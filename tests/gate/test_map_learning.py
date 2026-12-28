"""The map improves by itself, and nothing may spoil it: poses are known from the simulator."""

from __future__ import annotations

import json
import math
import shutil
from datetime import UTC, datetime, timedelta

import cv2
import numpy as np
import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz import learning as learning_mod
from image_guided_ptz.drivers.simulated import SimWorld, snow_panorama
from image_guided_ptz.learning import STRONG_INLIERS, SUPPORT_MIN_SUM, Look, MapLearning, Support, confirm_position
from image_guided_ptz.mapping import KeyframeMap, localize
from image_guided_ptz.vision.align import FeatureAligner

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_places_sim import _rig

T0 = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
SPOT = (10.0, -18.0)  # between the two rows of the map, wherever the run of chance put the lower one (-23 to -30)
VIEW = (13.5, -17.0)  # near it
SPOT_2, SPOT_3 = (-34.0, -12.0), (30.0, -30.0)
HEAVY = 0.45  # what is left of the setup map (15 or 16 points a view) places no picture, unless three views agree
NO_MAP = 0.6  # not one view of the setup map matches any more
ASIDE = 7.0  # degrees between two looks: the second one has to be turned a little
THIN_SNOW = 0.02  # a slightly soft picture keeps 60 points or more in two views (seeds 0-99); they must have 40 together
SNOW = 0.1  # leaves the sparse simulated map weak matches (20 to 60 points)


@pytest.fixture(scope="module")
def worlds():
    """The world the map was made in, and the same one under snow."""
    params = _rig().sim_camera.params
    plain = SimWorld(params)
    return {s: SimWorld(params, panorama=snow_panorama(plain.panorama, s)) if s else plain for s in (0, THIN_SNOW, SNOW, HEAVY, NO_MAP)}


@pytest.fixture
def data(sim_map, tmp_path):  # noqa: F811
    shutil.copytree(sim_map[0], tmp_path / "setup" / "map")
    return tmp_path / "setup"


@pytest.fixture
def ml(data, worlds):
    for w in worlds.values():  # the same pixel noise whatever ran before (see conftest)
        w._rng = np.random.default_rng(w.params.seed + 1)
    out = MapLearning(data, KeyframeMap.load(data / "map"))
    out.m.learned = out
    out.set_enabled(True)
    return out


def _look(ml, world, pose=SPOT, *, at=0, change=None, expected=None, second="same", **kw):
    """A look as a drive hands it over: the pose from the search, the expectation nearby."""
    image = world.render(*pose, 1.0)
    twin = world.render(*pose, 1.0)
    if change is not None:
        image, twin = change(image.copy()), change(twin.copy())
    loc = localize(ml.m, FeatureAligner(), image, prior=pose)
    ok = loc.success and geo.angular_distance((loc.pan, loc.tilt), pose) < 8
    return Look(image, (T0 + timedelta(hours=at)).isoformat(), expected=expected or (pose[0] + 1.0, pose[1] - 0.5),
                second=twin if isinstance(second, str) else second, found=(loc.pan, loc.tilt) if ok else None,
                inliers=loc.inliers if ok else 0, view=loc.view if ok else None, **kw)


def _files(ml):
    return sorted(p.name for p in ml.dir.iterdir() if p.suffix in (".jpg", ".npz")) if ml.dir.exists() else []


def _learn(ml, world, pose=SPOT, at=0.0):
    first = ml.observe(_look(ml, world, pose, at=at))
    assert first["result"] == "waiting", first
    second = ml.observe(_look(ml, world, (pose[0] + ASIDE, pose[1] + 0.5), at=at + 1))
    assert second["result"] == "learned", second
    return second["ids"][0]


def _put(ml, world, pose, at=0.0, learn=True, change=None):
    """An entry straight into the store, for tests of limits, undo and files."""
    look = _look(ml, world, pose, at=at, change=change)
    e = ml._new("view", look, pose, 30, reason="weak match", usual=200)
    e.features = f"learned/{e.id}.npz"
    cv2.imwrite(str(ml.data_dir / e.image), look.image)
    FeatureAligner().extract(look.image).to_npz(ml.data_dir / e.features)
    ml._keep_waiting(e)
    if learn:
        assert ml._add(e)
    return e.id


# ------------------------------------------------------------------ it learns
def test_a_weak_view_is_learned_after_a_second_look_and_then_found_better(ml, worlds):
    snow = worlds[SNOW]
    view = snow.render(*VIEW, 1.0)
    before = localize(ml.m, FeatureAligner(), view)
    name = _learn(ml, snow)
    after = localize(ml.m, FeatureAligner(), view)
    assert after.view == name and after.inliers > 1.5 * before.inliers
    assert geo.angular_distance((after.pan, after.tilt), VIEW) < 1.0
    entry = ml.state()["learned"][0]
    assert entry["kind"] == "view" and entry["reason"] == "weak match" and entry["matched"] < ml.weak_below(SPOT)
    assert geo.angular_distance((entry["pan"], entry["tilt"]), SPOT) < 1.0


def test_one_picture_alone_changes_nothing(ml, worlds):
    assert ml.observe(_look(ml, worlds[SNOW]))["result"] == "waiting"
    assert ml.state()["learned"] == [] and ml.state()["waiting"] == 1
    # again within ten minutes: the same gust, the same parked car - no second opinion
    again = ml.observe(_look(ml, worlds[SNOW], at=0.1))
    assert again["result"] == "waiting already" and ml.state()["learned"] == []


def test_one_weak_view_of_the_setup_is_not_enough_to_learn(ml, worlds):
    """What happens where the next row of the map lies too far away: nobody can say it is right."""
    look = _look(ml, worlds[SNOW])
    ml.m.keyframes[:] = ml.m.nearest(*SPOT, n=1)
    supports = ml._supports(ml.aligner.extract(look.image), SPOT, ml.m.hfov())
    assert len(supports) == 1 and SUPPORT_MIN_SUM <= supports[0].inliers < STRONG_INLIERS
    assert ml.observe(look)["result"] == "unconfirmed" and ml.state()["waiting"] == 0


def test_a_view_the_map_knows_well_is_not_learned(ml, worlds):
    assert ml.observe(_look(ml, worlds[0], (3.0, -9.0)))["result"] == "known"
    assert _files(ml) == []


def test_a_look_from_the_side_does_not_throw_a_waiting_picture_away(ml, worlds):
    name = _put(ml, worlds[SNOW], SPOT, learn=False)
    ml._waiting[0].pan, ml._waiting[0].tilt = SPOT
    beside = _look(ml, worlds[0], (1.0, -8.5), at=2)  # the map matches strongly there
    assert beside.inliers >= 100
    ml.observe(beside)
    assert [w.id for w in ml._waiting] == [name] or [e["id"] for e in ml.state()["learned"]] == [name]


def _unknown_look(ml, world, pose, at, **kw):
    """The map does not recognise this one (heavy snow): only the calculated position is known."""
    look = _look(ml, world, pose, at=at, **kw)
    look.found, look.inliers, look.view = None, 0, None
    return look


def _located_look(ml, world, pose, at, by=(120,), **kw):
    """The setup map locates it, by one strong view unless ``by`` says otherwise."""
    look = _look(ml, world, pose, at=at, **kw)
    look.found, look.inliers, look.view = pose, max(by), None
    ml._supports = lambda feats, near, reach: [learning_mod.Support(pose, n, f"k{i}") for i, n in enumerate(by)]
    return look


def test_two_steps_from_a_skewed_part_of_the_map_teach_nothing(ml, worlds):
    """The map is 5 degrees off around the starting point: both looks agree and are wrong."""
    heavy = worlds[HEAVY]
    for at, x in ((0, 2.0), (1, 3.0), (2, 4.0)):
        when = (T0 + timedelta(hours=at)).isoformat()
        ml._remember(learning_mod.Recent(heavy.render(x, -9.0, 1.0), (x + 5.0, -9.0), when))
        true = (14.0 + at * 4, -12.0)
        ml.observe(_unknown_look(ml, heavy, true, at=at + 0.1, expected=(true[0] + 4.0, -12.0)))
    assert ml.state()["learned"] == []
    # and one look the setup map locates rightly does not confirm the wrong position
    ml.observe(_located_look(ml, heavy, (14.0 + ASIDE, -12.0), at=4))
    assert ml.state()["learned"] == []


@pytest.mark.parametrize("why", ["too long ago", "movement disagrees", "too many steps"])
def test_when_a_picture_is_not_measured_against_the_last_one(ml, worlds, why):
    heavy = worlds[HEAVY]
    kw = {"hops": learning_mod.CHAIN_MAX_HOPS} if why == "too many steps" else {}
    ml._remember(learning_mod.Recent(heavy.render(2.0, -9.0, 1.0), (2.0, -9.0), T0.isoformat(), **kw))
    look = _unknown_look(ml, heavy, (14.0, -12.0), at=2 if why == "too long ago" else 0.1,
                         expected=(4.0, -9.0) if why == "movement disagrees" else None)
    assert ml.observe(look)["result"] == "gap"
    assert ml.state()["waiting"] == 0


# ------------------------------------------------------- attempts to spoil it
def _blur(img):
    return cv2.GaussianBlur(img, (0, 0), 3)


def _motion(img):
    return cv2.blur(img, (15, 1))


def _dark(img):
    return (img * 0.12).astype(np.uint8)


def _glare(img):
    return np.clip(img.astype(float) * 0.2 + 215, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("change, reason", [(_dark, "dark"), (_glare, "washed out"),
                                            (lambda w, i: w.smear(i, 1.6), "blurred"), (lambda w, i: w.smear(i, 1.2), "waiting")])
def test_only_a_sharp_picture_in_good_light_is_learned(ml, worlds, change, reason):
    # learned or not is about the picture here, not about the last matching point: under SNOW the soft
    # one had 39 to 49 of the 40 it needs (seed 25: 39, rightly not learned)
    world = worlds[THIN_SNOW if reason == "waiting" else SNOW]
    look = _look(ml, world, change=change if change in (_dark, _glare) else lambda img: change(world, img))
    look.found, look.inliers = SPOT, 30  # whatever the search made of it
    assert ml.observe(look)["result"] == reason
    assert ml.state()["waiting"] == (reason == "waiting") and (reason == "waiting" or _files(ml) == [])


def test_a_moving_camera_is_refused(ml, worlds):
    other = worlds[SNOW].render(SPOT[0] + 0.6, SPOT[1], 1.0)
    assert ml.observe(_look(ml, worlds[SNOW], second=other))["result"] == "moving"


def test_a_lying_search_result_does_not_place_a_picture_wrongly(ml, worlds):
    """The drive claims a pose 12 degrees off; the pictures decide."""
    for at in (0, 1, 2):
        look = _look(ml, worlds[SNOW], at=at)
        look.found = look.expected = (SPOT[0] + 12.0, SPOT[1])
        look.slack_deg = 30.0
        ml.observe(look)
    for e in ml.state()["learned"]:
        assert geo.angular_distance((e["pan"], e["tilt"]), SPOT) < 1.0


def _cover(img, share=0.7):
    h, w = img.shape[:2]
    patch = np.random.default_rng(9).integers(0, 255, (h // 8, w // 8, 3), np.uint8)
    img[:, : int(w * share)] = cv2.resize(patch, (w, h), interpolation=cv2.INTER_CUBIC)[:, : int(w * share)]
    return img


def test_an_animal_in_the_first_picture_is_cut_out(ml, worlds):
    def animal(img):
        h, w = img.shape[:2]
        patch = np.random.default_rng(4).integers(0, 255, (12, 12, 3), np.uint8)
        img[h // 3: h // 3 + 110, w // 2: w // 2 + 150] = cv2.resize(patch, (150, 110), interpolation=cv2.INTER_CUBIC)
        return img

    _put(ml, worlds[SNOW], SPOT, change=animal, learn=False)
    waiting = ml._waiting[0]
    had = len(ml.features(waiting))
    assert ml.observe(_look(ml, worlds[SNOW], (SPOT[0] + ASIDE, SPOT[1]), at=1))["result"] == "learned"
    kept = ml.features(ml._entries[0]).points
    h, w = ml.m.height, ml.m.width
    inside = ((kept[:, 0] > w // 2) & (kept[:, 0] < w // 2 + 150) & (kept[:, 1] > h // 3) & (kept[:, 1] < h // 3 + 110))
    assert inside.sum() == 0 and len(kept) < had


@pytest.mark.parametrize("off, looks", [(11.0, 1), (6.5, 2)])
def test_a_wrong_view_is_taken_out_once_the_map_contradicts_it(ml, worlds, off, looks):
    name = _put(ml, worlds[0], SPOT)
    ml._entries[0].pan += off  # as if a wrong position had got through all checks
    ml._save()
    # the snow has gone, and beside a setup view: that one matches strongly and disagrees
    for i in range(looks):
        assert [e["id"] for e in ml.state()["learned"]] == [name]
        ml.observe(_look(ml, worlds[0], (6.0, -9.5), at=30 + i))
    state = ml.state()
    assert state["learned"] == [] and state["history"][0]["action"] == "rejected" and state["history"][0]["id"] == name


def test_a_right_view_survives_small_disagreements_of_the_map(ml, worlds):
    name = _put(ml, worlds[0], SPOT)
    ml._entries[0].pan += 3.5
    ml._save()
    for i in range(4):
        ml.observe(_look(ml, worlds[0], (6.0, -9.5), at=30 + i))
    assert [e["id"] for e in ml.state()["learned"]] == [name]


def test_the_setup_view_wins_while_it_matches_strongly(ml, worlds):
    _learn(ml, worlds[SNOW])
    ml._entries[0].pan += 20.0
    loc = localize(ml.m, FeatureAligner(), worlds[0].render(3.0, -9.0, 1.0), prior=SPOT)
    assert loc.view is None and geo.angular_distance((loc.pan, loc.tilt), (3.0, -9.0)) < 1.0


@pytest.mark.parametrize("supports, ok", [
    ([(10, 0, 99)], False),  # one view alone, not strong
    ([(10, 0, 100)], True),
    ([(10, 0, 20), (10.5, 0.2, 20)], True),
    ([(10, 0, 16), (10.5, 0.2, 16)], False),  # agree, but too thin
    ([(10, 0, 30), (14, 0, 30)], False),  # contradict each other
    ([(10, 0, 30), (10.4, 0, 30), (40, 0, 58)], False),  # one view says otherwise, nearly as strongly
    ([(10, 0, 100), (16, 0, 60)], False),
    ([(10, 0, 30), (10.4, 0, 30), (40, 0, 20)], True),  # a stray weak match does not count
])
def test_when_a_position_counts_as_confirmed(supports, ok):
    got = confirm_position([Support((p, t), n, str(i)) for i, (p, t, n) in enumerate(supports)], (10.0, 0.0), 6.0)
    assert (got is not None) == ok
    if ok:
        assert abs(got[0][0] - 10.0) < 1.0


# -------------------------------------------------------- undo, limits, files
def test_nothing_learned_ever_touches_the_setup_and_undo_restores_it(ml, data, worlds):
    before = {p: p.read_bytes() for p in (data / "map").rglob("*") if p.is_file()}
    view = worlds[SNOW].render(*VIEW, 1.0)
    was = localize(ml.m, FeatureAligner(), view).to_dict()
    name = _learn(ml, worlds[SNOW])
    assert ml.image(name).is_file() and len(_files(ml)) == 2
    removed = ml.undo(name)
    assert [e["id"] for e in removed] == [name] and _files(ml) == []
    assert {p: p.read_bytes() for p in (data / "map").rglob("*") if p.is_file()} == before
    now = localize(ml.m, FeatureAligner(), view).to_dict()
    for d in (was, now):
        d.pop("seconds")
    assert now == was
    with pytest.raises(KeyError):
        ml.undo(name)
    with pytest.raises(KeyError):
        ml.image(name)
    assert _put(ml, worlds[SNOW], SPOT_2, at=5) != name, "an id is never used again"


def test_no_learned_view_helps_to_place_another_one(ml, worlds):
    """Errors would add up from one to the next, and undoing one would not be enough."""
    heavy = worlds[NO_MAP]
    _put(ml, heavy, SPOT)
    look = _look(ml, heavy, (SPOT[0] + ASIDE, SPOT[1]), at=2)
    assert ml._supports(ml.aligner.extract(look.image), (SPOT[0] + ASIDE, SPOT[1]), ml.m.hfov()) == [], "nobody else"
    assert look.view == "v1" and look.inliers >= 100, "the learned view locates it, and strongly"
    assert ml.observe(look)["result"] == "known"
    assert ml.state()["waiting"] == 0 and ml._recent == [], "nothing is measured from there either"
    assert ml.state()["learned"][0]["uses"] == 1


def test_switched_off_everything_is_as_without_it(ml, data, worlds):
    _learn(ml, worlds[SNOW])
    ml.set_enabled(False)
    view = worlds[SNOW].render(*VIEW, 1.0)
    off = localize(ml.m, FeatureAligner(), view).to_dict()
    plain = localize(KeyframeMap.load(data / "map"), FeatureAligner(), view).to_dict()
    for d in (off, plain):
        d.pop("seconds")
    assert off == plain and "view" not in off
    assert ml.observe(_look(ml, worlds[SNOW], SPOT_2, at=9)) == {"result": "off"}
    ml.set_enabled(True)
    assert localize(ml.m, FeatureAligner(), view).view == "v1", "kept on disk and used again"


def test_a_data_folder_that_never_learned_gets_no_file(data, worlds):
    m = KeyframeMap.load(data / "map")
    m.learned = MapLearning(data, m)
    assert m.learned.state()["enabled"] is False
    localize(m, FeatureAligner(), worlds[0].render(*SPOT, 1.0), prior=SPOT)
    assert not (data / "learned").exists()


def test_the_least_useful_view_goes_first(ml, worlds, monkeypatch):
    monkeypatch.setattr(learning_mod, "MAX_ENTRIES", 2)
    a = _learn(ml, worlds[SNOW])
    b = _put(ml, worlds[SNOW], SPOT_2, at=5)
    ml._entries[0].uses = 3
    ml._save()
    c = _put(ml, worlds[SNOW], SPOT_3, at=10)
    state = ml.state()
    assert {e["id"] for e in state["learned"]} == {a, c} and len(_files(ml)) == 4
    assert [h["id"] for h in state["history"] if h["action"] == "dropped"] == [b]


def test_the_disk_limit_holds(ml, worlds, monkeypatch):
    a = _learn(ml, worlds[SNOW])
    monkeypatch.setattr(learning_mod, "MAX_BYTES", int(1.5 * ml._bytes(ml._pictures())))
    b = _put(ml, worlds[SNOW], SPOT_2, at=5)
    assert [e["id"] for e in ml.state()["learned"]] == [b] != [a]


def test_waiting_pictures_are_limited_and_expire(ml, worlds, monkeypatch):
    monkeypatch.setattr(learning_mod, "MAX_WAITING", 2)
    for i, pose in enumerate([SPOT, SPOT_2, SPOT_3]):
        _put(ml, worlds[SNOW], pose, at=i, learn=False)
    assert ml.state()["waiting"] == 2 and len(_files(ml)) == 4
    _put(ml, worlds[SNOW], SPOT, at=24 * 20, learn=False)
    assert ml.state()["waiting"] == 1 and len(_files(ml)) == 2


@pytest.mark.parametrize("content", [b"", b"{", b"[]", b'{"enabled": true}', b"\xff\xfe\x00"])
def test_a_broken_file_switches_learning_off_and_never_stops_the_camera(data, worlds, content):
    (data / "learned").mkdir()
    (data / "learned" / "learned.json").write_bytes(content)
    m = KeyframeMap.load(data / "map")
    m.learned = MapLearning(data, m)
    assert localize(m, FeatureAligner(), worlds[0].render(*SPOT, 1.0), prior=SPOT).success
    assert m.learned.state()["enabled"] is False
    assert (data / "learned" / "learned.unreadable").read_bytes() == content
    assert m.learned.set_enabled(True)["enabled"] is True


def test_a_missing_picture_or_feature_file_drops_only_that_entry(ml, data, worlds):
    a = _learn(ml, worlds[SNOW])
    b = _put(ml, worlds[SNOW], SPOT_2, at=5)
    (data / "learned" / f"{a}.npz").unlink()
    assert [e["id"] for e in MapLearning(data).state()["learned"]] == [b]


@pytest.mark.parametrize("broken", [None, b"", b"PK\x03\x04 no archive"])
def test_a_feature_file_that_vanishes_or_breaks_never_stops_a_search(ml, data, worlds, broken):
    name = _learn(ml, worlds[SNOW])
    _put(ml, worlds[SNOW], SPOT_2, at=9, learn=False)
    ml._features.clear()
    for p in (data / "learned").glob("*.npz"):
        p.unlink() if broken is None else p.write_bytes(broken)
    view = worlds[SNOW].render(*VIEW, 1.0)
    assert localize(ml.m, FeatureAligner(), view).view is None and name
    ml.observe(_look(ml, worlds[SNOW], at=12))
    ml.observe(_look(ml, worlds[SNOW], SPOT_2, at=13))


def test_a_new_setup_makes_the_old_views_void(ml, data, worlds):
    _learn(ml, worlds[SNOW])
    p = data / "map" / "map.json"
    d = json.loads(p.read_text())
    d["keyframes"][0]["pan"] += 3.0
    p.write_text(json.dumps(d))
    state = MapLearning(data).state()
    assert state["learned"] == [] and state["enabled"] is True and state["history"][0]["action"] == "dropped"


def test_a_second_object_on_the_folder_is_noticed(ml, data, worlds):
    name = _learn(ml, worlds[SNOW])
    other = MapLearning(data)
    other.set_enabled(False)
    assert ml.active is False
    other.set_enabled(True)
    other.undo(name)
    assert ml.state()["learned"] == []
    assert localize(ml.m, FeatureAligner(), worlds[SNOW].render(*SPOT, 1.0), prior=SPOT).view is None


def test_a_full_disk_does_not_disturb_the_camera(ml, worlds, monkeypatch):
    def full(*a, **k):
        raise OSError(28, "No space left on device")

    look = _look(ml, worlds[SNOW])
    monkeypatch.setattr(learning_mod.Features, "to_npz", full)
    ml.submit(lambda: ml.observe(look))
    assert ml.flush(30)
    assert ml.state()["learned"] == [] and ml.state()["waiting"] == 0


# --------------------------------------------------------------------- areas
def test_a_place_that_cannot_be_located_is_marked_and_cleared(ml, worlds):
    plain = np.full((ml.m.height, ml.m.width, 3), 120, np.uint8)
    ml.observe(Look(plain, T0.isoformat(), expected=(5.0, -40.0), second=plain))
    unknown = SimWorld(_rig(seed=77).sim_camera.params).render(*SPOT, 1.0)
    ml.observe(Look(unknown, T0.isoformat(), expected=(-30.0, -38.0), second=unknown))
    kinds = {a["kind"]: a for a in ml.areas() if a["source"] == "drive"}
    assert set(kinds) == {"gap", "not_locatable"}
    gap = kinds["gap"]
    assert gap["pan_range"][0] <= -30.0 <= gap["pan_range"][1] and gap["tries"] == 1
    ml._reached((-30.0, -38.0))
    assert [a["kind"] for a in ml.areas() if a["source"] == "drive"] == ["not_locatable"]


def test_state_and_areas_are_json(ml, worlds):
    _learn(ml, worlds[SNOW])
    json.dumps([ml.state(), ml.areas()])
    assert math.isfinite(ml.state()["bytes"])
