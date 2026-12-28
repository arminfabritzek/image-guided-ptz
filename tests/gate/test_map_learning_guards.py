"""One test for each limit that protects the map: without that limit the test fails."""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np
import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz import learning as learning_mod
from image_guided_ptz.drivers.simulated import SimWorld, snow_panorama
from image_guided_ptz.learning import Reference
from image_guided_ptz.mapping import PoseMatch, localize, match_pose
from image_guided_ptz.vision.align import FeatureAligner

from test_goto_benchmark import sim_map  # noqa: F401
from test_map_learning import (ASIDE, HEAVY, SNOW, SPOT, SPOT_2, T0, VIEW, _look, _put,  # noqa: F401
                               _unknown_look, data, ml, worlds)

NEXT = (SPOT[0] + ASIDE, SPOT[1])


def _patch(img, x0, x1):
    """Something large and textured between ``x0`` and ``x1`` (shares of the width)."""
    h, w = img.shape[:2]
    noise = np.random.default_rng(9).integers(0, 255, (h // 8, w // 8, 3), np.uint8)
    img = img.copy()
    img[:, int(x0 * w):int(x1 * w)] = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)[:, int(x0 * w):int(x1 * w)]
    return img


def test_both_looks_must_give_the_same_position(ml, worlds):  # CONFIRM_AGREE_DEG
    name = _put(ml, worlds[SNOW], SPOT, learn=False)
    ml._waiting[0].pan -= 4.0
    ml._save()
    ml.observe(_look(ml, worlds[SNOW], NEXT, at=1))
    assert ml.state()["learned"] == [] and ml._waiting[0].id == name and ml._waiting[0].misses == 1


def _thin(ml, entry, keep):
    """The entry with only ``keep`` of its points."""
    f = ml.features(entry)
    pick = np.sort(np.random.default_rng(1).permutation(len(f))[:keep])
    ml._features[entry.id] = learning_mod._only(f, pick)


def test_a_strong_setup_view_leaves_no_word_to_a_learned_one(ml, worlds):  # LEARNED_NOT_NEEDED
    _put(ml, worlds[0], SPOT)
    asked = []
    real = ml.best_match
    ml.best_match = lambda *a: asked.append(1) or real(*a)
    pose = (3.0, -9.0)
    loc = localize(ml.m, FeatureAligner(), worlds[0].render(*pose, 1.0), prior=pose)
    assert loc.inliers >= 100 and loc.view is None and asked == []
    localize(ml.m, FeatureAligner(), worlds[SNOW].render(*VIEW, 1.0), prior=VIEW)
    assert asked == [1]


def test_only_so_many_views_of_one_spot(ml, worlds):  # MAX_PER_SPOT
    names = [_put(ml, worlds[SNOW], (SPOT[0] + i, SPOT[1]), at=i) for i in range(6)]
    other = _put(ml, worlds[SNOW], SPOT_2, at=7)
    assert {e["id"] for e in ml.state()["learned"]} == {*names[2:], other}


def test_a_picture_that_matches_no_better_than_the_map_is_not_learned(ml, worlds):  # MIN_GAIN
    name = _put(ml, worlds[SNOW], SPOT, learn=False)
    first = ml.features(ml._waiting[0])
    matched = match_pose(ml.m, ml.aligner, first, SPOT, 1.0, ml.aligner.extract(worlds[SNOW].render(*NEXT, 1.0)), 15)
    assert ml._second_look(_look(ml, worlds[SNOW], NEXT, at=1), ml.aligner.extract(worlds[SNOW].render(*NEXT, 1.0)), NEXT,
                           list(ml._waiting), int(matched.inliers / 1.2), learning_mod.BY_STRONG) == []
    assert ml.state()["learned"] == [] and name


def test_a_position_read_far_aside_of_a_setup_view_teaches_nothing(ml, worlds, monkeypatch):  # SUPPORT_REACH
    aligner = FeatureAligner()

    def says(kf, share):
        aside = (kf.pan + share * ml.m.hfov(), kf.tilt)
        feats = aligner.extract(worlds[0].render(*aside, 1.0))
        return f"kf{kf.id}" in {s.key for s in ml._supports(feats, aside, ml.m.hfov())}

    for kf in ml.m.keyframes[1:4]:
        assert says(kf, 0.2) and not says(kf, 0.5)  # the map reads an offset up to 12 % too small
    monkeypatch.setattr(learning_mod, "SUPPORT_REACH", 9.0)
    assert any(says(kf, 0.5) for kf in ml.m.keyframes[1:4]), "it is this limit that keeps them out"


def test_a_long_drive_does_not_widen_what_is_learned(ml, worlds):  # EXPECTED_SLACK_DEG
    look = _look(ml, worlds[SNOW], expected=(SPOT[0] - 9.0, SPOT[1]), slack_deg=15.0)
    assert ml.observe(look)["result"] == "unconfirmed" and ml.state()["waiting"] == 0


# ------------------------------------------------------ places and the home view
@pytest.fixture
def deeper(worlds):
    """More snow: the original place picture keeps 64 to 76 points in real matching, so it is weak."""
    return SimWorld(worlds[0].params, panorama=snow_panorama(worlds[0].panorama, 0.17))


def _arrival(ml, world, at, pose=SPOT, change=None):
    image = world.render(*pose, 1.0)
    if change is not None:
        image = change(image)
    look = _look(ml, world, pose, at=at)
    look.image, look.second = image, image
    ml._seen_through_lens(world.render(*SPOT_2, 1.0), SPOT_2, None)
    return look


@pytest.fixture
def original(ml, worlds):
    image = worlds[0].render(*SPOT, 1.0)
    ml._usual["tree|s"] = [400] * 5
    ml._save()
    return Reference(image, image)


def _visit(ml, original, look, pose=SPOT):
    return ml.observe_reference("tree", "s", original, look, None, pose, 1.0)["result"]


def _says_points(ml, original, monkeypatch, points):
    """The next arrivals match the original with these many points, one after the other."""
    real, points = ml.aligner.align, iter(points)

    def align(reference, *a, **k):
        r = real(reference, *a, **k)
        return dataclasses.replace(r, inliers=next(points)) if reference is original.image else r

    monkeypatch.setattr(ml.aligner, "align", align)


@pytest.mark.parametrize("before, points, result", [
    ([170, 170, 170], 51, "known"), ([170, 170, 170], 50, "waiting"),
    ([170, 170], 40, "known"), ([170, 170], 39, "waiting"),  # two arrivals do not say what is usual
    ([100, 100, 100], 40, "known"), ([100, 100, 100], 39, "waiting"),
])
def test_an_arrival_is_weak_below_three_tenths_of_the_usual_points(  # REF_WEAK_SHARE, REF_WEAK_MIN, REF_MIN_HITS
        ml, deeper, original, monkeypatch, before, points, result):
    ml._usual["tree|s"] = list(before)
    look = _arrival(ml, deeper, 0)
    _says_points(ml, original, monkeypatch, [points])
    assert _visit(ml, original, look) == result


@pytest.mark.parametrize("points, results", [
    ([162, 170, 181, 50], ["known"] * 3 + ["waiting"]),
    ([167, 164, 179, 57, 60, 51, 45, 39], ["known"] * 7 + ["waiting"]),
])
def test_the_points_two_processors_counted_in_the_same_snow(ml, deeper, original, monkeypatch, points, results):
    """One drive in snow with points around the limit: a processor without FMA counted the second row and learned
    nothing in five rounds. Both follow the rule. Every arrival that is not weak counts as usual, a weak one does
    not: in the second row the usual points sink from 167 to 60 and the limit to its minimum of 40."""
    ml._usual.pop("tree|s")
    _says_points(ml, original, monkeypatch, points)
    assert [_visit(ml, original, _arrival(ml, deeper, at)) for at in range(len(points))] == results
    assert ml._usual["tree|s"] == points[:-1]


def _gap_visit(ml, world, later, monkeypatch, off=1.0):
    """One visit of a gap at pan 45 from (3, -9); from the first step on the camera sees
    ``later``. ``off``: degrees between the calculated movement and the true one."""
    from image_guided_ptz.stages import gaps

    steps, looks, true = [], [], [3.0, -9.0]

    class Frame:
        def __init__(self):
            self.image = (later if steps else world).render(*true, 1.0)

    class Session:
        aligner = ml.aligner

        def settled_or_new(self):
            return Frame()

        settled_frame = settled_or_new

        def read(self, **k):
            return Frame()

    class Runner:
        learning, m, gap_runs = ml, ml.m, 0

        def _fast(self, s, pose, start, cfg):
            return {"pose": list(true)}

        def _remember_pose(self, *a):
            pass

    def step(s, runner, pose, goal):
        steps.append(1)
        true[0] += 14.0
        return pose[0] + 14.0 + off, pose[1]

    monkeypatch.setattr(gaps, "_step", step)
    monkeypatch.setattr(ml, "measure", lambda before, pose, now: PoseMatch(true[0], true[1], 1.0, 0.0, 90, 1.0, None))
    monkeypatch.setattr(ml, "submit", lambda job: looks.append(job.__defaults__[0]))
    result = gaps._visit(Session(), Runner(), {"pan": 45.0, "tilt": -9.0}, (3.0, -9.0))
    return result, looks


def test_filling_a_gap_stops_where_picture_and_movement_disagree(ml, worlds, monkeypatch):  # CHAIN_SLACK_DEG
    for off, measured in ((7.0, False), (1.0, True)):
        _, looks = _gap_visit(ml, worlds[0], worlds[HEAVY], monkeypatch, off)
        assert any(look.chained is not None for look in looks) == measured, off
        # the located picture it starts from is offered too: it confirms what an earlier run saw
        assert geo.angular_distance(looks[0].found, (3.0, -9.0)) < 1.0
        assert looks[0].view is None and looks[0].chained is None


def test_a_gap_is_not_measured_from_what_an_object_located(ml, worlds, monkeypatch):  # sound() in gaps
    from image_guided_ptz.stages import gaps

    monkeypatch.setattr(gaps, "LOCATED_INLIERS", 50)  # the simulator's view after the first step has about 95
    monkeypatch.setattr(ml, "sound", lambda feats, pose: False)
    assert _gap_visit(ml, worlds[0], worlds[HEAVY], monkeypatch) == ("unreached", [])
    # on the way: such a picture is one more step from the last sound one, not a new start
    for sound, first_step_measured in ((True, False), (False, True)):
        monkeypatch.setattr(ml, "sound", lambda feats, pose, sound=sound: sound or pose[0] < 10)
        _, looks = _gap_visit(ml, worlds[0], worlds[0], monkeypatch)
        assert any(look.chained is not None and look.chained[0] < 20 for look in looks) == first_step_measured


def test_only_points_that_moved_are_kept(ml, worlds):  # the ``moved`` part of _same_points
    """A drop that by chance lies where the turned scene would be drawn: still at its pixel."""
    aligner = FeatureAligner()
    f = aligner.extract(worlds[SNOW].render(*SPOT, 1.0))
    still = np.eye(3)
    assert ml._same_points(f, f, still, moved=False) is not None
    assert ml._same_points(f, f, still) is None, "nothing moved: nothing is known about any point"


# ------------------------------------------------------- matches that are no turn
def _zoomed(monkeypatch, zoom, of=lambda view: True):
    """Matches come out with another scale than a turn of the camera can give."""
    real = learning_mod.match_pose

    def match(m, aligner, view, *a):
        r = real(m, aligner, view, *a)
        return r if r is None or not of(view) else dataclasses.replace(r, zoom=r.zoom * zoom)

    monkeypatch.setattr(learning_mod, "match_pose", match)


@pytest.mark.parametrize("zoom,confirms", [(1.0, True), (1.1, False)])
def test_a_match_that_is_no_turn_confirms_nothing(ml, worlds, monkeypatch, zoom, confirms):  # stretched in _supports
    feats = ml.aligner.extract(worlds[0].render(3.0, -9.0, 1.0))
    _zoomed(monkeypatch, zoom)
    assert bool(ml._supports(feats, (3.0, -9.0), ml.m.hfov())) == confirms


@pytest.mark.parametrize("zoom,learned", [(1.0, True), (1.1, False)])
def test_a_second_look_that_is_no_turn_teaches_nothing(ml, worlds, monkeypatch, zoom, learned):  # stretched there
    _put(ml, worlds[SNOW], SPOT, learn=False)
    first = ml.features(ml._waiting[0])
    _zoomed(monkeypatch, zoom, of=lambda view: view is first)
    ml.observe(_look(ml, worlds[SNOW], NEXT, at=1))
    assert bool(ml.state()["learned"]) == learned


# ------------------------------------------------- matches on one part of the picture
@pytest.mark.parametrize("left,right,ok", [(0.1, 0.9, True), (0.2, 0.8, True), (0.3, 0.7, False), (0.0, 0.4, False)])
def test_the_points_that_confirm_a_position_lie_across_the_picture(left, right, ok):  # SPREAD_MIN
    many = [learning_mod.Support((10.0, -10.0), 200, "kf1", across=np.linspace(left, right, 200)),
            learning_mod.Support((10.5, -10.0), 150, "kf2", across=np.linspace(left, right, 150))]
    assert (learning_mod.confirm_position(many, (10.0, -10.0), 6.0) is not None) == ok
    stray = np.r_[np.linspace(left, right, 197), 0.0, 0.98, 0.99]
    many[0] = dataclasses.replace(many[0], across=stray)
    assert (learning_mod.confirm_position(many, (10.0, -10.0), 6.0) is not None) == ok, "a few stray points change nothing"


def test_two_views_that_together_cover_the_picture_confirm(ml):
    views = [learning_mod.Support((10.0, -10.0), 120, "kf1", across=np.linspace(0.0, 0.45, 120)),
             learning_mod.Support((10.5, -10.0), 120, "kf2", across=np.linspace(0.55, 1.0, 120))]
    assert learning_mod.confirm_position(views, None, 6.0) is not None
    assert learning_mod.confirm_position(views[:1], None, 6.0) is None


@pytest.mark.parametrize("right,known", [(0.9, True), (0.45, False)])
def test_nothing_is_measured_from_a_picture_an_object_located(ml, worlds, monkeypatch, right, known):  # sound anchors
    start, heavy = (3.0, -9.0), worlds[HEAVY]
    monkeypatch.setattr(ml, "_supports", lambda feats, near, reach: [
        learning_mod.Support(start, 150, "kf1", across=np.linspace(0.05, right, 150))]
        if geo.angular_distance(near, start) < 0.1 else [])
    ml.located(heavy.render(*start, 1.0), start, T0.isoformat())
    res = ml.observe(_unknown_look(ml, heavy, SPOT, 0.1))["result"]
    assert (res != "gap") == known, res


# ------------------------------------------------------------- waiting pictures, areas
def test_a_picture_nothing_shows_again_is_given_up(ml, worlds):  # CONFIRM_MISSES
    name = _put(ml, worlds[SNOW], SPOT, learn=False)
    ml._waiting[0].pan -= 4.0
    ml._save()
    still = []
    for at in (1, 2, 3):
        ml.observe(_look(ml, worlds[SNOW], NEXT, at=at))
        still.append(name in [w.id for w in ml._waiting])
    assert still == [True, True, False] and not (ml.dir / f"{name}.jpg").exists()


def test_undo_all_takes_the_marked_areas_back(ml):
    ml._mark((45.0, -9.0), "gap", T0.isoformat())
    assert ml.areas()
    ml.undo_all()
    assert ml.areas() == []


def test_the_position_is_the_mean_of_the_two_looks(ml, worlds):
    """An error of the first look counts half in the entry."""
    second, at = _look(ml, worlds[SNOW], NEXT, at=1), []
    for off in (0.0, -1.0):
        _put(ml, worlds[SNOW], SPOT, learn=False)
        ml._waiting[0].proof = learning_mod.BY_STRONG
        ml._waiting[0].pan += off
        ml._waiting[0].tilt += off
        ml._save()
        assert ml.observe(second)["result"] == "learned"
        at.append((ml._entries[0].pan, ml._entries[0].tilt))
        ml.undo_all()
    assert at[1][0] - at[0][0] == pytest.approx(-0.5, abs=0.2) and at[1][1] - at[0][1] == pytest.approx(-0.5, abs=0.2)


def test_only_its_own_files_are_ever_deleted(ml, data, worlds):
    """Whatever a file says: nothing outside its folder, and nothing it did not name itself."""
    name = _put(ml, worlds[SNOW], SPOT)
    setup = data / "map" / ml.m.keyframes[0].image
    notes = ml.dir / "notes.jpg"
    notes.write_bytes(b"x")
    ml._entries[0].wide_image = str(setup.relative_to(data))
    ml._save()
    ml.undo(name)
    e = ml._new("view", _look(ml, worlds[SNOW], SPOT_2), SPOT_2, 30, reason="weak match", usual=200)
    e.image, e.features, e.wide_image = "learned/notes.jpg", "map/map.json", "learned/../map/map.json"
    ml._delete_files([e])
    assert setup.is_file() and notes.is_file() and (data / "map" / "map.json").is_file()
    outside = [data / "v7.jpg", data / "map" / "v7.jpg", data / "map" / "v7.npz"]  # even with such a name
    for p in outside:
        p.write_bytes(b"x")
    e.image, e.features, e.wide_image = "v7.jpg", "map/v7.npz", "learned/../map/v7.jpg"
    ml._delete_files([e])
    assert all(p.is_file() for p in outside)


# ----------------------------------------------------------------- dirt on the lens
def _still_points(ml, monkeypatch, before, after):
    """What another picture shows at the same pixels, before and after painting over."""
    calls = []

    def fixed(a, b):
        calls.append(1)
        share = before if len(calls) == 1 else after
        n = share if isinstance(share, int) else int(share * len(a))
        return np.random.default_rng(0).permutation(len(a))[:n], np.zeros(0, int)

    monkeypatch.setattr(ml, "_others", lambda *a: [None])
    monkeypatch.setattr(ml, "_fixed", fixed)


@pytest.mark.parametrize("before,after,kept", [(10, 0, True), (10, 5, True), (10, 6, False), (1.0, 0, False)])
def test_a_picture_with_too_much_on_the_lens_is_not_kept(ml, worlds, monkeypatch, before, after, kept):
    """LENS_MAX_LEFT: such points are still there. LENS_MAX_SHARE: hardly any scene is left."""
    _still_points(ml, monkeypatch, before, after)
    assert (ml._clean(worlds[0].render(3.0, -9.0, 1.0), SPOT, None) is not None) == kept


