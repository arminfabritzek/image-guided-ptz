"""Map learning on real pictures: snow, drops, blur and what a comparison makes of them.

What is decided from given matches is tested in ``tests/gate/test_map_learning*.py``. Two tests
here are whole drives: they need what snow does to a real match."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import cv2
import numpy as np
import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz import learning as learning_mod
from image_guided_ptz.learning import MapLearning, stretched
from image_guided_ptz.mapping import PoseMatch, localize, match_pose
from image_guided_ptz.stages.places import final_check
from image_guided_ptz.vision.align import FeatureAligner

import test_focus
from test_goto_benchmark import sim_map  # noqa: F401
from test_learning_crossings import RECT, _record
from test_map_learning import (ASIDE, HEAVY, SNOW, SPOT, SPOT_2, T0, VIEW, _blur, _cover, _dark, _files, _glare,  # noqa: F401
                               _learn, _located_look, _look, _motion, _put, _unknown_look, data, ml, worlds)
from test_map_learning_attacks import _teach, _wrong_answers, burnt_in, dirt
from test_map_learning_drives import _place, _results, _snow, _true, ctl, hours  # noqa: F401
from test_map_learning_guards import NEXT, _arrival, _patch, _thin, _visit, deeper, original  # noqa: F401
from test_places_sim import place_dir  # noqa: F401


def test_weak_views_do_not_confirm_what_a_step_measured(ml, worlds):
    """Around the starting point the map is askew, and its weak views there say the same."""
    heavy = worlds[HEAVY]
    ml._remember(learning_mod.Recent(heavy.render(2.0, -9.0, 1.0), (2.0, -9.0), T0.isoformat()))
    assert ml.observe(_unknown_look(ml, heavy, (14.0, -12.0), at=0.1))["result"] == "waiting"
    aside = (14.0 + ASIDE, -12.0)
    assert ml.observe(_located_look(ml, heavy, aside, at=1, by=(60, 50)))["result"] == "waiting already"
    assert ml.observe(_located_look(ml, heavy, aside, at=2, by=(120,)))["result"] == "learned"


def test_a_picture_the_map_does_not_know_is_measured_against_the_last_located_one(ml, worlds):
    heavy = worlds[HEAVY]
    ml._remember(learning_mod.Recent(heavy.render(2.0, -9.0, 1.0), (2.0, -9.0), T0.isoformat()))
    out = ml.observe(_unknown_look(ml, heavy, (14.0, -12.0), at=0.1))
    assert out["result"] == "waiting" and geo.angular_distance(out["pose"], (14.0, -12.0)) < 1.0
    # another drive, an hour later: measured again the same way it agrees, and proves nothing,
    # for both would share an error of the map around the starting point
    ml._remember(learning_mod.Recent(heavy.render(3.0, -9.0, 1.0), (3.0, -9.0), (T0 + timedelta(hours=1)).isoformat()))
    assert ml.observe(_unknown_look(ml, heavy, (14.0 + ASIDE, -12.0), at=1.1))["result"] == "waiting already"
    assert ml.state()["learned"] == []
    # the snow gets less: the setup map locates the third look itself
    assert ml.observe(_located_look(ml, heavy, (14.0 + ASIDE, -12.0), at=2))["result"] == "learned"
    loc = localize(ml.m, FeatureAligner(), heavy.render(17.0, -13.0, 1.0))
    assert loc.view is not None and geo.angular_distance((loc.pan, loc.tilt), (17.0, -13.0)) < 1.0


@pytest.mark.parametrize("change, reason", [(_blur, "blurred"), (_motion, "blurred"), (_dark, "dark"),
                                            (_glare, "washed out")])
def test_a_bad_picture_is_refused(ml, worlds, change, reason):
    look = _look(ml, worlds[SNOW], change=change)
    look.found, look.inliers = SPOT, 30  # whatever the search made of it
    assert ml.observe(look)["result"] == reason
    assert ml.state()["waiting"] == 0 and _files(ml) == []


def test_a_position_nobody_confirms_is_refused(ml, worlds):
    look = _look(ml, worlds[SNOW])
    look.expected = (SPOT[0] - 25.0, SPOT[1])  # the drive should have ended elsewhere
    assert ml.observe(look)["result"] == "unconfirmed"
    foreign = np.random.default_rng(3).integers(0, 255, (56, 100, 3), np.uint8)
    look = _look(ml, worlds[SNOW])
    look.image = look.second = cv2.resize(foreign, (look.image.shape[1], look.image.shape[0]),
                                          interpolation=cv2.INTER_NEAREST)
    assert ml.observe(look)["result"] in ("unconfirmed", "moving")
    assert ml.state()["waiting"] == 0


def test_something_large_before_the_scene_is_thrown_away(ml, worlds):
    first = ml.observe(_look(ml, worlds[SNOW], change=_cover))
    if first["result"] == "waiting":  # sharp, still, and the free part gave the position
        ml.observe(_look(ml, worlds[SNOW], at=1))
    assert ml.state()["learned"] == []


def test_a_learned_view_answers_only_for_what_it_mostly_shows(ml, worlds):
    """Two pictures that share a strip match, but the position is stretched far beyond it."""
    heavy = worlds[HEAVY]
    _put(ml, heavy, SPOT)
    aligner = FeatureAligner()
    beside, far = heavy.render(SPOT[0] + 15, SPOT[1], 1.0), heavy.render(SPOT[0] + 30, SPOT[1], 1.0)
    assert localize(ml.m, aligner, beside).view == "v1"
    raw = aligner.align_features(ml.features(ml._entries[0]), aligner.extract(far))
    assert raw.success and raw.inliers >= learning_mod.LEARNED_MIN_INLIERS, "the match itself is there"
    assert not localize(ml.m, aligner, far).success


@pytest.mark.parametrize("share", [0.06, 0.12, 0.2, 0.25, 0.4])
@pytest.mark.parametrize("strength", [SNOW, HEAVY])
def test_drops_on_the_lens_never_teach_a_wrong_view(ml, worlds, share, strength):
    log = _teach(ml, worlds[strength], lambda at: lambda img: dirt(img, share))
    wrong, right = _wrong_answers(ml, worlds[strength], lambda at: lambda img: dirt(img, share))
    assert not wrong, (log, wrong)
    if share <= 0.12:
        assert ml.state()["learned"] and right, ("the scene around the drops is still learned", log)


@pytest.mark.parametrize("strength", [SNOW, HEAVY])
def test_burnt_in_text_never_teaches_a_wrong_view(ml, worlds, strength):
    log = _teach(ml, worlds[strength], burnt_in)
    wrong, right = _wrong_answers(ml, worlds[strength], burnt_in)
    assert not wrong and right and ml.state()["learned"], (log, wrong)
    h = ml.m.height
    for e in ml._entries:  # the text itself is not among the points
        assert (ml.features(e).points[:, 1] > h - 12).sum() <= 2


def test_a_place_picture_is_painted_over_where_the_lens_is_dirty(ml, worlds):
    snow = worlds[SNOW]

    def dirty(img):
        return dirt(img, 0.12)

    clean, dirt_only = snow.render(*SPOT, 1.0), dirty(np.full((ml.m.height, ml.m.width, 3), 120, np.uint8))
    assert ml._clean(dirty(clean), SPOT, None) is None, "nothing to compare with"
    ml._seen_through_lens(dirty(snow.render(*SPOT_2, 1.0)), SPOT_2, None)
    out = ml._clean(dirty(clean), SPOT, None)
    aligner = FeatureAligner()
    was = aligner.align(dirty(clean), dirt_only)
    now = aligner.align(out, dirt_only)
    assert was.inliers >= 60 and (not now.success or now.inliers < 10)
    assert aligner.align(clean, out).inliers > 100, "the scene is still there"
    ml._lens = [(img, d, t - learning_mod.LENS_WITHIN_S - 1) for img, d, t in ml._lens]
    assert ml._clean(dirty(clean), SPOT, None) is None, "too long ago"


def test_a_learned_view_never_overrides_the_calculated_movement(ml, worlds):
    heavy = worlds[HEAVY]
    _put(ml, heavy, SPOT)
    image = heavy.render(*VIEW, 1.0)
    there, elsewhere = (VIEW[0] + 5.0, VIEW[1]), (VIEW[0] + 14.0, VIEW[1])
    aligner = FeatureAligner()
    assert localize(ml.m, aligner, image, prior=there, slack_deg=6.0).view == "v1"
    assert not localize(ml.m, aligner, image, prior=elsewhere, slack_deg=6.0).success
    assert not localize(ml.m, aligner, image, prior=elsewhere).success
    assert localize(ml.m, aligner, image, prior=elsewhere, slack_deg=15.0).view == "v1"


def test_two_learned_views_that_contradict_each_other_say_nothing(ml, worlds):
    heavy = worlds[HEAVY]
    _put(ml, heavy, SPOT)
    _put(ml, heavy, (SPOT[0] + 3.0, SPOT[1]), at=1)
    image = heavy.render(*VIEW, 1.0)
    assert localize(ml.m, FeatureAligner(), image, prior=VIEW).success
    ml._entries[1].pan += 6.0
    ml._save()
    assert not localize(ml.m, FeatureAligner(), image, prior=VIEW).success


def test_a_view_that_was_taken_back_is_not_learned_again_at_once(ml, data, worlds, monkeypatch):  # noqa: F811
    snow = worlds[SNOW]
    name = _learn(ml, snow)
    beside = _put(ml, snow, (SPOT[0] + ASIDE, SPOT[1]), at=2, learn=False)
    ml.undo(name)
    assert beside not in [w.id for w in ml._waiting], "nor from a picture that already waits there"
    again = MapLearning(data, ml.m)  # it lasts over a restart
    for at in (3, 4):
        res = again.observe(_look(again, snow, (SPOT[0] + (at % 2) * ASIDE, SPOT[1]), at=at))
        assert res["result"] == "taken back here"
    assert again.state()["learned"] == [] and again.state()["waiting"] == 0
    assert again.observe(_look(again, snow, SPOT_2, at=5))["result"] == "waiting", "only that spot"
    later = (datetime.now(UTC) + timedelta(days=15)).isoformat()
    monkeypatch.setattr(learning_mod, "_now", lambda: later)
    assert again.observe(_look(again, snow, SPOT, at=6))["result"] == "waiting", "and not for ever"


def test_most_of_the_scene_must_be_there_again(ml, worlds):  # SAME_SHARE
    name = _put(ml, worlds[SNOW], SPOT, learn=False, change=lambda img: _patch(img, 0.0, 0.62))
    ml.observe(_look(ml, worlds[SNOW], NEXT, at=1))
    assert ml.state()["learned"] == [] and name not in [w.id for w in ml._waiting]


def test_a_learned_view_with_few_points_says_nothing(ml, worlds):  # LEARNED_MIN_INLIERS
    _put(ml, worlds[HEAVY], SPOT)
    aligner, image, view = FeatureAligner(), worlds[HEAVY].render(*VIEW, 1.0), ml._entries[0]
    feats, full = aligner.extract(image), ml.features(view)
    for keep in range(len(full), 0, -max(1, len(full) // 60)):
        ml._features[view.id] = full
        _thin(ml, view, keep)
        r = match_pose(ml.m, aligner, ml.features(view), (view.pan, view.tilt), 1.0, feats, 15)
        if r is not None and 20 <= r.inliers < learning_mod.LEARNED_MIN_INLIERS and not stretched((view.pan, view.tilt), r):
            break
    else:
        pytest.fail("no match between 20 points and the limit")
    assert not localize(ml.m, aligner, image, prior=VIEW).success


def test_a_stretched_match_is_not_a_turn_of_the_camera(ml, worlds):  # STRETCH_MAX_LN
    aligner = FeatureAligner()
    for pose in (SPOT, VIEW, NEXT):
        kf = ml.m.nearest(*pose, n=1)[0]
        r = match_pose(ml.m, aligner, ml.m.features(kf), (kf.pan, kf.tilt), 1.0, aligner.extract(worlds[0].render(*pose, 1.0)), 15)
        assert not stretched((kf.pan, kf.tilt), r), "the scale changes with the turn, and by how much is known"
        for wrong in (0.95, 1.05):
            assert stretched((kf.pan, kf.tilt), PoseMatch(r.pan, r.tilt, r.zoom * wrong, 0.0, 200, 1.0, r.alignment))
    heavy = worlds[HEAVY]
    _put(ml, heavy, SPOT)
    assert localize(ml.m, aligner, heavy.render(*VIEW, 1.0)).view == "v1"
    h, w = ml.m.height, ml.m.width
    narrower = cv2.resize(heavy.render(*VIEW, 1.0)[int(.04 * h):int(.96 * h), int(.04 * w):int(.96 * w)], (w, h))
    assert not localize(ml.m, aligner, narrower).success


def test_measured_steps_do_not_count_what_stays_on_the_lens(ml, worlds):  # FIXED_PX
    """Two pictures with the same drops, the view turned by 8 degrees: the drops say "not turned"."""
    from test_map_learning_attacks import dirt

    aligner, heavy = FeatureAligner(), worlds[HEAVY]
    a, b = (aligner.extract(dirt(heavy.render(*p, 1.0), 0.4)) for p in (SPOT, (SPOT[0] + 8.0, SPOT[1])))
    raw = match_pose(ml.m, aligner, a, SPOT, 1.0, b, 15)
    assert geo.angular_distance((raw.pan, raw.tilt), SPOT) < 1.0, "the drops alone would win"
    got = ml.measure(a, SPOT, b)
    assert got is None or geo.angular_distance((got.pan, got.tilt), (SPOT[0] + 8.0, SPOT[1])) < 1.0


def test_a_place_picture_is_learned_from_two_arrivals(ml, deeper, original):
    assert _visit(ml, original, _arrival(ml, deeper, 0)) == "waiting"
    assert _visit(ml, original, _arrival(ml, deeper, 1)) == "learned"


def test_two_arrivals_that_put_the_centre_elsewhere_teach_nothing(ml, deeper, original):  # REF_AGREE_SHARE
    assert _visit(ml, original, _arrival(ml, deeper, 0)) == "waiting"
    ml._waiting[0].anchor[0] += 0.04
    ml._save()
    _visit(ml, original, _arrival(ml, deeper, 1))
    assert ml.state()["learned"] == []


def test_a_weak_place_match_needs_the_map(ml, deeper, original, monkeypatch):  # the map's word below 100 points
    look = _arrival(ml, deeper, 0)
    assert 40 <= ml.aligner.align(original.image, look.image, reference_anchor=original.anchor).inliers < learning_mod.STRONG_INLIERS
    monkeypatch.setattr(ml, "_supports", lambda *a: [])
    assert _visit(ml, original, look) == "unconfirmed" and ml.state()["waiting"] == 0
    monkeypatch.undo()
    assert _visit(ml, original, look, pose=(SPOT[0] + 8.0, SPOT[1])) == "unconfirmed", "the map says: elsewhere"


def test_the_final_check_measures_the_zoom_against_the_original():  # ln_scale
    image = cv2.GaussianBlur(np.random.default_rng(2).integers(0, 255, (448, 800, 3), np.uint8), (0, 0), 2)
    ok = final_check(FeatureAligner(), image, image, 900.0)
    off = final_check(FeatureAligner(), image, image, 900.0, ln_scale=0.5)
    assert ok["hit"] and not off["hit"]


def test_a_place_picture_is_checked_for_the_lens_again_at_the_second_arrival(ml, deeper, original, monkeypatch):
    assert _visit(ml, original, _arrival(ml, deeper, 0)) == "waiting"
    first = ml._waiting[0]
    look = _arrival(ml, deeper, 1)
    monkeypatch.setattr(ml, "_others", lambda *a: [])
    _visit(ml, original, look)
    assert ml.state()["learned"] == [] and first.id in [w.id for w in ml._waiting], "nothing to compare with yet"
    shown = ml.aligner.extract(cv2.imread(str(ml.data_dir / first.image)))
    monkeypatch.setattr(ml, "_others", lambda *a: [shown])  # another direction shows the very same points
    _visit(ml, original, look)
    assert ml.state()["learned"] == [] and first.id not in [w.id for w in ml._waiting]


def test_a_place_picture_must_be_a_clear_gain(ml, deeper, original, monkeypatch):  # MIN_GAIN for places
    assert _visit(ml, original, _arrival(ml, deeper, 0)) == "waiting"
    look = _arrival(ml, deeper, 1)
    known = ml.aligner.align(original.image, look.image, reference_anchor=original.anchor).inliers
    again = ml.aligner.align(cv2.imread(str(ml.data_dir / ml._waiting[0].image)), look.image).inliers
    monkeypatch.setattr(learning_mod, "MIN_GAIN", 1.05 * again / known)
    _visit(ml, original, look)
    assert ml.state()["learned"] == []


def test_a_place_picture_that_was_taken_back_is_not_learned_again_at_once(ml, deeper, original):
    assert _visit(ml, original, _arrival(ml, deeper, 0)) == "waiting"
    assert _visit(ml, original, _arrival(ml, deeper, 1)) == "learned"
    ml.undo(ml.state()["learned"][0]["id"])
    assert _visit(ml, original, _arrival(ml, deeper, 2)) == "taken back here"
    assert ml.state()["waiting"] == 0
    assert ml._is_blocked("place", "tree", SPOT) and not ml._is_blocked("place", "pond", SPOT)
    assert not ml._is_blocked("view", None, SPOT) and not ml._is_blocked("home", None, SPOT)


@pytest.mark.parametrize("strength", [0.15])
def test_place_and_home_get_further_pictures_and_do_not_drift(ctl, hours, strength):
    c, rig = ctl
    place = _place(c, rig, pose=(20.0, -10.0))  # home and place show the lens to each other
    home = c.runner.home_view().wide_pose
    c.go_home()
    c.set_map_learning(True)
    log = _results(c.runner.learning)
    for _ in range(3):  # without snow everything is known
        assert c.go_to("tree", start=_true(rig))["hit"]
        assert c.go_home(start=_true(rig))["ok"]
        c.runner.learning.flush()
        hours.forward(1)
    # This snow keeps some 25 to 85 points, and with the usual 170 here an arrival is weak below about 50: noise and
    # processor would decide. Far more usual points make every arrival weak; the limit has exact tests of its own
    # (test_map_learning_guards.py). How often a real snow teaches something in five rounds is a rate.
    usual = c.runner.learning._usual
    assert len(usual) == 2 and all(len(points) == 3 for points in usual.values()), usual  # place and home count
    usual.update({key: [400] * 5 for key in usual})
    c.runner.learning._save()
    _snow(rig, strength)
    seen = []
    for _ in range(5):
        res = c.go_to("tree", start=_true(rig))
        seen.append((res["hit"], (res.get("final") or {}).get("inliers"), res.get("reference")))
        if res["hit"]:
            assert geo.angular_distance(_true(rig), (place.pan, place.tilt)) < 1.5, "a learned reference must not drift"
        back = c.go_home(start=_true(rig))
        assert back["ok"], (back, seen)
        assert geo.angular_distance(_true(rig), home) < 1.5
        c.runner.learning.flush()
        hours.forward(1)
    kinds = {e["kind"] for e in c.map_learning()["learned"]}
    assert {"place", "home"} <= kinds, (seen, log)
    assert all(hit for hit, _, _ in seen) and seen[-1][2] is not None and seen[-1][1] > 1.5 * seen[0][1], seen


def test_a_place_with_its_own_focus_gets_learned_pictures_taken_with_the_autofocus(sim_map, tmp_path, hours):  # noqa: F811
    ctl, rig = test_focus._controller(sim_map, tmp_path)
    ctl.find_focus("nest", RECT)
    ctl.go_home()
    ctl.set_map_learning(True)
    seen = _record(ctl.runner.learning, rig)
    chosen, checked = [], []
    choose, is_off = ctl.runner._choose, ctl.runner._zoom_is_off
    ctl.runner._choose = lambda *a: chosen.append(choose(*a)) or chosen[-1]
    ctl.runner._zoom_is_off = lambda s, ref, **k: checked.append((ref is chosen[-1].image, chosen[-1], k)) or is_off(s, ref, **k)

    def rounds(n):
        out = []
        for _ in range(n):
            v = ctl.go_to("nest")
            assert v["focus"]["set"] and ctl.focus_held_or_owed, v
            assert test_focus._lens_at(rig) == pytest.approx(test_focus.NEAR, abs=0.05)
            out.append(v)
            assert ctl.go_home()["ok"] and not ctl.focus_held_or_owed
            ctl.runner.learning.flush()
            hours.forward(1)
        return out

    assert all(v["hit"] for v in rounds(3))
    _snow(rig, 0.15)
    visits = rounds(5)
    # the zoom of the first visits in new snow is a guess at times: over 20 image noises one of 60 visits
    # ended at 0.134 (ln) with 0.10 allowed, another at 0.098. Learning is what is tested here
    assert sum(not v["hit"] for v in visits) <= 1 and visits[-1]["hit"], [v["final"] for v in visits]
    learned = ctl.map_learning()["learned"]
    assert any(e["kind"] == "place" and e["place"] == "nest" for e in learned), learned
    assert visits[-1].get("reference"), "and the visit uses it"
    # a learned picture is not exactly centred, nor taken at exactly the place's zoom
    assert any(ref.entry is not None for _, ref, _ in checked)
    assert all(same and k == {"anchor": ref.anchor, "ln_scale": ref.ln_scale} for same, ref, k in checked), checked
    assert seen and all(on and lens == pytest.approx(0.8, abs=0.02) for on, lens in seen), seen
    ctl.close()
