"""Wrong and missing matches at the places that decide on them.

Real matching gives such answers at high zoom and with little overlap: right ones with 8 to 13
inliers, wrong ones with 8 or 9, side by side. The stand-in is exact, so every wrong look here is
chosen by the test. What must always hold: never "arrived" at a wrong place, and no drive into an
end stop that is not there."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz.control import _sure, move_by, return_home, return_tolerance_px, visual_align, zoom_to_stop
from image_guided_ptz.mapping import KeyframeMap, localize
from image_guided_ptz.places import PlaceStore, target_from_pose
from image_guided_ptz.session import Session
from image_guided_ptz.stages import places as places_mod
from image_guided_ptz.stages.goto import goto_pose
from image_guided_ptz.stages.places import PlaceError, PlaceRunner
from image_guided_ptz.vision.align import FeatureAligner

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_places_sim import _rig, is_home, place_dir, true_direction  # noqa: F401
from test_session_bringup import _true_model


UPSIDE_DOWN = "fault in geometry.pose_after_rotation: the roll comes from a sine alone, 178 deg reads as 2"


def _session(rig, tmp_path, **kw):
    return Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                   return_home=False, **kw)


# ------------------------------------------------------------------ one search in the map
@pytest.mark.parametrize("turned, found", [
    (4.0, True), (12.0, False), (-12.0, False), (90.0, False),
    pytest.param(178.0, False, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=UPSIDE_DOWN)),
])
def test_a_turned_match_is_no_place(sim_map, vision, turned, found):  # noqa: F811
    """A camera on a pole does not roll: more than 8 deg is a wrong match."""
    m = KeyframeMap.load(sim_map[0])
    vision.on("localize").rotate(turned)
    loc = localize(m, FeatureAligner(), _rig().sim_camera.world.render(0.0, -8.0, 1.0))
    assert loc.success is found, loc
    assert found or loc.max_inliers >= 15, "the match itself was good"


@pytest.mark.parametrize("inliers, found", [(14, False), (15, True)])
def test_a_place_on_the_map_needs_fifteen_inliers(sim_map, vision, inliers, found):  # noqa: F811
    m = KeyframeMap.load(sim_map[0])
    home = m.nearest(0.0, -8.0, n=1)[0]
    vision.on("localize").inliers(inliers)
    loc = localize(m, FeatureAligner(), _rig().sim_camera.world.render(0.0, -8.0, 1.0),
                   exclude={k.id for k in m.keyframes} - {home.id})  # the others may share even fewer points
    assert loc.success is found and loc.max_inliers == inliers


# ------------------------------------------------------------------ driving on what was seen
def test_the_same_wrong_place_seen_twice_never_ends_in_arrived(sim_map, tmp_path, vision):  # noqa: F811
    """Two frames of one still view can share their error. The drive then starts off wrongly; what
    counts is that the end is looked at again."""
    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    rig = _rig(start_pan=-20.0)
    vision.on("localize", nth=(1, 2)).wrong(pan=25.0)
    with _session(rig, tmp_path) as s:
        g = goto_pose(s, m, model, (20.0, -8.0))
    assert g["start_localization"]["success"] and abs(g["start_localization"]["pan"] - 5.0) < 2.0  # it believed it
    off = geo.angular_distance(true_direction(m, rig), (20.0, -8.0))
    # 2 % of the width, 1.3 deg, is what "ok" promises; 1 deg more for a direction read off the map
    assert not g["ok"] or off <= math.degrees(math.atan(0.02 * m.width / m.focal_wide_px)) + 1.0, (off, g["legs"])


def test_home_after_the_same_wrong_place_twice(place_dir, vision):  # noqa: F811
    runner = PlaceRunner(place_dir)
    rig = _rig(start_pan=-20.0)
    vision.on("localize", nth=(1, 2)).wrong(pan=25.0)
    res = runner.go_home(rig)
    assert is_home(res, rig, runner) or not res["ok"], (res, rig.sim_camera.true_pose())


def _align_from_four_degrees(rig, model, tmp_path, vision, nth):
    """Bring the camera from pan 4 back to a picture taken at pan 0. Returns how far it ends beside it."""
    p = rig.sim_camera.params
    reference = rig.sim_camera.world.render(0.0, -8.0, 1.0)
    with _session(rig, tmp_path) as s:
        s.settled_frame()
        vision.on("align", nth=nth, ref_near=(0.0, -8.0, 0.1)).wrong(pan=6.0)
        res = visual_align(s, reference, model, focal_px=p.focal_wide, tilt_deg=-8.0)
    return res, geo.angular_distance(rig.sim_camera.true_pose()[:2], (0.0, -8.0))


def test_a_wrong_match_while_aligning_is_corrected_by_the_next_look(sim_map, tmp_path, vision):  # noqa: F811
    """The first look says 10 deg instead of 4: it drives past the picture, sees that and comes back."""
    rig = _rig(start_pan=4.0)
    res, off = _align_from_four_degrees(rig, sim_map[1], tmp_path, vision, nth=1)
    # what "aligned" and "quantized" promise: the return tolerance on each axis (8 px or more), and
    # the picture error of the last look (below 0.1 deg)
    promised = math.hypot(*return_tolerance_px(res.get("quantum_px")).values())
    promised_deg = math.degrees(math.atan(promised / rig.sim_camera.params.focal_wide)) + 0.1
    assert promised_deg < 4.0, "less than where it started, or this shows nothing"
    assert res["status"] in ("aligned", "quantized") and off <= promised_deg, (off, promised_deg, res["status"])


def test_one_picture_from_before_the_pulse_is_no_end_stop(sim_map, tmp_path, monkeypatch):  # noqa: F811
    """A large pulse, and the picture after it is the one from before. The next one shows the truth."""
    rig = _rig(start_pan=9.0)
    p = rig.sim_camera.params
    reference = rig.sim_camera.world.render(0.0, -8.0, 1.0)
    with _session(rig, tmp_path) as s:
        s.pulse(pan=-1, duration_ms=300)  # the gears are engaged to the left
        s.settled_frame()
        left = rig.sim_camera.true_pose()[0]
        assert left > 4.0
        real, seen = s.aligner.align, []

        def align(ref, image, **kw):
            # the picture itself, not a match moved by the way back: that would also hold by how much
            # the pulse missed its goal, and with 2 deg of it the axis seems to have moved
            seen.append(image)
            return real(ref, seen[0] if len(seen) == 2 else image, **kw)

        monkeypatch.setattr(s.aligner, "align", align)
        res = visual_align(s, reference, sim_map[1], focal_px=p.focal_wide, tilt_deg=-8.0)
        assert not any(e["event"] == "end_stop_suspected" for e in s.events)
    assert not res["end_stop"] and res["history"][1]["second_picture"], res
    assert res["status"] in ("aligned", "quantized") and abs(rig.sim_camera.true_pose()[0]) < 1.5, res


def test_a_wrong_match_with_few_points_does_not_steer(sim_map, tmp_path, vision):  # noqa: F811
    """Nine points say the camera stands on the other side. The next picture does not: no pulse the wrong way."""
    rig = _rig(start_pan=4.0)
    reference = rig.sim_camera.world.render(0.0, -8.0, 1.0)
    with _session(rig, tmp_path) as s:
        s.settled_frame()
        vision.on("align", nth=1, ref_near=(0.0, -8.0, 0.1)).wrong(pan=-12.0, inliers=9)
        res = visual_align(s, reference, sim_map[1], focal_px=rig.sim_camera.params.focal_wide, tilt_deg=-8.0)
        assert s.pulses[0].pan < 0
    assert res["status"] in ("aligned", "quantized"), res


def test_two_wrong_matches_with_few_points_that_differ_move_nothing(sim_map, tmp_path, vision):  # noqa: F811
    rig = _rig(start_pan=4.0)
    reference = rig.sim_camera.world.render(0.0, -8.0, 1.0)
    with _session(rig, tmp_path) as s:
        s.settled_frame()
        vision.on("align", nth=1, ref_near=(0.0, -8.0, 0.1)).wrong(pan=-12.0, inliers=9)
        vision.on("align", nth=2, ref_near=(0.0, -8.0, 0.1)).wrong(pan=5.0, inliers=11)
        res = visual_align(s, reference, sim_map[1], focal_px=rig.sim_camera.params.focal_wide, tilt_deg=-8.0)
        assert not s.pulses
    assert res["status"] == "lost" and "9 points" in res["last_reason"], res


@dataclass
class Match:
    success: bool
    pixel_dx: float
    pixel_dy: float
    scale: float
    inliers: int
    reason: str = ""


@pytest.mark.parametrize("points, again, sure", [
    (25, None, True), (24, (0.0, 1.0, 9), True), (24, None, False),  # None: the second look finds nothing
    (9, (12.0, 1.0, 9), True), (9, (12.1, 1.0, 9), False),  # 0.03 of 400 px
    (9, (0.0, math.exp(0.099), 9), True), (9, (0.0, math.exp(0.101), 9), False),
    (9, (90.0, 1.0, 25), True),  # a strong second look counts itself
])
def test_when_a_match_with_few_points_counts(points, again, sure):
    def match(dx, scale, inliers, ok=True):
        return Match(ok, dx, 0.0, scale, inliers)

    second = match(*again) if again else match(0.0, 1.0, 0, ok=False)
    s = SimpleNamespace(read=lambda: SimpleNamespace(image=np.zeros((224, 400, 3), np.uint8)), log=lambda *_a, **_k: None,
                        aligner=SimpleNamespace(align=lambda *_a, **_k: second))
    r = _sure(s, None, match(0.0, 1.0, points))
    assert r.success is sure and (not sure or r.pixel_dx == (90.0 if second.inliers == 25 else 0.0))


@pytest.mark.parametrize("inliers, good", [(8, True), (7, False)])
def test_a_match_needs_eight_inliers(vision, inliers, good):
    """The least a match may have. At high zoom true ones have no more."""
    world = _rig().sim_camera.world
    vision.on("align").inliers(inliers)
    r = FeatureAligner().align(world.render(0.0, -8.0, 1.0), world.render(3.0, -8.0, 1.0))
    assert r.success is good and r.inliers == inliers


def test_a_pan_looking_steeply_down_is_no_end_stop(tmp_path):
    """At -70 deg a pan moves the picture by a third of what it does at the horizon."""
    rig = _rig(start_tilt=-70.0, tilt_limits=(-80.0, 0.0))
    model = _true_model(rig.sim_camera.params)
    with _session(rig, tmp_path) as s:
        res = move_by(s, model, 25.0, 0.0, tilt_deg=-70.0)
        assert not res["stalled"] and len(res["chunks"]) >= 2, res
        assert not any(e["event"] == "end_stop_suspected" for e in s.events)
        assert all(c["observed_px"] < 0.5 * c["predicted_px"] / math.cos(math.radians(70)) for c in res["chunks"])


def test_an_end_stop_is_left_again_by_one_pulse_back(tmp_path):
    """Pushing against the stop has wound the gear up: one pulse back, then the drive is over."""
    rig = _rig(start_tilt=-20.0, speed_noise=0.0, duration_jitter_s=0.0)
    with _session(rig, tmp_path) as s:
        res = move_by(s, _true_model(rig.sim_camera.params), 0.0, 45.0, tilt_deg=-20.0)
        tilts = [1 if p.tilt > 0 else -1 for p in s.pulses]
    assert res["stalled"] == {"tilt": 1} and res["chunks"][-1]["backoff_ms"] > 0, res
    assert len(tilts) >= 3 and set(tilts[:-1]) == {1} and tilts[-1] == -1, tilts


def _drive_with_still_looks(tmp_path, *nth):
    """60 deg of pan, up to the stop; the nth comparisons seem to show no movement."""
    rig = _rig(speed_noise=0.0, duration_jitter_s=0.0)
    with _session(rig, tmp_path) as s:
        s.settled_frame()
        real, calls = s.aligner.align, []

        def stands_still(ref, cur, **kw):
            calls.append(1)
            return real(ref, ref, **kw) if len(calls) in nth else real(ref, cur, **kw)

        s.aligner.align = stands_still
        res = move_by(s, _true_model(rig.sim_camera.params), 60.0, 0.0)
        pans = [1 if p.pan > 0 else -1 for p in s.pulses]
    return res, pans, rig.sim_camera.true_pose()[0]


@pytest.mark.parametrize("nth", [2, 3])
def test_one_wrong_match_that_shows_no_movement_does_not_end_the_drive(tmp_path, nth):
    """The picture seems to stand still although the camera turned. Two more pictures of the same
    view show the way it came: no end stop, no pulse more, and the drive arrives."""
    res, pans, pan = _drive_with_still_looks(tmp_path, nth)
    assert res["stalled"] == {} and pans == [1] * 5, res
    assert sum("stall_check" in c for c in res["chunks"]) == 1
    assert pan == pytest.approx(60.0, abs=1.5)


@pytest.mark.parametrize("nth, stays_below", [((1, 2), 60.0), ((2, 3), 60.0), ((2, 3, 4), 35.0)])
def test_repeated_wrong_matches_without_movement_end_the_drive_but_safely(tmp_path, nth, stays_below):
    """They cost way: the first look of a session is taken for gear slack and driven again, up to
    the real stop; when also the short pulse of the check seems to stand still, it is a stop at once.
    What must hold: one pulse back is the last one, and the caller is told."""
    res, pans, pan = _drive_with_still_looks(tmp_path, *nth)
    assert res["stalled"] == {"pan": 1}, res
    assert pans.count(-1) == 1 and pans[-1] == -1, pans
    assert 0.0 < pan < stays_below


def test_true_matches_with_eight_inliers_are_no_end_stop(tmp_path, vision):
    rig = _rig(speed_noise=0.0, duration_jitter_s=0.0)
    vision.on("align").inliers(8)
    with _session(rig, tmp_path) as s:
        res = move_by(s, _true_model(rig.sim_camera.params), 40.0, 0.0)
    assert not res["stalled"], res
    assert rig.sim_camera.true_pose()[0] == pytest.approx(40.0, abs=4.0)


# what a match does to the drive: the same wrong one in the first look or in the first two, then the truth
LOOKS = pytest.mark.parametrize("name, nth, spoil", [
    ("eight inliers", None, lambda r: r.inliers(8)),
    ("wrong once", 1, lambda r: r.shift(px=60.0).inliers(9)),
    ("the same wrong one twice", (1, 2), lambda r: r.shift(px=60.0).inliers(9)),
], ids=lambda v: v if isinstance(v, str) else "")


@LOOKS
def test_a_return_that_says_home_is_home(tmp_path, vision, name, nth, spoil):
    """A careful return: "ok" only where the start view really is, whatever the first looks showed."""
    rig = _rig(speed_noise=0.0, duration_jitter_s=0.0)
    model = _true_model(rig.sim_camera.params)
    with _session(rig, tmp_path) as s:
        s.settled_frame()
        start = rig.sim_camera.true_pose()[:2]
        s.pulse(pan=1, duration_ms=1500)
        s.settled_frame()
        assert geo.angular_distance(start, rig.sim_camera.true_pose()[:2]) > 5.0
        spoil(vision.on("align", nth=nth, ref_near=(*start, 0.1)))
        res = return_home(s, model)
    off = geo.angular_distance(start, rig.sim_camera.true_pose()[:2])
    promised = math.hypot(*res["tolerance_px"].values()) / rig.sim_camera.params.focal_wide
    assert not res["ok"] or off <= math.degrees(math.atan(promised)) + 0.1, (off, res)
    assert res["ok"], res  # and it does come home: the later looks are right


# ------------------------------------------------------------------ the zoom at the start
@pytest.mark.parametrize("missed", [False, True])
def test_a_zoom_step_that_could_not_be_measured_leaves_the_start_zoom_unknown(tmp_path, vision, missed):
    """The way back zooms in by the start zoom: rather unknown than silently too small."""
    rig = _rig(start_zoom=3.0)
    with _session(rig, tmp_path) as s:
        s.settled_frame()
        if missed:
            vision.on("align", ref_zoom_above=1.5).miss()
        res = zoom_to_stop(s, -1)
        assert res["reached_stop"] and res["chain_gap"] is missed, res["chain"]
        assert s.zoom_estimate == 1.0
        if missed:
            assert s.start_zoom_estimate is None
            assert any(e["event"] == "zoom_chain_gap" for e in s.events)
        else:
            assert s.start_zoom_estimate == pytest.approx(3.0, rel=0.05)
    assert rig.sim_camera.true_pose()[2] == pytest.approx(1.0, abs=0.01)


# ------------------------------------------------------------------ saving a place
def _final_zoom_check(monkeypatch, vision, spoil):
    """Choose the error of the last comparison of ``create``: the zoomed picture against the wide one."""
    real = places_mod.visual_align

    def then_arm(s, *a, **kw):
        out = real(s, *a, **kw)
        if kw.get("label") == "create:recentre":
            spoil(vision.on("align", cur_zoom_above=1.5, ref_zoom_below=1.05))
        return out

    monkeypatch.setattr(places_mod, "visual_align", then_arm)


@pytest.mark.parametrize("name, spoil, must_save", [
    ("a wrong zoom with nine inliers, every time", lambda r: r.scale(0.6).inliers(9), False),
    ("the other way round", lambda r: r.scale(1.4).inliers(9), False),
    ("the true one with eight inliers", lambda r: r.inliers(8), True),
    ("no match, but every step was measured", lambda r: r.miss(), True),
    ("turned: no measurement", lambda r: r.rotate(60), True),
], ids=lambda v: v if isinstance(v, str) else "")
def test_the_final_zoom_check_never_saves_a_wrong_zoom(place_dir, monkeypatch, vision, name, spoil, must_save):  # noqa: F811
    """A wrong match, seen in every look: refused, or saved with the zoom that was measured on the
    way. Never with the wrong one."""
    runner = PlaceRunner(place_dir)
    rig = _rig()
    _final_zoom_check(monkeypatch, vision, spoil)
    try:
        place = runner.create(rig, "Gate", target_from_pose(runner.m, 0.0, -10.0, 2.2))["place"]
    except PlaceError as exc:
        assert not must_save and "zoom check failed" in str(exc), exc
        assert PlaceStore(place_dir).load() == []
        assert rig.sim_camera.true_pose()[2] == pytest.approx(1.0, abs=0.05)
    else:
        assert place["zoom"] == pytest.approx(rig.sim_camera.true_pose()[2], rel=0.1)


@pytest.mark.parametrize("axis, half", [("final_dx", 200.0), ("final_dy", 112.0)])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("share, saved", [(0.95, True), (1.05, False)])
def test_a_spot_that_would_leave_the_zoomed_picture_is_refused(place_dir, monkeypatch, axis, half, sign, share, saved):  # noqa: F811
    """The wide view is centred as far as the camera turns. What is left grows with the zoom."""
    runner = PlaceRunner(place_dir)
    real = places_mod.visual_align
    zoom = 3.0

    def ends_beside_it(s, *a, **kw):
        out = real(s, *a, **kw)
        if kw.get("label") == "create:wide":
            out.update(final_dx=0.0, final_dy=0.0)
            out[axis] = sign * share * half / zoom
        return out

    monkeypatch.setattr(places_mod, "visual_align", ends_beside_it)
    target = target_from_pose(runner.m, 0.0, -10.0, zoom)
    if saved:
        runner.create(_rig(), "Gate", target)
    else:
        with pytest.raises(PlaceError, match="cannot turn far enough"):
            runner.create(_rig(), "Gate", target)
    assert len(PlaceStore(place_dir).load()) == saved


@pytest.mark.parametrize("wrong", ["shift", "place"])
def test_a_visit_that_ends_beside_the_place_is_no_hit(place_dir, vision, wrong):  # noqa: F811
    """Every look during the visit shows the place 20 px, or 3 deg, beside where it is; the last
    look is right. The visit must not say it hit."""
    runner = PlaceRunner(place_dir)
    runner.create(_rig(), "Gate", target_from_pose(runner.m, 0.0, -10.0, 1.0))
    place = PlaceStore(place_dir).get("gate")
    real = places_mod.final_check
    rule = vision.on("align", ref_near=(0.0, -10.0, 4.0))
    rule.shift(px=30.0) if wrong == "shift" else rule.wrong(pan=5.0)

    def honest(*a, **k):
        vision.rules.clear()
        return real(*a, **k)

    places_mod_final, places_mod.final_check = places_mod.final_check, honest
    try:
        res = runner.visit(_rig(start_pan=8.0), place)
    finally:
        places_mod.final_check = places_mod_final
    assert rule.effect and not res["hit"], res["final"]


@LOOKS
def test_a_visit_that_says_hit_is_at_the_place(place_dir, vision, name, nth, spoil):  # noqa: F811
    runner = PlaceRunner(place_dir)
    rig = _rig(speed_noise=0.0, duration_jitter_s=0.0)
    runner.create(rig, "Gate", target_from_pose(runner.m, 0.0, -10.0, 1.0))
    made_at = rig.sim_camera.true_pose()[:2]
    spoil(vision.on("align", nth=nth, ref_near=(*made_at, 0.1)))
    rig = _rig(start_pan=20.0, speed_noise=0.0, duration_jitter_s=0.0)
    res = runner.visit(rig, PlaceStore(place_dir).get("gate"))
    off = geo.angular_distance(made_at, rig.sim_camera.true_pose()[:2])
    promised = math.atan(places_mod.ALIGNED_MAX_FOV * runner.m.width / runner.m.focal_wide_px)  # 1.9 deg
    assert not res["hit"] or off <= math.degrees(promised) + 0.1, (off, res["final"])
    assert res["hit"] or name.startswith("the same"), res["final"]
