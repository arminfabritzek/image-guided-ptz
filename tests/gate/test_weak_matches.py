"""Weak matches where a decision hangs on a match.

Real pictures far apart or at high zoom give 8 to 13 agreeing points for true matches and 8 to 9
for wrong ones; the stand-in alone never does. Each case comes three times: a wrong match of nine
points once, a true one of eight points, and the same wrong match twice in a row."""

from __future__ import annotations

from dataclasses import replace

import pytest

from image_guided_ptz.control import return_home
from image_guided_ptz.mapping import KeyframeMap
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Session
from image_guided_ptz.stages.calibrate import run_calibration
from image_guided_ptz.stages.map_extend import run_map_extend
from image_guided_ptz.stages.zoomcheck import ZOOM_LONG_REPEATS, measure_axis_speeds

from test_calibration import _rig as _calibration_rig
from test_map_extend import TRUE_POSE_MAX_DEG, _build_source_map, _record_truth, _true_pose_errors
from test_mapping import _sim_rig
from test_session_bringup import STEADY, _rig, _true_model

HOW = ["wrong once", "eight points", "wrong twice"]


def _spoil(vision, how, nth, *, kind="align", where=None, **wrong):
    """The ``nth`` match (and the next one) under ``where`` is a weak one."""
    rule = vision.on(kind, nth=(nth, nth + 1) if how == "wrong twice" else nth, **(where or {}))
    return rule.inliers(8) if how == "eight points" else rule.wrong(**wrong, inliers=9)


def _return_with(small_world, tmp_path, spoil):
    """1.6 deg right and 1.3 down of the start view, then home; ``spoil`` comes before the return."""
    rig = _rig(small_world)
    p = rig.sim_camera.params
    model = MotionModel.prior(p.width, p.height, px_per_s=80 * p.width / 800, hfov_deg=p.hfov_wide_deg)

    def home(s):
        spoil(rig)
        return return_home(s, model)

    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 home_fn=home) as s:
        s.pulse(pan=1, duration_ms=500)
        s.pulse(tilt=-1, duration_ms=400)
    pan, tilt, zoom = rig.sim_camera.true_pose()
    there = max(abs(pan - p.start_pan), abs(tilt - p.start_tilt)) < 1.0 and zoom == pytest.approx(1.0, abs=0.05)
    return s.home_result, there, (pan, tilt, zoom)


@pytest.mark.parametrize("wrong", [{"pan": 3.0}, {"pan": -3.0}, {"pan": -4.9, "tilt": 3.2}, {"zoom": 1.3}], ids=str)
@pytest.mark.parametrize("nth", [1, 2, 3])
@pytest.mark.parametrize("how", HOW)
def test_the_return_home_survives_a_weak_match(small_world, tmp_path, vision, how, nth, wrong):
    """One bad look is corrected by the next. Two may leave the camera beside home, but then
    the return says so."""
    home, there, pose = _return_with(small_world, tmp_path, lambda rig: _spoil(vision, how, nth, **wrong))
    if how != "wrong twice":
        assert there, (pose, home)
    assert there or not home["ok"], (pose, home)


def test_a_chance_match_that_says_home_does_not_end_the_return_as_ok(small_world, tmp_path, vision):
    """The first look says "at home" while the camera stands 3 deg beside; the check at the end sees it."""
    def says_home(rig):
        pan, tilt, _ = rig.sim_camera.true_pose()
        p = rig.sim_camera.params
        vision.on("align", nth=1).wrong(pan=p.start_pan - pan, tilt=p.start_tilt - tilt, inliers=9)

    home, there, pose = _return_with(small_world, tmp_path, says_home)
    assert home["ok"] == there, (pose, home)


@pytest.mark.parametrize("nth", [2, 4, 7])
@pytest.mark.parametrize("how", [*HOW, "wrong, 20 points"])
def test_no_weak_match_becomes_a_view_of_the_map(tmp_path, vision, how, nth):
    """A new view is placed where the map search finds it: a search that finds 9 or 8 points
    counts as not found, one with 20 (the search takes 15, a new view needs 25) as too weak, and every view kept lies where the camera really was."""
    import image_guided_ptz.stages.map_extend as mx

    search, calls = mx.localize, []

    def one_with_20_points(*a, **kw):
        loc = search(*a, **kw)
        calls.append(loc)
        return replace(loc, pan=loc.pan + 6.0, inliers=20) if len(calls) == nth and loc.success else loc

    with pytest.MonkeyPatch.context() as mp:
        src, model, truth, origin = _build_source_map(mp, tmp_path, seed=21)
        rig = _sim_rig(seed=21, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, start_pan=5.0)
        _record_truth(mp, rig, truth, origin)
        if how == "wrong, 20 points":
            mp.setattr(mx, "localize", one_with_20_points)
        else:
            _spoil(vision, how, nth, kind="localize", pan=6.0)
        rep = run_map_extend(rig, model, map_dir=tmp_path / "mf", source_map=src, pan_range=(-50, 50),
                             tilt_range=(-8, -24), max_cells=6, out=tmp_path / "r", sim=True)
    assert rep["summary"]["error"] is None and rep["summary"]["added"] >= 3, rep["summary"]
    err = _true_pose_errors(KeyframeMap.load(tmp_path / "mf"), truth)
    assert max(err.values()) < TRUE_POSE_MAX_DEG, err


@pytest.mark.parametrize("nth", [2, 3, 5])
@pytest.mark.parametrize("how", HOW)
def test_a_weak_match_does_not_spoil_the_measured_speeds(small_world, tmp_path, vision, how, nth):
    rig = _calibration_rig(small_world, tilt_limits=(-55.0, 25.0))
    _spoil(vision, how, nth, where={"cur_zoom_below": 1.02}, pan=5.0)
    s = run_calibration(rig, quick=True, out=tmp_path / "cal", save_to=None)["summary"]
    assert s["focal_px"] == pytest.approx(rig.sim_camera.params.focal_wide, rel=0.03), s
    for key in ("pan+", "pan-", "tilt+", "tilt-"):
        assert s["axes"][key]["speed_dps"] == pytest.approx(6.5, rel=0.05), key


@pytest.mark.parametrize("nth", range(1, 26, 3))
@pytest.mark.parametrize("how", HOW)
def test_a_weak_match_does_not_spoil_the_speed_at_zoom(tmp_path, vision, how, nth):
    """Pan and tilt speed at 2x as the setup measures them, one pulse seen 4 (tilt: 2) deg beside where it
    went. Each long pulse has two others to agree with; what does not agree is left out, or the
    level does not count."""
    rig = _sim_rig(seed=4, pan_zoom_speed_exp=1.0, tilt_zoom_speed_exp=1.0, start_zoom=2.0, start_tilt=-20.0, **STEADY)
    model = _true_model(rig.sim_camera.params)
    model.speed_scale = [[1.0, 1.0], [8.0, 0.125]]
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 return_home=False) as s:
        _spoil(vision, how, nth, pan=4.0, tilt=2.0)
        speeds = measure_axis_speeds(s, model, 2.0, long_repeats=ZOOM_LONG_REPEATS)
    for axis, sp in speeds.items():
        if sp["valid"]:
            assert sp["speed_dps_at_zoom"] == pytest.approx(6.5 / 2, rel=0.15), (axis, sp)


def test_a_wrong_short_pulse_that_looks_plausible_moves_the_speed_a_little(tmp_path, vision):
    """Seen 3 deg beside, a short pulse of 1.0 deg reads as 1.8: inside the band of half to twice the
    median, so it stays (open, docs/decisions.md). The speed then changes by about a tenth, not by half.
    Which look belongs to that pulse depends on chance, so each of a few looks is spoiled in turn."""
    def speed(nth):
        rig = _sim_rig(seed=4, pan_zoom_speed_exp=1.0, tilt_zoom_speed_exp=1.0, start_zoom=2.0, start_tilt=-20.0, **STEADY)
        model = _true_model(rig.sim_camera.params)
        model.speed_scale = [[1.0, 1.0], [8.0, 0.125]]
        with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / str(nth), install_signals=False,
                     return_home=False) as s:
            if nth:
                _spoil(vision, "wrong once", nth, pan=3.0)
            pan = measure_axis_speeds(s, model, 2.0, long_repeats=ZOOM_LONG_REPEATS)["pan"]
        assert pan["valid"]
        return pan["speed_dps_at_zoom"]

    clean = speed(0)
    changes = [speed(nth) / clean - 1.0 for nth in range(9, 13)]
    assert all(abs(c) < 0.15 for c in changes), changes
    assert min(changes) < -0.05, changes  # one of them was such a pulse: the open point is still there
