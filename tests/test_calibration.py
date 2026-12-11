from __future__ import annotations

from dataclasses import replace

import pytest

from image_guided_ptz.clock import RealClock, VirtualClock
from image_guided_ptz.drivers.simulated import SimCamera, SimulatedDriver, SimulatedFrameSource
from image_guided_ptz.motion_model import MotionModel, fit_axis
from image_guided_ptz.session import Session
from image_guided_ptz.stages.calibrate import Calibrator, run_calibration
from image_guided_ptz.stages.common import Rig


def _rig(small_world, clock=None, **overrides) -> Rig:
    params, world = small_world
    params = replace(params, **overrides)
    world.params = params
    cam = SimCamera(params, clock or VirtualClock(), world)
    return Rig(SimulatedDriver(cam, max_pulse_ms=2000), SimulatedFrameSource(cam), cam.clock, "sim", cam)


def test_fit_axis_rejects_outliers():
    windows = [0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.2]
    angles = [0.65, 1.3, 1.95, 3.25, 5.2, 7.8, 2.0]  # last one hit an end stop
    fit = fit_axis(windows, angles)
    assert fit.speed_dps == pytest.approx(6.5, rel=0.02)
    assert fit.n == 6


def test_quick_calibration_recovers_simulated_truth(small_world, tmp_path):
    rig = _rig(small_world, start_zoom=1.8, tilt_limits=(-55.0, 25.0))
    report = run_calibration(rig, quick=True, out=tmp_path / "cal", save_to=None)
    p = rig.sim_camera.params
    s = report["summary"]
    assert s["focal_px"] == pytest.approx(p.focal_wide, rel=0.02)
    assert s["tilt_offset_deg"] == pytest.approx(p.start_tilt, abs=0.5)
    assert s["start_zoom_estimate"] == pytest.approx(1.8, rel=0.05)
    for key in ("pan+", "pan-", "tilt+", "tilt-"):
        assert s["axes"][key]["speed_dps"] == pytest.approx(6.5, rel=0.05), key
    model = MotionModel.load(tmp_path / "cal" / "calibration.yaml")
    assert model.source == "calibration"
    pan, tilt, zoom = rig.sim_camera.true_pose()
    assert abs(pan - p.start_pan) < 0.5 and abs(tilt - p.start_tilt) < 0.5
    assert zoom == pytest.approx(1.8, rel=0.05)


def test_timing_test_in_real_time(small_world, tmp_path):
    rig = _rig(small_world, clock=RealClock(), latency_s=0.2, read_time_s=0.03)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s",
                 install_signals=False, still_wait_s=0.3) as s:
        cal = Calibrator(s, tmp_path)
        t = cal.timing_test("pan", 1, 600)
    assert t["ok"], {k: v for k, v in t.items() if k != "series"}
    # onset = rtt/2 + start delay + latency (+ frame quantization)
    assert 0.2 < t["onset_after_move_s"] < 0.5
    # pixel speed at wide zoom: 6.5 deg/s * f(px/deg)
    f = rig.sim_camera.params.focal_wide
    assert t["speed_px_s"] == pytest.approx(6.5 * f * 3.14159 / 180, rel=0.15)


def test_calibration_backs_off_from_end_stop(small_world, tmp_path):
    """Start at the upper tilt stop (like the SV3C): up pulses must be detected and undone."""
    rig = _rig(small_world, start_tilt=-8.0, tilt_limits=(-55.0, -7.0))
    report = run_calibration(rig, quick=True, out=tmp_path / "cal", save_to=None)
    flagged = [m for m in report["measurements"] if m["end_stop"]]
    assert all(m["axis"] == "tilt" and m["direction"] == 1 for m in flagged)
    assert report["summary"]["axes"]["tilt-"]["speed_dps"] == pytest.approx(6.5, rel=0.08)
    pan, tilt, _ = rig.sim_camera.true_pose()
    assert abs(tilt - (-7.0)) < 1.5 and abs(pan) < 1.0




@pytest.mark.parametrize("blocked_dir", [1, -1])
def test_big_moves_stay_balanced_when_the_stop_blocks_one_direction(small_world, tmp_path, monkeypatch, blocked_dir):
    """A check run (SV3C, home at the upper tilt stop): after step 4 tilt-up was
    blocked from 80 ms on; the big moves then drove down 2 x 2 s, broke off at the blocked
    up move and left the camera ~25 deg below its start view. The block is forced for the
    big moves only (the simulator never drifts into the stop like the SV3C did; step 4
    keeps its speed samples, as on the camera). Blocked down: the big moves go up first
    and hit the simulator's real upper stop at 0 deg."""
    from image_guided_ptz.stages import calibrate as cal_mod

    real_blocked = cal_mod.Calibrator.blocked
    monkeypatch.setattr(cal_mod.Calibrator, "blocked",
                        lambda self, axis, direction, duration_ms=0:
                        (axis == "tilt" and direction == blocked_dir and duration_ms >= 2000)
                        or real_blocked(self, axis, direction, duration_ms))
    rig = _rig(small_world, start_tilt=-8.0, tilt_limits=(-55.0, 0.0))
    report = run_calibration(rig, quick=True, out=tmp_path / "cal", save_to=None, zoom_table=False)
    big_tilt = [m for m in report["measurements"] if m["axis"] == "tilt" and m["extra"].get("big")]
    away = [m for m in big_tilt if m["direction"] == -blocked_dir and m["kind"] != "backoff"]
    back = [m for m in big_tilt if m["direction"] == blocked_dir]
    if blocked_dir > 0:
        assert len(away) == 2 and len(back) == 2, [(m["direction"], m["kind"]) for m in big_tilt]
    else:  # the first move up hits the stop at 0 deg, is backed off, nothing to undo
        assert len(away) == 1 and away[0]["end_stop"] and not back, [(m["direction"], m["kind"]) for m in big_tilt]
    p = rig.sim_camera.params
    assert report["summary"]["focal_px"] == pytest.approx(p.focal_wide, rel=0.03)
    assert report["return_home"]["ok"], report["return_home"]
    _, tilt, zoom = rig.sim_camera.true_pose()
    assert abs(tilt - (-8.0)) < 0.5 and zoom < 1.05


def test_a_lost_return_does_not_undo_zoom_pulses_that_hit_the_wide_stop(small_world, tmp_path, monkeypatch):
    """A check run: the start view was at the wide stop; step 2's zoom-out pulses
    changed nothing, but a lost return dead-reckoned them back as a 3x zoom-in. Once the
    zoom-out chain reached the stop the session knows its zoom (1x) and its wide frame."""
    import dataclasses

    from image_guided_ptz.stages import calibrate as cal_mod

    real_return = cal_mod.return_home

    def lost_first(session, model):
        real_align = session.aligner.align
        calls = {"n": 0}

        def align(a, b, **kw):
            calls["n"] += 1
            r = real_align(a, b, **kw)
            return dataclasses.replace(r, success=False, quality=0.0) if calls["n"] == 1 else r

        session.aligner.align = align
        return real_return(session, model)

    monkeypatch.setattr(cal_mod, "return_home", lost_first)
    rig = _rig(small_world, start_zoom=1.0)
    cam = rig.sim_camera
    seen = {"zoom_max": 1.0, "dr_zoom": 0}
    real_pulse = rig.driver.pulse

    def spy(*a, **kw):
        rec = real_pulse(*a, **kw)
        seen["zoom_max"] = max(seen["zoom_max"], cam.true_pose()[2])
        return rec

    rig.driver.pulse = spy
    report = run_calibration(rig, quick=True, out=tmp_path / "cal", save_to=None, zoom_table=False)
    rh = report["return_home"]
    assert not (rh.get("dead_reckoning") or {}).get("net_ln_zoom"), rh.get("dead_reckoning")
    assert seen["zoom_max"] < 1.05, seen
    assert rh["ok"], rh
    assert cam.true_pose()[2] < 1.05
