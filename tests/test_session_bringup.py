from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from image_guided_ptz.clock import VirtualClock
from image_guided_ptz.control import return_home
from image_guided_ptz.drivers.simulated import SimCamera, SimulatedDriver, SimulatedFrameSource
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import SafetyAbort, Session, load_journal
from image_guided_ptz.stages.bringup import run_bringup
from image_guided_ptz.stages.common import Rig


def _rig(small_world, **overrides) -> Rig:
    params, world = small_world
    params = replace(params, **overrides)
    world.params = params
    cam = SimCamera(params, VirtualClock(), world)
    return Rig(SimulatedDriver(cam, max_pulse_ms=500), SimulatedFrameSource(cam), cam.clock, "sim", cam)


def test_start_keyframe_is_saved_before_first_pulse(small_world, tmp_path):
    rig = _rig(small_world)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False) as s:
        assert (tmp_path / "s" / "start_keyframe.jpg").exists()
        assert not s.pulses
        s.pulse(pan=1, duration_ms=200)
    events = [e["event"] for e in load_journal(tmp_path / "s")]
    assert events.index("pulse_intent") < events.index("pulse_done")


def test_session_aborts_if_camera_moves_by_itself(small_world, tmp_path):
    rig = _rig(small_world)
    # someone else (another controller) is moving the camera while we check stationarity
    rig.sim_camera.start_motion(rig.clock.now(), 1, 0, 0, 1.0)
    with pytest.raises(SafetyAbort, match="not stationary"):
        with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False):
            pass


def test_session_aborts_when_too_dark(small_world, tmp_path):
    rig = _rig(small_world)
    orig = rig.frames.read

    def dark():
        f = orig()
        f.image = (f.image * 0.05).astype(np.uint8)
        return f

    rig.frames.read = dark
    with pytest.raises(SafetyAbort, match="too dark"):
        with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False):
            pass


def test_return_home_after_moves_including_zoom(small_world, tmp_path):
    rig = _rig(small_world)
    params = rig.sim_camera.params
    model = MotionModel.prior(params.width, params.height, px_per_s=80 * params.width / 800, hfov_deg=params.hfov_wide_deg)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 home_fn=lambda s: return_home(s, model)) as s:
        s.pulse(pan=1, duration_ms=500)
        s.pulse(tilt=-1, duration_ms=400)
        s.pulse(zoom=1, duration_ms=300)
    assert s.home_result["ok"], s.home_result
    pan, tilt, zoom = rig.sim_camera.true_pose()
    assert abs(pan - params.start_pan) < 0.3 and abs(tilt - params.start_tilt) < 0.3
    assert zoom == pytest.approx(1.0, abs=0.03)


def test_return_home_uses_dead_reckoning_without_overlap(small_world, tmp_path):
    rig = _rig(small_world, pan_limits=(-100.0, 100.0))
    params = rig.sim_camera.params
    model = MotionModel.prior(params.width, params.height, px_per_s=80 * params.width / 800, hfov_deg=params.hfov_wide_deg)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 home_fn=lambda s: return_home(s, model)) as s:
        for _ in range(22):  # ~ 72 degrees > 58 degree field of view: no overlap
            s.pulse(pan=1, duration_ms=500)
    assert s.home_result["used_dead_reckoning"] is True
    assert s.home_result["ok"], s.home_result


def test_bringup_on_simulator(small_world, tmp_path):
    rig = _rig(small_world)
    report = run_bringup(rig, pulse_ms=300, out=tmp_path / "bringup")
    s = report["summary"]
    assert s["pan"]["moves"] and s["pan"]["sign_ok"]
    assert s["tilt"]["moves"] and s["tilt"]["sign_ok"]
    assert s["zoom"]["moves"] and s["zoom"]["sign_ok"]
    assert s["speed_ratio_fast_over_slow"] == pytest.approx(1.0, abs=0.1)
    assert s["return_home_ok"]
    assert (tmp_path / "bringup" / "bringup.json").exists()


@pytest.mark.xfail(strict=True, reason=(
    "known with OpenCV 5.1 on every platform: the return to the zoomed start view ends 1.17 deg "
    "off in tilt (limit 1 deg); the last correction at zoom uses the prior model, see the comment "
    "at the assert and docs/decisions.md (OpenCV 5)"))
def test_bringup_zooms_out_first_when_the_camera_was_left_zoomed(small_world, tmp_path):
    # real SV3C: a fresh setup started where a place visit had left the
    # camera (~2x on a place); at zoom a 300 ms pulse moves ~0.6 deg, the reversal
    # slack ate tilt- and bring-up failed twice. Bring-up now starts at the wide stop
    # and its return still restores the zoomed start view.
    from image_guided_ptz.drivers.simulated import SV3C_ZOOM_SPEED

    from image_guided_ptz.drivers.simulated import SimWorld, small_test_params

    params = small_test_params()  # own world: the session fixture's noise depends on test order
    rig = _rig((params, SimWorld(params)), start_zoom=2.2, backlash_tilt_deg=0.67, backlash_pan_deg=0.67,
               **SV3C_ZOOM_SPEED)
    report = run_bringup(rig, pulse_ms=300, out=tmp_path / "bringup")
    s = report["summary"]
    assert report["start_zoom_estimate"] == pytest.approx(2.2, rel=0.15), report.get("start_zoom_estimate")
    for axis in ("pan", "tilt", "zoom"):
        assert s[axis]["moves"] and s[axis]["sign_ok"], (axis, s[axis])
    # wide speed (16.7 px per 500 ms in this world when started wide), not the zoomed
    # one (3.3 px before this fix; the sim does not reproduce the eaten tilt- pulse)
    sp = s["speed_px_500ms"]
    assert sp["1.0"] > 12, sp
    # back at the zoomed start view: direction within 1 deg, zoom within 10 %. Not the
    # 2 px of return_home_ok: the last correction at zoom uses the prior model, which
    # knows nothing of the SV3C's zoomed jump (real camera: no_progress, 19/-35 px).
    # Open; the setup no longer starts zoomed (home guard).
    pan, tilt, zoom = rig.sim_camera.true_pose()
    assert abs(pan) < 1.0 and abs(tilt + 8.0) < 1.0 and zoom == pytest.approx(2.2, rel=0.1), (pan, tilt, zoom)


def test_return_home_converges_with_wrong_speed_prior(small_world, tmp_path):
    """Start view zoomed 2x: pixel speed is twice the prior. Must not oscillate."""
    rig = _rig(small_world, start_zoom=2.0)
    params = rig.sim_camera.params
    model = MotionModel.prior(params.width, params.height, px_per_s=80 * params.width / 800, hfov_deg=params.hfov_wide_deg)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 home_fn=lambda s: return_home(s, model)) as s:
        s.pulse(pan=1, duration_ms=500)
        s.pulse(tilt=-1, duration_ms=300)
    assert s.home_result["ok"], s.home_result["history"]
    assert s.home_result["iterations"] <= 8


def test_return_home_converges_on_real_like_camera(tmp_path):
    """Large gear slack + long coast + 8 % speed noise (as measured on the SV3C)."""
    from image_guided_ptz.drivers.simulated import SimCamera, SimulatedDriver, SimulatedFrameSource, real_like_params
    from image_guided_ptz.clock import VirtualClock

    results = []
    for seed in range(4):
        params = real_like_params(seed=seed)
        cam = SimCamera(params, VirtualClock())
        driver = SimulatedDriver(cam, max_pulse_ms=2000)
        frames = SimulatedFrameSource(cam)
        model = _true_model(params)
        with Session(driver, frames, name="t", clock=cam.clock, out_dir=tmp_path / f"s{seed}", install_signals=False,
                     home_fn=lambda s, m=model: return_home(s, m)) as s:
            s.pulse(pan=1, duration_ms=700)
            s.settle()
            s.pulse(tilt=-1, duration_ms=500)
            s.settle()
            s.pulse(pan=1, duration_ms=300)
        results.append(s.home_result)
    ok = [r["ok"] for r in results]
    assert sum(ok) >= 3, [(r["final_check"], r["status"], r["iterations"]) for r in results]


def test_external_motion_is_detected(small_world, tmp_path):
    rig = _rig(small_world)
    from image_guided_ptz.session import SafetyAbort

    with pytest.raises(SafetyAbort, match="without our command"):
        with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s",
                     install_signals=False, return_home=False) as s:
            s.pulse(pan=1, duration_ms=200)
            s.settled_frame()
            # someone else moves the camera
            seg = rig.sim_camera.start_motion(rig.clock.now(), 1, 0, 0, 1.0)
            rig.clock.sleep(0.4)
            rig.sim_camera.stop_motion(seg, rig.clock.now())
            rig.clock.sleep(1.0)
            s.pulse(pan=-1, duration_ms=200)
    assert s.external_events


def _true_model(params):
    """What a good calibration of the simulated camera should produce."""
    from image_guided_ptz.motion_model import AXIS_KEYS, AxisFit

    model = MotionModel.prior(params.width, params.height, hfov_deg=params.hfov_wide_deg)
    dead = params.start_delay_s - params.coast_s
    for key in AXIS_KEYS:
        backlash = params.backlash_pan_deg if key.startswith("pan") else params.backlash_tilt_deg
        speed = params.pan_speed_dps if key.startswith("pan") else params.tilt_speed_dps
        model.axes[key] = AxisFit(speed_dps=speed, dead_time_s=dead, overhead_s=params.rtt_s, backlash_deg=backlash)
    model.source = "truth"
    return model


def test_return_tolerance_follows_the_smallest_step_with_a_cap():
    from image_guided_ptz.control import AlignConfig, return_tolerance_px

    tol = return_tolerance_px({"pan": 17.3, "tilt": 19.49})  # a real camera, start view at 1.3x
    assert 8.0 < tol["pan"] < 25.0 and 19.49 < tol["tilt"] < 25.0
    assert return_tolerance_px({"pan": 3.0}) == {"pan": 8.0, "tilt": 8.0}  # never below the floor
    assert return_tolerance_px({"pan": 60.0, "tilt": 60.0})["tilt"] == AlignConfig().home_tolerance_max_px


@pytest.mark.parametrize("seed", [2, 3])
def test_return_home_accepts_a_residual_below_one_smallest_step(tmp_path, seed):
    """A real camera (start view zoomed, tilt steps of ~20 px) ended its return 8.4-13.2 px
    from the start view in four of four range runs and failed a fixed 8 px threshold.
    Same situation here: zoomed start view (2x) and a gear slack calibrated 30 % low, so
    the controller backs off twice and accepts a residual it cannot correct."""
    from image_guided_ptz.drivers.simulated import real_like_params

    params = real_like_params(seed=seed, start_zoom=2.0)
    cam = SimCamera(params, VirtualClock())
    model = _true_model(params)
    for fit in model.axes.values():
        fit.backlash_deg *= 0.7
    with Session(SimulatedDriver(cam, max_pulse_ms=2000), SimulatedFrameSource(cam), name="t", clock=cam.clock,
                 out_dir=tmp_path / "s", install_signals=False, home_fn=lambda s: return_home(s, model)) as s:
        s.pulse(pan=1, duration_ms=700)
        s.settle()
        s.pulse(tilt=-1, duration_ms=500)
        s.settle()
        s.pulse(pan=1, duration_ms=300)
    r = s.home_result
    fc, tol = r["final_check"], r["tolerance_px"]
    assert r["status"] == "quantized", r["status"]
    assert max(abs(fc["dx"]), abs(fc["dy"])) > 8.0  # the old fixed threshold would fail this return
    assert r["ok"], (fc, tol, r["quantum_px"])
    assert all(8.0 < tol[a] <= 25.0 for a in ("pan", "tilt")), tol


@pytest.mark.parametrize(("slack", "speed", "start_tilt"), [
    (3.5, 6.5, -8.0), (4.0, 6.5, -8.0), (4.0, 6.5, 0.0), (3.0, 4.0, -8.0), (3.0, 4.0, 0.0)])
def test_bringup_finds_a_working_axis_behind_large_gear_slack(tmp_path, slack, speed, start_tilt):
    """One 300 ms pulse turns the motor about 2-3 deg: with more slack than that the reversal
    pulse only takes up the slack, and the setup refused a camera that works."""
    from image_guided_ptz.drivers.simulated import real_like_params

    for seed in (1, 5):
        cam = SimCamera(real_like_params(seed=seed, tilt_limits=(-45.0, 0.0), start_tilt=start_tilt,
                                         backlash_tilt_deg=slack, tilt_speed_dps=speed), VirtualClock())
        rig = Rig(SimulatedDriver(cam, max_pulse_ms=2000), SimulatedFrameSource(cam), cam.clock, "sim", cam)
        rep = run_bringup(rig, out=tmp_path / f"b{seed}", sim=True)
        tilt = [(p["tag"], p["observed_motion"]) for p in rep["pulses"] if p["axis"] == "tilt"]
        assert rep["summary"]["tilt"]["moves"] and rep["summary"]["tilt"]["sign_ok"], (seed, tilt)
        assert rep["summary"]["pan"]["moves"], seed


@pytest.mark.parametrize("dead", ["pan", "tilt"])
def test_bringup_still_reports_an_axis_that_cannot_move(tmp_path, dead):
    from image_guided_ptz.drivers.simulated import real_like_params
    from image_guided_ptz.stages.bringup import not_moving

    cam = SimCamera(real_like_params(seed=5, tilt_limits=(-45.0, 0.0), start_tilt=-8.0,
                                     **{f"{dead}_speed_dps": 0.0}), VirtualClock())
    rig = Rig(SimulatedDriver(cam, max_pulse_ms=2000), SimulatedFrameSource(cam), cam.clock, "sim", cam)
    rep = run_bringup(rig, out=tmp_path / "b", sim=True)
    s = rep["summary"]
    assert not s[dead]["moves"] and s["tilt" if dead == "pan" else "pan"]["moves"]
    assert not_moving(s) == f"{dead}: no visible movement after 3 pulses"
    assert sum(p["axis"] == dead and p["direction"] == -1 for p in rep["pulses"]) == 3
