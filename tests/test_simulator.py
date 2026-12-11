from __future__ import annotations

from dataclasses import replace

import pytest

from image_guided_ptz.clock import VirtualClock
from image_guided_ptz.drivers.base import PtzDriver, UnsupportedOperation
from image_guided_ptz.drivers.simulated import SimCamera, SimulatedDriver, SimulatedFrameSource, make_sim
from image_guided_ptz.vision.align import FeatureAligner


def _sim(small_world, **overrides):
    params, world = small_world
    params = replace(params, **overrides)
    world.params = params  # same panorama, new physics
    cam = SimCamera(params, VirtualClock(), world)
    return cam, SimulatedDriver(cam), SimulatedFrameSource(cam)


def test_driver_protocol(small_world):
    _cam, driver, _frames = _sim(small_world)
    assert isinstance(driver, PtzDriver)


def test_pulse_moves_speed_times_window_minus_dead_time(small_world):
    cam, driver, _ = _sim(small_world, start_delay_s=0.1, coast_s=0.05, backlash_pan_deg=0.0,
                          duration_jitter_s=0.0, speed_noise=0.0)
    rec = driver.pulse(pan=1, duration_ms=1000)
    driver.clock.sleep(0.5)
    pan, tilt, _zoom = cam.true_pose()
    expected = 6.5 * (rec.effective_window_s + 0.05 - 0.1)
    assert pan == pytest.approx(expected, abs=0.02)
    assert tilt == pytest.approx(cam.params.start_tilt)


def test_speed_argument_ignored_unless_variable_speed(small_world):
    cam, driver, _ = _sim(small_world, speed_noise=0.0, duration_jitter_s=0.0, backlash_pan_deg=0.0)
    rec = driver.pulse(pan=1, duration_ms=500, speed=0.2)
    driver.clock.sleep(0.3)
    slow = cam.true_pose()[0]
    expected = 6.5 * (rec.effective_window_s + cam.params.coast_s - cam.params.start_delay_s)
    cam2, driver2, _ = _sim(small_world, speed_noise=0.0, duration_jitter_s=0.0, backlash_pan_deg=0.0, variable_speed=True)
    driver2.pulse(pan=1, duration_ms=500, speed=0.2)
    driver2.clock.sleep(0.3)
    assert slow == pytest.approx(expected, abs=0.05)
    assert cam2.true_pose()[0] == pytest.approx(slow * 0.2, abs=0.05)


def test_backlash_loses_motion_on_reversal(small_world):
    cam, driver, _ = _sim(small_world, backlash_pan_deg=1.0, speed_noise=0.0, duration_jitter_s=0.0)
    driver.pulse(pan=1, duration_ms=500)
    driver.clock.sleep(0.2)
    p1 = cam.true_pose()[0]
    driver.pulse(pan=-1, duration_ms=500)
    driver.clock.sleep(0.2)
    p2 = cam.true_pose()[0]
    assert (p1 - p2) == pytest.approx(p1 - 0.0 - 1.0 + 0.5, abs=0.05)  # first half-gap was centred


def test_end_stop_clamps(small_world):
    cam, driver, _ = _sim(small_world, pan_limits=(-60.0, 2.0))
    for _ in range(3):
        driver.pulse(pan=1, duration_ms=1000)
    driver.clock.sleep(0.2)
    assert cam.true_pose()[0] == pytest.approx(2.0, abs=cam.params.backlash_pan_deg / 2 + 1e-6)


def test_frame_latency_shows_old_pose(small_world):
    cam, driver, frames = _sim(small_world, latency_s=0.5, read_time_s=0.01)
    driver.pulse(pan=1, duration_ms=1000)
    early = frames.read()
    driver.clock.sleep(1.0)
    late = frames.read()
    aligner = FeatureAligner()
    r = aligner.align(early.image, late.image)
    assert r.success and r.pixel_dx < -5  # scene still moved after the "immediate" frame


def test_zoom_changes_scale(small_world):
    cam, driver, frames = _sim(small_world)
    a = frames.read()
    driver.pulse(zoom=1, duration_ms=500)
    driver.clock.sleep(0.5)
    b = frames.read()
    r = FeatureAligner().align(a.image, b.image)
    assert r.success and r.scale > 1.1
    assert cam.true_pose()[2] > 1.1


def test_position_feedback_variant(small_world):
    _cam, driver, _ = _sim(small_world)
    with pytest.raises(UnsupportedOperation):
        driver.get_position()
    cam2, driver2, _ = _sim(small_world, position_feedback=True)
    driver2.goto_position(10.0, -5.0)
    pan, tilt, _ = driver2.get_position()
    assert pan == pytest.approx(10.0, abs=0.1) and tilt == pytest.approx(-5.0, abs=0.1)


def test_make_sim_default_world_renders():
    cam, driver, frames = make_sim()
    f = frames.read()
    assert f.image.shape == (448, 800, 3)
