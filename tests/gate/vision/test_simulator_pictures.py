"""The drawn picture of the simulated camera, looked at with real matching."""

from __future__ import annotations

from image_guided_ptz.drivers.simulated import make_sim
from image_guided_ptz.vision.align import FeatureAligner

from test_simulator import _sim


def test_zoom_changes_scale(small_world):
    cam, driver, frames = _sim(small_world)
    a = frames.read()
    driver.pulse(zoom=1, duration_ms=500)
    driver.clock.sleep(0.5)
    b = frames.read()
    r = FeatureAligner().align(a.image, b.image)
    assert r.success and r.scale > 1.1
    assert cam.true_pose()[2] > 1.1


def test_make_sim_default_world_renders():
    cam, driver, frames = make_sim()
    f = frames.read()
    assert f.image.shape == (448, 800, 3)
