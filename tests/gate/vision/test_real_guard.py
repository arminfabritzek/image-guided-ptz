"""The external-motion guard on real pictures: no alarm on degraded frames of a still camera
(on a real camera 6 of 8 zoomed sessions aborted), still an alarm on a foreign move.
What the session does with the verdicts is tested in ``tests/gate/test_guard.py``."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from image_guided_ptz import guard
from image_guided_ptz.vision.align import FeatureAligner

from test_mapping import _sim_rig


def _degrade(img: np.ndarray, sigma: float = 6.0, seed: int = 0) -> np.ndarray:
    """Refocusing blur plus sensor/JPEG noise: features exist but stop matching."""
    rng = np.random.default_rng(seed)
    b = cv2.GaussianBlur(img, (0, 0), sigma).astype(np.float32)
    b += rng.normal(0, 5.0, size=b.shape).astype(np.float32)
    return np.clip(b, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def world():
    return _sim_rig(seed=11, start_zoom=3.5, start_tilt=-8.0).sim_camera.world


def test_degraded_frame_of_a_still_camera_is_not_motion(world):
    al = FeatureAligner()
    ref = world.render(5.0, -8.0, 3.5)
    cur = _degrade(world.render(5.0, -8.0, 3.5))
    # the real-camera failure: no feature match. Measured 0 pairs of the 12 a match needs
    # (with the blur of 2.6 px used before, 9 and 10)
    assert not al.align(ref, cur).success
    assert guard.legacy_decide(al, ref, [cur, _degrade(world.render(5.0, -8.0, 3.5), seed=1)]) == "moved"
    v = guard.classify(al, ref, cur)
    # measured: likeness 0.970 (still from 0.80), shift 0.2 px (still up to 4)
    assert v.state == "still" and v.evidence == "dense", v


@pytest.mark.parametrize("pose, zoom, sharp, degraded", [
    # small pan (~0.6 deg, ~6 % of the zoomed view): measured 13.1 px, motion from 2.5 (features)
    # and 6 px (dense)
    ((5.6, -8.0), 3.5, "features", "dense shift"),
    # foreign zoom-out: measured likeness 0.12 to 0.13, another view below 0.55
    ((5.0, -8.0), 2.4, None, "scene changed"),
    # large pan, almost no overlap: measured likeness -0.37
    ((14.0, -8.0), 3.5, None, "scene changed"),
])
def test_foreign_move_is_motion(world, pose, zoom, sharp, degraded):
    al = FeatureAligner()
    ref = world.render(5.0, -8.0, 3.5)
    for cur, evidence in ((world.render(*pose, zoom), sharp), (_degrade(world.render(*pose, zoom)), degraded)):
        v = guard.classify(al, ref, cur)
        assert v.state == "moved", v
        assert evidence is None or v.evidence == evidence, v
        # whether the sharp picture after a zoom gives enough matches depends on the processor
        # (12 needed, 16 found on one of them); then the zoom is what they show
        if v.evidence == "features" and zoom != 3.5:
            assert v.details["scale"] == pytest.approx(zoom / 3.5, rel=0.1), v  # motion from 5 %, this is 31 %
        elif v.evidence == "features":
            assert v.details["shift_px"] > 2 * 2.5, v
