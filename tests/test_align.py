"""Alignment tests. First five copied from WatchMyBirds ``tests/test_visual_alignment.py``
(Apache-2.0); AKAZE, feature reuse and homography tests are new."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from image_guided_ptz.vision.align import FeatureAligner, Features


def _textured_scene() -> np.ndarray:
    rng = np.random.default_rng(7)
    image = np.full((480, 720, 3), 24, dtype=np.uint8)
    for index in range(160):
        center = tuple(int(value) for value in rng.integers([10, 10], [710, 470]))
        color = tuple(int(value) for value in rng.integers(60, 250, size=3))
        cv2.circle(image, center, int(rng.integers(3, 10)), color, -1)
        if index % 7 == 0:
            cv2.line(image, (center[0] - 10, center[1]), (center[0] + 10, center[1]), color, 2)
    cv2.rectangle(image, (220, 140), (510, 360), (130, 90, 40), 6)
    cv2.putText(image, "FEEDER", (265, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (240, 240, 240), 3)  # privacy-check: allow (synthetic text from the upstream test)
    return image


def _shift(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    transform = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, transform, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT)


@pytest.mark.parametrize("method", ["sift", "orb", "akaze"])
def test_feature_alignment_recovers_translation(method, tmp_path):
    reference = _textured_scene()
    current = _shift(reference, 62.0, -31.0)
    debug_path = tmp_path / f"{method}.jpg"
    result = FeatureAligner(method=method).align(reference, current, debug_path=debug_path)
    assert result.success is True
    assert result.inliers >= 8
    assert result.quality >= 0.45
    assert result.pixel_dx == pytest.approx(62.0, abs=4.0)
    assert result.pixel_dy == pytest.approx(-31.0, abs=4.0)
    assert result.scale == pytest.approx(1.0, abs=0.02)
    assert debug_path.exists()


def test_feature_alignment_recovers_zoom_scale():
    reference = _textured_scene()
    transform = cv2.getRotationMatrix2D((360, 240), 0.0, 1.12)
    current = cv2.warpAffine(reference, transform, (720, 480), borderMode=cv2.BORDER_REFLECT)
    result = FeatureAligner(method="auto").align(reference, current)
    assert result.success is True
    assert result.scale == pytest.approx(1.12, abs=0.025)


def test_feature_alignment_projects_clicked_reference_anchor():
    reference = _textured_scene()
    current = _shift(reference, 62, -31)
    result = FeatureAligner(method="auto").align(reference, current, reference_anchor=(0.75, 0.25))
    assert result.success is True
    assert result.mapped_x == pytest.approx((720 * 0.75 + 62) / 720, abs=0.01)
    assert result.mapped_y == pytest.approx((480 * 0.25 - 31) / 480, abs=0.01)


def test_feature_alignment_rejects_invalid_reference_anchor():
    with pytest.raises(ValueError, match="reference_anchor"):
        FeatureAligner(method="orb").align(_textured_scene(), _textured_scene(), reference_anchor=(1.1, 0.5))


def test_feature_alignment_rejects_featureless_frames(tmp_path):
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    debug_path = tmp_path / "failure.jpg"
    result = FeatureAligner(method="orb").align(blank, blank.copy(), debug_path=debug_path)
    assert result.success is False
    assert result.quality == 0.0
    assert "features" in result.reason
    assert debug_path.exists()


def test_homography_is_in_original_pixels_when_downscaling():
    reference = cv2.resize(_textured_scene(), (1440, 960))
    current = _shift(reference, 120.0, 40.0)
    result = FeatureAligner(max_dimension=720).align(reference, current)
    assert result.success
    h = result.H / result.H[2, 2]
    assert h[0, 2] == pytest.approx(120.0, abs=3.0)
    assert h[1, 2] == pytest.approx(40.0, abs=3.0)


def test_precomputed_features_round_trip(tmp_path):
    aligner = FeatureAligner()
    reference = _textured_scene()
    feats = aligner.extract(reference)
    path = tmp_path / "f.npz"
    feats.to_npz(path)
    loaded = Features.from_npz(path)
    assert len(loaded) == len(feats) and loaded.method == "sift"
    result = aligner.align_features(loaded, aligner.extract(_shift(reference, -20, 10)))
    assert result.success and result.pixel_dx == pytest.approx(-20, abs=2)
