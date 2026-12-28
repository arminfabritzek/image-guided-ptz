"""CPU-friendly local-feature alignment (SIFT / ORB / AKAZE).

Copied from WatchMyBirds ``utils/visual_alignment.py`` (Apache-2.0, see
NOTICE) and extended:

* AKAZE as a third classic detector;
* features can be extracted once and reused (map keyframes);
* the result carries the full homography in *original* pixel coordinates
  (reference -> current), which calibration and mapping need.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class AlignmentResult:
    """Geometric relationship between a target view and the current view."""

    success: bool
    method: str
    model: str
    reference_keypoints: int
    current_keypoints: int
    good_matches: int
    inliers: int
    inlier_ratio: float
    coverage: float
    reprojection_rmse: float | None
    quality: float
    error_x: float | None
    error_y: float | None
    pixel_dx: float | None
    pixel_dy: float | None
    mapped_x: float | None = None
    mapped_y: float | None = None
    scale: float | None = None
    rotation_deg: float | None = None
    reason: str = ""
    homography: list[list[float]] | None = None

    @property
    def error_magnitude(self) -> float | None:
        if self.error_x is None or self.error_y is None:
            return None
        return math.hypot(self.error_x, self.error_y)

    @property
    def H(self) -> np.ndarray | None:  # noqa: N802 - conventional name
        return None if self.homography is None else np.asarray(self.homography, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["error_magnitude"] = self.error_magnitude
        return payload


@dataclass
class Features:
    """Keypoints (original pixel coordinates) and descriptors of one image."""

    points: np.ndarray  # (N, 2) float32
    sizes: np.ndarray  # (N,) float32, for debug drawing
    descriptors: np.ndarray | None
    width: int
    height: int
    method: str
    extra: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.points.shape[0])

    def to_npz(self, path: Path) -> None:
        desc = self.descriptors if self.descriptors is not None else np.zeros((0, 0), np.uint8)
        if desc.dtype == np.float32 and desc.size and float(desc.max()) <= 255.0:
            desc = np.round(desc).astype(np.uint8)  # SIFT values are integral, <= 255
        np.savez_compressed(
            path,
            points=self.points.astype(np.float32),
            sizes=self.sizes.astype(np.float32),
            descriptors=desc,
            shape=np.array([self.width, self.height]),
            method=np.array(self.method),
        )

    @classmethod
    def from_npz(cls, path: Path) -> Features:
        data = np.load(path, allow_pickle=False)
        method = str(data["method"])
        desc = data["descriptors"]
        if desc.size == 0:
            desc = None
        elif method == "sift":
            desc = desc.astype(np.float32)
        w, h = (int(v) for v in data["shape"])
        return cls(data["points"], data["sizes"], desc, w, h, method)


# rows compared at once: the block of distances then stays in the processor's cache
MATCH_BLOCK = 128


def ratio_matches(ref: np.ndarray, cur: np.ndarray, ratio: float) -> list[Any]:
    """The ratio-test matches of ``cv2.BFMatcher.knnMatch(k=2)``, about five times faster.

    |a - b|^2 = |a|^2 + |b|^2 - 2ab, with the products from the matrix library. Not an
    approximation: SIFT values are whole numbers up to 255 and every sum stays below
    2^24, where float32 is exact."""
    n_cur = np.einsum("ij,ij->i", cur, cur)
    n_ref = np.einsum("ij,ij->i", ref, ref)
    columns = cur.T
    out: list[Any] = []
    for at in range(0, len(ref), MATCH_BLOCK):
        block = ref[at: at + MATCH_BLOCK]
        d = block @ columns
        d *= -2.0
        d += n_cur
        rows = np.arange(len(block))
        nearest = d.argmin(axis=1)
        first = d[rows, nearest]
        d[rows, nearest] = np.inf
        own = n_ref[at: at + MATCH_BLOCK]
        d1 = np.sqrt(np.maximum(first + own, 0.0))
        d2 = np.sqrt(np.maximum(d.min(axis=1) + own, 0.0))
        out += [cv2.DMatch(at + int(i), int(nearest[i]), float(d1[i])) for i in np.flatnonzero(d1 < ratio * d2)]
    return out


# A transform that maps the reference onto (almost) one spot is no alignment. Many
# features of a textured reference can match the few keypoints of an almost plain view;
# RANSAC then fits such a collapsed transform with many "inliers" (scale 0 or nearly 0).
# A homography needs four distinct points; a scale below 1:50 is far beyond any zoom
# ratio between two views of the cameras this package drives (docs/decisions.md).
MIN_DISTINCT_INLIER_POINTS = 4
MIN_PLAUSIBLE_SCALE = 0.02


# Pictures whose features are kept: a pulse is judged on the picture before and after it, so
# without this every picture went through the detector two or three times (the slowest step
# on a small computer). Eight cover an alignment with its reference; about 1.3 MB each.
FEATURES_KEPT = 8


class FeatureAligner:
    """Match SIFT/ORB/AKAZE features and estimate a robust image transform."""

    def __init__(
        self,
        *,
        method: str = "auto",
        max_features: int = 2500,
        ratio_threshold: float = 0.75,
        min_matches: int = 12,
        min_inliers: int = 8,
        ransac_threshold_px: float = 4.0,
        max_dimension: int = 1280,
    ) -> None:
        requested = method.strip().lower()
        if requested not in {"auto", "sift", "orb", "akaze"}:
            raise ValueError("method must be auto, sift, orb, or akaze")
        if requested in {"auto", "sift"} and hasattr(cv2, "SIFT_create"):
            self.method = "sift"
            self._detector = cv2.SIFT_create(nfeatures=max_features)
            self._norm = cv2.NORM_L2
        elif requested == "sift":
            raise RuntimeError("This OpenCV build does not provide SIFT")
        elif requested == "akaze":
            if not hasattr(cv2, "AKAZE_create"):
                raise RuntimeError("This OpenCV build does not provide AKAZE (OpenCV 5?)")
            self.method = "akaze"
            self._detector = cv2.AKAZE_create(threshold=0.0008)
            self._norm = cv2.NORM_HAMMING
            if ratio_threshold == 0.75:
                ratio_threshold = 0.8
        else:
            self.method = "orb"
            self._detector = cv2.ORB_create(nfeatures=max_features)
            self._norm = cv2.NORM_HAMMING
            if ratio_threshold == 0.75:
                ratio_threshold = 0.82
        self.max_features = int(max_features)
        self.ratio_threshold = float(ratio_threshold)
        self.min_matches = max(4, int(min_matches))
        self.min_inliers = max(4, int(min_inliers))
        self.ransac_threshold_px = max(0.5, float(ransac_threshold_px))
        self.max_dimension = max(320, int(max_dimension))
        self._matcher = cv2.BFMatcher(self._norm, crossCheck=False)
        self._kept: OrderedDict[tuple[Any, ...], Features] = OrderedDict()
        self._kept_lock = threading.Lock()

    # ------------------------------------------------------------------ features
    def extract(self, image: np.ndarray) -> Features:
        """Features of ``image``; the same picture (by content) is not searched twice. The
        result is shared: do not change it."""
        if image is None or image.size == 0:
            return self._detect(image)
        key = (image.shape, image.dtype.str, hashlib.blake2b(np.ascontiguousarray(image), digest_size=16).digest())
        with self._kept_lock:
            found = self._kept.get(key)
            if found is not None:
                self._kept.move_to_end(key)
                return found
        found = self._detect(image)
        with self._kept_lock:
            self._kept[key] = found
            while len(self._kept) > FEATURES_KEPT:
                self._kept.popitem(last=False)
        return found

    def _detect(self, image: np.ndarray) -> Features:
        gray, _bgr, factor = self._prepare(image)
        keypoints, descriptors = self._detector.detectAndCompute(gray, None)
        if self.method == "akaze" and len(keypoints) > self.max_features:
            order = np.argsort([-k.response for k in keypoints])[: self.max_features]
            keypoints = [keypoints[i] for i in order]
            descriptors = descriptors[order] if descriptors is not None else None
        pts = np.float32([k.pt for k in keypoints]).reshape(-1, 2) / factor
        sizes = np.float32([k.size for k in keypoints]).reshape(-1) / factor
        h, w = image.shape[:2]
        return Features(pts, sizes, descriptors, int(w), int(h), self.method)

    # ----------------------------------------------------------------- alignment
    def align(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        *,
        reference_anchor: tuple[float, float] = (0.5, 0.5),
        debug_path: Path | None = None,
    ) -> AlignmentResult:
        self._check_anchor(reference_anchor)
        ref_f = self.extract(reference)
        cur_f = self.extract(current)
        result, inlier_mask, matches = self._align_features(ref_f, cur_f, reference_anchor)
        if debug_path is not None:
            write_debug(reference, current, ref_f, cur_f, matches, inlier_mask, result, debug_path)
        return result

    def align_features(
        self,
        reference: Features,
        current: Features,
        *,
        reference_anchor: tuple[float, float] = (0.5, 0.5),
    ) -> AlignmentResult:
        self._check_anchor(reference_anchor)
        return self._align_features(reference, current, reference_anchor)[0]

    @staticmethod
    def _check_anchor(anchor: tuple[float, float]) -> None:
        ax, ay = anchor
        if not 0.0 <= ax <= 1.0 or not 0.0 <= ay <= 1.0:
            raise ValueError("reference_anchor coordinates must be between 0 and 1")

    def _match(self, ref: Features, cur: Features) -> list[Any]:
        if ref.descriptors is None or cur.descriptors is None:
            return []
        if len(ref) < 2 or len(cur) < 2:
            return []
        d_ref, d_cur = ref.descriptors, cur.descriptors
        if self._norm == cv2.NORM_L2:
            d_ref, d_cur = d_ref.astype(np.float32, copy=False), d_cur.astype(np.float32, copy=False)
            if ref.method == cur.method == "sift":
                return ratio_matches(d_ref, d_cur, self.ratio_threshold)
        pairs = self._matcher.knnMatch(d_ref, d_cur, k=2)
        return [
            first
            for pair in pairs
            if len(pair) == 2
            for first, second in [pair]
            if first.distance < self.ratio_threshold * second.distance
        ]

    def _fit(
        self, ref: Features, cur: Features, points_ref: np.ndarray, points_cur: np.ndarray, threshold: float
    ) -> tuple[np.ndarray | None, np.ndarray | None, str]:
        """Transform of the matched points, inlier mask, model. ``ref`` and ``cur`` are not
        needed here; a stand-in for tests calculates from them (``testing.py``)."""
        transform, mask = cv2.findHomography(points_ref, points_cur, cv2.RANSAC, threshold)
        model = "homography"
        if transform is None or mask is None:
            affine, mask = cv2.estimateAffinePartial2D(
                points_ref, points_cur, method=cv2.RANSAC, ransacReprojThreshold=threshold
            )
            if affine is not None:
                transform = np.vstack([affine, [0.0, 0.0, 1.0]])
                model = "affine"
        return transform, mask, model

    def _align_features(
        self, ref: Features, cur: Features, anchor: tuple[float, float]
    ) -> tuple[AlignmentResult, np.ndarray | None, list[Any]]:
        if ref.descriptors is None or cur.descriptors is None or len(ref) < 4 or len(cur) < 4:
            return self._failure(len(ref), len(cur), "not enough image features"), None, []
        good = self._match(ref, cur)
        if len(good) < self.min_matches:
            return (
                self._failure(len(ref), len(cur), f"only {len(good)} ratio-test matches", len(good)),
                None,
                good,
            )
        points_ref = np.float32([ref.points[m.queryIdx] for m in good])
        points_cur = np.float32([cur.points[m.trainIdx] for m in good])
        # RANSAC threshold is defined at working resolution; scale to original px
        scale_ref = max(ref.width, ref.height) / min(self.max_dimension, max(ref.width, ref.height))
        threshold = self.ransac_threshold_px * scale_ref
        transform, mask, model = self._fit(ref, cur, points_ref, points_cur, threshold)
        if transform is None or mask is None:
            return (
                self._failure(
                    len(ref), len(cur), "RANSAC could not estimate a stable transform", len(good)
                ),
                None,
                good,
            )
        inlier_mask = mask.ravel().astype(bool)
        inliers = int(inlier_mask.sum())
        inlier_ratio = inliers / len(good)
        coverage = self._coverage(points_ref[inlier_mask], ref.width, ref.height)
        rmse = self._reprojection_rmse(points_ref[inlier_mask], points_cur[inlier_mask], transform)
        rmse_work = rmse / scale_ref
        quality = self._quality(inliers, inlier_ratio, coverage, rmse_work)

        ax, ay = anchor
        anchor_ref = np.float32([[[ref.width * ax, ref.height * ay]]])
        mapped = cv2.perspectiveTransform(anchor_ref, transform)[0, 0]
        dx = float(mapped[0] - cur.width / 2.0)
        dy = float(mapped[1] - cur.height / 2.0)
        scale, rotation_deg = self._local_scale_and_rotation(
            transform, ref.width / 2.0, ref.height / 2.0, min(ref.width, ref.height) * 0.1
        )
        finite = bool(np.isfinite(mapped).all()) and bool(np.isfinite(transform).all())
        plausible = abs(dx) <= cur.width * 1.5 and abs(dy) <= cur.height * 1.5
        distinct = len(np.unique(points_cur[inlier_mask], axis=0))
        collapsed = not (math.isfinite(scale) and scale >= MIN_PLAUSIBLE_SCALE) or distinct < MIN_DISTINCT_INLIER_POINTS
        success = inliers >= self.min_inliers and finite and plausible and not collapsed
        if success:
            reason = ""
        elif collapsed and inliers >= self.min_inliers:
            reason = (f"transform collapses the reference onto {distinct} distinct point(s) "
                      f"(scale {scale:.3g}, {inliers} inliers): no alignment")
        else:
            reason = "transform failed geometry safety checks"
        result = AlignmentResult(
            success=success,
            method=self.method,
            model=model,
            reference_keypoints=len(ref),
            current_keypoints=len(cur),
            good_matches=len(good),
            inliers=inliers,
            inlier_ratio=inlier_ratio,
            coverage=coverage,
            reprojection_rmse=rmse,
            quality=quality,
            error_x=dx / cur.width if success else None,
            error_y=dy / cur.height if success else None,
            pixel_dx=dx if success else None,
            pixel_dy=dy if success else None,
            mapped_x=float(mapped[0] / cur.width) if success else None,
            mapped_y=float(mapped[1] / cur.height) if success else None,
            scale=scale if success else None,
            rotation_deg=rotation_deg if success else None,
            reason=reason,
            homography=transform.tolist() if success else None,
        )
        return result, inlier_mask, good

    # ------------------------------------------------------------------ helpers
    def _prepare(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        if image is None or image.size == 0:
            raise ValueError("image must not be empty")
        if image.ndim == 2:
            gray = image
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 3:
            bgr = image
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("image must be grayscale or BGR")
        height, width = gray.shape[:2]
        factor = min(1.0, self.max_dimension / max(height, width))
        if factor < 1.0:
            size = (max(1, round(width * factor)), max(1, round(height * factor)))
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        return gray, bgr, factor

    @staticmethod
    def _coverage(points: np.ndarray, width: int, height: int) -> float:
        if len(points) < 2:
            return 0.0
        _x, _y, w, h = cv2.boundingRect(points.reshape(-1, 1, 2))
        return min(1.0, (w * h) / max(1.0, width * height))

    @staticmethod
    def _reprojection_rmse(source: np.ndarray, target: np.ndarray, transform: np.ndarray) -> float:
        if len(source) == 0:
            return float("inf")
        projected = cv2.perspectiveTransform(source.reshape(-1, 1, 2), transform)
        error = projected.reshape(-1, 2) - target
        return float(np.sqrt(np.mean(np.sum(error * error, axis=1))))

    @staticmethod
    def _local_scale_and_rotation(
        transform: np.ndarray, center_x: float, center_y: float, step: float
    ) -> tuple[float, float]:
        samples = np.float32(
            [[[center_x, center_y]], [[center_x + step, center_y]], [[center_x, center_y + step]]]
        ).reshape(1, 3, 2)
        mapped = cv2.perspectiveTransform(samples, transform)[0]
        horizontal = mapped[1] - mapped[0]
        vertical = mapped[2] - mapped[0]
        scale_x = float(np.linalg.norm(horizontal) / step)
        scale_y = float(np.linalg.norm(vertical) / step)
        scale = math.sqrt(max(0.0, scale_x * scale_y))
        rotation_deg = math.degrees(math.atan2(horizontal[1], horizontal[0]))
        return scale, rotation_deg

    @staticmethod
    def _quality(inliers: int, inlier_ratio: float, coverage: float, rmse: float) -> float:
        score = (
            0.50 * min(1.0, inlier_ratio)
            + 0.25 * min(1.0, inliers / 40.0)
            + 0.15 * min(1.0, coverage / 0.25)
            + 0.10 * math.exp(-rmse / 5.0)
        )
        return max(0.0, min(1.0, score))

    def _failure(
        self, ref_count: int, cur_count: int, reason: str, good_matches: int = 0
    ) -> AlignmentResult:
        return AlignmentResult(
            success=False,
            method=self.method,
            model="none",
            reference_keypoints=ref_count,
            current_keypoints=cur_count,
            good_matches=good_matches,
            inliers=0,
            inlier_ratio=0.0,
            coverage=0.0,
            reprojection_rmse=None,
            quality=0.0,
            error_x=None,
            error_y=None,
            pixel_dx=None,
            pixel_dy=None,
            reason=reason,
        )


def _keypoints(features: Features) -> list[cv2.KeyPoint]:
    return [
        cv2.KeyPoint(float(x), float(y), float(s) if s > 0 else 4.0)
        for (x, y), s in zip(features.points, features.sizes, strict=False)
    ]


def write_debug(
    reference: np.ndarray,
    current: np.ndarray,
    ref_f: Features,
    cur_f: Features,
    matches: list[Any],
    inlier_mask: np.ndarray | None,
    result: AlignmentResult,
    debug_path: Path,
) -> None:
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    ref_img = reference if reference.ndim == 3 else cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR)
    cur_img = current if current.ndim == 3 else cv2.cvtColor(current, cv2.COLOR_GRAY2BGR)
    selected = matches[:100]
    draw_mask = None
    if inlier_mask is not None:
        draw_mask = [int(v) for v in inlier_mask[: len(selected)]]
    canvas = cv2.drawMatches(
        ref_img,
        _keypoints(ref_f),
        cur_img,
        _keypoints(cur_f),
        selected,
        None,
        matchesMask=draw_mask,
        matchColor=(52, 211, 153),
        singlePointColor=(100, 116, 139),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    if result.mapped_x is not None and result.mapped_y is not None:
        target = (
            ref_img.shape[1] + round(result.mapped_x * cur_img.shape[1]),
            round(result.mapped_y * cur_img.shape[0]),
        )
        cv2.drawMarker(canvas, target, (0, 191, 255), cv2.MARKER_CROSS, 28, 2)
    header = np.full((92, canvas.shape[1], 3), (24, 24, 27), dtype=np.uint8)
    line_1 = (
        f"{result.method.upper()} / {result.model}  quality={result.quality:.3f}  "
        f"inliers={result.inliers}/{result.good_matches}"
    )
    if result.error_x is not None and result.error_y is not None:
        line_2 = (
            f"dx={result.pixel_dx:+.1f}px dy={result.pixel_dy:+.1f}px  "
            f"scale={result.scale:.4f} rot={result.rotation_deg:+.2f}deg"
        )
    else:
        line_2 = result.reason
    cv2.putText(header, line_1, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (244, 244, 245), 2)
    cv2.putText(header, line_2, (18, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (161, 161, 170), 2)
    if not cv2.imwrite(str(debug_path), np.vstack([header, canvas])):
        raise OSError(f"Could not write debug image: {debug_path}")


def brightness_stats(image: np.ndarray) -> dict[str, float]:
    """Mean/percentile brightness and Laplacian sharpness (texture) of a frame."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return {
        "mean": float(gray.mean()),
        "p05": float(np.percentile(gray, 5)),
        "p95": float(np.percentile(gray, 95)),
        "laplacian_var": float(lap.var()),
        "is_gray": bool(
            image.ndim == 2
            or float(np.abs(image[..., 0].astype(int) - image[..., 2].astype(int)).mean()) < 2.0
        ),
    }
