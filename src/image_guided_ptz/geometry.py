"""Rotation-only camera geometry for a pan/tilt head.

Conventions (used everywhere in this package):

* World frame: x right, y down, z forward at pan=0/tilt=0. "Up" is (0, -1, 0).
* Pose: ``pan`` in degrees, positive = camera turns right; ``tilt`` in degrees
  of elevation above the plane perpendicular to the pan axis, positive = up.
* Camera frame: OpenCV (x right, y down, z forward). The camera never rolls
  relative to the pan axis (roll is only reported as a diagnostic).
* Intrinsics: square pixels, principal point at the image centre (w/2, h/2).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

UP_WORLD = np.array([0.0, -1.0, 0.0])


@dataclass(frozen=True)
class Pose:
    pan: float
    tilt: float

    def as_tuple(self) -> tuple[float, float]:
        return (self.pan, self.tilt)


def intrinsics(focal_px: float, width: int, height: int) -> np.ndarray:
    return np.array(
        [[focal_px, 0.0, width / 2.0], [0.0, focal_px, height / 2.0], [0.0, 0.0, 1.0]]
    )


def hfov_deg(focal_px: float, width: int) -> float:
    return math.degrees(2.0 * math.atan(width / (2.0 * focal_px)))


def focal_from_hfov(hfov: float, width: int) -> float:
    return width / (2.0 * math.tan(math.radians(hfov) / 2.0))


def direction(pan_deg: float, tilt_deg: float) -> np.ndarray:
    p, t = math.radians(pan_deg), math.radians(tilt_deg)
    return np.array([math.cos(t) * math.sin(p), -math.sin(t), math.cos(t) * math.cos(p)])


def pan_tilt_of(direction_world: np.ndarray) -> tuple[float, float]:
    d = np.asarray(direction_world, dtype=float)
    d = d / np.linalg.norm(d)
    pan = math.degrees(math.atan2(d[0], d[2]))
    tilt = math.degrees(math.asin(max(-1.0, min(1.0, -d[1]))))
    return pan, tilt


def rotation_cam_to_world(pan_deg: float, tilt_deg: float) -> np.ndarray:
    """R_wc: columns are the camera x/y/z axes expressed in world coordinates."""
    p = math.radians(pan_deg)
    z_c = direction(pan_deg, tilt_deg)
    x_c = np.array([math.cos(p), 0.0, -math.sin(p)])
    y_c = np.cross(z_c, x_c)
    return np.column_stack([x_c, y_c, z_c])


def rotation_world_to_cam(pan_deg: float, tilt_deg: float) -> np.ndarray:
    return rotation_cam_to_world(pan_deg, tilt_deg).T


def wrap_deg(angle: float) -> float:
    """Wrap to (-180, 180]."""
    a = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def pixel_to_direction(
    u: float, v: float, pose: tuple[float, float], focal_px: float, width: int, height: int
) -> np.ndarray:
    ray = np.array([(u - width / 2.0) / focal_px, (v - height / 2.0) / focal_px, 1.0])
    d = rotation_cam_to_world(*pose) @ ray
    return d / np.linalg.norm(d)


def direction_to_pixel(
    d_world: np.ndarray, pose: tuple[float, float], focal_px: float, width: int, height: int
) -> tuple[float, float] | None:
    c = rotation_world_to_cam(*pose) @ np.asarray(d_world, dtype=float)
    if c[2] <= 1e-9:
        return None
    return (focal_px * c[0] / c[2] + width / 2.0, focal_px * c[1] / c[2] + height / 2.0)


def pixel_to_pose(
    u: float, v: float, pose: tuple[float, float], focal_px: float, width: int, height: int
) -> tuple[float, float]:
    """Pose that puts pixel (u, v) of a view taken at ``pose`` in the image centre."""
    pan, tilt = pan_tilt_of(pixel_to_direction(u, v, pose, focal_px, width, height))
    # keep pan continuous with the source pose (no +-180 jumps)
    pan = pose[0] + wrap_deg(pan - pose[0])
    return pan, tilt


def angular_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    da, db = direction(*a), direction(*b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(da @ db)))))


def homography_between(
    pose_i: tuple[float, float],
    pose_j: tuple[float, float],
    k_i: np.ndarray,
    k_j: np.ndarray,
) -> np.ndarray:
    """Maps pixels of view i to pixels of view j (pure rotation)."""
    r_rel = rotation_world_to_cam(*pose_j) @ rotation_cam_to_world(*pose_i)
    return k_j @ r_rel @ np.linalg.inv(k_i)


def nearest_rotation(m: np.ndarray) -> np.ndarray:
    u, _s, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def _normalize_scale(m: np.ndarray) -> np.ndarray | None:
    det = float(np.linalg.det(m))
    if not np.isfinite(det) or abs(det) < 1e-12:
        return None
    return m / np.cbrt(det)


def rotation_from_homography(h: np.ndarray, k_i: np.ndarray, k_j: np.ndarray) -> np.ndarray | None:
    m = _normalize_scale(np.linalg.inv(k_j) @ np.asarray(h, dtype=float) @ k_i)
    if m is None:
        return None
    return nearest_rotation(m)


def pose_after_rotation(
    pose_i: tuple[float, float], r_rel: np.ndarray
) -> tuple[tuple[float, float], float]:
    """Pose of view j given view i's pose and R_rel (cam_i -> cam_j). Returns (pose, roll_deg)."""
    r_cw_j = r_rel @ rotation_world_to_cam(*pose_i)
    r_wc_j = r_cw_j.T
    pan, tilt = pan_tilt_of(r_wc_j[:, 2])
    pan = pose_i[0] + wrap_deg(pan - pose_i[0])
    x_c = r_wc_j[:, 0]
    roll = math.degrees(math.asin(max(-1.0, min(1.0, float(-x_c[1])))))
    return (pan, tilt), roll


def pose_from_homography(
    pose_i: tuple[float, float], h: np.ndarray, k_i: np.ndarray, k_j: np.ndarray
) -> tuple[tuple[float, float], float] | None:
    r = rotation_from_homography(h, k_i, k_j)
    if r is None:
        return None
    return pose_after_rotation(pose_i, r)


def overlap_points(h: np.ndarray, size_i: tuple[int, int], size_j: tuple[int, int]) -> tuple[np.ndarray, np.ndarray] | None:
    """The same points in picture i and in picture j, spread over the part both show."""
    xs, ys = np.meshgrid(np.linspace(0, size_i[0], 21), np.linspace(0, size_i[1], 13))
    here = np.column_stack([xs.ravel(), ys.ravel()])
    there = here @ np.asarray(h, dtype=float)[:, :2].T + np.asarray(h, dtype=float)[:, 2]
    ahead = there[:, 2] > 1e-9
    here, there = here[ahead], there[ahead, :2] / there[ahead, 2:]
    common = ((there >= 0) & (there < size_j)).all(axis=1)
    return (here[common], there[common]) if common.sum() >= 6 else None


def rays(points: np.ndarray, focal: float, size: tuple[int, int], bend: float = 0.0) -> np.ndarray:
    """The directions of points of a picture, as unit vectors. ``bend``: how much a lens that draws
    straight lines as barrels presses the edge of the picture together."""
    u = (points - np.array(size) / 2.0) / focal
    u = u * (1.0 + bend * (u ** 2).sum(axis=-1, keepdims=True))
    out = np.concatenate([u, np.ones((*u.shape[:-1], 1))], axis=-1)
    return np.asarray(out / np.linalg.norm(out, axis=-1, keepdims=True))


def rotation_axis_angle(r: np.ndarray) -> tuple[np.ndarray, float]:
    angle = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0)))
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.array([0.0, -1.0, 0.0]), 0.0
    return axis / n, math.degrees(angle)


def tilt_from_pan_axis(axis_cam: np.ndarray) -> tuple[float, float]:
    """Elevation and roll of a view from the pan rotation axis seen in its frame.

    For a camera at elevation t the world "up" axis in camera coordinates is
    (0, -cos t, sin t); roll shows up as a non-zero x component.
    """
    a = np.asarray(axis_cam, dtype=float)
    if a[1] > 0:
        a = -a
    tilt = math.degrees(math.atan2(a[2], -a[1]))
    roll = math.degrees(math.atan2(a[0], -a[1]))
    return tilt, roll


def orthonormality_error(h: np.ndarray, focal_px: float, width: int, height: int) -> float:
    k = intrinsics(focal_px, width, height)
    m = _normalize_scale(np.linalg.inv(k) @ np.asarray(h, dtype=float) @ k)
    if m is None:
        return float("inf")
    return float(np.linalg.norm(m @ m.T - np.eye(3)))


def estimate_focal(
    homographies: Sequence[np.ndarray],
    width: int,
    height: int,
    *,
    f_min: float = 150.0,
    f_max: float = 20000.0,
) -> tuple[float, dict]:
    """Focal length (px) that makes all pure-rotation homographies most orthonormal.

    Returns (focal, diagnostics). The error curve is flat for tiny rotations;
    use moves of at least ~20 % of the field of view.
    """
    hs = [np.asarray(h, dtype=float) for h in homographies]
    if not hs:
        raise ValueError("need at least one homography")

    def cost(f: float) -> float:
        return float(sum(orthonormality_error(h, f, width, height) ** 2 for h in hs))

    grid = np.geomspace(f_min, f_max, 600)
    costs = np.array([cost(f) for f in grid])
    i = int(np.argmin(costs))
    lo, hi = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
    phi = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    for _ in range(60):
        if cost(c) < cost(d):
            b = d
        else:
            a = c
        c, d = b - phi * (b - a), a + phi * (b - a)
    best = (a + b) / 2
    best_cost = cost(best)
    # curvature-based sharpness: how much the cost rises at +-10 %
    rise = (cost(best * 0.9) + cost(best * 1.1)) / 2 - best_cost
    per_h = [orthonormality_error(h, best, width, height) for h in hs]
    return best, {
        "cost": best_cost,
        "rise_at_10pct": rise,
        "n": len(hs),
        "per_homography_error": per_h,
        "grid_min_at_edge": i in (0, len(grid) - 1),
    }


def robust_mean(values: Iterable[float]) -> tuple[float, float, int]:
    """Median-filtered mean and std (drops values > 3 MAD from the median)."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), 0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    keep = arr if mad == 0 else arr[np.abs(arr - med) <= 3 * mad]
    return float(keep.mean()), float(keep.std(ddof=1)) if keep.size > 1 else 0.0, int(keep.size)
