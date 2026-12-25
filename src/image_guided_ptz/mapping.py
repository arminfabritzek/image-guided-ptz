"""Keyframe map: poses, pose-graph refinement, localization, preview mosaic.

Pose convention (see geometry.py): pan in degrees (right positive, relative to
the session start view), tilt = elevation in degrees (up positive, absolute as
far as the calibration's tilt offset is right). Map keyframes are taken at the
wide zoom stop.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz.vision.align import AlignmentResult, FeatureAligner, Features


@dataclass
class Keyframe:
    id: int
    pan: float
    tilt: float
    zoom: float
    captured_utc: str
    image: str  # path relative to the map directory
    features: str
    brightness: float
    dr_pan: float | None = None  # dead-reckoned pose when captured
    dr_tilt: float | None = None
    row: int | None = None
    col: int | None = None
    _features: Features | None = field(default=None, repr=False, compare=False)
    _image: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_features", None)
        d.pop("_image", None)
        return d


@dataclass
class KeyframeMap:
    root: Path
    focal_wide_px: float
    width: int
    height: int
    keyframes: list[Keyframe] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------- storage
    def add(self, image: np.ndarray, features: Features, pan: float, tilt: float, *, zoom: float = 1.0,
            captured_utc: str = "", brightness: float = 0.0, **extra: Any) -> Keyframe:
        kid = len(self.keyframes)
        (self.root / "keyframes").mkdir(parents=True, exist_ok=True)
        img_rel = f"keyframes/kf_{kid:03d}.jpg"
        feat_rel = f"keyframes/kf_{kid:03d}.npz"
        cv2.imwrite(str(self.root / img_rel), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        features.to_npz(self.root / feat_rel)
        kf = Keyframe(kid, pan, tilt, zoom, captured_utc, img_rel, feat_rel, brightness, **extra)
        kf._features = features
        kf._image = image
        self.keyframes.append(kf)
        return kf

    def features(self, kf: Keyframe) -> Features:
        if kf._features is None:
            kf._features = Features.from_npz(self.root / kf.features)
        return kf._features

    def image(self, kf: Keyframe) -> np.ndarray:
        if kf._image is None:
            img = cv2.imread(str(self.root / kf.image))
            if img is None:
                raise FileNotFoundError(self.root / kf.image)
            kf._image = img
        return kf._image

    def save(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "map.json"
        data = {
            "focal_wide_px": self.focal_wide_px,
            "width": self.width,
            "height": self.height,
            "meta": self.meta,
            "keyframes": [k.to_dict() for k in self.keyframes],
            "edges": self.edges,
        }
        path.write_text(json.dumps(data, indent=1, default=_json_default), encoding="utf-8")
        return path

    @classmethod
    def load(cls, root: Path) -> KeyframeMap:
        data = json.loads((root / "map.json").read_text(encoding="utf-8"))
        m = cls(root, float(data["focal_wide_px"]), int(data["width"]), int(data["height"]), meta=data.get("meta", {}))
        m.keyframes = [Keyframe(**k) for k in data["keyframes"]]
        m.edges = data.get("edges", [])
        return m

    # ------------------------------------------------------------ geometry
    def K(self, zoom: float = 1.0) -> np.ndarray:
        return geo.intrinsics(self.focal_wide_px * zoom, self.width, self.height)

    def hfov(self) -> float:
        return geo.hfov_deg(self.focal_wide_px, self.width)

    def vfov(self) -> float:
        return 2 * math.degrees(math.atan(self.height / 2 / self.focal_wide_px))

    def nearest(self, pan: float, tilt: float, n: int = 4, max_deg: float | None = None) -> list[Keyframe]:
        scored = sorted(self.keyframes, key=lambda k: geo.angular_distance((pan, tilt), (k.pan, k.tilt)))
        if max_deg is not None:
            scored = [k for k in scored if geo.angular_distance((pan, tilt), (k.pan, k.tilt)) <= max_deg]
        return scored[:n]

    def target_pixel(self, kf: Keyframe, pan: float, tilt: float) -> tuple[float, float] | None:
        """Pixel of direction (pan, tilt) in keyframe ``kf``'s image (None if behind)."""
        return geo.direction_to_pixel(geo.direction(pan, tilt), (kf.pan, kf.tilt), self.focal_wide_px * kf.zoom,
                                      self.width, self.height)

    def pose_of_pixel(self, kf: Keyframe, u: float, v: float) -> tuple[float, float]:
        return geo.pixel_to_pose(u, v, (kf.pan, kf.tilt), self.focal_wide_px * kf.zoom, self.width, self.height)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


# ------------------------------------------------------------------ poses
def relative_from_homography(H: np.ndarray, pose_i: tuple[float, float], K_i: np.ndarray, K_j: np.ndarray) -> tuple[float, float, float] | None:
    """(dpan, dtilt, roll) of camera j relative to camera i from H (i -> j)."""
    res = geo.pose_from_homography(pose_i, np.asarray(H), K_i, K_j)
    if res is None:
        return None
    (pan_j, tilt_j), roll = res
    return geo.wrap_deg(pan_j - pose_i[0]), tilt_j - pose_i[1], roll


def optimize_poses(m: KeyframeMap, fixed: int = 0, iterations: int = 4) -> dict[str, Any]:
    """Least-squares pan/tilt from relative edge measurements (node ``fixed`` held)."""
    n = len(m.keyframes)
    if n == 0:
        return {"n": 0}
    x = np.array([[k.pan, k.tilt] for k in m.keyframes], dtype=float)
    K = m.K()
    usable = [e for e in m.edges if e.get("success") and e.get("H") is not None]
    for _ in range(iterations):
        rows, rhs = [], []
        for e in usable:
            i, j = e["i"], e["j"]
            rel = relative_from_homography(np.asarray(e["H"]), (x[i, 0], x[i, 1]), K, K)
            if rel is None:
                continue
            e["rel"] = [rel[0], rel[1]]
            # a camera that turns (almost) all the way round matches its first against its last
            # view: the short way there is one full turn less than the pans on the map say
            turns = 360.0 * round((x[j, 0] - x[i, 0] - rel[0]) / 360.0)
            rel = (rel[0] + turns, rel[1])
            for c in range(2):
                row = np.zeros(2 * n)
                row[2 * j + c] = 1.0
                row[2 * i + c] = -1.0
                rows.append(row)
                rhs.append(rel[c])
        for c in range(2):  # gauge: hold one node
            row = np.zeros(2 * n)
            row[2 * fixed + c] = 1.0
            rows.append(row * 100.0)
            rhs.append(x[fixed, c] * 100.0)
        if len(rows) <= 2:
            break
        A = np.vstack(rows)
        b = np.asarray(rhs)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        x = sol.reshape(n, 2)
    residuals = []
    px_per_deg = m.focal_wide_px * math.pi / 180
    for e in usable:
        if "rel" not in e:
            continue
        i, j = e["i"], e["j"]
        r = (x[j] - x[i]) - np.asarray(e["rel"])
        r[0] = geo.wrap_deg(r[0])
        e["residual_deg"] = [float(r[0]), float(r[1])]
        residuals.append(float(np.hypot(*r)))
    before = np.array([[k.pan, k.tilt] for k in m.keyframes])
    for k, (pan, tilt) in zip(m.keyframes, x, strict=True):
        k.pan, k.tilt = float(pan), float(tilt)
    return {
        "n_nodes": n,
        "n_edges": len(usable),
        "edge_residual_deg_median": float(np.median(residuals)) if residuals else None,
        "edge_residual_deg_max": float(np.max(residuals)) if residuals else None,
        "edge_residual_px_median": float(np.median(residuals) * px_per_deg) if residuals else None,
        "edge_residual_px_max": float(np.max(residuals) * px_per_deg) if residuals else None,
        "shift_from_initial_deg_max": float(np.max(np.hypot(*(x - before).T))) if n else 0.0,
    }


# ------------------------------------------------------------ localization
@dataclass
class LocalizationResult:
    success: bool
    pan: float | None = None
    tilt: float | None = None
    zoom: float | None = None
    roll: float | None = None
    keyframe: int | None = None
    inliers: int = 0
    quality: float = 0.0
    candidates: int = 0
    seconds: float = 0.0
    method: str = ""
    reason: str = ""
    # most inliers of any keyframe match, also below ``min_inliers`` (for choosing that minimum)
    max_inliers: int = 0
    alignment: AlignmentResult | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("alignment", None)
        return d


def localize(
    m: KeyframeMap,
    aligner: FeatureAligner,
    image: np.ndarray,
    *,
    prior: tuple[float, float] | None = None,
    radius_deg: float | None = None,
    max_candidates: int = 4,
    exclude: set[int] | None = None,
    current_features: Features | None = None,
    min_inliers: int = 15,
    max_roll_deg: float = 8.0,
    zoom_range: tuple[float, float] = (0.6, 12.0),
    enough_inliers: int | None = None,
) -> LocalizationResult:
    """Pose of ``image`` from the best-matching keyframe.

    With a ``prior`` only keyframes within ``radius_deg`` (default: one FOV) are
    tried (local mode); without, all keyframes are tried (global relocalization).
    ``enough_inliers``: stop at the first keyframe, nearest first, that matches this well.
    """
    t0 = time.perf_counter()
    exclude = exclude or set()
    feats = current_features or aligner.extract(image)
    if prior is not None:
        radius = radius_deg if radius_deg is not None else m.hfov()
        cands = [k for k in m.nearest(prior[0], prior[1], n=max_candidates, max_deg=radius) if k.id not in exclude]
        method = "local"
    else:
        cands = [k for k in m.keyframes if k.id not in exclude]
        method = "global"
    h, w = image.shape[:2]
    best: LocalizationResult | None = None
    rejected = 0
    max_inl = 0
    for kf in cands:
        r = aligner.align_features(m.features(kf), feats)
        if r.success:
            max_inl = max(max_inl, int(r.inliers or 0))
        if not r.success or r.homography is None or (r.inliers or 0) < min_inliers:
            continue
        zoom = kf.zoom * float(r.scale or 1.0)
        if not zoom_range[0] <= zoom <= zoom_range[1]:
            rejected += 1
            continue
        K_kf = geo.intrinsics(m.focal_wide_px * kf.zoom, m.width, m.height)
        K_cur = geo.intrinsics(m.focal_wide_px * zoom, w, h)
        res = geo.pose_from_homography((kf.pan, kf.tilt), np.asarray(r.homography), K_kf, K_cur)
        if res is None or abs(res[1]) > max_roll_deg:
            rejected += 1  # not a plausible camera rotation: wrong match
            continue
        (pan, tilt), roll = res
        cand = LocalizationResult(True, pan, tilt, zoom, roll, kf.id, int(r.inliers or 0), float(r.quality), len(cands),
                                  0.0, method, alignment=r)
        if best is None or (cand.inliers, cand.quality) > (best.inliers, best.quality):
            best = cand
            if enough_inliers is not None and best.inliers >= enough_inliers:
                break
    if best is None:
        return LocalizationResult(False, candidates=len(cands), seconds=time.perf_counter() - t0, method=method,
                                  reason=f"no plausible keyframe match ({rejected} rejected)", max_inliers=max_inl)
    best.seconds = time.perf_counter() - t0
    best.max_inliers = max_inl
    return best


# ---------------------------------------------------------------- mosaic
def render_mosaic(m: KeyframeMap, px_per_deg: float = 4.0, margin_deg: float = 5.0) -> np.ndarray:
    """Equirectangular preview: each keyframe is warped by its pose (no blending)."""
    if not m.keyframes:
        return np.zeros((10, 10, 3), np.uint8)
    hf, vf = m.hfov() / 2, m.vfov() / 2
    pans = [k.pan for k in m.keyframes]
    tilts = [k.tilt for k in m.keyframes]
    p0, p1 = min(pans) - hf - margin_deg, max(pans) + hf + margin_deg
    t0, t1 = min(tilts) - vf - margin_deg, max(tilts) + vf + margin_deg
    W = int((p1 - p0) * px_per_deg)
    H = int((t1 - t0) * px_per_deg)
    canvas = np.zeros((H, W, 3), np.uint8)
    pan_grid = p0 + (np.arange(W) + 0.5) / px_per_deg
    tilt_grid = t1 - (np.arange(H) + 0.5) / px_per_deg
    P, T = np.meshgrid(np.radians(pan_grid), np.radians(tilt_grid))
    # world direction (x right, y down, z forward)
    d = np.stack([np.cos(T) * np.sin(P), -np.sin(T), np.cos(T) * np.cos(P)], axis=-1)
    for kf in sorted(m.keyframes, key=lambda k: -geo.angular_distance((k.pan, k.tilt), (np.mean(pans), np.mean(tilts)))):
        img = m.image(kf)
        R = geo.rotation_world_to_cam(kf.pan, kf.tilt)
        c = d @ R.T
        f = m.focal_wide_px * kf.zoom
        z = c[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = f * c[..., 0] / z + m.width / 2
            v = f * c[..., 1] / z + m.height / 2
        valid = (z > 0) & (u >= 0) & (u < m.width - 1) & (v >= 0) & (v < m.height - 1)
        mapx = np.where(valid, u, -1).astype(np.float32)
        mapy = np.where(valid, v, -1).astype(np.float32)
        warped = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        canvas[valid] = warped[valid]
    # grid lines every 10 deg
    for pan in range(int(math.ceil(p0 / 10) * 10), int(p1) + 1, 10):
        x = int((pan - p0) * px_per_deg)
        cv2.line(canvas, (x, 0), (x, H - 1), (60, 60, 60), 1)
    for tilt in range(int(math.ceil(t0 / 10) * 10), int(t1) + 1, 10):
        y = int((t1 - tilt) * px_per_deg)
        cv2.line(canvas, (0, y), (W - 1, y), (60, 60, 60), 1)
    for kf in m.keyframes:
        x, y = int((kf.pan - p0) * px_per_deg), int((t1 - kf.tilt) * px_per_deg)
        cv2.circle(canvas, (x, y), 4, (0, 200, 255), -1)
        cv2.putText(canvas, str(kf.id), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    return canvas
