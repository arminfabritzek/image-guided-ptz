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
from image_guided_ptz import limits
from image_guided_ptz.vision.align import AlignmentResult, FeatureAligner, Features, ratio_matches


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
    # further views learned by itself (image_guided_ptz.learning.MapLearning); None: only the setup's
    learned: Any = field(default=None, repr=False, compare=False)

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


# --------------------------------------------------------- breaks in the map
# A pair of views that match well, while the map holds them this far apart from what the
# match says. With a lens as calibrated it was at most 0.6 deg in sound maps; across the tear of a real
# map 11 to 17. A lens that bends the picture does it as well, and the wider it is the more: with a bend
# of 0.1 about 5 deg in a view of 45 deg, 8 and more in one of 70 (docs/decisions.md).
BREAK_DEG = 5.0
JUDGED_MIN_INLIERS = 25  # as MIN_EDGE_INLIERS of the extension
JUDGED_NONROT_DEG = 0.6  # a match that no turn of the camera explains better than this says nothing
AGREES_DEG = 3.0  # as EDGE_CONSISTENCY_DEG of the extension
# One explanation of the breaks is named only if it leaves this share of the other's error at most, and
# if both together do not leave this share of its own. Real map: 0.34 for the lens, and both together
# nothing more. Else nothing is named: a wrong name costs a wrong remedy.
CAUSE_SHARE = 0.6
LENS_OFF_MIN = 0.1  # a focal length less than this off its calibration is not what tears a map
# As little of the elevation says nothing: the smallest error that tore a simulated map was 2 deg (view of
# 70 deg). A bent picture alone looks like up to 0.9 deg of it with a bend of 0.2 at 70 deg, but like 1.5 with
# 0.3, and like 3.8 at 90 deg with 0.2. This limit does not stop those, CAUSE_SHARE did in every such map
ELEVATION_OFF_MIN_DEG = 1.5
_POINTS = 6
_FIT_NOISE = 1.0  # so little is left where one explanation is perfect that a share of it says nothing
_FULL_PULL_PX = 5.0  # a pair further off pulls with less than its full error


@dataclass
class _Pairs:
    """The good matches between views: the same points in both pictures, where they overlap."""

    edges: list[dict[str, Any]]
    i: np.ndarray
    j: np.ndarray
    here: np.ndarray  # pairs x points x 2
    there: np.ndarray


def _judged_pairs(m: KeyframeMap) -> tuple[_Pairs | None, int]:
    """The good matches of the map, those left out as contradicting it included, and how many good
    matches cannot be judged, because no turn of the camera explains them."""
    size, edges, points, left_out = (m.width, m.height), [], [], 0
    for e in m.edges:
        if e.get("H") is None or int(e.get("inliers") or 0) < JUDGED_MIN_INLIERS:
            continue
        both = geo.overlap_points(np.asarray(e["H"]), size, size)
        if both is None:
            continue
        a, b = (geo.rays(p, m.focal_wide_px, size) for p in both)
        turn = geo.nearest_rotation(b.T @ a)
        if np.degrees(np.linalg.norm(a @ turn.T - b, axis=1)).mean() > JUDGED_NONROT_DEG:
            left_out += 1
            continue
        pick = np.linspace(0, len(a) - 1, _POINTS).astype(int)
        edges.append(e)
        points.append((both[0][pick], both[1][pick]))
    if not edges:
        return None, left_out
    return _Pairs(edges, np.array([e["i"] for e in edges]), np.array([e["j"] for e in edges]),
                  np.array([p[0] for p in points]), np.array([p[1] for p in points])), left_out


def _turns(poses: np.ndarray) -> np.ndarray:
    return np.array([geo.rotation_world_to_cam(p, t) for p, t in poses])


def _apart(m: KeyframeMap, pairs: _Pairs, poses: np.ndarray, scale: float = 1.0, bend: float = 0.0) -> np.ndarray:
    """For every pair and point: how far apart ``poses`` hold what both views show, in radians (x, y, z)."""
    turn, size, focal = _turns(poses), (m.width, m.height), m.focal_wide_px * scale
    return np.asarray(geo.rays(pairs.here, focal, size, bend) @ turn[pairs.i]
                      - geo.rays(pairs.there, focal, size, bend) @ turn[pairs.j])


def _off_deg(apart: np.ndarray) -> np.ndarray:
    return np.asarray(np.degrees(np.linalg.norm(apart, axis=2)).mean(axis=1))


def find_breaks(m: KeyframeMap) -> list[dict[str, Any]]:
    """Pairs of views that match well although the map holds them far apart."""
    pairs, _ = _judged_pairs(m)
    if pairs is None:
        return []
    off = _off_deg(_apart(m, pairs, np.array([[k.pan, k.tilt] for k in m.keyframes])))
    return [{"views": [e["i"], e["j"]], "inliers": int(e["inliers"]), "off_deg": round(float(d), 1)}
            for e, d in zip(pairs.edges, off, strict=True) if limits.over("map.break", d, BREAK_DEG, strict=True)]


@dataclass
class _Fit:
    cost: float  # in pixels: an angle would make every wider lens look better
    poses: np.ndarray
    scale: float
    bend: float
    off_deg: np.ndarray


def _calibrated_tilt(m: KeyframeMap, fixed: int) -> float:
    """The elevation of the start view as calibrated: the motor had just been sent back there when
    view ``fixed`` was taken. Where the map holds the view has a part of the error in it already."""
    k = m.keyframes[fixed]
    return float(k.tilt if k.dr_tilt is None else k.dr_tilt)


def _fit(m: KeyframeMap, pairs: _Pairs, fixed: int, *, lens: bool, elevation: bool, iterations: int = 60) -> _Fit:
    """The poses that fit all pairs best. Free are the width of the lens (``lens``), the elevation of
    view ``fixed`` (``elevation``), or both; what is not free stays as calibrated. How much the lens
    bends the picture is always free, so that this alone favours neither."""
    n = len(m.keyframes)
    x = np.r_[np.array([[k.pan, k.tilt] for k in m.keyframes]).ravel(), 1.0, 0.0]
    x[2 * fixed + 1] = _calibrated_tilt(m, fixed)
    held = [2 * fixed] + ([] if elevation else [2 * fixed + 1]) + ([] if lens else [2 * n])
    free = np.setdiff1d(np.arange(2 * n + 2), held)
    rows, step, damp = np.arange(len(pairs.i)), 1e-4, 1e-3

    def off(v: np.ndarray, d_pose: int | None = None) -> np.ndarray:
        poses = v[:-2].reshape(n, 2).copy()
        if d_pose is not None:
            poses[:, d_pose] += step
        return _apart(m, pairs, poses, v[-2], v[-1]) * m.focal_wide_px * v[-2]

    def cost(r: np.ndarray) -> tuple[float, np.ndarray]:
        root = np.sqrt(1.0 + (np.linalg.norm(r, axis=2).mean(axis=1) / _FULL_PULL_PX) ** 2)
        return float((root - 1.0).sum()), 1.0 / root

    r = off(x)
    now, weight = cost(r)
    size = (m.width, m.height)
    for _ in range(iterations):
        turn = _turns(x[:-2].reshape(n, 2))
        a, b = (geo.rays(p, m.focal_wide_px * x[-2], size, x[-1]) * m.focal_wide_px * x[-2] for p in (pairs.here, pairs.there))
        jac = np.zeros((*r.shape, 6))  # pan and tilt of view i, of view j, width, bend
        for c in range(2):
            moved = x[:-2].reshape(n, 2).copy()
            moved[:, c] += step
            slope = (_turns(moved) - turn) / step
            jac[..., c], jac[..., 2 + c] = a @ slope[pairs.i], -(b @ slope[pairs.j])
        for c in (4, 5):
            v = x.copy()
            v[2 * n + c - 4] += step
            jac[..., c] = (off(v) - r) / step
        flat, res = jac.reshape(len(rows), -1, 6), r.reshape(len(rows), -1)
        at = np.column_stack([2 * pairs.i, 2 * pairs.i + 1, 2 * pairs.j, 2 * pairs.j + 1,
                              np.full_like(rows, 2 * n), np.full_like(rows, 2 * n + 1)])
        normal, rhs = np.zeros((len(x), len(x))), np.zeros(len(x))
        np.add.at(normal, (at[:, :, None], at[:, None, :]), np.einsum("e,epa,epb->eab", weight, flat, flat))
        np.add.at(rhs, at, -np.einsum("e,epa,ep->ea", weight, flat, res))
        normal, rhs = normal[np.ix_(free, free)], rhs[free]
        better = False
        while damp < 1e6 and not better:
            v = x.copy()
            v[free] += np.linalg.solve(normal + damp * np.diag(np.diag(normal) + 1e-9), rhs)
            if 0.3 < v[-2] < 3.0 and -0.5 < v[-1] < 1.0:  # no lens lies outside
                tried = off(v)
                then, w = cost(tried)
                better = then < now
            damp *= 0.2 if better else 5.0
        if not better:
            break
        gain, x, r, now, weight = now - then, v, tried, then, w
        if gain < 1e-5 * now:
            break
    poses = x[:-2].reshape(n, 2)
    return _Fit(now, poses, float(x[-2]), float(x[-1]), _off_deg(_apart(m, pairs, poses, x[-2], x[-1])))


def judge_breaks(m: KeyframeMap, fixed: int = 0) -> dict[str, Any]:
    """Look for breaks in a finished map, and for what explains them. **The map is never changed.**

    ``cause`` is "lens" (it shows more or less than calibrated), "elevation" (of the start view) or
    None: not clear, or both. ``not_judged`` (of how many) is there when most of the good matches say
    nothing: then no break does not mean a sound map. The cause is an estimate from the matches, not a
    measurement: with a wrong width the pictures turn against each other much as they do with a wrong
    elevation, so a map solved anew with the wrong one of the two fits its own matches and is up to
    30 deg off (docs/decisions.md)."""
    breaks = find_breaks(m)
    out: dict[str, Any] = {"breaks": breaks, "cause": None}
    pairs, left_out = _judged_pairs(m)
    judged = 0 if pairs is None else len(pairs.edges)
    if left_out > judged:
        out["not_judged"] = [left_out, left_out + judged]
    if not breaks or pairs is None:
        return out
    lens = _fit(m, pairs, fixed, lens=True, elevation=False)
    elevation = _fit(m, pairs, fixed, lens=False, elevation=True)
    both = _fit(m, pairs, fixed, lens=True, elevation=True)
    out["hfov_deg"] = round(geo.hfov_deg(m.focal_wide_px, m.width), 1)
    out["lens"] = {"hfov_deg": round(geo.hfov_deg(m.focal_wide_px * lens.scale, m.width), 1), "bend": round(lens.bend, 2),
                   "cost": round(lens.cost, 1)}
    out["elevation"] = {"off_deg": round(float(elevation.poses[fixed, 1] - _calibrated_tilt(m, fixed)), 1),
                        "cost": round(elevation.cost, 1)}
    out["both_cost"] = round(both.cost, 1)
    was = np.array([b["views"] for b in breaks]).tolist()
    torn = np.array([[e["i"], e["j"]] in was for e in pairs.edges])

    def explains(this: _Fit, other: _Fit) -> bool:
        return bool(limits.under("map.cause", this.cost, CAUSE_SHARE * other.cost)
                    and both.cost >= CAUSE_SHARE * this.cost - _FIT_NOISE
                    and (this.off_deg[torn] <= AGREES_DEG).sum() * 2 > torn.sum())

    if explains(lens, elevation) and abs(lens.scale - 1.0) >= LENS_OFF_MIN:
        out["cause"] = "lens"
    elif explains(elevation, lens) and abs(out["elevation"]["off_deg"]) >= ELEVATION_OFF_MIN_DEG:
        out["cause"] = "elevation"
    return out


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
    view: str | None = None  # id of the learned view that matched; None: a keyframe of the setup
    alignment: AlignmentResult | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("alignment", None)
        if self.view is None:
            d.pop("view")
        return d


@dataclass
class PoseMatch:
    """Pose of a picture from its match with one view of known pose."""

    pan: float
    tilt: float
    zoom: float
    roll: float
    inliers: int
    quality: float
    alignment: AlignmentResult = field(repr=False)


def _pose_of(m: KeyframeMap, r: AlignmentResult, pose: tuple[float, float], view_zoom: float, size: tuple[int, int],
             max_roll_deg: float, zoom_range: tuple[float, float]) -> PoseMatch | None:
    """None: not a plausible camera rotation, a wrong match."""
    zoom = view_zoom * float(r.scale or 1.0)
    if not zoom_range[0] <= zoom <= zoom_range[1]:
        return None
    K_view = geo.intrinsics(m.focal_wide_px * view_zoom, m.width, m.height)
    K_cur = geo.intrinsics(m.focal_wide_px * zoom, *size)
    res = geo.pose_from_homography(pose, np.asarray(r.homography), K_view, K_cur)
    if res is None or abs(res[1]) > max_roll_deg:
        return None
    (pan, tilt), roll = res
    return PoseMatch(pan, tilt, zoom, roll, int(r.inliers or 0), float(r.quality), r)


def match_pose(m: KeyframeMap, aligner: FeatureAligner, view: Features, pose: tuple[float, float], zoom: float,
               current: Features, min_inliers: int, *, max_roll_deg: float = 8.0,
               zoom_range: tuple[float, float] = (0.6, 12.0)) -> PoseMatch | None:
    """Pose of ``current`` from one view taken at ``pose``, or None."""
    r = aligner.align_features(view, current)
    if not r.success or r.homography is None or (r.inliers or 0) < min_inliers:
        return None
    return _pose_of(m, r, pose, zoom, (current.width, current.height), max_roll_deg, zoom_range)


# a setup view that matches this well needs no learned one beside it (as NEAR_STRONG_INLIERS)
LEARNED_NOT_NEEDED = 100


# A search of the whole map compares the picture with every view, and on a small computer
# nearly all of that time goes into comparing points. A sample of the picture's points finds
# the few views that can match well; only if one of them does is the rest left out.
PRESELECT_POINTS = 250  # a tenth of a full picture, so the sample costs a tenth of the search
# recorded map of 83 views, 96 pictures with a strong match: the best view was always among
# the first 4 (docs/decisions.md)
PRESELECT_VIEWS = 6
# as goto.NEAR_STRONG_INLIERS: in the pictures recorded so far no wrong position had as many (no
# proof for other places, so two frames still have to agree); below it every view is asked
PRESELECT_ENOUGH = 100


def likely_first(m: KeyframeMap, aligner: FeatureAligner, feats: Features, cands: list[Keyframe]) -> list[Keyframe]:
    """All of ``cands``, those a sample of the picture's points fits best first. The order
    stays as it is where a sample would save nothing or cannot be compared this way."""
    if len(cands) <= 2 * PRESELECT_VIEWS or feats.method != "sift" or feats.descriptors is None:
        return cands
    # the detector returns the points by position: every n-th is spread over the picture
    sample = feats.descriptors[:: max(1, len(feats) // PRESELECT_POINTS)].astype(np.float32, copy=False)
    votes: dict[int, int] = {}
    for kf in cands:
        view = m.features(kf)
        usable = view.method == "sift" and view.descriptors is not None and len(view) >= 2
        votes[kf.id] = len(ratio_matches(sample, view.descriptors, aligner.ratio_threshold)) if usable else 0
    return sorted(cands, key=lambda k: -votes[k.id])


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
    slack_deg: float | None = None,
) -> LocalizationResult:
    """Pose of ``image`` from the best-matching keyframe.

    With a ``prior`` only keyframes within ``radius_deg`` (default: one FOV) are
    tried (local mode); without, the whole map is searched (global relocalization): the
    likely keyframes first, and all others unless one of those matches strongly.
    ``enough_inliers``: stop at the first keyframe, nearest first, that matches this well.
    ``slack_deg``: a learned view (see :mod:`image_guided_ptz.learning`) may answer this far
    from ``prior`` at most; the setup's views are not bound by it.
    """
    t0 = time.perf_counter()
    exclude = exclude or set()
    feats = current_features or aligner.extract(image)
    if prior is not None:
        radius = radius_deg if radius_deg is not None else m.hfov()
        cands = [k for k in m.nearest(prior[0], prior[1], n=max_candidates, max_deg=radius) if k.id not in exclude]
        method = "local"
    else:
        cands = likely_first(m, aligner, feats, [k for k in m.keyframes if k.id not in exclude])
        method = "global"
    h, w = image.shape[:2]
    best: LocalizationResult | None = None
    rejected = 0
    max_inl = 0
    for tried, kf in enumerate(cands):
        if prior is None and tried == PRESELECT_VIEWS and best is not None \
                and limits.count("localize.first_views", best.inliers, PRESELECT_ENOUGH):
            break
        r = aligner.align_features(m.features(kf), feats)
        if r.success:
            max_inl = max(max_inl, int(r.inliers or 0))
        if not r.success or r.homography is None or (r.inliers or 0) < min_inliers:
            continue
        p = _pose_of(m, r, (kf.pan, kf.tilt), kf.zoom, (w, h), max_roll_deg, zoom_range)
        if p is None:
            rejected += 1
            continue
        if best is None or (p.inliers, p.quality) > (best.inliers, best.quality):
            best = LocalizationResult(True, p.pan, p.tilt, p.zoom, p.roll, kf.id, p.inliers, p.quality, len(cands),
                                      0.0, method, alignment=r)
            if enough_inliers is not None and best.inliers >= enough_inliers:
                break
    if m.learned is not None and (
            best is None or not limits.count("localize.without_learned", best.inliers, LEARNED_NOT_NEEDED)):
        # the setup's own views come first and decide alone while they match well: learned
        # ones then cost no time and cannot change the answer
        got = m.learned.best_match(aligner, feats, prior, radius if prior is not None else None, slack_deg, min_inliers)
        if got is not None:
            e, p = got
            max_inl = max(max_inl, p.inliers)
            if best is None or m.learned.agree((best.pan, best.tilt), best.inliers, p):
                best = LocalizationResult(True, p.pan, p.tilt, p.zoom, p.roll, e.keyframe, p.inliers, p.quality,
                                          len(cands), 0.0, method, view=e.id, alignment=p.alignment)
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
