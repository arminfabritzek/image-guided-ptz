"""Has the image settled after a move?

A fixed wait after the stop command is not enough for every camera: darkness
(long exposure), heavy stream compression or a slow encoder can keep motion
smear in the frames well after the motor stopped. After a pulse the session
waits the measured minimum (``settle_s`` from the calibration), then reads
snapshots until two consecutive *distinct* frames

* show near-zero shift (phase correlation on the full grey image and on each
  quadrant, so a running zoom shows up too), and
* have the same sharpness (variance of the Laplacian; smear lowers it, so a
  rising sharpness means the image is still clearing up, a falling one that
  refocusing has begun).

Byte-identical frames do not count: a cheap camera may serve the same cached
snapshot twice, which says nothing about the camera.

A camera that does not settle within the cap is reported as *not settled*
(``NotSettled``); the caller does not continue with a smeared frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from image_guided_ptz.frames.base import Frame

SHIFT_MAX_PX = 1.0  # full-resolution pixels between two consecutive frames
SHARPNESS_CHANGE_MAX = 0.15  # relative sharpness change, either way: smear clearing (rise), refocus starting (drop)
SHARPNESS_FLOOR = 5.0  # below this (dark frames: 0.3-1.1; daylight 35-70) the relative change is noise
MIN_STD = 3.0  # grey-level std below this: textureless (sky, plain wall), shift not measurable
MAD_MAX = 3.0  # textureless frames: mean absolute grey difference that still counts as the same image
GRID_COLS, GRID_ROWS = 4, 4  # cells for the stable-majority verdict
CELL_MIN_RESPONSE = 0.3  # a cell's correlation peak below this says nothing about its shift
INLIER_TOL_PX = 1.0  # a cell agrees with a motion hypothesis within this residual
MIN_CELLS = 3  # fewer reliable/agreeing cells: no majority verdict
MAJORITY = 0.5  # share of the reliable cells that must agree on the camera motion
# a zoom step counts at half the corner distance (where the old per-quadrant shift measured it):
# 0.5 % -> 1.15 px (caught); still SV3C pairs at 3x breathe by 0.2-0.3 % (autofocus) -> 0.5-0.7 px
ZOOM_REF_RADIUS = 0.5
FULL_MIN_RESPONSE = 0.1  # whole-image peak below this: its shift is noise (a real-camera run: 25-88 px at 0.01-0.03)
INTERVAL_S = 0.25  # between reads (plus the read time itself)
MAX_EXTRA_S = 6.0  # cap after the minimum wait
# A frame far less sharp than the settled frame before the move may still be smeared:
# two smeared frames early in a blur tail can look alike (simulator, blur tail 0.8 s:
# sharpness 3-4 against 45 settled; without this rule 3 of the 4 test worlds took a
# smeared frame with OpenCV 4, all 4 with OpenCV 5).
# Such a frame counts as settled only after a second still pair in a row; a view that
# is just less textured costs one more read. The session passes the reference only
# after a pan or tilt move: a zoom step changes the sharpness of the view itself.
SMEAR_SUSPECT_RATIO = 0.5

# Calibrated on 174 consecutive frame pairs of the still SV3C (a guard
# recording, wide and 3x): the half-resolution Laplacian variance changed by a
# median 5 % and p90 33 % between frames of a camera that did not move (JPEG
# noise, branches in the wind), and OpenCV's phase correlation on the
# half-resolution image returned a constant 0.5 px (an image against itself:
# (0, 0.5)). Now: phase correlation at full resolution minus its self-bias, and
# the Laplacian variance of the half-resolution image after a 1 px Gaussian
# (p95 rise 8.7 % on still pairs; a sigma-1.5 smear lowers it by 35-90 %).
# A zoom still running scales the image about its centre: the whole-image
# shift stays near 0 (0.39 px for a 0.5 % step), so the shift is also measured
# per quadrant (0.5 % zoom: 1.1-1.3 px, caught 87/87; still pairs with a
# response >= 0.3: 4/174 above 1 px, each costs one more read).


class NotSettled(RuntimeError):
    """The image did not settle within the cap after a move."""


def _grey(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return g.astype(np.float32)


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian of the half-resolution grey image after a 1 px
    Gaussian (fine JPEG noise and leaf flicker barely move it, smear does)."""
    g = _grey(img)
    h = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(cv2.GaussianBlur(h, (0, 0), 1.0), cv2.CV_32F).var())


_BIAS: dict[tuple[int, int], tuple[float, float]] = {}


def _phase_shift(ga: np.ndarray, gb: np.ndarray) -> tuple[float, float, float]:
    shape = (ga.shape[1], ga.shape[0])
    win = cv2.createHanningWindow(shape, cv2.CV_32F)
    if shape not in _BIAS:  # OpenCV returns a small constant offset for some sizes (image vs itself)
        (bx, by), _ = cv2.phaseCorrelate(ga, ga, win)
        _BIAS[shape] = (float(bx), float(by))
    (dx, dy), resp = cv2.phaseCorrelate(ga, gb, win)
    bx, by = _BIAS[shape]
    return float(dx - bx), float(dy - by), float(resp)


def _cells(shape: tuple[int, int]) -> list[tuple[slice, slice, float, float]]:
    """Grid cells (rows, cols, centre x, centre y relative to the image centre)."""
    h, w = shape
    out = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            y0, y1 = r * h // GRID_ROWS, (r + 1) * h // GRID_ROWS
            x0, x1 = c * w // GRID_COLS, (c + 1) * w // GRID_COLS
            out.append((slice(y0, y1), slice(x0, x1), (x0 + x1) / 2 - w / 2, (y0 + y1) / 2 - h / 2))
    return out


def cell_motion(ga: np.ndarray, gb: np.ndarray) -> list[dict[str, Any]]:
    """Phase-correlation shift of every grid cell; ``reliable``: textured and a
    clear correlation peak (a cell of sky, or one whose content changed - a
    near object swinging in the wind, a moving animal - has none and says nothing)."""
    out = []
    for ys, xs, cx, cy in _cells(ga.shape):
        ca, cb = np.ascontiguousarray(ga[ys, xs]), np.ascontiguousarray(gb[ys, xs])
        std = float(min(ca.std(), cb.std()))
        if std < MIN_STD:
            out.append({"cx": cx, "cy": cy, "reliable": False, "std": std})
            continue
        dx, dy, resp = _phase_shift(ca, cb)
        out.append({"cx": cx, "cy": cy, "dx": dx, "dy": dy, "response": resp, "std": std,
                    "reliable": resp >= CELL_MIN_RESPONSE})
    return out


def _fit(cells: list[dict[str, Any]]) -> tuple[np.ndarray, float]:
    """Least squares: displacement = (tx, ty) + k * (cx, cy) (pan/tilt + zoom about the centre)."""
    d = np.array([[c["dx"], c["dy"]] for c in cells])
    p = np.array([[c["cx"], c["cy"]] for c in cells])
    pc = p - p.mean(0)
    den = float((pc * pc).sum())
    k = float(((d - d.mean(0)) * pc).sum() / den) if den > 0 else 0.0
    return d.mean(0) - k * p.mean(0), k


def _residual(c: dict[str, Any], t: np.ndarray, k: float) -> float:
    return float(np.hypot(c["dx"] - t[0] - k * c["cx"], c["dy"] - t[1] - k * c["cy"]))


def dominant_motion(cells: list[dict[str, Any]], tol_px: float = INLIER_TOL_PX) -> dict[str, Any] | None:
    """The camera motion that most reliable cells agree on (exhaustive RANSAC
    over single cells - a pure shift - and cell pairs - shift plus zoom), refit
    on its inliers. A camera move or zoom moves every cell coherently; a
    swinging object moves only its own cells, which end up as outliers."""
    rel = [c for c in cells if c.get("reliable")]
    if len(rel) < MIN_CELLS:
        return None
    d = np.array([[c["dx"], c["dy"]] for c in rel])
    p = np.array([[c["cx"], c["cy"]] for c in rel])
    n = len(rel)
    i, j = np.triu_indices(n, 1)
    dp = p[i] - p[j]
    den = (dp * dp).sum(1)
    ok = den > 0
    i, j, dp, den = i[ok], j[ok], dp[ok], den[ok]
    k_pair = ((d[i] - d[j]) * dp).sum(1) / den
    t_pair = (d[i] + d[j]) / 2 - k_pair[:, None] * (p[i] + p[j]) / 2
    ts = np.vstack([d, t_pair])  # hypotheses: every single cell (pure shift), every pair (shift + zoom)
    ks = np.concatenate([np.zeros(n), k_pair])
    res = np.linalg.norm(d[None] - ts[:, None] - ks[:, None, None] * p[None], axis=2)  # (hyps, cells)
    inl = res <= tol_px
    count = inl.sum(1)
    err = np.where(inl, res, 0.0).sum(1)
    best = int(np.lexsort((err, -count))[0])
    sel = [rel[q] for q in np.flatnonzero(inl[best])]
    t, k = _fit(sel) if len(sel) >= 2 else (d[best % n] if best < n else ts[best], 0.0)
    # the simpler model wins when it explains the same cells: a pure shift needs no zoom term
    # (a free zoom term fitted to the cells at the edge of a swinging object invented 0.7 px)
    t0 = np.array([float(np.mean([c["dx"] for c in sel])), float(np.mean([c["dy"] for c in sel]))])
    if all(_residual(c, t0, 0.0) <= tol_px for c in sel):
        t, k = t0, 0.0
    sel = [c for c in rel if _residual(c, t, k) <= tol_px] or sel
    return {"t": (float(t[0]), float(t[1])), "k": float(k), "inliers": len(sel), "reliable": n,
            "inlier_cells": sel}


def _laplacian(img: np.ndarray) -> np.ndarray:
    g = _grey(img)
    h = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return cv2.Laplacian(cv2.GaussianBlur(h, (0, 0), 1.0), cv2.CV_32F)


def _cell_sharpness_change(a: np.ndarray, b: np.ndarray, cells: list[dict[str, Any]]) -> float:
    """Median relative sharpness change over the cells of the stable majority: a
    refocus or smear changes all of them, an object passing the edge of a few
    cells does not move the median."""
    la, lb = _laplacian(a), _laplacian(b)
    h2, w2 = la.shape
    hw, hh = w2 / (2 * GRID_COLS), h2 / (2 * GRID_ROWS)
    changes = []
    for c in cells:
        x0, y0 = (c["cx"] + 2 * w2 / 2) / 2, (c["cy"] + 2 * h2 / 2) / 2
        ys = slice(max(0, int(round(y0 - hh))), int(round(y0 + hh)))
        xs = slice(max(0, int(round(x0 - hw))), int(round(x0 + hw)))
        va, vb = float(la[ys, xs].var()), float(lb[ys, xs].var())
        changes.append((vb - va) / max(va, SHARPNESS_FLOOR))
    return float(np.median(changes))


def compare(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Shared motion verdict for the settle check, the stationarity check at the
    start of a session and the external-motion guard: decided on the *stable
    majority* of the image (``dominant_motion``), not on its largest-moving part."""
    ga, gb = _grey(a), _grey(b)
    identical = bool(a.shape == b.shape and np.array_equal(a, b))
    textured = bool(min(float(ga.std()), float(gb.std())) >= MIN_STD)
    dom = dominant_motion(cell_motion(ga, gb)) if ga.shape == gb.shape else None
    out: dict[str, Any] = {
        "identical": identical,
        "textured": textured,
        "mad": float(np.abs(ga - gb).mean()),
    }
    if dom is not None:
        h, w = ga.shape
        r_ref = ZOOM_REF_RADIUS * float(np.hypot(w / 2, h / 2))
        # motion of the stable majority: its shift plus what its zoom does halfway to the corner
        out["shift_px"] = float(np.hypot(*dom["t"])) + abs(dom["k"]) * r_ref
        out["zoom_px"] = abs(dom["k"]) * r_ref
        out["cells_reliable"], out["cells_agree"] = dom["reliable"], dom["inliers"]
        out["majority"] = dom["inliers"] >= max(MIN_CELLS, MAJORITY * dom["reliable"])
        cells = dom["inlier_cells"] if out["majority"] else None
    else:
        # too few cells with a clear peak (dark, sky, the frame filled by something moving):
        # the whole image decides, but only on a clear correlation peak
        dx, dy, resp = _phase_shift(ga, gb) if ga.shape == gb.shape else (0.0, 0.0, 0.0)
        full = float(np.hypot(dx, dy))
        out["shift_full_px"], out["response"] = full, resp
        out["shift_px"] = full if resp >= FULL_MIN_RESPONSE else None
        out["cells_reliable"], out["cells_agree"] = 0, 0
        out["majority"] = None
        cells = None
    sa, sb = sharpness(a), sharpness(b)
    out["sharpness"] = [sa, sb]
    # signed (> 0 = getting sharper), relative to at least the floor: dark frames rely on the shift
    out["sharpness_change"] = _cell_sharpness_change(a, b, cells) if cells else (sb - sa) / max(sa, SHARPNESS_FLOOR)
    return out


def verdict(c: dict[str, Any], *, shift_max_px: float = SHIFT_MAX_PX,
            sharpness_change_max: float = SHARPNESS_CHANGE_MAX) -> str:
    """"still", "moving" or "undecided" (no reliable measurement: never counts as still)."""
    if c["identical"]:
        return "undecided"  # a cached snapshot says nothing about the camera
    if not c["textured"]:  # nothing to measure a shift on: same image is all we can ask for
        return "still" if c["mad"] <= MAD_MAX else "undecided"
    if c.get("majority") is False:
        return "undecided"  # cells disagree and no majority holds still: something large moves
    if c.get("shift_px") is None:
        return "undecided"
    if c["shift_px"] > shift_max_px:
        return "moving"
    return "still" if abs(c["sharpness_change"]) <= sharpness_change_max else "moving"


def is_settled(c: dict[str, Any], *, shift_max_px: float = SHIFT_MAX_PX,
               sharpness_change_max: float = SHARPNESS_CHANGE_MAX) -> bool:
    return verdict(c, shift_max_px=shift_max_px, sharpness_change_max=sharpness_change_max) == "still"


@dataclass
class SettleResult:
    frame: Frame
    settled: bool
    seconds: float  # from the start of the wait (end of the pulse) to the accepted frame
    reads: int
    identical_reads: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    prev_frame: Frame | None = None  # the frame before ``frame`` (diagnostics)

    def summary(self) -> dict[str, Any]:
        last = self.history[-1] if self.history else {}
        return {"settled": self.settled, "seconds": round(self.seconds, 3), "reads": self.reads,
                "identical_reads": self.identical_reads, "last_shift_px": last.get("shift_px"),
                "last_sharpness_change": last.get("sharpness_change")}


def wait_settled(read: Any, sleep: Any, now: Any, *, min_s: float, max_extra_s: float = MAX_EXTRA_S,
                 interval_s: float = INTERVAL_S, shift_max_px: float = SHIFT_MAX_PX,
                 sharpness_change_max: float = SHARPNESS_CHANGE_MAX,
                 ref_sharpness: float | None = None) -> SettleResult:
    """``read()`` returns a Frame, ``sleep(s)`` waits, ``now()`` is the clock.
    ``ref_sharpness``: sharpness of the settled frame before the move (see
    ``SMEAR_SUSPECT_RATIO``)."""
    t0 = now()
    sleep(min_s)
    prev = read()
    before = None
    reads, identical = 1, 0
    confirmed = 0  # still pairs in a row
    history: list[dict[str, Any]] = []
    deadline = t0 + min_s + max_extra_s
    while True:
        if now() >= deadline:
            return SettleResult(prev, False, now() - t0, reads, identical, history, before)
        sleep(interval_s)
        cur = read()
        reads += 1
        c = compare(prev.image, cur.image)
        c["t"] = now() - t0
        history.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k != "sharpness"})
        if c["identical"]:
            identical += 1
            continue  # a cached snapshot: wait for a new capture
        if is_settled(c, shift_max_px=shift_max_px, sharpness_change_max=sharpness_change_max):
            confirmed += 1
            suspect = bool(ref_sharpness and c["sharpness"][1] < SMEAR_SUSPECT_RATIO * ref_sharpness)
            if not suspect or confirmed >= 2:
                return SettleResult(cur, True, now() - t0, reads, identical, history, prev)
            history[-1]["smear_suspect"] = True
        else:
            confirmed = 0
        before, prev = prev, cur


def aggregate(journals: list[Any]) -> dict[str, Any]:
    """Settle times per axis from session journals (``settle`` events)."""
    import json
    import statistics

    rows: list[dict[str, Any]] = []
    for path in journals:
        for line in path.read_text(encoding="utf-8").splitlines():
            if '"event": "settle"' not in line:
                continue
            e = json.loads(line)
            lp = e.get("last_pulse") or {}
            axis = "+".join(a for a in ("pan", "tilt", "zoom") if lp.get(a)) or "none"
            rows.append({"axis": axis, "seconds": e.get("seconds"), "min_s": e.get("min_s"), "reads": e.get("reads"),
                         "settled": e.get("settled"), "identical_reads": e.get("identical_reads", 0),
                         "session": path.parent.name})

    def stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
        sec = sorted(r["seconds"] for r in rs if r["seconds"] is not None)
        extra = sorted(r["seconds"] - (r["min_s"] or 0) for r in rs if r["seconds"] is not None)
        return {"n": len(rs), "not_settled": sum(1 for r in rs if not r["settled"]),
                "seconds_median": statistics.median(sec) if sec else None,
                "seconds_p90": sec[min(len(sec) - 1, int(0.9 * len(sec)))] if sec else None,
                "seconds_max": sec[-1] if sec else None,
                "beyond_minimum_median": statistics.median(extra) if extra else None,
                "beyond_minimum_max": extra[-1] if extra else None,
                "reads_median": statistics.median(r["reads"] for r in rs) if rs else None,
                "identical_reads": sum(r["identical_reads"] for r in rs)}

    by_axis: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_axis.setdefault(r["axis"], []).append(r)
    return {"all": stats(rows), "by_axis": {k: stats(v) for k, v in sorted(by_axis.items())},
            "sessions": sorted({r["session"] for r in rows})}
