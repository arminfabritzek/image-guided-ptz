"""`image-guided-ptz setup`: one command from an unknown camera to a calibrated camera,
a map, a home view and a PASS/FAIL self-check, without a human or an LLM.

Stages (in this order; each one is a full safety session of its own):

1. ``bringup``      frames, one pulse per axis/direction, speed/Timeout/GetStatus probes
2. ``calibrate``    motion model, backlash, focal length (quick); no zoom-in at the start view
3. ``range``        mechanical limits by visual odometry (hints for the map)
4. ``map``          a small seed row at the start view, then frontier growth over the range
5. ``home``         choose the home view by rule (``select_home``), drive there, tilt to the stop
6. ``zoom``         zoom rates and range at a calibration spot chosen by rule (``zoom_spots``):
                    near the horizon (distant), still, textured, away from home - where a
                    hanging object may swing (real camera)
7. ``localization`` offline leave-one-out relocalization on the new map
8. ``selfcheck``    fixed goto targets at the wide stop + relocalization from a random pose
9. ``return_home``  ``restore`` to the new home view; the camera rests there

Calibration runs before range because the range sweep needs a motion model.

Resumable: ``<data_dir>/setup_state.json`` records every stage; a rerun skips
finished stages and continues (the map stage continues its own grid). The
state is written atomically after every stage. ``--max-seconds`` pauses before
a stage that would not fit (exit code 3), so the same command can also run in
supervised chunks.

Everything the run writes goes to ``data_dir`` (images, map, calibration);
``reports/setup/<data_dir name>/`` gets JSON and ``setup_report.md`` only.
Setup never reads ``data/map*``, ``data/calibration.yaml`` or ``data/home.json``.
"""

from __future__ import annotations

import copy

import json
import math
import os
import random
import shlex
import shutil
import statistics
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from image_guided_ptz import __version__
from image_guided_ptz import geometry as geo
from image_guided_ptz import limits
from image_guided_ptz.config import DATA_DIR, REPORTS_DIR, SOURCE_ROOT, is_source_checkout
from image_guided_ptz.control import return_tolerance_px, within_return_tolerance
from image_guided_ptz.drivers.base import Capabilities
from image_guided_ptz.focus import FocusHold
from image_guided_ptz.mapping import KeyframeMap, judge_breaks, localize
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.safety import describe_exception
from image_guided_ptz.session import Session
from image_guided_ptz.stages.common import Rig, save_image, utc_now, write_json

STATE_VERSION = 1
STAGES = ["bringup", "calibrate", "range", "map", "home", "zoom", "localization", "selfcheck", "return_home"]
# camera time of the zoom stage, for pausing between levels (setup --max-seconds): one
# level, the return to the home view after a pause or at the end, and goto + probe +
# zoom range at a spot. Per level from the SV3C's per-pulse times in a check run
# (incl. settling and image match: short 2.9 s, take-up 3.1-3.4, check 2.9, 800 ms
# 3.7): per axis and direction round 0 (take-up, check, 2 short, long) ~15.7 s and
# two more rounds (take-up, check, long) ~9.9 s each, so ~71 s per axis, ~7 s
# re-centring, ~13 s zoom positioning: ~170 s (one long pulse: ~70 s). Not yet timed
# on the camera with the new sequence.
ZOOM_LEVEL_ESTIMATE_S = 180
ZOOM_RESERVE_S = 120
ZOOM_START_ESTIMATE_S = 150
# rough camera time per stage on the SV3C (s): used only to pause before a stage that would not fit
# measured on the SV3C in a real setup run: bring-up 58 s, calibrate 486 s, range 398 s, map ~12 s per cell
STAGE_ESTIMATE_S = {"bringup": 90, "calibrate": 500, "range": 420, "map": 150, "home": 150, "zoom": ZOOM_START_ESTIMATE_S + ZOOM_LEVEL_ESTIMATE_S + ZOOM_RESERVE_S, "localization": 240,
                    "selfcheck": 360, "return_home": 150}
MAP_CHUNK_RESERVE_S = 200  # a map chunk overran its budget by ~100 s and then needs ~60 s to return to its start view
ZOOM_LEFT_OUT = "left out on request (--skip-zoom)"
EXTRA_NOT_FINISHED = "not finished"  # an extra zoom row that was begun
RETRY_STAGES = {"bringup", "calibrate", "range", "map", "home", "zoom", "return_home"}  # one automatic retry each

# --- PASS/FAIL rule (frozen before the real-camera runs) ---
LOC_MIN_SUCCESS = 0.90  # leave-one-out global relocalization success on the new map
LOC_SAMPLE = 30  # keyframes tested (seeded sample); all 116 of a real setup map took > 10 min
GOTO_MAX_ERROR_FOV = 0.02  # a self-check target counts when the visual end error is <= 2 % of the image width
GOTO_MAX_FAILURES = 1  # of the fixed targets at most one may miss
RELOC_MIN_INLIERS = 25
HOME_MAX_PX = 8.0  # final return to the home view: floor; the tolerance grows to one smallest step (max 25 px)

# --- home rule ---
NONROT_LIMIT = 0.2  # non-rotational part of neighbour homographies at which a view scores zero
# start view usable as home (the user pointed the camera at what they want to watch):
START_MIN_INLIERS = 50  # median inliers with the neighbours (real setup: home view 252)
# Raw inliers depend on how far the neighbour keyframes overlap the view, so the check
# reads them per full overlap (inliers / overlap, neighbours overlapping >= 15 %) and
# compares with the same density over the whole map. Simulator: start views 0.67-0.81
# of the map, a start view half covered by a flat grey sector 0.46-0.52; real camera
# maps: home views 0.89 and 0.98, cables in front of a white wall 0.07-0.36.
START_MIN_DENSITY_RATIO = 0.6
DENSITY_MIN_OVERLAP = 0.15
# The start view is judged by the neighbours that overlap it most. Farther ones match weakly
# if at all, and only the matched ones are counted: a view that three distant views happened
# to match as well was refused (real camera: 286 instead of 613, limit 325).
START_NEIGHBOURS = 3
# The near-wall check takes more of them: something that moves in front of the start view bends
# the match with single neighbours (simulator: 3 % of them), and two of three were bent by chance
START_WALL_NEIGHBOURS = 5
START_MAX_NONROT = 0.10  # near wall (real setup: a near wall 0.115; home view 0.076, distant views 0.03-0.05)
START_MAX_OFFSET_FOV = 0.5  # the top-row keyframe used for the check lies within half an image of the start pan
END_STOP_MARGIN_FOV = 0.5  # candidates at least half an image width away from a pan end stop

# --- zoom calibration spot (real camera: zoomed in at the home view a near object swinging
# in the wind filled the frame, nothing settled; a hanging object can sit at home) ---
# the zoomed part of the spot (its central quarter) lies outside the home image from
# 0.5 + 0.125 = 0.625 image widths on; 0.75 leaves a margin
ZOOM_SPOT_MIN_HOME_FOV = 0.75
# with fewer than two spots a view a little nearer to home serves too, looked at from this far
# away: at most 0.15 image widths beside the view, so most of what was judged stays in the picture
ZOOM_SPOT_MOVED_HOME_FOV = 0.80
ZOOM_SPOT_MAX_MOVE_FOV = 0.15
# image centre at most this far below the horizon: distant structure preferred. The map tilt
# is horizon-referenced (calibrate's tilt_offset). A real setup picked the floor below the camera at
# -43.6 deg - a flat surface rotates like a distant view and passes the non-rotation check.
ZOOM_SPOT_MAX_BELOW_HORIZON_DEG = 10.0
ZOOM_CENTRE_FRAC = 0.25  # the central part of the wide view that stays in view up to ~4x
ZOOM_CENTRE_MIN_FEATURES = 40  # corner features there for a full spot score
ZOOM_SPOT_TRIES = 3  # spots where a zoom level failed before the stage fails
ZOOM_SPOT_VISITS = 6  # spots driven to (steady or not) before the stage fails
# the zoom speed measurement runs at least this far below the highest known tilt (range
# limit, highest keyframe, home): a check run measured at a keyframe 0.1 deg
# from the upper stop; tilt goes down and back up per level (~3 deg) and crept up to
# 0.7 deg per level into the stop (800 ms up 0.56/0.73 deg vs 1.09 down at 2.35x/3.77x)
ZOOM_TILT_STOP_MARGIN_DEG = 3.0
ZOOM_PROBE_PAIRS = 4  # live check of the image centre before zooming in
# steadiness of the centre crop between still frames (phase correlation). Real spots
# measured on a real camera: steady ones 0.94-0.99 and 0.02-0.06 px (8 runs, 5 spots);
# one real setup's keyframe 0.43 and 0.30 px - accepted with the earlier 0.3 / 0.6 px, and
# at 3.8x four take-ups did not match (no pan row). A near object swinging in the wind: 3-4 px.
ZOOM_PROBE_MAX_SHIFT_PX = 0.15
ZOOM_PROBE_MIN_RESPONSE = 0.8


@dataclass
class SetupConfig:
    data_dir: Path
    report_dir: Path | None = None
    sim: bool = False
    max_seconds: float | None = None
    home_override: int | None = None
    seed: int = 1
    tilt_span_deg: float = 40.0
    overlap: float = 0.6
    selfcheck_targets: int = 5
    calibrate_quick: bool = True
    # home guard: the setup takes its start direction as the home view, so
    # it must start there. Reference: the data dir's own views/home.jpg, else this
    # home.json's "home" view (the CLI passes data/home.json); new_home skips the check
    home_reference: Path | None = None
    new_home: bool = False
    # run the zoom stage again (after "zoom table incomplete", or to re-measure); the
    # other stages stay as they are
    redo_zoom: bool = False
    # leave the zoom measurement out: the map and wide places are ready about half an hour
    # earlier, zoomed places stay blocked until ``redo_zoom``
    skip_zoom: bool = False
    argv: list[str] = field(default_factory=list)

    def reports(self) -> Path:
        return self.report_dir or (REPORTS_DIR / ("sim_setup" if self.sim else "setup") / self.data_dir.name)


HOME_GUARD_MAX_SHIFT = 0.10  # of the image width/height
HOME_GUARD_MAX_LN_SCALE = 0.10
HOME_GUARD_MESSAGE = ("The camera is not at its home view. Drive it home first "
                      "(web page or `image-guided-ptz places --data-dir <folder> home`). "
                      "To make the current view the new home view: `--new-home`.")


def home_reference_image(data_dir: Path, home_file: Path | None) -> tuple[Path | None, str | None]:
    """The image the setup's start view is compared with: the setup's own home view
    (a resumed setup), else the ``home`` view of ``home_file``."""
    own = data_dir / "views" / "home.jpg"
    if own.exists():
        return own, "this setup's own home view"
    if home_file is not None and home_file.exists():
        try:
            view = (json.loads(home_file.read_text()).get("views") or {}).get("home") or {}
        except (OSError, ValueError):
            return None, None
        ref = view.get("reference")
        if ref and (home_file.parent / ref).exists():
            return home_file.parent / ref, f"home view of {home_file}"
    return None, None


def check_start_at_home(rig: Rig, ref_path: Path, aligner: Any | None = None) -> dict[str, Any]:
    """Compare the current camera image with the home reference, without moving."""
    from image_guided_ptz.vision.align import FeatureAligner

    ref = cv2.imread(str(ref_path))
    cur = rig.frames.read().image
    if ref is None:
        return {"ok": False, "reason": f"reference image not readable: {ref_path}"}
    if ref.shape[:2] != cur.shape[:2]:
        ref = cv2.resize(ref, (cur.shape[1], cur.shape[0]))
    r = (aligner or FeatureAligner()).align(ref, cur)
    h, w = cur.shape[:2]
    out: dict[str, Any] = {"reference": str(ref_path), "match": bool(r.success), "inliers": r.inliers}
    if not r.success:
        return {**out, "ok": False, "reason": "no image match with the home view"}
    out.update(dx=r.pixel_dx, dy=r.pixel_dy, scale=r.scale)
    ok = (abs(r.pixel_dx) <= HOME_GUARD_MAX_SHIFT * w and abs(r.pixel_dy) <= HOME_GUARD_MAX_SHIFT * h
          and abs(math.log(r.scale or 1.0)) <= HOME_GUARD_MAX_LN_SCALE)
    out["ok"] = ok
    if not ok:
        out["reason"] = (f"offset {r.pixel_dx:+.0f}/{r.pixel_dy:+.0f} px, scale {r.scale:.2f} "
                         f"(allowed: {HOME_GUARD_MAX_SHIFT:.0%} of the image, scale ±10 %)")
    return out


class Paused(Exception):
    """Not enough of the time budget left for the next stage (rerun to continue)."""


class NeedsUser(Exception):
    """A decision only the camera's owner can make (no automatic retry)."""


# ------------------------------------------------------------------ state
def _git_commit() -> dict[str, Any]:
    if not is_source_checkout(SOURCE_ROOT):  # installed: git would report whatever repository surrounds it
        return {"commit": f"v{__version__}", "dirty": False}
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=SOURCE_ROOT, capture_output=True, text=True,
                              timeout=5).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=SOURCE_ROOT,
                                    capture_output=True, text=True, timeout=5).stdout.strip())
        if head:
            return {"commit": head, "dirty": dirty}
    except Exception:  # noqa: BLE001 - no git: the version has to do
        pass
    return {"commit": f"v{__version__}", "dirty": None}


def load_state(data_dir: Path) -> dict[str, Any]:
    p = data_dir / "setup_state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"version": STATE_VERSION, "created_utc": utc_now(), "stages": {}, "invocations": []}


def save_state(data_dir: Path, state: dict[str, Any]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = data_dir / "setup_state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, data_dir / "setup_state.json")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def check_data_dir(data_dir: Path) -> None:
    """Refuse the shared data directory and foreign non-empty directories."""
    d = data_dir.resolve()
    if d == DATA_DIR.resolve() or d in {(DATA_DIR / x).resolve() for x in ("map", "map_full", "sessions")}:
        raise SystemExit(f"setup needs its own data directory, not {data_dir}")
    if d.exists() and any(d.iterdir()) and not (d / "setup_state.json").exists():
        raise SystemExit(f"{data_dir} is not empty and holds no setup_state.json: refusing to write into it")


# ------------------------------------------------------------- capabilities
def verified_capabilities(declared: Capabilities, bringup_summary: dict[str, Any],
                          position_probe: dict[str, Any] | None = None) -> dict[str, Any]:
    """Trust a capability only when the driver declares it *and* bring-up saw it
    work. The SV3C declares AbsoluteMove and accepts a speed value; neither works."""
    ratio = bringup_summary.get("speed_ratio_fast_over_slow")
    speed_ok = bool(declared.variable_speed and ratio is not None and ratio >= 1.5)
    pos_ok = bool(declared.position_feedback and position_probe and position_probe.get("changes_with_motion"))
    return {
        "declared": {"variable_speed": declared.variable_speed, "position_feedback": declared.position_feedback,
                     "absolute_move": declared.absolute_move},
        "variable_speed": speed_ok,
        "position_feedback": pos_ok,
        "absolute_move": bool(declared.absolute_move and pos_ok),
        "evidence": {"speed_ratio_fast_over_slow": ratio, "position_probe": position_probe},
    }


def plan_stages(caps: dict[str, Any]) -> list[dict[str, Any]]:
    """The stage list for the verified capabilities.

    Without feedback (SV3C) every stage runs in its pulse/vision variant. With
    position feedback the stages that only exist to work around its absence get
    their feedback variant: the pulse-model calibration shrinks to the optics
    (focal length, tilt offset) and the range reads positions instead of chaining
    images. Those variants are seams for a future driver (e.g. a Dahua with
    AbsoluteMove); they are not built yet: the stages fall back to the
    pulse/vision path and the report says so."""
    plan = []
    for name in STAGES:
        entry = {"name": name, "variant": "vision"}
        if name == "calibrate":
            entry["variant"] = "optics_only" if caps.get("position_feedback") else "pulse_model"
        if name == "range" and caps.get("position_feedback"):
            entry["variant"] = "position_readout"
        if name in ("map", "selfcheck", "home") and caps.get("absolute_move"):
            entry["moves"] = "absolute"
        if caps.get("variable_speed"):
            entry["fine_speed"] = "slow"
        plan.append(entry)
    return plan


# ------------------------------------------------------------------ home rule
def _nonrot(h: Any, k: np.ndarray, ki: np.ndarray) -> float:
    """How far K^-1 H K is from a rotation: 0 for a pure rotation (distant scene);
    a near wall seen from a camera whose optical centre sits off the axis adds a
    translation term and makes it grow."""
    mtx = ki @ np.asarray(h, dtype=float) @ k
    det = np.linalg.det(mtx)
    if not np.isfinite(det) or abs(det) < 1e-9:
        return float("inf")
    mtx = mtx / np.cbrt(det)
    return float(np.linalg.norm(mtx.T @ mtx - np.eye(3)))


def _overlap(m: KeyframeMap, i: int, j: int) -> float:
    """Share of the image two keyframes have in common, from their poses (0..1)."""
    a, b = m.keyframes[i], m.keyframes[j]
    return (max(0.0, 1.0 - abs(geo.wrap_deg(a.pan - b.pan)) / m.hfov())
            * max(0.0, 1.0 - abs(a.tilt - b.tilt) / m.vfov()))


def _edge_density(m: KeyframeMap, e: dict[str, Any]) -> float | None:
    """Inliers of an edge per full overlap; None when the images overlap too little."""
    f = _overlap(m, e["i"], e["j"])
    return float(e.get("inliers") or 0) / f if f >= DENSITY_MIN_OVERLAP else None


def map_density(m: KeyframeMap) -> float | None:
    """Median inliers per full overlap over all matched neighbour pairs of the map."""
    d = [x for e in m.edges if e.get("success") and (x := _edge_density(m, e)) is not None]
    return statistics.median(d) if d else None


def keyframe_metrics(m: KeyframeMap) -> dict[int, dict[str, Any]]:
    f = m.focal_wide_px
    k = np.array([[f, 0, m.width / 2], [0, f, m.height / 2], [0, 0, 1.0]])
    ki = np.linalg.inv(k)
    per: dict[int, dict[str, list[Any]]] = {kf.id: {"inliers": [], "nonrot": [], "density": [], "near": []}
                                              for kf in m.keyframes}
    for e in m.edges:
        if not e.get("success") or e.get("H") is None:
            continue
        nr = _nonrot(e["H"], k, ki)
        dens = _edge_density(m, e)
        overlap = _overlap(m, e["i"], e["j"])
        for a in (e["i"], e["j"]):
            if a in per:
                per[a]["inliers"].append(float(e.get("inliers") or 0))
                per[a]["nonrot"].append(nr)
                per[a]["near"].append((overlap, dens, nr))
                if dens is not None:
                    per[a]["density"].append(dens)
    out: dict[int, dict[str, Any]] = {}
    for kid, d in per.items():
        near = sorted(d["near"], key=lambda x: -x[0])
        near_dens = [x[1] for x in near[:START_NEIGHBOURS] if x[1] is not None]
        out[kid] = {
            "edges": len(d["inliers"]),
            "inliers_median": statistics.median(d["inliers"]) if d["inliers"] else 0.0,
            "nonrot_median": statistics.median(d["nonrot"]) if d["nonrot"] else float("inf"),
            "density_median": statistics.median(d["density"]) if d["density"] else None,
            "near_density": statistics.median(near_dens) if near_dens else None,
            "near_nonrot": statistics.median(x[2] for x in near[:START_WALL_NEIGHBOURS]) if near else float("inf"),
        }
    return out


def score_views(m: KeyframeMap, *, pan_limits: tuple[float, float] | None = None,
                top_row_only: bool = False) -> list[dict[str, Any]]:
    """Visual quality of each keyframe as a relocalization anchor:
    median feature inliers with the neighbours (texture that survives a change
    of view) x max(0, 1 - median non-rotational homography error / 0.2)
    (parallax: near walls and railings score low). Keyframes within half an
    image of a measured pan end stop score zero. ``top_row_only``: per pan
    column (0.4 image widths) only the highest keyframe."""
    metrics = keyframe_metrics(m)
    hf = m.hfov()
    kfs = list(m.keyframes)
    if top_row_only:
        cols: dict[int, Any] = {}
        for kf in kfs:
            c = round(kf.pan / (0.4 * hf))
            if c not in cols or kf.tilt > cols[c].tilt:
                cols[c] = kf
        kfs = list(cols.values())
    out = []
    for kf in sorted(kfs, key=lambda k: (k.pan, k.tilt)):
        mt = metrics.get(kf.id, {"edges": 0, "inliers_median": 0.0, "nonrot_median": float("inf")})
        near_stop = bool(pan_limits and (kf.pan < pan_limits[0] + END_STOP_MARGIN_FOV * hf
                                         or kf.pan > pan_limits[1] - END_STOP_MARGIN_FOV * hf))
        score = 0.0 if (near_stop or mt.get("edges", 0) < 2) else \
            mt["inliers_median"] * max(0.0, 1.0 - mt["nonrot_median"] / NONROT_LIMIT)
        out.append({"id": kf.id, "pan": kf.pan, "tilt": kf.tilt, "near_end_stop": near_stop, **mt, "score": score})
    return out


def select_anchors(m: KeyframeMap, *, pan_limits: tuple[float, float] | None = None, n: int = 3,
                   avoid: list[tuple[float, float]] | None = None) -> list[dict[str, Any]]:
    """Relocalization anchors: the best-scoring keyframes, each at least one
    image width away from the others and from ``avoid`` (the home view). A
    distant, richly textured view (seen on a real camera) is a good
    anchor, not a good home."""
    hf = m.hfov()
    taken = list(avoid or [])
    out: list[dict[str, Any]] = []
    for c in sorted(score_views(m, pan_limits=pan_limits), key=lambda c: -c["score"]):
        if c["score"] <= 0 or len(out) >= n:
            break
        if any(geo.angular_distance((c["pan"], c["tilt"]), p) < hf for p in taken):
            continue
        if c.get("nonrot_median", float("inf")) > START_MAX_NONROT:
            continue  # a near wall matches well but its poses are skewed by parallax (real setup: +40)
        out.append(c)
        taken.append((c["pan"], c["tilt"]))
    return out


def check_home_view(m: KeyframeMap, pose: tuple[float, float]) -> dict[str, Any]:
    """Is the view at ``pose`` usable as home? Judged on the nearest top-row
    keyframe and the neighbours that overlap it most: enough stable features, not a near
    wall."""
    hf = m.hfov()
    cands = score_views(m, top_row_only=True)
    if not cands:
        return {"keyframe": None, "problems": ["empty map"]}
    c = min(cands, key=lambda c: abs(geo.wrap_deg(c["pan"] - pose[0])))
    offset = abs(geo.wrap_deg(c["pan"] - pose[0]))
    problems = []
    if offset > START_MAX_OFFSET_FOV * hf:
        problems.append(f"no top-row keyframe within half an image of pan {pose[0]:.1f} ({offset:.1f} deg away)")
    dens = c.get("near_density", c.get("density_median"))
    nonrot = c.get("near_nonrot", c.get("nonrot_median", float("inf")))
    ref = map_density(m) if dens is not None else None
    if not limits.count("setup.start_neighbours", c.get("edges", 0), 2):
        problems.append(f"too few stable features ({c.get('edges', 0)} matched neighbours)")
    elif dens is None or ref is None:
        # no neighbour overlaps enough to read a density: the raw count decides
        if c.get("inliers_median", 0) < START_MIN_INLIERS:
            problems.append(f"too few stable features ({c.get('inliers_median', 0):.0f} median inliers)")
    elif (limits.under("setup.start_inliers", dens, START_MIN_INLIERS, strict=True)
          or limits.under("setup.start_density", dens, START_MIN_DENSITY_RATIO * ref, strict=True)):
        problems.append(f"fewer matching details than usual on this map ({dens:.0f} inliers per full overlap, "
                        f"the map's median is {ref:.0f})")
    if limits.over("setup.start_near_wall", nonrot, START_MAX_NONROT, strict=True):
        problems.append(f"near objects shift against the background (non-rotational error {nonrot:.3f}, "
                        f"limit {START_MAX_NONROT:.2f})")
    return {"keyframe": c["id"], "keyframe_pose": [c["pan"], c["tilt"]], "offset_deg": offset,
            "inliers_median": c.get("inliers_median"), "nonrot_median": nonrot,
            "density_median": dens, "map_density": ref, "problems": problems}


def select_home(m: KeyframeMap, *, start_pose: tuple[float, float] | None = None,
                override: int | None = None) -> dict[str, Any]:
    """The home view is the user's choice, never computed (industry practice:
    Frigate return_preset, Hanwha, Milestone, Synology, TP-Link). Setup takes
    the start direction - where the camera looked when the setup began, i.e.
    where the user pointed it - at the widest zoom,
    tilted up to the stop. ``--home <keyframe>`` or ``image-guided-ptz set-home``
    choose explicitly. The visual check only rejects an unusable start view; it
    never picks another one (on a real camera the visual rule picked a distant,
    richly textured view 102 deg from the home view)."""
    if override is not None:
        kf = next((k for k in m.keyframes if k.id == override), None)
        if kf is None:
            raise SystemExit(f"--home {override}: no such keyframe")
        return {"rule": "override (--home)", "chosen": override, "pose": [kf.pan, kf.tilt], "usable": True,
                "check": check_home_view(m, (kf.pan, kf.tilt))}
    if start_pose is None:
        raise ValueError("select_home needs the start pose or an override")
    chk = check_home_view(m, start_pose)
    pose = [start_pose[0], chk["keyframe_pose"][1] if chk.get("keyframe_pose") else start_pose[1]]
    return {"rule": "start direction", "chosen": chk["keyframe"], "pose": pose, "start_pose": list(start_pose),
            "usable": not chk["problems"], "check": chk}


def selfcheck_targets(m: KeyframeMap, home_pose: tuple[float, float], n: int = 5) -> list[dict[str, Any]]:
    """Fixed targets by rule: well-connected, low-parallax keyframes nearest to
    fixed offsets from home (in image widths/heights)."""
    metrics = keyframe_metrics(m)
    hf, vf = m.hfov(), m.vfov()
    offsets = [(-1.0, -0.6), (1.0, -0.6), (0.0, -1.3), (-2.0, -0.2), (2.0, -1.0), (-1.5, -1.5), (1.5, -0.2)]
    good = [kf for kf in m.keyframes
            if metrics[kf.id]["edges"] >= 3 and metrics[kf.id]["nonrot_median"] <= 0.12]
    if len(good) < n:
        good = [kf for kf in m.keyframes if metrics[kf.id]["edges"] >= 2]
    used: set[int] = set()
    out = []
    for dp, dt in offsets:
        want = (home_pose[0] + dp * hf, home_pose[1] + dt * vf)
        pool = [kf for kf in good if kf.id not in used and geo.angular_distance((kf.pan, kf.tilt), home_pose) > 0.3 * hf]
        if not pool:
            break
        kf = min(pool, key=lambda k: geo.angular_distance((k.pan, k.tilt), want))
        used.add(kf.id)
        out.append({"keyframe": kf.id, "pose": [kf.pan, kf.tilt], "offset_fov": [dp, dt]})
        if len(out) >= n:
            break
    return out


def _centre(img: np.ndarray, frac: float = ZOOM_CENTRE_FRAC) -> np.ndarray:
    h, w = img.shape[:2]
    cw, ch = max(16, int(w * frac)), max(16, int(h * frac))
    return np.ascontiguousarray(img[(h - ch) // 2:(h + ch) // 2, (w - cw) // 2:(w + cw) // 2])


def centre_features(img: np.ndarray) -> int:
    """Corner features in the central part of the view (all that a zoom keeps)."""
    g = _centre(img)
    g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g
    return len(cv2.ORB_create(nfeatures=500, edgeThreshold=8, patchSize=15).detect(g, None))


def _moved_from_home(m: KeyframeMap, c: dict[str, Any], home_pose: tuple[float, float],
                     pan_limits: tuple[float, float] | None) -> dict[str, Any] | None:
    """The view ``c``, too near to home for a zoom spot, from a direction further away; None if
    that is too far beside it, at a pan end stop, or outside the map."""
    hf = m.hfov()
    d_pan, d_tilt = geo.wrap_deg(c["pan"] - home_pose[0]), c["tilt"] - home_pose[1]
    away = geo.angular_distance((c["pan"], c["tilt"]), home_pose)
    if away < (ZOOM_SPOT_MOVED_HOME_FOV - ZOOM_SPOT_MAX_MOVE_FOV) * hf:
        return None
    share = ZOOM_SPOT_MOVED_HOME_FOV * hf / away
    tilts = [k.tilt for k in m.keyframes]
    pan, tilt = c["pan"] + (share - 1.0) * d_pan, min(max(tilts), max(min(tilts), home_pose[1] + share * d_tilt))
    if pan_limits and not pan_limits[0] + END_STOP_MARGIN_FOV * hf <= pan <= pan_limits[1] - END_STOP_MARGIN_FOV * hf:
        return None
    if not limits.over("setup.zoom_spot_home", geo.angular_distance((pan, tilt), home_pose), ZOOM_SPOT_MIN_HOME_FOV * hf):
        return None  # the edge of the map took the distance away again
    return {**c, "pan": pan, "tilt": tilt, "moved_from": [c["pan"], c["tilt"]]}


def zoom_spots(m: KeyframeMap, *, home_pose: tuple[float, float], pan_limits: tuple[float, float] | None = None,
               n: int = 6) -> list[dict[str, Any]]:
    """Calibration spots for the zoom measurement, best first. Views near the horizon
    (centre at most ``ZOOM_SPOT_MAX_BELOW_HORIZON_DEG`` below it: distant structure) come
    first; views further down (floor, near walls) only as a fallback. Within each group:
    richly textured views that match the map like a pure rotation (the anchor score:
    inliers x low non-rotational error - this does NOT measure distance: a camera rotating
    about its own centre sees no parallax on the floor below it either; a real setup picked
    the floor below the camera) whose image centre -
    all that stays in view at the tele end - is textured too; at least one image
    width from the home view (a hanging object may swing there) and half an
    image from a pan end stop; the spots at least one image apart. With fewer than two such
    views, views a little nearer to home are looked at from further away (last in the order)."""
    hf = m.hfov()
    good = [c for c in score_views(m, pan_limits=pan_limits)
            if c["score"] > 0 and c.get("nonrot_median", float("inf")) <= START_MAX_NONROT]
    far = [limits.over("setup.zoom_spot_home", geo.angular_distance((c["pan"], c["tilt"]), home_pose),
                       ZOOM_SPOT_MIN_HOME_FOV * hf) for c in good]
    picked: list[dict[str, Any]] = []
    _pick_spots(m, [c for c, ok in zip(good, far) if ok], picked, n)
    if len(picked) < 2:
        moved = [_moved_from_home(m, c, home_pose, pan_limits) for c, ok in zip(good, far) if not ok]
        _pick_spots(m, [c for c in moved if c is not None], picked, n)
    return picked


def _pick_spots(m: KeyframeMap, cands: list[dict[str, Any]], picked: list[dict[str, Any]], n: int) -> None:
    """The best of ``cands``, one image apart from each other and from those already in ``picked``."""
    hf = m.hfov()
    for c in cands:
        c["near_horizon"] = c["tilt"] >= -ZOOM_SPOT_MAX_BELOW_HORIZON_DEG
    cands.sort(key=lambda c: (not c["near_horizon"], -c["score"]))
    out: list[dict[str, Any]] = []
    for c in cands[:4 * n]:
        kf = next(k for k in m.keyframes if k.id == c["id"])
        cf = centre_features(m.image(kf))
        out.append({**c, "centre_features": cf,
                    "spot_score": c["score"] * min(1.0, cf / ZOOM_CENTRE_MIN_FEATURES)})
    out.sort(key=lambda c: (not c["near_horizon"], -c["spot_score"]))
    for c in out:
        if c["spot_score"] <= 0 or len(picked) >= n:
            continue
        if any(limits.under("setup.zoom_spots_apart", geo.angular_distance((c["pan"], c["tilt"]), (p["pan"], p["tilt"])),
                            hf, strict=True) for p in picked):
            continue
        picked.append(c)


def tilt_top(m: KeyframeMap, bounds: dict[str, Any], home_pose: tuple[float, ...]) -> float:
    """Highest tilt known to be reachable, in map coordinates: the range's upper limit,
    the highest keyframe or the home view, whichever is highest (on a real setup run the
    range put the stop at +1.40, a keyframe at +1.51 and home at +1.66: the frames differ)."""
    vals = [k.tilt for k in m.keyframes] + [home_pose[1]]
    vals += [float(t) for t in (bounds.get("tilt") or []) if t is not None]
    return max(vals)


def tilt_bottom(range_summary: dict[str, Any]) -> float | None:
    """The lower tilt stop the range stage ran into (None if it ended elsewhere)."""
    td = (range_summary or {}).get("tilt_down") or {}
    return float(td["limit_deg"]) if td.get("end") == "stop" and td.get("limit_deg") is not None else None


def zoom_margin_after_a_stop(model: MotionModel) -> float:
    """How far from the stops a level is repeated that ended in one: the usual margin and one slack for every round
    of the measurement. An estimate of how far the rounds creep, not a bound: a take-up pulse is planned for 1.5
    times the slack plus 0.2 deg and lasts at least 300 ms, and can go past the slack by as much (3.2 deg per round
    with a slack of 3 in the simulator). After a pan stop the tilt distance grows as well, without use or harm."""
    from image_guided_ptz.stages.zoomcheck import ZOOM_LONG_REPEATS

    slack = max(abs(model.backlash_deg("tilt+")), abs(model.backlash_deg("tilt-")))
    return ZOOM_TILT_STOP_MARGIN_DEG + ZOOM_LONG_REPEATS * slack


def zoom_measure_pose(spot: dict[str, Any], top: float | None, bottom: float | None = None,
                      margin: float = ZOOM_TILT_STOP_MARGIN_DEG) -> tuple[float, float]:
    """Where the zoom speed is measured for ``spot``: its pan, its tilt but at least
    ``margin`` below ``top`` and above ``bottom`` (the lower stop:
    a simulated setup's only spot sat 3.3 deg above it and the first take-up down ran
    into it), in the middle if there is no room for that. The usual margin keeps a spot in its
    near-horizon tier: it lowers a top-row spot by a few degrees, inside the 10 deg tier."""
    tilt = float(spot["tilt"])
    if top is not None:
        tilt = min(tilt, top - margin)
    if bottom is not None:
        tilt = max(tilt, bottom + margin)
        if top is not None and top - bottom < 2 * margin:
            tilt = (top + bottom) / 2
    return float(spot["pan"]), tilt


def zoom_tilt_first(tilt: float, top: float | None, bottom: float | None) -> int:
    """First tilt direction of the speed measurement: away from the nearer stop (down,
    as before, unless the lower stop is nearer)."""
    if bottom is None or top is None:
        return -1
    return 1 if tilt - bottom < top - tilt else -1


def ran_into_stop(error: str | None, tilt: float, top: float | None, bottom: float | None) -> bool:
    """Whether a zoom level probably failed because the measurement ran into an end stop:
    it says so, or tilt failed at a spot within two margins of a tilt stop (pulses that end
    in the stop halfway do not look like one, but fit no line: "speed not positive")."""
    if not error:
        return False
    near = any(t is not None and abs(tilt - t) <= 2 * ZOOM_TILT_STOP_MARGIN_DEG for t in (top, bottom))
    return ": end stop" in error or (near and "tilt: " in error)


def centre_probe(s: Session, pairs: int = ZOOM_PROBE_PAIRS) -> dict[str, Any]:
    """Watch the image centre for a few frames before zooming in: textured and
    still (no hanging object or branch swinging through what the zoom will fill)."""
    from image_guided_ptz import settle

    prev = s.settled_or_new()
    shifts, resps = [], []
    for _ in range(pairs):
        s.clock.sleep(0.3)
        cur = s.read()
        ga = settle._grey(_centre(prev.image))
        gb = settle._grey(_centre(cur.image))
        dx, dy, resp = settle._phase_shift(ga, gb)
        shifts.append(float(np.hypot(dx, dy)))
        resps.append(float(resp))
        prev = cur
    feats = centre_features(prev.image)
    ok = (limits.under("setup.zoom_probe_shift", max(shifts), ZOOM_PROBE_MAX_SHIFT_PX)
          and limits.over("setup.zoom_probe_response", min(resps), ZOOM_PROBE_MIN_RESPONSE)
          and feats >= ZOOM_CENTRE_MIN_FEATURES // 2)
    return {"ok": ok, "max_shift_px": max(shifts), "min_response": min(resps), "centre_features": feats}


# ------------------------------------------------------------------ stages
class SetupRunner:
    def __init__(self, rig: Rig, cfg: SetupConfig) -> None:
        self.rig = rig
        self.cfg = cfg
        self.data = cfg.data_dir
        self.rep = cfg.reports()
        self.work = self.data / "stage_reports"  # stage outputs incl. images stay in data/
        self.state = load_state(self.data)
        self.now = rig.clock.now  # real camera: wall time; simulator: virtual time (realistic budgets in tests)
        self.t0 = self.now()
        self.ran_this_invocation: list[str] = []

    # helpers
    def model(self) -> MotionModel:
        return MotionModel.load(self.data / "calibration.yaml")

    def map(self) -> KeyframeMap:
        return KeyframeMap.load(self.data / "map")

    def remaining(self) -> float | None:
        if self.cfg.max_seconds is None:
            return None
        return self.cfg.max_seconds - (self.now() - self.t0)

    def _copy_json(self, src: Path, name: str) -> None:
        dst = self.rep / name
        dst.mkdir(parents=True, exist_ok=True)
        for p in src.rglob("*.json"):
            shutil.copy(p, dst / p.name)

    # 1
    def stage_bringup(self) -> dict[str, Any]:
        from image_guided_ptz.stages.bringup import not_moving, run_bringup

        out = self.work / "bringup"
        rep = run_bringup(self.rig, out=out, sim=self.cfg.sim)
        self._copy_json(out, "bringup")
        s = rep.get("summary") or {}
        dead = not_moving(s)
        if dead:
            raise RuntimeError(f"bring-up: {dead} ({ {a: s.get(a) for a in ('pan', 'tilt')} })")
        probe = None
        caps = self.rig.driver.capabilities
        if caps.position_feedback:
            probe = self._position_probe()
        if s.get("return_home_ok") is False:
            # its zoom pulses end just off the wide stop (simulator: 1.02-1.06x), and no zoom
            # pulse is small enough for calibrate to come back to such a start view; the
            # stop itself is reached exactly
            from image_guided_ptz.control import zoom_to_stop

            with Session(self.rig.driver, self.rig.frames, name="setup-bringup-wide", clock=self.rig.clock,
                         return_home=False) as session:
                zoom_to_stop(session, -1)
        self._check_return("bringup", s)
        vc = verified_capabilities(caps, s, probe)
        self.state["capabilities"] = vc
        self.state["plan"] = plan_stages(vc)
        return {"pan": s.get("pan"), "tilt": s.get("tilt"), "zoom": s.get("zoom"),
                "speed_ratio_fast_over_slow": s.get("speed_ratio_fast_over_slow"),
                "timeout_honoured": s.get("timeout_honoured"), "capabilities": vc}

    def _position_probe(self) -> dict[str, Any]:
        d = self.rig.driver
        try:
            before = d.get_position()
            d.pulse(pan=1, duration_ms=300)
            self.rig.clock.sleep(1.0)
            mid = d.get_position()
            d.pulse(pan=-1, duration_ms=300)
            self.rig.clock.sleep(1.0)
            after = d.get_position()
        except Exception as exc:  # noqa: BLE001
            return {"changes_with_motion": False, "error": describe_exception(exc)}
        moved = abs(mid[0] - before[0]) > 0.2
        return {"changes_with_motion": bool(moved), "before": before, "mid": mid, "after": after}

    def _variant(self, name: str) -> str:
        for e in self.state.get("plan") or []:
            if e["name"] == name:
                return e.get("variant", "vision")
        return "vision"

    def _fallback_if_unbuilt(self, stage: str, variant: str) -> None:
        """The feedback variants are planned but not built: run the pulse/vision
        path (it works on any camera) and say so in the report."""
        if self._variant(stage) == variant:
            self.state.setdefault("notes", []).append(
                f"{stage}: the camera has verified position feedback, but the variant '{variant}' is not built "
                "yet; the pulse and image method was used")

    def _check_return(self, stage: str, summary: dict[str, Any] | None, *, critical: bool = False) -> None:
        """A stage session that did not get back to its start view.

        Critical (the stage fails; its retry measures again from where the
        camera rests): calibrate - the tilt frame is absolute through
        ``tilt_offset_deg`` measured from its start view, so a miss would shift
        the elevation of range and map; range - its limits are relative to its
        start view, while the map seed starts wherever the camera rests.
        A note otherwise: bring-up (its start frame is localized visually for
        the home), map seed and chunks (later stages localize in the map)."""
        if (summary or {}).get("return_home_ok") is not False:
            return
        if critical:
            raise RuntimeError(f"{stage}: camera did not return to its start view; "
                               "range and map would not share the measured frame")
        self.state.setdefault("return_misses", []).append(stage)
        self.state.setdefault("notes", []).append(
            f"{stage}: did not get back to the start view; the following stages find their position on the map")

    # 2
    def stage_calibrate(self) -> dict[str, Any]:
        from image_guided_ptz.stages.calibrate import run_calibration

        self._fallback_if_unbuilt("calibrate", "optics_only")
        out = self.work / "calibration"
        rep = run_calibration(self.rig, quick=self.cfg.calibrate_quick, out=out, sim=self.cfg.sim,
                              save_to=self.data / "calibration.yaml", zoom_table=False)
        self._copy_json(out, "calibration")
        if not (self.data / "calibration.yaml").exists():
            raise RuntimeError(f"calibration wrote no model: {rep.get('error')}")
        self._check_return("calibrate", rep.get("summary"), critical=True)
        mdl = self.model()
        return {"focal_wide_px": mdl.focal_wide_px, "tilt_offset_deg": mdl.tilt_offset_deg,
                "summary": rep.get("summary")}

    # 3
    def stage_range(self) -> dict[str, Any]:
        from image_guided_ptz.stages.range import run_range

        self._fallback_if_unbuilt("range", "position_readout")
        out = self.work / "range"
        rem = self.remaining()
        rep = run_range(self.rig, self.model(), m=None, axes="both", sim=self.cfg.sim,
                        max_seconds=None if rem is None else max(60.0, rem - 60.0), out=out)
        self._copy_json(out, "range")
        s = rep.get("summary") or {}
        if rep.get("error"):
            raise RuntimeError(f"range: {rep['error']}")
        self._check_return("range", s, critical=True)
        return s

    def _map_bounds(self, mdl: MotionModel) -> dict[str, Any]:
        rs = (self.state["stages"].get("range") or {}).get("summary") or {}

        def lim(key: str) -> float | None:
            v = rs.get(key) or {}
            return v.get("limit_deg") if isinstance(v, dict) else None

        endless = rs.get("pan_endless") is True
        pmin, pmax = lim("pan_minus"), lim("pan_plus")
        if endless:
            pmin, pmax = -180.0, 180.0
        pmin = -180.0 if pmin is None else pmin
        pmax = 180.0 if pmax is None else pmax
        top = lim("tilt_up")
        top = (mdl.tilt_offset_deg + 5.0) if top is None else top
        bottom = lim("tilt_down")
        t_to = top - self.cfg.tilt_span_deg
        if bottom is not None:
            t_to = max(t_to, bottom)
        return {"pan": [pmin, pmax], "tilt": [top, t_to], "pan_endless": endless}

    # 4
    def stage_map(self) -> dict[str, Any]:
        from image_guided_ptz.stages.map_extend import run_map_extend
        from image_guided_ptz.stages.mapping import run_mapping

        mdl = self.model()
        map_dir = self.data / "map"
        hf = math.degrees(2 * math.atan(mdl.width / 2 / mdl.focal_wide_px))
        st = self.state["stages"].setdefault("map", {})
        if not (map_dir / "map.json").exists():
            out = self.work / "map_seed"
            rep = run_mapping(self.rig, model=mdl, sim=self.cfg.sim, out=out, map_dir=map_dir,
                              pan_half_span_deg=(1 - self.cfg.overlap) * hf, tilt_span_deg=0.0,
                              overlap=self.cfg.overlap)
            self._copy_json(out, "map_seed")
            if not (map_dir / "map.json").exists():
                raise RuntimeError(f"seed map not written: {rep.get('error')}")
            self._check_return("map seed", rep.get("summary"))
        bounds = self._map_bounds(mdl)
        st["bounds"] = bounds
        save_state(self.data, self.state)
        chunks = []
        while True:
            rem = self.remaining()
            if rem is not None and rem < STAGE_ESTIMATE_S["map"] and (chunks or self.ran_this_invocation):
                raise Paused("map: time budget used up (the grid continues on the next run)")
            out = self.work / f"map_extend_{len(chunks) + len(st.get('chunks', []))}"
            rep = run_map_extend(self.rig, mdl, map_dir=map_dir, source_map=None,
                                 pan_range=tuple(bounds["pan"]), tilt_range=tuple(bounds["tilt"]),
                                 overlap=self.cfg.overlap, sim=self.cfg.sim,
                                 max_seconds=None if rem is None else max(90.0, rem - MAP_CHUNK_RESERVE_S), out=out)
            self._copy_json(out, out.name)
            s = rep.get("summary") or {}
            chunks.append({k: s.get(k) for k in ("added", "skipped", "cells_remaining", "stopped", "keyframes_after",
                                                 "pose_graph_residual_deg_max", "error", "seconds")})
            st.setdefault("chunks", []).append(chunks[-1])
            save_state(self.data, self.state)
            if s.get("error"):
                raise RuntimeError(f"map extension: {s['error']}")
            self._check_return(f"map chunk {len(st['chunks'])}", s)
            if s.get("stopped") in (None, "frontier exhausted"):
                break
            if not s.get("added"):
                if s.get("stopped") == "max_seconds":
                    raise Paused("map: no time left for another cell (the grid continues on the next run)")
                break  # stuck: no reachable cell left
        breaks = self._report_breaks()
        m = self.map()
        pans = [k.pan for k in m.keyframes]
        tilts = [k.tilt for k in m.keyframes]
        return {"keyframes": len(m.keyframes), "pan_span": [min(pans), max(pans)], "tilt_span": [min(tilts), max(tilts)],
                "bounds": bounds, "chunks": len(st.get("chunks", [])), "last_stop": chunks[-1]["stopped"] if chunks else None,
                "breaks": breaks}

    def _report_breaks(self) -> dict[str, Any]:
        """The finished map: is it broken anywhere? The user is told where, how far, and what the likely
        cause is. The map stays as it is: a map solved anew by the wrong cause fits its own matches
        and is further off than before (docs/decisions.md)."""
        m = self.map()
        out = judge_breaks(m, int(m.meta.get("fixed_keyframe", 0)))
        said = self.state.get("notes", [])
        # what an earlier run of this stage said of the map no longer counts
        notes = [n for n in said if not (n.startswith("map: ") and ("do not fit together" in n or "could not be judged" in n))]
        if out["breaks"]:
            worst = max(out["breaks"], key=lambda x: x["off_deg"])
            views = [m.keyframes[v] for v in worst["views"]]
            pan, tilt = statistics.fmean(k.pan for k in views), statistics.fmean(k.tilt for k in views)
            why = {
                "lens": f"Likely cause: the lens shows about {(out.get('lens') or {}).get('hfov_deg', 0):.0f} deg, the calibration "
                        f"measured {out.get('hfov_deg', 0):.0f}",
                "elevation": f"Likely cause: the start view looks about {abs((out.get('elevation') or {}).get('off_deg', 0)):.0f} deg "
                             f"{'lower' if (out.get('elevation') or {}).get('off_deg', 0) < 0 else 'higher'} than calibrated",
                None: "The cause is not clear (a lens that bends the picture can do this as well)",
            }[out["cause"]]
            notes.append(f"map: {len(out['breaks'])} pairs of views do not fit together, worst near pan {pan:.0f}, tilt {tilt:.0f} "
                         f"({worst['off_deg']:.0f} deg). Drives there may need a second correction. {why}. The map was not changed")
        if "not_judged" in out:
            left_out, of = out["not_judged"]
            notes.append(f"map: could not be judged: in {left_out} of {of} pairs of views no turn of the camera explains the "
                         "match. A lens that bends the picture strongly does this, or something near")
        if notes != said:
            self.state["notes"] = notes
            save_state(self.data, self.state)
        return out

    # 5
    def _user_home(self) -> dict[str, Any] | None:
        """A home view the owner set with ``image-guided-ptz set-home`` (kept as is)."""
        from image_guided_ptz.stages.restore import load_views

        f = self.data / "home.json"
        if not f.exists():
            return None
        v = load_views(f).get("views", {}).get("home")
        return v if v and str(v.get("source", "")).startswith("set-home") else None

    def _write_views(self, m: KeyframeMap, home: dict[str, Any] | None, anchors: list[dict[str, Any]]) -> None:
        from image_guided_ptz.stages.restore import load_views, save_views

        f = self.data / "home.json"
        data = load_views(f) if f.exists() else {"views": {}}
        views = self.data / "views"
        views.mkdir(parents=True, exist_ok=True)
        if home is not None:
            data["views"]["home"] = home
        data["default"] = "home"
        for k in [k for k in data["views"] if k.startswith("anchor_")]:
            del data["views"][k]
        for i, a in enumerate(anchors, 1):
            kf = next(k for k in m.keyframes if k.id == a["id"])
            cv2.imwrite(str(views / f"anchor_{i}.jpg"), m.image(kf), [cv2.IMWRITE_JPEG_QUALITY, 95])
            data["views"][f"anchor_{i}"] = {
                "reference": f"views/anchor_{i}.jpg", "wide_pose": [kf.pan, kf.tilt], "start_zoom": 1.0,
                "at_upper_tilt_stop": False, "map_dir": "map",
                "source": f"setup {utc_now()}: relocalization anchor, keyframe {kf.id}, score {a['score']:.0f}"}
        save_views(f, data)

    def stage_home(self) -> dict[str, Any]:
        from image_guided_ptz.control import zoom_to_stop
        from image_guided_ptz.stages.goto import goto_pose
        from image_guided_ptz.stages.setup_drive import LookSession, known_pose, look_near
        from image_guided_ptz.stages.views import _tilt_up_to_stop

        mdl, m = self.model(), self.map()
        bounds = (self.state["stages"].get("map") or {}).get("bounds") or {}
        pan_limits = None if bounds.get("pan_endless") else tuple(bounds.get("pan") or ()) or None
        user = self._user_home()
        if user is not None and self.cfg.home_override is None:
            # the owner's explicit choice: no motion here, the check is information only
            pose = (float(user["wide_pose"][0]), float(user["wide_pose"][1]))
            sel = {"rule": "set-home (user)", "pose": list(pose), "usable": True, "check": check_home_view(m, pose)}
            anchors = select_anchors(m, pan_limits=pan_limits, avoid=[pose])
            write_json(self.rep / "home_selection.json", {**sel, "anchors": anchors})
            self._write_views(m, None, anchors)
            return {"selection": sel, "home_pose": list(pose), "user_set": True,
                    "anchors": [{k: a[k] for k in ("id", "pan", "tilt", "score")} for a in anchors]}
        start_pose, start_src = self._start_pose(m, mdl)
        sel = select_home(m, override=self.cfg.home_override, start_pose=start_pose)
        sel["start_pose_source"] = start_src
        anchors = select_anchors(m, pan_limits=pan_limits, avoid=[tuple(sel["pose"])])
        write_json(self.rep / "home_selection.json", {**sel, "anchors": anchors,
                                                      "scores": score_views(m, pan_limits=pan_limits)})
        if not sel["usable"]:
            self._write_views(m, None, anchors)  # anchors are useful even without a home
            raise NeedsUser(
                "the start view may be hard to find again (" + "; ".join(sel["check"]["problems"]) + "). "
                "The map is kept. To use this view all the same, or another one, point the camera there and run: "
                f"image-guided-ptz set-home --data-dir {shlex.quote(str(self.data))} "
                "(or rerun setup with --home <keyframe>), then run the setup command again")
        res: dict[str, Any] = {"selection": sel,
                               "anchors": [{k: a[k] for k in ("id", "pan", "tilt", "score")} for a in anchors]}
        with LookSession.for_model(self.rig.driver, self.rig.frames, name="setup-home", clock=self.rig.clock,
                                   model=mdl, return_home=False) as s:
            zoom_to_stop(s, -1)
            g = goto_pose(s, m, mdl, tuple(sel["pose"]), current=known_pose(s, m, start_pose, where="home:start"))
            res["goto"] = {k: g.get(k) for k in ("ok", "final_error_fov", "legs", "error")}
            if g.get("error"):
                raise RuntimeError(f"home: goto failed: {g['error']}")
            up = _tilt_up_to_stop(s, mdl)
            res["tilt_to_stop"] = {k: up.get(k) for k in ("reached_stop", "pulses")}
            frame = s.settled_frame(s.settle_s)  # kept for good: never the shortened wait
            loc = look_near(m, s.aligner, frame.image, tuple(sel["pose"]))
        if not loc.success:
            raise RuntimeError("home: the view at the stop does not localize on the new map")
        views = self.data / "views"
        views.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(views / "home.jpg"), frame.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self._write_views(m, {"reference": "views/home.jpg", "wide_pose": [loc.pan, loc.tilt], "start_zoom": 1.0,
                              "at_upper_tilt_stop": bool(up.get("reached_stop")), "map_dir": "map",
                              "source": f"setup {utc_now()}: {sel['rule']}"}, anchors)
        res["home_pose"] = [loc.pan, loc.tilt]
        res["localization_inliers"] = loc.inliers
        return res

    # 6
    def stage_zoom(self) -> dict[str, Any]:
        """Zoom rates, zoom range and the pan/tilt speed at zoom - measured at calibration
        spots chosen by rule (``zoom_spots``), never at the home view; back home afterwards.

        A spot is measured only if its image centre is steady (``centre_probe``). The
        levels (``ZOOM_SPEED_LEVELS``) count one by one; a level that fails at a spot
        (no image match, an end stop, too few long pulses) is measured again at the
        next steady spot, and the levels done stay. Progress is kept in the setup
        state, so the stage pauses between levels when the time budget runs out and
        continues on the next run. Without every level the stage fails: no partial
        table is stored."""
        from dataclasses import asdict

        from image_guided_ptz.control import zoom_to_stop
        from image_guided_ptz.motion_model import ZoomFit
        from image_guided_ptz.settle import NotSettled
        from image_guided_ptz.stages.calibrate import Calibrator, measure_zoom_range
        from image_guided_ptz.stages.goto import goto_pose
        from image_guided_ptz.stages.setup_drive import LookSession, known_pose, return_from
        from image_guided_ptz.stages.zoomcheck import (ZOOM_JUMP_LEVELS, ZOOM_SPEED_LEVELS, jump_level,
                                                        measure_zoom_speeds, same_pulses, store_zoom_rows)

        mdl, m = self.model(), self.map()
        tables0 = copy.deepcopy((mdl.speed_scale, mdl.speed_scale_axis, mdl.intercept_axis))
        bounds = (self.state["stages"].get("map") or {}).get("bounds") or {}
        pan_limits = None if bounds.get("pan_endless") else tuple(bounds.get("pan") or ()) or None
        home_pose = tuple((self.state["stages"].get("home") or {}).get("summary", {}).get("home_pose") or (0.0, 0.0))
        spots = zoom_spots(m, home_pose=home_pose, pan_limits=pan_limits)
        top = tilt_top(m, bounds, home_pose)
        bottom = tilt_bottom((self.state["stages"].get("range") or {}).get("summary") or {})
        out = self.work / "zoom"
        out.mkdir(parents=True, exist_ok=True)
        st = self.state["stages"].setdefault("zoom", {})
        if (st.get("progress") or {}).get("complete"):
            st.pop("progress")  # a finished measurement (e.g. a copied run set to pending): start afresh
        prog: dict[str, Any] = st.setdefault("progress", {"tried": [], "levels": [], "done": [], "rows": {"pan": [], "tilt": []},
                                                          "zoom_fit": None, "zoom_details": None})
        if prog.get("incomplete"):
            # a rerun after an incomplete table (--redo-zoom): the levels measured stay, the
            # spots get a new chance (the wind may have dropped)
            prog.setdefault("tried_before", []).extend(prog["tried"])
            prog["tried"] = []
            prog["incomplete"] = False
        tried: list[dict[str, Any]] = prog["tried"]
        source = f"setup zoom {utc_now()}"

        def save() -> None:
            save_state(self.data, self.state)

        def levels_left() -> list[float]:
            return [lv for lv in ZOOM_SPEED_LEVELS if lv not in prog["done"]]

        extra: list[dict[str, Any]] = prog.setdefault("extra", [])
        for e in extra:
            if e["error"] == EXTRA_NOT_FINISHED:
                e["error"] = "the setup was stopped during this row"

        def row_to_repeat() -> bool:
            """The last extra row ended in a stop and is to be measured once more."""
            return bool(extra) and extra[-1]["error"] == EXTRA_NOT_FINISHED

        def next_levels() -> list[float]:
            """The planned levels first, then rows where the speed jumps between two."""
            left = levels_left()
            if row_to_repeat():
                return [extra[-1]["target"]]
            if left or self.cfg.skip_zoom or len(extra) >= ZOOM_JUMP_LEVELS:
                return left
            table = copy.deepcopy(mdl)
            store_zoom_rows(table, prog["rows"], source)  # after a pause the loaded model lacks them
            level = jump_level(table, prog["rows"], [e["target"] for e in extra],
                               fine=[e["reached"] for e in extra if e.get("as_expected")])
            return [] if level is None else [level]

        def failed_spots() -> int:
            return sum(1 for t in tried if t.get("status") == "level_failed")

        ctx: dict[str, Any] = {"start_pose": home_pose, "here": None}  # here: where the camera looks, if known
        measured_here = 0
        paused = False
        failure: str | None = None

        def store_table() -> tuple[bool, float, str | None, list[dict[str, Any]]]:
            """The rows measured so far as the zoom table of ``calibration.yaml``."""
            # the table holds the levels measured from the lowest one up, without a gap: across
            # a missing level it would interpolate what was never measured
            reached = {lv["target"]: lv.get("same_zoom_as") or lv["reached"] for lv in prog["levels"] if not lv.get("failed")}
            lead: list[float] = []
            for lv in sorted(ZOOM_SPEED_LEVELS):
                if lv not in prog["done"]:
                    break
                lead.append(lv)
            valid_up_to = max([reached[lv] for lv in lead if lv in reached], default=1.0)
            rows_use = {a: [r for r in prog["rows"][a] if r[0] <= valid_up_to + 1e-9] for a in ("pan", "tilt")}
            mdl.speed_scale, mdl.speed_scale_axis, mdl.intercept_axis = copy.deepcopy(tables0)
            if all(rows_use.values()):
                store_zoom_rows(mdl, rows_use, source)
            else:
                mdl.speed_scale, mdl.speed_scale_axis, mdl.intercept_axis = [[1.0, 1.0]], {}, {}
            if prog["zoom_fit"]:
                mdl.zoom = ZoomFit(**prog["zoom_fit"])
            complete = not levels_left()
            reason = None if complete else self._zoom_incomplete_reason(tried, failure)
            mdl.notes["zoom_table"] = {"complete": complete, "valid_up_to": valid_up_to,
                                       "missing": levels_left(), "reason": reason, "levels": sorted(prog["done"]),
                                       "measured_utc": utc_now()}
            mdl.take_measured_zoom()
            used_spots = [t for t in tried if t.get("levels_done")]
            if used_spots:
                spot0 = used_spots[0]
                mdl.notes["zoom_spot"] = {"keyframe": spot0["id"], "pose": [spot0["pan"], spot0["tilt"]],
                                          "measure_pose": spot0.get("measure_pose"), "measured_utc": utc_now(),
                                          "spots": {str(t["id"]): t["levels_done"] for t in used_spots}}
            mdl.save(self.data / "calibration.yaml")
            return complete, valid_up_to, reason, used_spots

        if self.cfg.skip_zoom and levels_left():
            failure = ZOOM_LEFT_OUT
            _, valid_up_to, reason, used_spots = store_table()
            prog["complete"], prog["incomplete"] = False, True
            save()
            write_json(self.rep / "zoom.json", {"spots": tried, "result": None, "complete": False, "reason": reason,
                                                "levels_done": prog["done"], "levels_left": levels_left()})
            return {"complete": False, "valid_up_to": valid_up_to, "levels_missing": levels_left(), "reason": reason,
                    "left_out": True, "spots_used": [t["id"] for t in used_spots]}

        recovered: dict[str, Any] = {}

        @contextmanager
        def extra_rows_are_optional() -> Iterator[None]:
            """Whatever ends an extra row must not cost the complete table."""
            try:
                yield
            except Exception as exc:  # noqa: BLE001 - the camera was stopped
                if not (extra and extra[-1].get("error") == EXTRA_NOT_FINISHED):
                    raise
                extra[-1]["error"] = describe_exception(exc)
                for t in tried:
                    if t.get("status") == "in_use":
                        t["status"] = "used"
                save()
                recovered.update(self._recover_before_retry("zoom"))

        with extra_rows_are_optional(), \
                LookSession.for_model(self.rig.driver, self.rig.frames, name="setup-zoom", clock=self.rig.clock,
                                      model=mdl,
                                      home_fn=lambda s: return_from(s, m, mdl, ctx.get("start_pose"), ctx["here"])) as s:
            zoom_to_stop(s, -1)
            ctx["here"] = known_pose(s, m, home_pose, where="zoom:start")
            if ctx["here"]:
                ctx["start_pose"] = ctx["here"]
            if prog["zoom_fit"]:
                mdl.zoom = ZoomFit(**prog["zoom_fit"])
            current: dict[str, Any] | None = None
            while levels := next_levels():
                jump = not levels_left()
                if jump and not extra:
                    store_table()
                if jump:
                    store_zoom_rows(mdl, prog["rows"], source)  # after a pause the loaded model lacks them
                if jump and current is None and not any(t.get("status") == "in_use" for t in tried):
                    break  # not worth another spot: the table is complete without it
                if current is None:
                    # the spot in use before a pause first, then the rule's order
                    resume = [t for t in tried if t.get("status") == "in_use"]
                    used = {t["id"] for t in tried if t.get("status") != "in_use"}
                    cands = ([sp for sp in spots if sp["id"] == resume[0]["id"]] if resume else []) + \
                            [sp for sp in spots if sp["id"] not in used and not (resume and sp["id"] == resume[0]["id"])]
                    if row_to_repeat():  # at its own spot or not at all
                        cands = cands[:1]
                    for spot in cands:
                        if failed_spots() >= ZOOM_SPOT_TRIES or len(used) >= ZOOM_SPOT_VISITS:
                            break
                        entry = next((t for t in tried if t["id"] == spot["id"]), None)
                        if entry is None:
                            entry = {k: spot[k] for k in ("id", "pan", "tilt", "score", "centre_features", "spot_score",
                                                          "near_horizon")}
                            tried.append(entry)
                        pose = zoom_measure_pose(spot, top, bottom, zoom_margin_after_a_stop(mdl)
                                                 if "driven_to_again" in entry else ZOOM_TILT_STOP_MARGIN_DEG)
                        entry["measure_pose"] = list(pose)
                        entry["tilt_top"] = top
                        entry["tilt_bottom"] = bottom
                        entry["tilt_first"] = zoom_tilt_first(pose[1], top, bottom)
                        g = goto_pose(s, m, mdl, pose, current=known_pose(s, m, ctx["here"], where="zoom:spot"))
                        ctx["here"] = g.get("pose_after")
                        entry["goto_error_fov"] = g.get("final_error_fov")
                        if g.get("error"):
                            entry.update(status="goto_failed", error=f"goto: {g['error']}")
                            used.add(spot["id"])
                            save()
                            continue
                        entry["probe"] = centre_probe(s)
                        entry.setdefault("probes", []).append(entry["probe"])
                        if not entry["probe"]["ok"]:
                            entry.update(status="unsteady", skipped="image centre not textured or not still")
                            used.add(spot["id"])
                            save()
                            continue
                        entry["status"] = "in_use"
                        current = entry
                        save()
                        break
                    if current is None and row_to_repeat():
                        extra[-1]["error"] = f"{resume[0]['driven_to_again']['error']}, and the spot could not be used again"
                        resume[0]["status"] = "used"  # the table comes from there
                        save()
                        break
                    if current is None:
                        failure = "no further steady spot"
                        break
                if prog["zoom_fit"] is None:
                    cal = Calibrator(s, out)
                    cal.frame = s.settled_or_new()
                    try:
                        zfit, details = measure_zoom_range(cal, mdl)
                    except NotSettled as exc:
                        current.update(status="level_failed", error=f"zoom range: {describe_exception(exc)}")
                        current = None
                        s.settle_strict = False
                        zoom_to_stop(s, -1)
                        s.settle_strict = True
                        save()
                        continue
                    prog["zoom_fit"] = asdict(zfit)
                    prog["zoom_details"] = details["fit"]
                    save_image(out / "zoom_spot_wide.jpg", s.settled_or_new().image)
                    save()

                def before_level(target: float) -> bool:
                    rem = self.remaining()
                    return bool(measured_here and rem is not None and rem < ZOOM_LEVEL_ESTIMATE_S + ZOOM_RESERVE_S)

                def counting_before(target: float) -> bool:
                    nonlocal measured_here
                    if before_level(target):
                        return True
                    measured_here += 1
                    return False

                straight = copy.deepcopy(mdl) if jump else None  # what the table says there without the row
                if jump and not row_to_repeat():
                    extra.append({"target": levels[0], "done": False, "error": EXTRA_NOT_FINISHED})
                    save()
                try:
                    mid = measure_zoom_speeds(s, mdl, levels=tuple(levels), rows=prog["rows"], source=source,
                                              stop_on_failure=True, before_level=counting_before,
                                              fine_check=False if jump else None,
                                              tilt_first=current.get("tilt_first", -1))
                except NotSettled as exc:
                    mid = {"levels": [], "rows": prog["rows"], "done": [], "paused": False,
                           "failed_level": levels[0], "error": describe_exception(exc)}
                    s.settle_strict = False
                    zoom_to_stop(s, -1)
                    s.settle_strict = True
                zoom_to_stop(s, -1)
                s.zoom_estimate = 1.0
                for lv in mid["levels"]:
                    lv["spot"] = current["id"]
                prog["levels"].extend(mid["levels"])
                prog["rows"] = mid["rows"]
                error = mid.get("error") or next((lv.get("error") for lv in reversed(mid["levels"]) if lv.get("failed")), None)
                if jump:
                    if mid["paused"]:
                        extra.pop()
                    else:
                        entry = extra[-1]
                        entry.update(done=bool(mid["done"]), error=error)
                        if mid["done"] and mid["levels"]:
                            entry["reached"] = mid["levels"][-1].get("same_zoom_as") or mid["levels"][-1]["reached"]
                            entry["as_expected"] = same_pulses(straight, mdl, entry["reached"])
                        elif ran_into_stop(error, current["measure_pose"][1], top, bottom) and "driven_to_again" not in current:
                            # as a planned level below: once more, further from the stop
                            current["driven_to_again"] = {"level": levels[0], "error": error}
                            entry["error"] = EXTRA_NOT_FINISHED
                            current = None
                    save()
                    if mid["paused"]:
                        paused = True
                        break
                    continue
                prog["done"].extend(mid["done"])
                current.setdefault("levels_done", []).extend(mid["done"])
                current["measured"] = bool(current["levels_done"])  # for older zoom.json readers
                save()
                if mid["failed_level"] is not None:
                    if ran_into_stop(error, current["measure_pose"][1], top, bottom) and "driven_to_again" not in current:
                        # the measurement creeps a little with every level, at last into a stop
                        # a few degrees away. The spot is good: drive there again, further from
                        # the stop, and repeat the level, once. A stop that really is in the way ends it the second time
                        current["driven_to_again"] = {"level": mid["failed_level"], "error": error}
                    else:
                        current.update(status="level_failed", failed_level=mid["failed_level"], error=error)
                    current = None
                    save()
                    continue
                if mid["paused"]:
                    paused = True
                    break
            if not paused and not levels_left():
                for t in tried:  # also the spot of an earlier run, if --skip-zoom left further rows out
                    if t.get("status") == "in_use":
                        t["status"] = "used"
        hr = s.home_result or {}
        fc = hr.get("final_check") or {}
        home_ok = within_return_tolerance(fc, hr.get("tolerance_px") or return_tolerance_px(None))
        if recovered:
            fc, home_ok = recovered.get("final_check") or {}, bool(recovered.get("ok"))
        if paused:
            write_json(self.rep / "zoom.json", {"spots": tried, "result": None, "levels_done": prog["done"],
                                                "levels_left": levels_left(), "return_home_final": fc,
                                                "return_home_ok": home_ok, "paused": True})
            save()
            raise Paused(f"zoom: time budget used up after {len(prog['done'])} of {len(ZOOM_SPEED_LEVELS)} levels "
                         "(the next run continues at the next level)")
        complete, valid_up_to, reason, used_spots = store_table()
        zf = ZoomFit(**prog["zoom_fit"]) if prog["zoom_fit"] else None
        result = {"fit": prog["zoom_details"], "mid": {"ok": complete, "levels": prog["levels"], "rows": prog["rows"]},
                  "zoom_max": mdl.zoom.zoom_max if zf else None, "rate_in": zf.rate_in if zf else None,
                  "rate_out": zf.rate_out if zf else None}
        res = {"spots": tried, "result": result, "complete": complete, "valid_up_to": valid_up_to,
               "levels_done": prog["done"], "levels_left": levels_left(), "reason": reason,
               "return_home_final": fc, "return_home_ok": home_ok, "paused": False}
        write_json(self.rep / "zoom.json", res)
        prog["complete"] = complete
        prog["incomplete"] = not complete
        save()
        self._check_return("zoom", res)
        levels = [{"target": lv["target"], "reached": round(lv["reached"], 3), "error": lv.get("error"), "spot": lv.get("spot"),
                   "same_zoom_as": lv.get("same_zoom_as"), "fill": bool(lv.get("fill")),
                   **{a: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in (lv.get("speeds") or {}).get(a, {}).items()
                          if k != "clean"} for a in ("pan", "tilt")}}
                  for lv in prog["levels"]]
        spot = used_spots[0] if used_spots else (tried[0] if tried else {})
        return {"complete": complete, "valid_up_to": valid_up_to, "levels_missing": levels_left(), "reason": reason,
                "spot": {k: spot.get(k) for k in ("id", "pan", "tilt", "centre_features", "probe", "near_horizon")},
                "spots_used": [t["id"] for t in used_spots],
                "spots_rejected": [{"id": t["id"], "status": t.get("status"), "probe": t.get("probe"), "error": t.get("error"),
                                    "failed_level": t.get("failed_level"), "levels_done": t.get("levels_done") or []}
                                   for t in tried if t.get("status") in ("unsteady", "level_failed", "goto_failed")],
                "spots_tried": len(tried), "zoom_max": result["zoom_max"], "rate_in": result["rate_in"],
                "rate_out": result["rate_out"], "zoom_speed_levels": levels,
                "speed_scale_axis": mdl.speed_scale_axis, "intercept_axis": mdl.intercept_axis,
                "return_home_ok": home_ok, "return_home_final": fc}

    @staticmethod
    def _zoom_incomplete_reason(tried: list[dict[str, Any]], failure: str | None) -> str:
        """Why the zoom table is incomplete, from the spots tried."""
        if failure == ZOOM_LEFT_OUT:
            return failure
        uns = [t for t in tried if t.get("status") == "unsteady"]
        bad = [t for t in tried if t.get("status") == "level_failed"]
        nogo = [t for t in tried if t.get("status") == "goto_failed"]
        parts = []
        if tried and len(uns) == len(tried):
            parts.append(f"all {len(uns)} measuring spots visited had an unsteady image centre "
                         "(the image moved between still frames, probably wind in leaves)")
        else:
            if uns:
                parts.append(f"{len(uns)} measuring spot(s) with an unsteady image centre (probably wind)")
            for t in bad:
                lvl = t.get("failed_level")
                parts.append(f"at keyframe {t['id']} the zoom level "
                             + (f"{lvl:.1f}×" if isinstance(lvl, (int, float)) else "?")
                             + f" failed ({t.get('error') or 'no details'})")
            if nogo:
                parts.append(f"{len(nogo)} measuring spot(s) not reached")
        if not tried:
            parts.append("no measuring spot on the map")
        elif failure == "no further steady spot" and len(uns) < len(tried):
            parts.append("no further measuring spots")
        return "; ".join(parts)

    def _start_pose(self, m: KeyframeMap, mdl: MotionModel) -> tuple[tuple[float, float], str]:
        """Where the camera looked when the setup began: the bring-up start frame
        (taken before any move, possibly zoomed) localized in the new map; if that
        fails, the map origin (the map's seed row starts at the start view)."""
        img_path = self.work / "bringup" / "start_keyframe.jpg"
        if img_path.exists():
            img = cv2.imread(str(img_path))
            if img is not None:
                from image_guided_ptz.stages.setup_drive import look_near
                from image_guided_ptz.vision.align import FeatureAligner

                loc = look_near(m, FeatureAligner(), img, (0.0, mdl.tilt_offset_deg))  # the map begins at this view
                if loc.success:
                    return (loc.pan, loc.tilt), "localized bring-up start frame"
        return (0.0, mdl.tilt_offset_deg), "map origin (seed row at the start view)"

    # 6
    def stage_localization(self) -> dict[str, Any]:
        from image_guided_ptz.stages.localize import evaluate_map

        ev = evaluate_map(self.map(), seed=self.cfg.seed, sample=LOC_SAMPLE)
        write_json(self.rep / "localization.json", {k: v for k, v in ev.items()})
        return {k: ev.get(k) for k in ("keyframes", "map_keyframes", "global_success_rate", "local_success_rate",
                                       "global_error_deg", "global_seconds")}

    # 7
    def stage_selfcheck(self) -> dict[str, Any]:
        from image_guided_ptz.control import move_by, zoom_to_stop
        from image_guided_ptz.stages.goto import goto_pose
        from image_guided_ptz.stages.setup_drive import LookSession, known_pose, return_from

        mdl, m = self.model(), self.map()
        home_pose = tuple((self.state["stages"].get("home") or {}).get("summary", {}).get("home_pose") or (0.0, 0.0))
        targets = selfcheck_targets(m, home_pose, self.cfg.selfcheck_targets)
        rng = random.Random(self.cfg.seed)
        ctx: dict[str, Any] = {"start_pose": home_pose, "here": None}  # here: where the camera looks, if known
        results: list[dict[str, Any]] = []
        reloc: dict[str, Any] = {}
        with LookSession.for_model(self.rig.driver, self.rig.frames, name="setup-selfcheck", clock=self.rig.clock,
                                   model=mdl,
                                   home_fn=lambda s: return_from(s, m, mdl, ctx.get("start_pose"), ctx["here"])) as s:
            zoom_to_stop(s, -1)
            ctx["here"] = known_pose(s, m, home_pose, where="selfcheck:start")
            if ctx["here"]:
                ctx["start_pose"] = ctx["here"]
            for t in targets:
                g = goto_pose(s, m, mdl, tuple(t["pose"]), current=known_pose(s, m, ctx["here"], where="selfcheck:from"))
                ctx["here"] = g.get("pose_after")
                ok = bool(g.get("final_error_fov") is not None and g["final_error_fov"] <= GOTO_MAX_ERROR_FOV)
                results.append({**t, "ok": ok, "final_error_fov": g.get("final_error_fov"),
                                "final_error_deg": g.get("final_error_deg"), "legs": len(g.get("legs") or []),
                                "status": (g.get("visual") or {}).get("status"), "seconds": g.get("seconds")})
            # relocalization from a random pose: a blind move (dead reckoning only), then global relocalization
            kf = rng.choice(m.keyframes)
            want = (kf.pan + rng.uniform(-0.3, 0.3) * m.hfov(), kf.tilt + rng.uniform(-0.3, 0.3) * m.vfov())
            here = known_pose(s, m, ctx["here"], where="selfcheck:random")
            if here:
                ctx["here"] = None  # the end of the blind move is for the whole map to find
                move_by(s, mdl, geo.wrap_deg(want[0] - here[0]), want[1] - here[1], label="selfcheck:random",
                        tilt_deg=here[1])
                rl = localize(m, s.aligner, s.settled_or_new().image)
                reloc = {"seed": self.cfg.seed, "keyframe": kf.id, "wanted_pose": list(want), **rl.to_dict(),
                         "ok": bool(rl.success and (rl.inliers or 0) >= RELOC_MIN_INLIERS)}
                if rl.success:
                    ctx["here"] = (rl.pan, rl.tilt)
                    s.pose_estimate = None
            else:
                reloc = {"seed": self.cfg.seed, "ok": False, "error": "start of the random move did not localize"}
        hr = s.home_result or {}
        fc = hr.get("final_check") or {}
        home_ok = within_return_tolerance(fc, hr.get("tolerance_px") or return_tolerance_px(None))
        res = {"targets": results, "goto_ok": sum(1 for r in results if r["ok"]), "goto_n": len(results),
               "relocalization": reloc, "return_home_final": fc, "return_home_ok": home_ok}
        write_json(self.rep / "selfcheck.json", res)
        return res

    # 8
    def stage_return_home(self) -> dict[str, Any]:
        from image_guided_ptz.stages.restore import restore_from_home_file

        out = self.work / "restore"
        rep = restore_from_home_file(self.rig, self.data / "home.json", self.map(), self.model(), target="home",
                                     sim=self.cfg.sim, out=out)
        self._copy_json(out, "restore")
        fc = rep.get("final_check") or {}
        tol = return_tolerance_px((rep.get("align") or {}).get("quantum_px"))
        ok = within_return_tolerance(fc, tol)
        return {"ok": ok, "final_check": fc, "tolerance_px": tol, "error": (rep.get("summary") or {}).get("error")}

    def _recover_before_retry(self, stage: str) -> dict[str, Any]:
        """Back to the start view of the failed attempt before the retry
        (real camera: the retry started where the failure had left the camera -
        zoomed onto a near object swinging in the wind - and could not even begin). Recovery session:
        zoom out first, confirm stillness at the wide stop, then return visually."""
        from image_guided_ptz.stages.recover import recover_last_session

        try:
            if (self.data / "calibration.yaml").exists():
                mdl = self.model()
            else:
                f = self.rig.frames.read()
                mdl = MotionModel.prior(f.width, f.height)
            r = recover_last_session(self.rig, model=mdl)
            fc = r.get("final_check") or {}
            note = {"stage": stage, "ok": r.get("ok"), "session": r.get("recovered_session"),
                    "final_check": {k: fc.get(k) for k in ("success", "dx", "dy")}, "error": r.get("error")}
        except Exception as exc:  # noqa: BLE001 - the retry itself decides; the camera was stopped
            note = {"stage": stage, "ok": False, "error": describe_exception(exc)}
        self.state.setdefault("recoveries", []).append(note)
        save_state(self.data, self.state)
        return note

    # driver
    def run(self) -> dict[str, Any]:
        cfg = self.cfg
        inv = {"started_utc": utc_now(), "argv": cfg.argv, **_git_commit(), "stages_run": [],
               "max_seconds": cfg.max_seconds}
        self.state.setdefault("invocations", []).append(inv)
        self.state.setdefault("config", {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.__dict__.items()
                                         if k not in ("argv",)})
        save_state(self.data, self.state)
        hold = FocusHold(self.data)
        if hold.active:  # a program that was killed at a place left the lens at its focus
            hold.give_back(self.rig)
        if not cfg.new_home:
            ref, source = home_reference_image(self.data, cfg.home_reference)
            if ref is not None:
                chk = check_start_at_home(self.rig, ref)
                chk["source"] = source
                inv["home_check"] = chk
                if not chk["ok"]:
                    inv.update(status="not_at_home", finished_utc=utc_now())
                    save_state(self.data, self.state)
                    return {"status": "not_at_home", "message": HOME_GUARD_MESSAGE, "home_check": chk}
        else:
            inv["home_check"] = {"skipped": "--new-home"}
        if self.cfg.redo_zoom:
            zst = self.state["stages"].setdefault("zoom", {"status": "pending", "attempts": 0, "seconds": 0.0})
            if zst.get("status") in ("done", "failed"):
                zst.setdefault("redone", []).append({k: zst.get(k) for k in ("status", "finished_utc", "error")}
                                                    | {"complete": (zst.get("summary") or {}).get("complete")})
                zst.update(status="pending", attempts=0, error=None)
                inv["redo_zoom"] = True
                save_state(self.data, self.state)
        status = "done"
        for name in STAGES:
            st = self.state["stages"].setdefault(name, {"status": "pending", "attempts": 0, "seconds": 0.0})
            if st.get("status") == "done":
                continue
            rem = self.remaining()
            # pause before a stage that would not fit - but the first stage of an
            # invocation always runs, or a budget below one estimate would never progress
            if rem is not None and rem < STAGE_ESTIMATE_S[name] and name != "map" and inv["stages_run"]:
                status = "paused"
                break
            fn: Callable[[], dict[str, Any]] = getattr(self, f"stage_{name}")
            tries = 2 if name in RETRY_STAGES else 1
            for attempt in range(tries):
                st.update(status="running", started_utc=utc_now())
                st["attempts"] = st.get("attempts", 0) + 1
                save_state(self.data, self.state)
                t = self.now()
                try:
                    summary = fn()
                except Paused as exc:
                    st["seconds"] = st.get("seconds", 0.0) + self.now() - t
                    st["attempts"] -= 1  # a pause is not a failed try: the stage continues next time
                    st["chunks_paused"] = st.get("chunks_paused", 0) + 1
                    st.update(status="paused", note=str(exc))
                    status = "paused"
                    break
                except (NotImplementedError, NeedsUser) as exc:
                    st["seconds"] = st.get("seconds", 0.0) + self.now() - t
                    st.update(status="failed", error=str(exc) if isinstance(exc, NeedsUser) else f"not implemented: {exc}")
                    status = "failed"
                    break
                except Exception as exc:  # noqa: BLE001 - every stage failure is reported, the camera was stopped
                    st["seconds"] = st.get("seconds", 0.0) + self.now() - t
                    st.setdefault("errors", []).append(describe_exception(exc))
                    st.update(status="failed", error=describe_exception(exc))
                    save_state(self.data, self.state)
                    if attempt + 1 < tries:
                        if name != "bringup":  # bring-up's own session returns to the same start view
                            self._recover_before_retry(name)
                        continue
                    status = "failed"
                    break
                st["seconds"] = st.get("seconds", 0.0) + self.now() - t
                st.update(status="done", finished_utc=utc_now(), summary=summary)
                st.pop("error", None)
                inv["stages_run"].append(name)
                self.ran_this_invocation.append(name)
                save_state(self.data, self.state)
                break
            if status != "done":
                break
        inv["finished_utc"] = utc_now()
        inv["status"] = status
        if status in ("done", "failed"):
            self.state["verdict"] = verdict(self.state)
        else:
            self.state.pop("verdict", None)
        save_state(self.data, self.state)
        self.rep.mkdir(parents=True, exist_ok=True)
        write_json(self.rep / "setup_state.json", self.state)
        report_md = render_report(self.state, cfg)
        (self.rep / "setup_report.md").write_text(report_md, encoding="utf-8")
        (self.data / "setup_report.md").write_text(report_md, encoding="utf-8")
        return {"status": status, "verdict": self.state.get("verdict"), "report": str(self.rep / "setup_report.md")}


def verdict(state: dict[str, Any]) -> dict[str, Any]:
    """PASS only if every stage finished and every frozen criterion holds; a
    criterion whose stage did not finish is covered by that stage's reason."""
    reasons: list[str] = []
    stg = state.get("stages", {})

    def done(name: str) -> bool:
        return (stg.get(name) or {}).get("status") == "done"

    for name in STAGES:
        if not done(name):
            err = (stg.get(name) or {}).get("error")
            reasons.append(f"stage {name} not finished" + (f": {err}" if err else ""))
    if done("localization"):
        rate = ((stg["localization"].get("summary") or {}).get("global_success_rate"))
        if rate is None or rate < LOC_MIN_SUCCESS:
            reasons.append(f"leave-one-out relocalization {rate} < {LOC_MIN_SUCCESS}")
    if done("selfcheck"):
        sc = stg["selfcheck"].get("summary") or {}
        n, ok = sc.get("goto_n", 0), sc.get("goto_ok", 0)
        if n == 0 or n - ok > GOTO_MAX_FAILURES:
            reasons.append(f"targets: {ok}/{n} reached within {GOTO_MAX_ERROR_FOV:.0%} of the image width "
                           f"(at most {GOTO_MAX_FAILURES} may miss)")
        if not (sc.get("relocalization") or {}).get("ok"):
            reasons.append("relocalization from a random pose failed")
        if not sc.get("return_home_ok"):
            reasons.append("the return after the self-check ended outside the tolerance "
                           f"({HOME_MAX_PX:.0f} px, or one smallest step if that is larger)")
    if done("return_home") and not (stg["return_home"].get("summary") or {}).get("ok"):
        reasons.append("the final drive to the home view ended outside the tolerance "
                       f"({HOME_MAX_PX:.0f} px, or one smallest step if that is larger)")
    warnings: list[str] = []
    zsum = (stg.get("zoom") or {}).get("summary") or {}
    if done("zoom") and zsum.get("complete") is False:
        warnings.append(zoom_incomplete_warning(zsum))
    if reasons:
        return {"result": "FAIL", "reasons": reasons, "warnings": warnings}
    return {"result": "ZOOM_INCOMPLETE" if warnings else "PASS", "reasons": [], "warnings": warnings}


def zoom_incomplete_warning(zsum: dict[str, Any]) -> str:
    """The warning for a setup whose zoom table is incomplete."""
    missing = ", ".join(_f(z, 1) + "×" for z in zsum.get("levels_missing") or [])
    top = zsum.get("valid_up_to") or 1.0
    cover = (f"Only the range up to {_f(top, 1)}× is measured" if top > 1.05
             else "No zoom level is measured")
    return (f"Zoom table incomplete: missing levels {missing or '–'}. Reason: {zsum.get('reason') or 'unknown'}. "
            f"{cover}; places with more zoom are blocked, wide places work normally. "
            "Repeat only the zoom measurement later (e.g. without wind): "
            "image-guided-ptz setup --data-dir <folder> --redo-zoom")


_RULE_TEXT = {"start direction": "start direction (where the camera looked at the start), widest view, upper stop",
            "set-home (user)": "user (image-guided-ptz set-home)", "override (--home)": "user (--home)"}


def _f(x: Any, nd: int = 1) -> str:
    if x is None:
        return "–"
    if isinstance(x, (list, tuple)):
        return "/".join(_f(v, nd) for v in x)
    if isinstance(x, (int, float)):
        return f"{x:.{nd}f}"
    return str(x)


def _fmt_s(x: float | None) -> str:
    if x is None:
        return "–"
    return f"{x / 60:.1f} min" if x >= 90 else f"{x:.0f} s"


def render_report(state: dict[str, Any], cfg: SetupConfig) -> str:
    v = state.get("verdict") or {"result": "NOT FINISHED", "reasons": ["the setup is not finished yet"]}
    stg = state.get("stages", {})
    inv = state.get("invocations", [])
    commits = {(i.get("commit"), i.get("dirty")) for i in inv}
    lines = [f"# Setup `{cfg.data_dir.name}`", "",
             f"**Result: {v['result']}**", ""]
    if v.get("reasons"):
        lines += ["Reasons:", ""] + [f"- {r}" for r in v["reasons"]] + [""]
    for w in v.get("warnings") or []:
        lines += [f"> **Warning:** {w}", ""]
    lines += ["## Stages", "", "| Stage | Status | Duration | Attempts |", "|---|---|---|---|"]
    total = 0.0
    for name in STAGES:
        st = stg.get(name) or {}
        total += st.get("seconds") or 0.0
        pz = st.get("chunks_paused")
        lines.append(f"| {name} | {st.get('status', 'open')} | {_fmt_s(st.get('seconds'))} | {st.get('attempts', 0)}"
                     + (f" (plus {pz} pause(s) for the time budget)" if pz else "") + " |")
    lines += ["", f"All stages: {_fmt_s(total)}.", ""]
    lines += ["## Runs", "",
              f"- Runs of the command: {len(inv)}"
              + (" (in parts, the same command each time)" if len(inv) > 1 else ""),
              f"- Code version: {', '.join(f'{c[:10] if c else '?'}{' (modified)' if d else ''}' for c, d in commits)}"
              + (" – **the code changed between the runs**" if len(commits) > 1 else ""),
              f"- Automatic repeats of a stage: {sum(max(0, (stg.get(n) or {}).get('attempts', 0) - 1) for n in STAGES)}",
              "- Manual changes: none the program can see (a changed code would show above as a second version).",
              ""]
    caps = state.get("capabilities") or {}
    if caps:
        lines += ["## Camera capabilities (measured, not only declared)", "",
                  f"- variable speed: {'yes' if caps.get('variable_speed') else 'no'} "
                  f"(declared: {'yes' if caps.get('declared', {}).get('variable_speed') else 'no'}, "
                  f"ratio fast/slow {_f(caps.get('evidence', {}).get('speed_ratio_fast_over_slow'), 2)})",
                  f"- position feedback: {'yes' if caps.get('position_feedback') else 'no'} "
                  f"(declared: {'yes' if caps.get('declared', {}).get('position_feedback') else 'no'})", ""]
    rng = (stg.get("range") or {}).get("summary") or {}
    mp = (stg.get("map") or {}).get("summary") or {}
    if rng or mp:
        lines += ["## Range and map", ""]
        if rng:
            lines.append(f"- Pan range {_f(rng.get('pan_range_deg'))}°, endless: {'yes' if rng.get('pan_endless') else 'no'}; "
                         f"tilt range {_f(rng.get('tilt_range_deg'))}°")
        if mp:
            lines.append(f"- Map: {mp.get('keyframes')} images, pan {_f(mp.get('pan_span'))}°, tilt {_f(mp.get('tilt_span'))}°, "
                         f"{mp.get('chunks')} part(s) of map extension")
        lines.append("")
    hm = (stg.get("home") or {}).get("summary") or {}
    if hm:
        sel = hm.get("selection") or {}
        chk = sel.get("check") or {}
        lines += ["## Home view", "",
                  f"- Chosen by: {_RULE_TEXT.get(sel.get('rule'), sel.get('rule'))}, pose {_f(hm.get('home_pose'))}°"
                  + (f", at the upper stop: {'yes' if (hm.get('tilt_to_stop') or {}).get('reached_stop') else 'no'}"
                     if hm.get("tilt_to_stop") else ""),
                  f"- Check (can only reject, not choose): {'usable' if not chk.get('problems') else '; '.join(chk['problems'])}"
                  f" (keyframe {chk.get('keyframe')}, {_f(chk.get('inliers_median'), 0)} inliers, parallax {_f(chk.get('nonrot_median'), 3)})"]
        for i, a in enumerate(hm.get("anchors") or [], 1):
            lines.append(f"- Relocalization anchor {i}: keyframe {a['id']} at pan {_f(a['pan'])}°, tilt {_f(a['tilt'])}° "
                         f"(score {_f(a['score'], 0)}; view `anchor_{i}` in home.json)")
        lines.append("")
    zm = (stg.get("zoom") or {}).get("summary") or {}
    if zm.get("left_out"):
        lines += ["## Zoom calibration", "", f"- Not measured: {zm.get('reason')}. Zoomed places are blocked until "
                  "`image-guided-ptz setup --data-dir <folder> --redo-zoom` has measured it.", ""]
    elif zm:
        sp = zm.get("spot") or {}
        pr = sp.get("probe") or {}
        fc = zm.get("return_home_final") or {}
        if sp.get("near_horizon"):
            kind = (f"near the horizon (image centre at most {_f(ZOOM_SPOT_MAX_BELOW_HORIZON_DEG, 0)}° below it), "
                    "so probably distant structure; the distance itself is not measured")
        else:
            kind = (f"fallback spot more than {_f(ZOOM_SPOT_MAX_BELOW_HORIZON_DEG, 0)}° below the horizon, "
                    "probably near structure (floor, wall): no spot near the horizon was usable")
        used = zm.get("spots_used") or [sp.get("id")]
        lines += ["## Zoom calibration", "",
                  f"- Calibration spot: keyframe {sp.get('id')} at pan {_f(sp.get('pan'))}°, tilt {_f(sp.get('tilt'))}° "
                  f"(not at the home view; {kind}; {sp.get('centre_features')} features in the image centre; "
                  f"{zm.get('spots_tried')} spot(s) visited"
                  + (f"; measured at keyframe {', '.join(str(i) for i in used)}" if len(used) > 1 else "") + ")",
                  f"- Image centre before zooming in: largest shift {_f(pr.get('max_shift_px'), 2)} px, "
                  f"lowest correlation {_f(pr.get('min_response'), 2)} → {'steady' if pr.get('ok') else 'not steady'} "
                  f"(limits {_f(ZOOM_PROBE_MAX_SHIFT_PX, 2)} px, {_f(ZOOM_PROBE_MIN_RESPONSE, 2)})"]
        for rj in zm.get("spots_rejected") or []:
            rp = rj.get("probe") or {}
            if rj.get("status") == "level_failed":
                kept = rj.get("levels_done") or []
                lines.append(f"- Keyframe {rj.get('id')}: zoom level {_f(rj.get('failed_level'), 1)}× failed ({rj.get('error')}); "
                             + (f"the levels {', '.join(_f(x, 1) + '×' for x in kept)} from there count, the rest was measured at "
                                "the next steady spot" if kept else "went on at the next steady spot"))
                continue
            why = {"unsteady": f"image centre not steady ({_f(rp.get('max_shift_px'), 2)} px, correlation {_f(rp.get('min_response'), 2)})",
                   "goto_failed": f"not reached ({rj.get('error')})"}.get(rj.get("status") or "", str(rj.get("status")))
            lines.append(f"- Rejected: keyframe {rj.get('id')}: {why}")
        lines += [
                  f"- Zoom range {_f(zm.get('zoom_max'))}×, zoom speed in {_f(zm.get('rate_in'), 3)}/s, "
                  f"out {_f(zm.get('rate_out'), 3)}/s (ln scale per second)"]
        if zm.get("complete") is False:
            lines.append("- **Zoom table incomplete** – missing levels "
                         + ", ".join(_f(z, 1) + "×" for z in zm.get("levels_missing") or [])
                         + f"; valid up to {_f(zm.get('valid_up_to'), 2)}×; reason: {zm.get('reason')}")
        lv = zm.get("zoom_speed_levels") or []
        if lv:
            from image_guided_ptz.stages.zoomcheck import ZOOM_FINE_MIN_DISTINCT, ZOOM_FINE_RANGE, distinct_zooms

            good = [x["reached"] for x in lv if not x.get("error") and not x.get("same_zoom_as")]
            fine = distinct_zooms(good)
            lo, hi = ZOOM_FINE_RANGE
            lines.append(f"- Fine range {_f(lo, 2)}–{_f(hi, 2)}×: {len(fine)} distinct measured zooms "
                         f"({', '.join(_f(z, 2) + '×' for z in fine) or '–'}; required {ZOOM_FINE_MIN_DISTINCT}). "
                         "Each row holds for the zoom measured in the image, not for the nominal level.")
            lines.append("- Pan and tilt at zoom (share of the wide-view speed, fixed jump per pulse):")
            for x in lv:
                name = "extra level" if x.get("fill") else f"level {_f(x.get('target'), 1)}×"
                at = f" ({name}{', keyframe ' + str(x.get('spot')) if len(used) > 1 else ''})"
                if x.get("error"):
                    lines.append(f"  - {_f(x.get('reached'), 2)}×{at}: failed, {x['error']}")
                    continue
                if x.get("same_zoom_as"):
                    lines.append(f"  - level {_f(x.get('target'), 1)}×: same zoom as the measured {_f(x['same_zoom_as'], 2)}×, "
                                 "not measured again")
                    continue
                parts = []
                for a in ("pan", "tilt"):
                    d = x.get(a) or {}
                    f, i = d.get("factor"), d.get("intercept_deg")
                    parts.append(f"{a.capitalize()} {_f(100 * f, 0) if f else '–'} %, jump "
                                 f"{_f(i, 2) if i is not None else '–'}°")
                lines.append(f"  - {_f(x.get('reached'), 2)}×{at}: " + "; ".join(parts))
        lines += [f"- Return to the home view: {'ok' if zm.get('return_home_ok') else 'missed'} ({_f(fc.get('dx'))}/{_f(fc.get('dy'))} px)",
                  ""]
    loc = (stg.get("localization") or {}).get("summary") or {}
    sc = (stg.get("selfcheck") or {}).get("summary") or {}
    if loc or sc:
        lines += ["## Self-check", ""]
        if loc:
            lines.append(f"- Leave-one-out relocalization: {_f(loc.get('global_success_rate'), 2)} (limit {LOC_MIN_SUCCESS})")
        for t in sc.get("targets", []):
            e = t.get("final_error_fov")
            lines.append(f"- Target keyframe {t['keyframe']}: {'ok' if t['ok'] else 'missed'}, remaining error "
                         f"{'–' if e is None else f'{100 * e:.2f} %'} of the image width, {t.get('legs')} leg(s)")
        rl = sc.get("relocalization") or {}
        if rl:
            lines.append(f"- Relocalization from a random pose (seed {rl.get('seed')}): "
                         f"{'ok' if rl.get('ok') else 'failed'}, {rl.get('inliers')} inliers")
        fc = sc.get("return_home_final") or {}
        lines.append(f"- Return after the self-check: {_f(fc.get('dx'))}/{_f(fc.get('dy'))} px")
        lines.append("")
    rh = (stg.get("return_home") or {}).get("summary") or {}
    if rh:
        fc = rh.get("final_check") or {}
        lines += ["## End", "", f"- Camera at the home view: {'yes' if rh.get('ok') else 'no'} "
                  f"({_f(fc.get('dx'))}/{_f(fc.get('dy'))} px)", ""]
    if state.get("notes"):
        lines += ["## Notes", ""] + [f"- {x}" for x in state["notes"]] + [""]
    if state.get("recoveries"):
        lines += ["## Recovery before a repeat", ""]
        for r in state["recoveries"]:
            fc = r.get("final_check") or {}
            lines.append(f"- before the second attempt of {r.get('stage')}: "
                         + ("back at the start view" if r.get("ok") else "not confirmed")
                         + (f" ({_f(fc.get('dx'))}/{_f(fc.get('dy'))} px)" if fc.get("success") else "")
                         + (f"; error: {r['error']}" if r.get("error") else ""))
        lines.append("")
    failed = [(n, (stg.get(n) or {}).get("error")) for n in STAGES if (stg.get(n) or {}).get("error")]
    if failed:
        lines += ["## Errors", ""] + [f"- {n}: {e}" for n, e in failed] + [""]
    return "\n".join(lines)


def set_home(rig: Rig, data_dir: Path, *, tilt_to_stop: bool = False, sim: bool = False) -> dict[str, Any]:
    """``image-guided-ptz set-home``: make the camera's current view (at its current
    zoom, or at the upper tilt stop) the home view of a setup data directory."""
    from image_guided_ptz.stages.views import define_view

    if not (data_dir / "map" / "map.json").exists() or not (data_dir / "calibration.yaml").exists():
        raise SystemExit(f"{data_dir} holds no setup map: run image-guided-ptz setup --data-dir {shlex.quote(str(data_dir))} first")
    return define_view(rig, MotionModel.load(data_dir / "calibration.yaml"), KeyframeMap.load(data_dir / "map"),
                       name="home", home_file=data_dir / "home.json", map_dir=data_dir / "map",
                       tilt_to_stop=tilt_to_stop, set_default=True, sim=sim, out=data_dir / "stage_reports" / "set_home",
                       source="set-home")


def run_setup(rig: Rig, cfg: SetupConfig) -> dict[str, Any]:
    check_data_dir(cfg.data_dir)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return SetupRunner(rig, cfg).run()
