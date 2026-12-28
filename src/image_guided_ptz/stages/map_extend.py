"""Extend an existing keyframe map at the wide zoom stop (append, resumable).

The source map (e.g. ``data/map``) is never written: on first use it is
copied to the target directory and every chunk appends to that copy. Poses stay
in the source map's frame (pan relative to the source map's start view, tilt =
elevation): the pose graph is re-optimised with the same fixed keyframe, and
the report says how far the original keyframes moved.

One chunk = one session: wide stop, global relocalization, then the planned
grid cells that no keyframe covers yet, in serpentine order, until
``max_seconds``; the map is saved after every keyframe, so a rerun continues
where the last one stopped. Each new keyframe gets edges to every keyframe
within ``edge_radius_fov`` field of views (not only its scan neighbour), so new
rows tie into the old map, not just into each other. The return home goes via
the map (relocalize, visual goto, regular return).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz import limits
from image_guided_ptz.control import move_by, zoom_to_stop
from image_guided_ptz.mapping import KeyframeMap, find_breaks, localize, optimize_poses, relative_from_homography, render_mosaic
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.stages.common import Rig, report_dir, save_image, utc_now, write_json
from image_guided_ptz.stages.goto import NEAR_STRONG_INLIERS, confirmed_localization
from image_guided_ptz.stages.mapping import _closest_to
from image_guided_ptz.stages.setup_drive import LookSession, return_from
from image_guided_ptz.vision.align import brightness_stats

MIN_KEYFRAME_FEATURES = 60
MIN_EDGE_INLIERS = 25  # weak matches across little overlap gave 17 deg wrong edges in the simulator
MIN_LOC_INLIERS = 25
EDGE_CONSISTENCY_DEG = 3.0  # edge rotation vs. the two localized poses


def prepare_map_dir(map_dir: Path, source_map: Path | None) -> KeyframeMap:
    """Load the extension map; on first use copy the source map (never modified)."""
    if source_map is not None and map_dir.resolve() == source_map.resolve():
        raise SystemExit("the extension must not write into the source map directory")
    if not (map_dir / "map.json").exists():
        if source_map is None or not (source_map / "map.json").exists():
            raise SystemExit(f"no map in {map_dir} and no source map to copy")
        shutil.copytree(source_map, map_dir, dirs_exist_ok=False)
        m = KeyframeMap.load(map_dir)
        tilt0 = float(m.meta.get("tilt_offset_deg", 0.0) or 0.0)
        m.meta.setdefault("fixed_keyframe", _closest_to(m, 0.0, tilt0))
        m.meta["source_map"] = str(source_map)
        m.meta["source_keyframes"] = len(m.keyframes)
        m.meta["source_poses"] = [[k.pan, k.tilt] for k in m.keyframes]
        m.meta.setdefault("extend_chunks", [])
        m.save()
    m = KeyframeMap.load(map_dir)
    if "fixed_keyframe" not in m.meta:
        tilt0 = float(m.meta.get("tilt_offset_deg", 0.0) or 0.0)
        m.meta["fixed_keyframe"] = _closest_to(m, 0.0, tilt0)
    m.meta.setdefault("source_keyframes", len(m.keyframes))
    m.meta.setdefault("source_poses", [[k.pan, k.tilt] for k in m.keyframes])
    m.meta.setdefault("extend_chunks", [])
    return m


def plan_cells(m: KeyframeMap, pan_range: tuple[float, float], tilt_range: tuple[float, float],
               overlap: float = 0.3) -> list[tuple[int, int, float, float]]:
    """Grid (row, col, pan, tilt) over the ranges; top row first, serpentine."""
    step_p, step_t = (1 - overlap) * m.hfov(), (1 - overlap) * m.vfov()
    p0, p1 = sorted(pan_range)
    t_hi, t_lo = max(tilt_range), min(tilt_range)
    n_cols = max(1, math.ceil((p1 - p0) / step_p - 1e-6) + 1)
    n_rows = max(1, math.ceil((t_hi - t_lo) / step_t - 1e-6) + 1)
    cols = [p0 + k * (p1 - p0) / (n_cols - 1) for k in range(n_cols)] if n_cols > 1 else [(p0 + p1) / 2]
    rows = [t_hi - k * (t_hi - t_lo) / (n_rows - 1) for k in range(n_rows)] if n_rows > 1 else [t_hi]
    cells = []
    for ri, t in enumerate(rows):
        order = range(len(cols)) if ri % 2 == 0 else reversed(range(len(cols)))
        cells.extend((ri, ci, cols[ci], t) for ci in order)
    return cells


def covered(m: KeyframeMap, pan: float, tilt: float, overlap: float = 0.3) -> bool:
    step_p, step_t = (1 - overlap) * m.hfov(), (1 - overlap) * m.vfov()
    # at steep tilt a keyframe covers more pan: cos(tilt) widens the cell
    cos_t = max(0.2, math.cos(math.radians(tilt)))
    return any(abs(geo.wrap_deg(k.pan - pan)) * cos_t < 0.5 * step_p and abs(k.tilt - tilt) < 0.5 * step_t
               for k in m.keyframes)


def _next_cell(m: KeyframeMap, todo: list[tuple[int, int, float, float]], here: tuple[float, float],
               overlap: float) -> tuple[int, int, float, float]:
    """Frontier growth: the open cell closest to the map (so the new keyframe
    overlaps it well), among those the one nearest to the camera."""
    bucket = 0.5 * (1 - overlap) * min(m.hfov(), m.vfov())

    def key(c: tuple[int, int, float, float]) -> tuple[int, float]:
        to_map = min(geo.angular_distance((k.pan, k.tilt), (c[2], c[3])) for k in m.keyframes)
        return int(to_map / bucket), geo.angular_distance(here, (c[2], c[3]))

    return min(todo, key=key)


def _check_edge(m: KeyframeMap, a: Any, b: Any, edge: dict[str, Any]) -> dict[str, Any]:
    """Reject weak or inconsistent edges (one bad edge drags the whole graph)."""
    if not edge["success"] or edge["H"] is None:
        return {}
    if not limits.count("map.pair_inliers", edge["inliers"], MIN_EDGE_INLIERS):
        return {"success": False, "rejected": f"only {edge['inliers']} inliers"}
    rel = relative_from_homography(np.asarray(edge["H"]), (a.pan, a.tilt), m.K(), m.K())
    if rel is None:
        return {"success": False, "rejected": "not a rotation"}
    err = math.hypot(geo.wrap_deg(a.pan + rel[0] - b.pan), a.tilt + rel[1] - b.tilt)
    if limits.over("map.pair_pose", err, EDGE_CONSISTENCY_DEG, strict=True):
        return {"success": False, "rejected": f"disagrees with the localized poses by {err:.1f} deg"}
    return {}


def source_drift(m: KeyframeMap) -> dict[str, Any]:
    src = m.meta.get("source_poses") or []
    d = [geo.angular_distance((k.pan, k.tilt), (p[0], p[1])) for k, p in zip(m.keyframes, src, strict=False)]
    return {"n": len(d), "max_deg": float(max(d)) if d else 0.0, "median_deg": float(np.median(d)) if d else 0.0}


ATTEMPTS_FILE = "extend_attempts.json"


def _cell_key(pan: float, tilt: float) -> str:
    return f"{pan:.2f},{tilt:.2f}"


def load_attempts(map_dir: Path) -> dict[str, Any]:
    """Cells tried in earlier chunks and the end stops found there.

    Real setup run: on the distorted far left (the camera looks at a near
    wall) a new keyframe does not land in its planned cell, so the
    cell never counts as covered; every chunk tried it again and added
    duplicates (11 keyframes, 3 cells). A cell is now tried once."""
    f = map_dir / ATTEMPTS_FILE
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"cells": {}, "pan_limits": [None, None], "tilt_floor": None}


def _save_attempts(map_dir: Path, att: dict[str, Any]) -> None:
    tmp = map_dir / (ATTEMPTS_FILE + ".tmp")
    tmp.write_text(json.dumps(att, indent=1) + "\n", encoding="utf-8")
    tmp.replace(map_dir / ATTEMPTS_FILE)


def run_map_extend(
    rig: Rig,
    model: MotionModel,
    *,
    map_dir: Path,
    source_map: Path | None,
    pan_range: tuple[float, float],
    tilt_range: tuple[float, float],
    overlap: float = 0.3,
    edge_radius_fov: float = 0.8,
    reach_fov: float = 0.75,
    max_seconds: float | None = None,
    max_cells: int | None = None,
    drift_warn_deg: float = 0.5,
    sim: bool = False,
    out: Path | None = None,
) -> dict[str, Any]:
    out_dir = out or report_dir("map_extend", sim=sim)
    m = prepare_map_dir(map_dir, source_map)
    fixed = int(m.meta["fixed_keyframe"])
    n_before = len(m.keyframes)
    cells = plan_cells(m, pan_range, tilt_range, overlap)
    report: dict[str, Any] = {"stage": "map_extend", "started_utc": utc_now(), "map_dir": str(map_dir),
                              "pan_range": list(pan_range), "tilt_range": list(tilt_range), "overlap": overlap,
                              "fixed_keyframe": fixed, "keyframes_before": n_before, "cells_planned": len(cells)}
    added: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    att = load_attempts(map_dir)
    pl = att.get("pan_limits") or [None, None]
    reach = {"pan": [pl[0] if pl[0] is not None else -math.inf, pl[1] if pl[1] is not None else math.inf],
              "tilt_floor": att["tilt_floor"] if att.get("tilt_floor") is not None else -math.inf}

    def remember(pan: float, tilt: float, result: str) -> None:
        att["cells"][_cell_key(pan, tilt)] = result
        att["pan_limits"] = [v if math.isfinite(v) else None for v in reach["pan"]]
        att["tilt_floor"] = reach["tilt_floor"] if math.isfinite(reach["tilt_floor"]) else None
        _save_attempts(map_dir, att)

    home_ctx: dict[str, Any] = {}
    t_wall = time.monotonic()
    with LookSession.for_model(rig.driver, rig.frames, name="map_extend", clock=rig.clock, model=model,
                               home_fn=lambda s: return_from(s, m, model, home_ctx.get("start_pose"),
                                                             home_ctx.get("here"))) as s:
        t0 = s.clock.now()
        wide = zoom_to_stop(s, -1)
        if not wide.get("chain_gap"):  # a gap leaves the zoom unknown, not wrong
            s.start_zoom_estimate = math.exp(-wide["total_ln_scale"]) if wide["total_ln_scale"] else 1.0
        # the setup starts at the view its map begins with; anywhere else the whole map is searched
        loc, _ = confirmed_localization(s, m, (0.0, float(m.meta.get("tilt_offset_deg", 0.0) or 0.0)), where="extend:start")
        report["start_localization"] = loc.to_dict()
        if not loc.success:
            report["error"] = "start view not in the map (global relocalization failed)"
        else:
            home_ctx["start_pose"] = (loc.pan, loc.tilt)
            here = home_ctx["here"] = (loc.pan, loc.tilt)
            todo = [c for c in cells if not covered(m, c[2], c[3], overlap) and _cell_key(c[2], c[3]) not in att["cells"]]
            report["cells_todo"] = len(todo)
            report["cells_tried_before"] = len(att["cells"])
            while todo:
                ri, ci, pan, tilt = _next_cell(m, todo, here, overlap)
                # frontier only: a cell farther than ``reach_fov`` from every keyframe cannot be
                # localized yet (real camera: 29 such visits in one chunk, all skipped). Stop the
                # chunk; the next one starts from the grown map.
                to_map = min(geo.angular_distance((k.pan, k.tilt), (pan, tilt)) for k in m.keyframes)
                if to_map > reach_fov * m.hfov():
                    report["stopped"] = "frontier exhausted"
                    break
                todo.remove((ri, ci, pan, tilt))
                if max_seconds is not None and s.clock.now() - t0 > max_seconds:
                    report["stopped"] = "max_seconds"
                    break
                if max_cells is not None and len(added) + len(skipped) >= max_cells:
                    report["stopped"] = "max_cells"
                    break
                if not reach["pan"][0] <= pan <= reach["pan"][1] or tilt < reach["tilt_floor"]:
                    skipped.append({"row": ri, "col": ci, "pan": pan, "tilt": tilt, "reason": "beyond an end stop"})
                    remember(pan, tilt, "beyond an end stop")
                    continue
                remember(pan, tilt, "tried")  # before the move: a kill mid-move does not make it retry forever
                if covered(m, pan, tilt, overlap):  # a keyframe of this chunk landed close enough
                    continue
                mv = move_by(s, model, geo.wrap_deg(pan - here[0]), tilt - here[1], tilt_deg=here[1],
                             label=f"extend:{ri},{ci}")
                dr = (here[0] + mv["predicted_deg"]["pan"], here[1] + mv["predicted_deg"]["tilt"])
                for axis, d in mv["stalled"].items():
                    if axis == "pan":
                        reach["pan"][1 if d > 0 else 0] = dr[0]
                    elif d < 0:
                        reach["tilt_floor"] = dr[1]
                home_ctx["here"] = dr
                frame = s.rested_frame()
                feats = s.aligner.extract(frame.image)
                long_move = (abs(geo.wrap_deg(pan - here[0])) * math.cos(math.radians(here[1])) > 0.5 * m.hfov()
                             or abs(tilt - here[1]) > 0.5 * m.vfov())
                loc = localize(m, s.aligner, frame.image, prior=dr, radius_deg=1.2 * m.hfov(), max_candidates=6,
                               current_features=feats)
                # dead reckoning over more than half an image is not trusted: there only a strong
                # match near it counts (as for every long drive), else the whole map decides
                if not loc.success or (long_move and not limits.count("localize.strong", loc.inliers, NEAR_STRONG_INLIERS)):
                    whole = localize(m, s.aligner, frame.image, current_features=feats)
                    loc = whole if whole.success else loc
                if len(feats) < MIN_KEYFRAME_FEATURES or not loc.success or loc.inliers < MIN_LOC_INLIERS:
                    here = home_ctx["here"] = (loc.pan, loc.tilt) if loc.success else dr
                    reason = ("textureless" if len(feats) < MIN_KEYFRAME_FEATURES else
                              "not localized" if not loc.success else "weak localization")
                    skipped.append({"row": ri, "col": ci, "pan": pan, "tilt": tilt, "features": len(feats),
                                    "localized": loc.success, "loc_inliers": loc.inliers, "reason": reason})
                    s.log("extend_skip", **skipped[-1])
                    remember(pan, tilt, reason)
                    continue
                stats = brightness_stats(frame.image)
                kf = m.add(frame.image, feats, loc.pan, loc.tilt, captured_utc=utc_now(), brightness=stats["mean"],
                           dr_pan=dr[0], dr_tilt=dr[1])  # row/col stay None: not part of the source map's grid
                n_edges = 0
                for nb in m.keyframes[:-1]:
                    if geo.angular_distance((nb.pan, nb.tilt), (kf.pan, kf.tilt)) > edge_radius_fov * m.hfov():
                        continue
                    r = s.aligner.align_features(m.features(nb), feats)
                    edge = {"i": nb.id, "j": kf.id, "success": bool(r.success), "inliers": int(r.inliers or 0),
                            "quality": float(r.quality),
                            "H": np.asarray(r.homography).tolist() if r.success and r.homography is not None else None}
                    edge.update(_check_edge(m, nb, kf, edge))
                    m.edges.append(edge)
                    n_edges += int(edge["success"])
                added.append({"id": kf.id, "row": ri, "col": ci, "planned": [pan, tilt], "pose": [kf.pan, kf.tilt],
                              "edges_matched": n_edges, "loc_inliers": loc.inliers, "brightness": stats["mean"]})
                s.log("extend_keyframe", **added[-1])
                here = home_ctx["here"] = (kf.pan, kf.tilt)
                m.save()  # resumable: every keyframe is on disk before the next move
                remember(pan, tilt, f"keyframe {kf.id}")
            report["limits_found"] = {"pan": [v if math.isfinite(v) else None for v in reach["pan"]],
                                      "tilt_floor": reach["tilt_floor"] if math.isfinite(reach["tilt_floor"]) else None}
            if added:
                report["pose_graph"] = optimize_poses(m, fixed=fixed)
            drift = source_drift(m)
            report["source_keyframe_drift"] = drift
            if limits.over("map.drift", drift["max_deg"], drift_warn_deg, strict=True):
                report["warning"] = (f"original keyframes moved up to {drift['max_deg']:.2f} deg after re-optimisation: "
                                     "poses defined on the source map (home.json) may need re-checking")
            report["breaks"] = find_breaks(m)  # named here, looked into when the whole map is made (setup)
            m.meta["extend_chunks"] = list(m.meta.get("extend_chunks", [])) + [
                {"utc": report["started_utc"], "added": len(added), "skipped": len(skipped)}]
            m.save()
            if added:
                save_image(map_dir / "mosaic.jpg", render_mosaic(m))  # data/ only: may show neighbours
            # best estimate of where we are, for the return home
            s.pose_estimate = (geo.wrap_deg(here[0] - home_ctx["start_pose"][0]), here[1] - home_ctx["start_pose"][1])
    report["added"] = added
    report["skipped"] = skipped
    report["return_home"] = {k: v for k, v in (s.home_result or {}).items() if k != "history"}
    report["seconds"] = time.monotonic() - t_wall
    report["finished_utc"] = utc_now()
    att = load_attempts(map_dir)
    remaining = [c for c in cells if not covered(m, c[2], c[3], overlap) and _cell_key(c[2], c[3]) not in att["cells"]]
    uncovered_tried = [c for c in cells if not covered(m, c[2], c[3], overlap) and _cell_key(c[2], c[3]) in att["cells"]]
    report["summary"] = {
        "keyframes_before": n_before,
        "keyframes_after": len(m.keyframes),
        "added": len(added),
        "skipped": len(skipped),
        "skipped_reasons": sorted({x["reason"] for x in skipped}),
        "cells_remaining": len(remaining),
        "cells_tried_not_covered": len(uncovered_tried),
        "stopped": report.get("stopped"),
        "source_keyframe_drift": report.get("source_keyframe_drift"),
        "pose_graph_residual_deg_max": (report.get("pose_graph") or {}).get("edge_residual_deg_max"),
        "warning": report.get("warning"),
        "breaks": len(report.get("breaks") or []),
        "error": report.get("error"),
        "return_home_ok": report["return_home"].get("ok"),
        "return_home_final": report["return_home"].get("final_check"),
        "seconds": report["seconds"],
    }
    write_json(out_dir / f"map_extend_{report['started_utc'].replace(':', '')}.json", report)
    return report
