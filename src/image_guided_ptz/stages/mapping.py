"""Stage 3 - map: scan a pan/tilt range at the wide zoom stop into keyframes.

Grid with ~30 % overlap, serpentine order, end stops detected visually. Each
keyframe stores a downscaled image, features, the dead-reckoned pose and the
visual-odometry pose; a pose graph over all neighbour edges gives the final
poses. A loop-closure visit to the first keyframe measures how far dead
reckoning drifted over the whole scan.
"""

from __future__ import annotations

import math
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz.config import DATA_DIR
from image_guided_ptz.control import AlignConfig, move_by, return_home, visual_align, zoom_to_stop
from image_guided_ptz.mapping import KeyframeMap, optimize_poses, relative_from_homography, render_mosaic
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Session
from image_guided_ptz.stages.common import Rig, report_dir, save_image, utc_now, write_json
from image_guided_ptz.vision.align import FeatureAligner, brightness_stats

MAP_DIR = DATA_DIR / "map"


def grid_offsets(half_span_deg: float, step_deg: float) -> list[float]:
    n = max(0, math.ceil(half_span_deg / step_deg - 1e-6))
    step = half_span_deg / n if n else step_deg
    return [k * step for k in range(-n, n + 1)]


def run_mapping(
    rig: Rig,
    *,
    model: MotionModel | None = None,
    quick: bool = False,
    sim: bool = False,
    out: Path | None = None,
    map_dir: Path | None = None,
    pan_half_span_deg: float | None = None,
    tilt_span_deg: float | None = None,
    overlap: float = 0.3,
) -> dict[str, Any]:
    from image_guided_ptz.stages.calibrate import CALIBRATION_FILE

    if model is None and CALIBRATION_FILE.exists() and not sim:
        model = MotionModel.load(CALIBRATION_FILE)
    if model is None or model.source == "prior":
        raise RuntimeError("stage 3 needs a calibration (run `image-guided-ptz calibrate` first)")
    out = out or report_dir("map", sim=sim)
    map_dir = map_dir or (DATA_DIR / ("sim_map" if sim else "map"))
    if (map_dir / "map.json").exists():  # keep older maps
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        shutil.move(str(map_dir), str(map_dir.with_name(f"{map_dir.name}_{stamp}")))
    aligner = FeatureAligner()
    probe = rig.frames.read()
    width, height = probe.width, probe.height
    hf = geo.hfov_deg(model.focal_wide_px, width)
    vf = 2 * math.degrees(math.atan(height / 2 / model.focal_wide_px))
    pan_half = pan_half_span_deg if pan_half_span_deg is not None else (hf if quick else 1.5 * hf)
    tilt_span = tilt_span_deg if tilt_span_deg is not None else (vf if quick else 1.5 * vf)
    step_p, step_t = (1 - overlap) * hf, (1 - overlap) * vf
    cols = grid_offsets(pan_half, step_p)
    n_rows = max(1, math.ceil(tilt_span / step_t - 1e-6) + 1)
    rows = [-k * (tilt_span / (n_rows - 1) if n_rows > 1 else 0.0) for k in range(n_rows)]
    report: dict[str, Any] = {
        "stage": "map", "started_utc": utc_now(), "rig": rig.info, "hfov_deg": hf, "vfov_deg": vf,
        "overlap": overlap, "pan_offsets": cols, "tilt_offsets": rows, "model_source": model.source,
    }
    m = KeyframeMap(map_dir, model.focal_wide_px, width, height)
    t_start = time.monotonic()
    settle = max(1.0, float(model.notes.get("settle_s", 1.5) or 1.5))
    with Session(rig.driver, rig.frames, name="map", clock=rig.clock, aligner=aligner, settle_s=settle,
                 home_fn=lambda s: return_home(s, model)) as session:
        report["start_brightness"] = brightness_stats(session.start_frame.image)
        wide = zoom_to_stop(session, -1)
        if not wide.get("chain_gap"):  # a gap leaves the zoom unknown, not wrong
            session.start_zoom_estimate = math.exp(-wide["total_ln_scale"]) if wide["total_ln_scale"] else 1.0
        report["zoom_to_wide"] = {k: v for k, v in wide.items() if k != "chain"}
        tilt0 = model.tilt_offset_deg
        dr = [0.0, tilt0]  # dead-reckoned pose (pan relative to start, tilt absolute)
        # the start view's pose is known exactly (pan 0 by definition): the first keyframe
        # is registered against it by vision. Earlier it took its dead-reckoned
        # pose, and every later keyframe (registered against its neighbour) inherited the
        # first leg's error as a constant offset - 6 deg in a setup test, where the seed
        # row's middle keyframe then sat 6 deg beside the start (home) view
        start_feats = aligner.extract(session.settled_or_new().image)
        pan_limits = [-math.inf, math.inf]
        tilt_floor = -math.inf
        by_cell: dict[tuple[int, int], int] = {}
        moves: list[dict[str, Any]] = []
        for ri, t_off in enumerate(rows):
            target_tilt = tilt0 + t_off
            if target_tilt < tilt_floor:
                break
            order = list(range(len(cols))) if ri % 2 == 0 else list(reversed(range(len(cols))))
            for ci in order:
                target_pan = cols[ci]
                if not pan_limits[0] <= target_pan <= pan_limits[1]:
                    continue
                mv = move_by(session, model, target_pan - dr[0], target_tilt - dr[1], label=f"map:{ri},{ci}")
                dr[0] += mv["predicted_deg"]["pan"]
                dr[1] += mv["predicted_deg"]["tilt"]
                moves.append({"row": ri, "col": ci, **{k: v for k, v in mv.items() if k != "chunks"}, "n_chunks": len(mv["chunks"])})
                if "pan" in mv["stalled"]:
                    d = mv["stalled"]["pan"]
                    if d > 0:
                        pan_limits[1] = dr[0]
                    else:
                        pan_limits[0] = dr[0]
                if "tilt" in mv["stalled"] and mv["stalled"]["tilt"] < 0:
                    tilt_floor = dr[1]
                frame = session.settled_or_new()
                feats = aligner.extract(frame.image)
                stats = brightness_stats(frame.image)
                kf = m.add(frame.image, feats, dr[0], dr[1], captured_utc=utc_now(), brightness=stats["mean"],
                           dr_pan=dr[0], dr_tilt=dr[1], row=ri, col=ci)
                # edges: previous keyframe in scan order and the neighbour in the row above
                neighbours = []
                if len(m.keyframes) > 1:
                    neighbours.append(m.keyframes[-2])
                above = by_cell.get((ri - 1, ci))
                if above is not None and m.keyframes[above] not in neighbours:
                    neighbours.append(m.keyframes[above])
                vo_pose = None
                for nb in neighbours:
                    r = aligner.align_features(m.features(nb), feats)
                    edge = {"i": nb.id, "j": kf.id, "success": bool(r.success), "inliers": int(r.inliers or 0),
                            "quality": float(r.quality), "H": np.asarray(r.homography).tolist() if r.success and r.homography is not None else None}
                    m.edges.append(edge)
                    if r.success and r.homography is not None and vo_pose is None:
                        rel = relative_from_homography(r.homography, (nb.pan, nb.tilt), m.K(), m.K())
                        if rel is not None:
                            vo_pose = (nb.pan + rel[0], nb.tilt + rel[1])
                if vo_pose is None and len(m.keyframes) == 1 and abs(dr[0]) < 0.75 * hf and abs(dr[1] - tilt0) < 0.75 * vf:
                    # only with an expected overlap, enough inliers and agreement with dead
                    # reckoning (a 60 deg seed column once matched the start view spuriously:
                    # 9 inliers, tilt +29 deg); otherwise the dead-reckoned pose as before
                    r = aligner.align_features(start_feats, feats)
                    first: dict[str, Any] = {"dr": list(dr), "inliers": int(r.inliers or 0), "used": False}
                    if r.success and r.homography is not None and (r.inliers or 0) >= 20:
                        rel = relative_from_homography(r.homography, (0.0, tilt0), m.K(), m.K())
                        if rel is not None:
                            cand = (rel[0], tilt0 + rel[1])
                            first["vo"] = list(cand)
                            if abs(cand[0] - dr[0]) <= 0.25 * hf and abs(cand[1] - dr[1]) <= 0.25 * vf:
                                vo_pose = cand
                                first["used"] = True
                    report["first_keyframe_from_start_view"] = first
                if vo_pose is not None:
                    kf.pan, kf.tilt = vo_pose
                by_cell[(ri, ci)] = kf.id
                session.log("keyframe", id=kf.id, row=ri, col=ci, dr=list(dr), vo=list(vo_pose) if vo_pose else None,
                            brightness=stats["mean"])
        report["moves"] = moves
        report["pan_limits_found"] = [v if math.isfinite(v) else None for v in pan_limits]
        report["tilt_floor_found"] = tilt_floor if math.isfinite(tilt_floor) else None
        vo_poses = [(k.pan, k.tilt) for k in m.keyframes]
        graph = optimize_poses(m, fixed=_closest_to(m, 0.0, tilt0))
        report["pose_graph"] = graph
        # per keyframe: dead reckoning vs refined pose (accumulated DR error over the scan)
        rows_out = []
        for k, vo in zip(m.keyframes, vo_poses, strict=True):
            rows_out.append({
                "id": k.id, "row": k.row, "col": k.col, "pan": k.pan, "tilt": k.tilt,
                "dr_minus_refined_deg": [k.dr_pan - k.pan, k.dr_tilt - k.tilt],
                "vo_minus_refined_deg": [vo[0] - k.pan, vo[1] - k.tilt],
            })
        report["keyframes"] = rows_out
        # loop closure: visually return to keyframe 0 and compare with dead reckoning
        kf0 = m.keyframes[0]
        mv = move_by(session, model, kf0.pan - dr[0], kf0.tilt - dr[1], detect_stall=False, label="map:loop")
        dr[0] += mv["predicted_deg"]["pan"]
        dr[1] += mv["predicted_deg"]["tilt"]
        first = session.settled_or_new()
        r0 = aligner.align(m.image(kf0), first.image)
        open_loop_px = [r0.pixel_dx, r0.pixel_dy] if r0.success else None
        res = visual_align(session, m.image(kf0), model, cfg=AlignConfig(match_zoom=False), tilt_deg=kf0.tilt, label="map:loop")
        dr_after_align = list(dr)  # visual pulses are not added: compare the open-loop estimate
        # best estimate of where we are now, for the return home
        ppd = model.px_per_deg()
        if res.get("final_dx") is not None and res["status"] != "lost":
            here = (kf0.pan - res["final_dx"] / ppd, kf0.tilt + res["final_dy"] / ppd)
        else:
            here = (dr[0], dr[1])
        session.pose_estimate = (here[0], here[1] - tilt0)
        report["loop_closure"] = {
            "pulses_in_scan": len(session.pulses),
            "open_loop_error_px": open_loop_px,
            "open_loop_error_deg": [v / model.px_per_deg() for v in open_loop_px] if open_loop_px else None,
            "visual_align": {k: v for k, v in res.items() if k != "history"},
            "dr_pose_when_back": dr_after_align,
        }
        m.meta = {
            "created_utc": utc_now(), "tilt_offset_deg": tilt0, "hfov_deg": hf, "vfov_deg": vf,
            "overlap": overlap, "model_source": model.source, "start_zoom_estimate": session.start_zoom_estimate,
        }
        m.save()
        mosaic = render_mosaic(m)
        save_image(out / "mosaic_preview.jpg", _downscale(mosaic, 1400))
        save_image(map_dir / "mosaic.jpg", mosaic)
    report["return_home"] = {k: v for k, v in (session.home_result or {}).items() if k != "history"}
    report["seconds"] = time.monotonic() - t_start
    report["finished_utc"] = utc_now()
    report["summary"] = {
        "keyframes": len(m.keyframes),
        "edges": len(m.edges),
        "edges_matched": sum(1 for e in m.edges if e["success"]),
        "pose_graph": graph,
        "dr_error_deg_max": float(np.max([np.hypot(*r["dr_minus_refined_deg"]) for r in rows_out])) if rows_out else None,
        "dr_error_deg_median": float(np.median([np.hypot(*r["dr_minus_refined_deg"]) for r in rows_out])) if rows_out else None,
        "loop_closure_open_loop_deg": report["loop_closure"]["open_loop_error_deg"],
        "pan_limits_found": report["pan_limits_found"],
        "tilt_floor_found": report["tilt_floor_found"],
        "seconds": report["seconds"],
        "return_home_ok": report["return_home"].get("ok"),
        "return_home_final": report["return_home"].get("final_check"),
    }
    write_json(out / "map.json", report)
    return report


def _closest_to(m: KeyframeMap, pan: float, tilt: float) -> int:
    return min(m.keyframes, key=lambda k: geo.angular_distance((k.dr_pan or k.pan, k.dr_tilt or k.tilt), (pan, tilt))).id


def _downscale(img: np.ndarray, max_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    return cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
