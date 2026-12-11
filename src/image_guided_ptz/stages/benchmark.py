"""Stage 6 - benchmark: random goto trials at wide zoom and zoomed in.

Each trial records success, the final error as a fraction of the field of
view, the open-loop (dead-reckoning-only) error after the coarse move,
corrections, pulses and seconds. Every ``repeat_every`` trials the first target
is visited again (repeatability over the session). Dead-reckoning drift: the
pose predicted from all pulses of the session vs the localized pose.

Runs can be split into several sessions (``--trials 15``); ``summarize_runs``
pools all runs found in the report directory.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz.config import DATA_DIR
from image_guided_ptz.control import predicted_net_motion, zoom_to_stop
from image_guided_ptz.mapping import KeyframeMap, localize
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import SafetyAbort, Session
from image_guided_ptz.stages.common import Rig, report_dir, save_image, utc_now, write_json
from image_guided_ptz.stages.goto import _set_pose_estimate, goto_pose, map_return_home
from image_guided_ptz.vision.align import brightness_stats


def load_inputs(sim: bool = False, map_dir: Path | None = None) -> tuple[KeyframeMap, MotionModel]:
    from image_guided_ptz.stages.calibrate import CALIBRATION_FILE

    map_dir = map_dir or (DATA_DIR / ("sim_map" if sim else "map"))
    if not (map_dir / "map.json").exists():
        raise SystemExit(f"no map in {map_dir}: run `image-guided-ptz map` first")
    if not CALIBRATION_FILE.exists():
        raise SystemExit("no calibration: run `image-guided-ptz calibrate` first")
    return KeyframeMap.load(map_dir), MotionModel.load(CALIBRATION_FILE)


def random_target(m: KeyframeMap, rng: random.Random, inner: float = 0.7) -> tuple[float, float]:
    """Uniform over keyframes, then over the keyframe's central area, restricted to
    the range spanned by keyframe centres (anything beyond was not reachable:
    e.g. above the upper tilt stop)."""
    pans = [k.pan for k in m.keyframes]
    tilts = [k.tilt for k in m.keyframes]
    for _ in range(200):
        kf = rng.choice(m.keyframes)
        u = m.width * (0.5 + inner * (rng.random() - 0.5))
        v = m.height * (0.5 + inner * (rng.random() - 0.5))
        pan, tilt = m.pose_of_pixel(kf, u, v)
        if min(pans) <= pan <= max(pans) and min(tilts) <= tilt <= max(tilts):
            return pan, tilt
    return m.keyframes[0].pan, m.keyframes[0].tilt


def run_benchmark(
    rig: Rig,
    *,
    trials: int | None = None,
    zoom_trials: int | None = None,
    zoom_level: float = 3.0,
    sim: bool = False,
    seed: int | None = None,
    m: KeyframeMap | None = None,
    model: MotionModel | None = None,
    out: Path | None = None,
    repeat_every: int = 10,
    max_seconds: float | None = None,
) -> dict[str, Any]:
    if m is None or model is None:
        m2, model2 = load_inputs(sim=sim)
        m = m or m2
        model = model or model2
    trials = 50 if trials is None else trials
    zoom_trials = 20 if zoom_trials is None else zoom_trials
    out = out or report_dir("benchmark", sim=sim)
    run_id = utc_now().replace(":", "").replace("-", "")
    seed = seed if seed is not None else int(time.time()) % 100000
    rng = random.Random(seed)
    settle = max(1.0, float(model.notes.get("settle_s", 1.5) or 1.5))
    report: dict[str, Any] = {"stage": "benchmark", "run_id": run_id, "seed": seed, "started_utc": utc_now(),
                              "rig": rig.info, "zoom_level": zoom_level, "trials": []}
    t_run = time.monotonic()
    home_ctx: dict[str, Any] = {}
    with Session(rig.driver, rig.frames, name="benchmark", clock=rig.clock, settle_s=settle,
                 home_fn=lambda s: map_return_home(s, m, model, home_ctx.get("start_pose"))) as session:
        report["start_brightness"] = brightness_stats(session.start_frame.image)
        wide = zoom_to_stop(session, -1)
        if not wide.get("chain_gap"):  # a gap leaves the zoom unknown, not wrong
            session.start_zoom_estimate = math.exp(-wide["total_ln_scale"]) if wide["total_ln_scale"] else 1.0
        frame = session.settled_or_new()
        loc0 = localize(m, session.aligner, frame.image)
        report["start_localization"] = loc0.to_dict()
        if not loc0.success:
            raise SafetyAbort("global relocalization of the start view failed")
        start_pose = (loc0.pan, loc0.tilt)
        home_ctx["start_pose"] = start_pose
        pose = start_pose
        n_pulses_start = len(session.pulses)
        first_target: tuple[float, float] | None = None
        plan: list[tuple[str, float]] = [("wide", 1.0)] * trials + [("zoom", zoom_level)] * zoom_trials
        try:
            for idx, (mode, zoom) in enumerate(plan):
                if max_seconds is not None and time.monotonic() - t_run > max_seconds:
                    report["stopped_early"] = f"time budget {max_seconds:.0f}s"
                    break
                repeat = mode == "wide" and first_target is not None and idx > 0 and idx % repeat_every == 0
                target = first_target if repeat else random_target(m, rng)
                assert target is not None
                if first_target is None:
                    first_target = target
                brightness = brightness_stats(session.settled_or_new().image)["mean"]
                if brightness < session.min_brightness + 10:
                    report["stopped_early"] = f"getting dark (mean brightness {brightness:.0f})"
                    break
                res = goto_pose(session, m, model, target, current=pose, zoom_target=zoom)
                res.update({"index": idx, "mode": mode, "repeat_of_first": repeat, "brightness": brightness})
                # dead-reckoning drift: all pulses of the wide part vs localized pose
                if mode == "wide" and res.get("final_localization", {}).get("success"):
                    net_deg, _ = predicted_net_motion(session, model)
                    dr_pose = (start_pose[0] + net_deg["pan"], start_pose[1] + net_deg["tilt"])
                    fl = res["final_localization"]
                    res["session_dr_drift_deg"] = geo.angular_distance(dr_pose, (fl["pan"], fl["tilt"]))
                    res["session_pulses"] = len(session.pulses) - n_pulses_start
                report["trials"].append(_slim(res))
                if idx < 3 or idx % 10 == 0:
                    save_image(out / f"run_{run_id}_trial_{idx:03d}.jpg", session.settled_or_new().image, max_width=480)
                pose = tuple(res["pose_after"]) if res.get("pose_after") else target
                if mode == "zoom":
                    zoom_to_stop(session, -1)
                session.log("trial", index=idx, mode=mode, ok=res.get("ok"), error_fov=res.get("final_error_fov"),
                            dr_error_fov=res.get("dr_only_error_fov"), seconds=res.get("seconds"))
        except SafetyAbort as exc:  # keep the trials done so far; the session still returns home
            report["aborted"] = str(exc)
            session.log("benchmark_aborted", reason=str(exc))
        _set_pose_estimate(session, m, {"pose_after": list(pose)}, start_pose=start_pose)
    report["return_home"] = {k: v for k, v in (session.home_result or {}).items() if k != "history"}
    report["seconds"] = time.monotonic() - t_run
    report["finished_utc"] = utc_now()
    report["summary"] = summarize(report["trials"])
    report["summary"]["return_home_ok"] = report["return_home"].get("ok")
    report["summary"]["return_home_final"] = report["return_home"].get("final_check")
    write_json(out / f"run_{run_id}.json", report)
    pooled = summarize_runs(out)
    write_json(out / "summary.json", pooled)
    report["pooled"] = pooled
    return report


_HISTORY_KEYS = ("iteration", "success", "quality", "dx", "dy", "scale", "pan_ms", "pan_dir", "pan_kind",
                 "pan_predicted_px", "tilt_ms", "tilt_dir", "tilt_kind", "tilt_predicted_px", "zoom_ms", "backoff",
                 "response", "gain")


def _slim(res: dict[str, Any]) -> dict[str, Any]:
    """Keep the alignment histories, but only the fields needed to analyse failures."""
    out = {}
    for k, v in res.items():
        if k.endswith("history") and isinstance(v, list):
            out[k] = [{kk: e[kk] for kk in _HISTORY_KEYS if kk in e} for e in v]
        else:
            out[k] = v
    return out


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=float)
    return {"n": int(a.size), "median": float(np.median(a)), "mean": float(np.mean(a)), "p90": float(np.percentile(a, 90)),
            "max": float(np.max(a)), "min": float(np.min(a))}


def summarize(trials: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in ("wide", "zoom"):
        t = [x for x in trials if x.get("mode") == mode]
        if not t:
            continue
        out[mode] = {
            "trials": len(t),
            "success_rate": sum(1 for x in t if x.get("ok")) / len(t),
            "final_error_fov": _stats([x["final_error_fov"] for x in t if x.get("final_error_fov") is not None]),
            "final_error_deg": _stats([x["final_error_deg"] for x in t if x.get("final_error_deg") is not None]),
            "dr_only_error_fov": _stats([x["dr_only_error_fov"] for x in t if x.get("dr_only_error_fov") is not None]),
            "dr_only_error_deg": _stats([x["dr_only_error_deg"] for x in t if x.get("dr_only_error_deg") is not None]),
            "final_map_error_deg": _stats([x["final_map_error_deg"] for x in t if x.get("final_map_error_deg") is not None]),
            "iterations": _stats([x["iterations"] for x in t if x.get("iterations") is not None]),
            "pulses": _stats([x["pulses"] for x in t if x.get("pulses") is not None]),
            "seconds": _stats([x["seconds"] for x in t if x.get("seconds") is not None]),
            "lost": sum(1 for x in t if (x.get("visual") or {}).get("status") == "lost"),
            "status_counts": _counts([(x.get("visual_zoom") or x.get("visual") or {}).get("status") for x in t]),
        }
    rep = [x for x in trials if x.get("repeat_of_first")]
    if rep:
        out["repeat_first_target_error_fov"] = [x.get("final_error_fov") for x in rep]
    drift = [(x["session_pulses"], x["session_dr_drift_deg"]) for x in trials if x.get("session_dr_drift_deg") is not None]
    if drift:
        out["session_dr_drift"] = {"first": drift[0], "last": drift[-1], "max_deg": max(d for _, d in drift)}
    return out


def _counts(values: list[Any]) -> dict[str, int]:
    c: dict[str, int] = {}
    for v in values:
        c[str(v)] = c.get(str(v), 0) + 1
    return c


def summarize_runs(out: Path) -> dict[str, Any]:
    trials: list[dict[str, Any]] = []
    runs = []
    for path in sorted(out.glob("run_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        runs.append({"run_id": data.get("run_id"), "trials": len(data.get("trials", [])),
                     "return_home_ok": (data.get("return_home") or {}).get("ok"),
                     "drift": (data.get("summary") or {}).get("session_dr_drift")})
        trials.extend(data.get("trials", []))
    return {"runs": runs, "pooled": summarize(trials)}
