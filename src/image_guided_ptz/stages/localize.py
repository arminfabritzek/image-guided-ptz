"""Stage 4 - localization against the keyframe map (offline, no camera motion).

* global relocalization: every keyframe is localized against the map without
  itself (leave-one-out) and compared with its pose-graph pose;
* local mode: the same with a dead-reckoning-like prior perturbed by a random
  error of up to ``prior_error_deg`` (only keyframes near the prior are tried);
* the online localizations recorded during the benchmark (start of each
  session, after every coarse move, after every visual correction) are pooled.
"""

from __future__ import annotations

import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz.mapping import Keyframe, KeyframeMap, localize
from image_guided_ptz.stages.common import Rig, report_dir, utc_now, write_json
from image_guided_ptz.vision.align import FeatureAligner, Features


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=float)
    return {"n": int(a.size), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)), "max": float(a.max())}


# Pictures looked for at once. The matching runs in OpenCV and numpy, which let other threads
# work; four cover the small computers this package runs on and leave a desktop usable.
EVALUATE_WORKERS = 4


class _Stopped(RuntimeError):
    pass


class _StoppableAligner(FeatureAligner):
    """Gives up before the next comparison once ``stop`` is set: a stop request then waits
    for one pair of pictures, not for a search of the whole map."""

    def __init__(self, stop: threading.Event) -> None:
        super().__init__()
        self._stop = stop

    def _match(self, ref: Features, cur: Features) -> list[Any]:
        if self._stop.is_set():
            raise _Stopped("evaluation stopped")
        return super()._match(ref, cur)


def evaluate_map(m: KeyframeMap, *, prior_error_deg: float = 5.0, seed: int = 0,
                 sample: int | None = None, workers: int | None = None) -> dict[str, Any]:
    """Leave-one-out relocalization of every keyframe (or of a seeded random
    sample of ``sample`` keyframes, each still matched against the whole map:
    a real setup map of 116 keyframes took more than 10 minutes). ``workers`` keyframes
    at once (default: one per processor core, at most ``EVALUATE_WORKERS``); the result
    does not depend on it, except the measured seconds."""
    stop = threading.Event()
    aligner = _StoppableAligner(stop)
    rng = random.Random(seed)
    tested = list(m.keyframes)
    if sample is not None and sample < len(tested):
        tested = sorted(random.Random(seed).sample(tested, sample), key=lambda k: k.id)
    # drawn in order, whatever finishes first
    priors = [(kf.pan + rng.uniform(-prior_error_deg, prior_error_deg),
               kf.tilt + rng.uniform(-prior_error_deg, prior_error_deg)) for kf in tested]
    for kf in m.keyframes:
        m.features(kf)  # loaded once, before the threads share them

    def test(kf: Keyframe, shape: tuple[int, ...], feats: Features, prior: tuple[float, float]) -> dict[str, Any]:
        img = np.broadcast_to(np.uint8(0), shape)  # with the features given, only the size is used
        g = localize(m, aligner, img, exclude={kf.id}, current_features=feats)
        loc = localize(m, aligner, img, prior=prior, exclude={kf.id}, current_features=feats)
        row: dict[str, Any] = {"id": kf.id, "global": g.to_dict(), "local": loc.to_dict(), "prior": list(prior)}
        if g.success:
            row["global_error_deg"] = geo.angular_distance((g.pan, g.tilt), (kf.pan, kf.tilt))
        if loc.success:
            row["local_error_deg"] = geo.angular_distance((loc.pan, loc.tilt), (kf.pan, kf.tilt))
        return row

    pool = ThreadPoolExecutor(max_workers=workers or min(EVALUATE_WORKERS, os.cpu_count() or 1))
    try:
        jobs = []
        for kf, prior in zip(tested, priors, strict=True):
            img = m.image(kf)
            # the queue holds no picture: hundreds of MB for a large map
            jobs.append(pool.submit(test, kf, img.shape, aligner.extract(img), prior))  # one detector: this thread only
        rows = [j.result() for j in jobs]
    finally:  # also on Ctrl-C: nothing new begins, what runs ends at its next pair
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
    n = len(rows)
    return {
        "keyframes": n,
        "map_keyframes": len(m.keyframes),
        "global_success_rate": sum(1 for r in rows if r["global"]["success"]) / n if n else None,
        "local_success_rate": sum(1 for r in rows if r["local"]["success"]) / n if n else None,
        "global_error_deg": _stats([r["global_error_deg"] for r in rows if "global_error_deg" in r]),
        "local_error_deg": _stats([r["local_error_deg"] for r in rows if "local_error_deg" in r]),
        "global_seconds": _stats([r["global"]["seconds"] for r in rows]),
        "local_seconds": _stats([r["local"]["seconds"] for r in rows]),
        "rows": rows,
    }


def pool_benchmark_localizations(bench_dir: Path) -> dict[str, Any]:
    starts, coarse, final = [], [], []
    for path in sorted(bench_dir.rglob("run_*.json")):
        if "excluded" in path.parts[-2]:
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("start_localization"):
            starts.append(d["start_localization"])
        for t in d.get("trials", []):
            if t.get("after_coarse_localization"):
                coarse.append(t["after_coarse_localization"])
            if t.get("final_localization"):
                final.append(t["final_localization"])

    def summary(items: list[dict[str, Any]]) -> dict[str, Any]:
        ok = [x for x in items if x.get("success")]
        return {"n": len(items), "success_rate": len(ok) / len(items) if items else None,
                "seconds": _stats([x["seconds"] for x in items]), "inliers": _stats([x["inliers"] for x in ok]),
                "methods": {m: sum(1 for x in items if x.get("method") == m) for m in ("local", "global")}}

    return {"session_start_global": summary(starts), "after_coarse_move": summary(coarse), "after_visual": summary(final)}


def run_localization(rig: Rig | None = None, *, trials: int | None = None, sim: bool = False,
                     map_dir: Path | None = None) -> dict[str, Any]:
    from image_guided_ptz.stages.benchmark import load_inputs

    m, _model = load_inputs(sim=sim, map_dir=map_dir)
    out = report_dir("localize", sim=sim)
    report: dict[str, Any] = {"stage": "localize", "started_utc": utc_now(), "map": str(m.root.name)}
    report["leave_one_out"] = evaluate_map(m)
    bench = report_dir("benchmark", sim=sim)
    report["benchmark_online"] = pool_benchmark_localizations(bench)
    loo = report["leave_one_out"]
    report["summary"] = {
        "keyframes": loo["keyframes"],
        "global_success_rate": loo["global_success_rate"],
        "global_error_deg": loo["global_error_deg"],
        "global_seconds": loo["global_seconds"],
        "local_success_rate": loo["local_success_rate"],
        "local_error_deg": loo["local_error_deg"],
        "local_seconds": loo["local_seconds"],
        "benchmark_online": report["benchmark_online"],
    }
    report["finished_utc"] = utc_now()
    write_json(out / "localize.json", report)
    return report
