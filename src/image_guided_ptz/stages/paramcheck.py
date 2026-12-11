"""Do the ONVIF ``speed`` argument or the ``Timeout`` change how far a pulse moves?

A real-camera run answered this with one pulse per condition, each a direction reversal
(gear slack included) and while another controller may have been active. Here:
wide zoom, per pan direction one take-up pulse, then ``repeats`` rounds of all
conditions as same-direction pulses of equal length, the order rotated each
round so drift or position along the sweep does not favour one condition.

Conditions: baseline (driver default speed, no Timeout), speed 0.2, speed 1.0,
Timeout 0.2 s held for the full pulse (a camera-side dead-man would cut it).
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from image_guided_ptz.control import return_home, zoom_to_stop
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Session
from image_guided_ptz.stages.common import Rig, report_dir, utc_now, write_json

CONDITIONS: list[tuple[str, dict[str, Any]]] = [
    ("baseline", {}),
    ("speed0.2", {"speed": 0.2}),
    ("speed1.0", {"speed": 1.0}),
    ("timeout0.2", {"timeout_s": 0.2}),
]


def run_paramcheck(rig: Rig, model: MotionModel, *, repeats: int = 3, pulse_ms: int = 400, sim: bool = False,
                   out: Path | None = None) -> dict[str, Any]:
    out_dir = out or report_dir("paramcheck", sim=sim)
    report: dict[str, Any] = {"stage": "paramcheck", "started_utc": utc_now(), "rig": rig.info, "repeats": repeats,
                              "pulse_ms": pulse_ms, "conditions": [c for c, _ in CONDITIONS]}
    settle = max(1.0, float(model.notes.get("settle_s", 1.5) or 1.5))
    rows: list[dict[str, Any]] = []
    with Session(rig.driver, rig.frames, name="paramcheck", clock=rig.clock, settle_s=settle,
                 home_fn=lambda s: return_home(s, model)) as s:
        wide = zoom_to_stop(s, -1)
        report["zoom_to_wide"] = {k: v for k, v in wide.items() if k != "chain"}
        expected_px = model.fit_for("pan", 1).angle(pulse_ms) * model.px_per_deg()
        for d in (1, -1):
            s.pulse(duration_ms=300, note=f"paramcheck:takeup{d:+d}", pan=d)
            prev = s.settled_frame()
            stopped = False
            for rnd in range(repeats):
                order = CONDITIONS[rnd % len(CONDITIONS):] + CONDITIONS[:rnd % len(CONDITIONS)]
                for name, kwargs in order:
                    s.pulse(duration_ms=pulse_ms, note=f"paramcheck:{name}{d:+d}", pan=d, **kwargs)
                    cur = s.settled_frame()
                    r = s.aligner.align(prev.image, cur.image)
                    prev = cur
                    row = {"direction": d, "round": rnd, "condition": name, "success": r.success,
                           "px": abs(r.pixel_dx) if r.success and r.pixel_dx is not None else None}
                    rows.append(row)
                    if name == "baseline" and row["px"] is not None and row["px"] < 0.25 * expected_px:
                        row["end_stop"] = True  # image stopped shifting: do not keep driving into it
                        s.pulse(duration_ms=pulse_ms, note="paramcheck:backoff", pan=-d)
                        prev = s.settled_frame()
                        stopped = True
                        break
                if stopped:
                    break
    report["pulses"] = rows
    report["return_home"] = {k: v for k, v in (s.home_result or {}).items() if k != "history"}
    summary: dict[str, Any] = {"expected_px_baseline": expected_px}
    for name, _ in CONDITIONS:
        vals = [r["px"] for r in rows if r["condition"] == name and r["px"] is not None and not r.get("end_stop")]
        summary[name] = {"n": len(vals), "mean_px": statistics.fmean(vals) if vals else None,
                         "sd_px": statistics.stdev(vals) if len(vals) > 1 else None}
    base = summary["baseline"]["mean_px"]
    for name, _ in CONDITIONS[1:]:
        m = summary[name]["mean_px"]
        summary[name]["ratio_to_baseline"] = m / base if m is not None and base else None
    summary["return_home_ok"] = report["return_home"].get("ok")
    report["summary"] = summary
    report["finished_utc"] = utc_now()
    write_json(out_dir / f"paramcheck_{report['started_utc'].replace(':', '')}.json", report)
    return report
