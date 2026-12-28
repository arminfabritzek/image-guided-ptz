"""Record the camera's current view as a named view in ``home.json``.

Default: the reference image is the session's start view at its own zoom
(taken before anything moves), then the camera zooms out to the wide stop,
localizes globally on the map (wide pose) and returns to the view.

``tilt_to_stop``: at the wide stop the camera first tilts up until the image
stops shifting (one stalled pulse, no back-off: the stop is the mechanical tilt
reference) and the view there is recorded with zoom 1. The camera then stays
at the new view - like ``restore``, this session ends at the view it defines,
not at its start view.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import cv2

from image_guided_ptz.control import return_home, zoom_to_stop
from image_guided_ptz.mapping import KeyframeMap, localize
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import SafetyAbort, Session
from image_guided_ptz.stages.common import Rig, report_dir, utc_now, write_json
from image_guided_ptz.stages.range import Tracker
from image_guided_ptz.stages.restore import load_views, save_views


def _tilt_up_to_stop(s: Session, model: MotionModel, *, pulse_ms: int = 1000, max_pulses: int = 25) -> dict[str, Any]:
    frame = s.settled_or_new()
    tr = Tracker(s, model, (0.0, model.tilt_offset_deg), frame)
    rows = []
    for _ in range(max_pulses):
        row = tr.step("tilt", 1, pulse_ms, note="define-view:tilt-up")
        rows.append(row)
        if not row["matched"]:
            raise SafetyAbort("view lost while tilting up to the stop (textureless?)")
        if row["clean"] and row["observed_deg"] < 0.4 * row["predicted_deg"]:
            return {"reached_stop": True, "pulses": len(rows), "steps": rows}
    return {"reached_stop": False, "pulses": len(rows), "steps": rows}


def define_view(rig: Rig, model: MotionModel, m: KeyframeMap, *, name: str, home_file: Path,
                map_dir: Path | None = None, tilt_to_stop: bool = False, set_default: bool = False,
                sim: bool = False, out: Path | None = None, source: str = "define-view") -> dict[str, Any]:
    out_dir = out or report_dir("define_view", sim=sim)
    settle = max(1.0, float(model.notes.get("settle_s", 1.5) or 1.5))
    report: dict[str, Any] = {"stage": "define_view", "started_utc": utc_now(), "name": name,
                              "tilt_to_stop": tilt_to_stop}
    view: dict[str, Any] | None = None
    with Session(rig.driver, rig.frames, name="define-view", clock=rig.clock, settle_s=settle,
                 return_home=not tilt_to_stop, home_fn=lambda s: return_home(s, model)) as s:
        reference = s.start_frame
        wide = zoom_to_stop(s, -1)
        zoom = math.exp(-wide["total_ln_scale"]) if wide["total_ln_scale"] else 1.0
        zoom = 1.0 if zoom < 1.05 else zoom
        s.start_zoom_estimate = zoom
        if tilt_to_stop:
            report["tilt_up"] = {k: v for k, v in _tilt_up_to_stop(s, model).items() if k != "steps"}
            if not report["tilt_up"]["reached_stop"]:
                report["error"] = "upper tilt stop not reached"
            reference = s.settled_frame(s.settle_s)  # stored for good: the full wait
            zoom = 1.0
        loc = localize(m, s.aligner, s.settled_or_new().image)
        report["localization"] = loc.to_dict()
        if not loc.success:
            report["error"] = "view not in the map (global relocalization failed)"
        elif "error" not in report:
            view = {"reference": f"views/{name}.jpg", "wide_pose": [loc.pan, loc.tilt], "start_zoom": zoom,
                    "at_upper_tilt_stop": tilt_to_stop, "source": f"{source} {report['started_utc']}"}
            if map_dir is not None:
                view["map_dir"] = os.path.relpath(map_dir.resolve(), home_file.parent.resolve())
        s.pose_estimate = (0.0, 0.0)  # pan/tilt untouched (or the view is where we stand)
    if view is not None:
        (home_file.parent / "views").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(home_file.parent / view["reference"]), reference.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        data = load_views(home_file)
        data["views"][name] = view
        if set_default or not data.get("default"):
            data["default"] = name
        save_views(home_file, data)
    report["view"] = view
    report["return_home"] = {k: v for k, v in (s.home_result or {}).items() if k != "history"}
    report["finished_utc"] = utc_now()
    report["summary"] = {"name": name, "view": view, "error": report.get("error"),
                         "return_home_ok": report["return_home"].get("ok") if not tilt_to_stop else "n/a (stays at the view)"}
    write_json(out_dir / f"define_view_{name}_{report['started_utc'].replace(':', '')}.json", report)
    return report
