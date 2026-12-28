"""Bring the camera back to a given view using the map (after a failed return).

0. optional idle watch: frames only, no command - abort if the camera moves by
   itself (on a real camera something once moved it while no session was open),
1. zoom out to the wide stop, 2. global relocalization against the map (two frames
must agree; when none does, tilt up in bounded steps until the map localizes),
3. visual goto to the home direction at wide zoom, 4. zoom in to the home
zoom, 5. visual alignment against the zoomed reference image.

The session may start on a textureless or out-of-focus view (that is where a
failed return can leave the camera), so the stationarity check accepts it and
the external-motion guard is off until the wide view has been relocalized;
from then on the guard is active again.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz import limits
from image_guided_ptz.control import AlignConfig, _zoom_by, move_by, visual_align, zoom_to_stop
from image_guided_ptz.learning import Reference
from image_guided_ptz.mapping import KeyframeMap
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import SafetyAbort, Session
from image_guided_ptz.stages.common import Rig, report_dir, utc_now, write_json
from image_guided_ptz.stages.goto import NEAR_STRONG_INLIERS, confirmed_localization, goto_pose, stable_localization


def idle_watch(session: Session, seconds: float, *, interval_s: float = 2.0, threshold_px: float = 2.5) -> dict[str, Any]:
    """Read frames for ``seconds`` without sending anything; abort on motion."""
    first = session.read()
    shifts: list[float] = []
    unverifiable = 0
    t_end = session.clock.now() + seconds
    while session.clock.now() < t_end:
        session.clock.sleep(interval_s)
        r = session.aligner.align(first.image, session.read().image)
        if not r.success:
            unverifiable += 1
            continue
        shift = math.hypot(r.pixel_dx or 0.0, r.pixel_dy or 0.0)
        shifts.append(shift)
        if shift > threshold_px or abs(math.log(max(r.scale or 1.0, 1e-6))) > 0.02:
            out = {"seconds": seconds, "moved": True, "shift_px": shift, "scale": r.scale}
            session.log("idle_watch", **out)
            raise SafetyAbort(f"camera moved by itself during the idle watch ({shift:.1f} px); another controller active?")
    out = {"seconds": seconds, "moved": False, "frames_compared": len(shifts), "unverifiable": unverifiable,
           "max_shift_px": max(shifts) if shifts else None}
    session.log("idle_watch", **out)
    return out


# lost at the wide stop: tilt up until the map localizes (the manual recovery that worked on
# the real camera); home views lie near the top of the map, a lost camera below it (it
# followed a target down, or a move ended at a plain view). In all TILT_SEARCH_PULSES thirds
# of the image height. The whole map is searched at the latest TILT_SEARCH_LOOK_FOV after
# the last such search. Neighbouring searches then still share a third of the picture, so
# the camera cannot pass a map unseen, and a search costs far more time than a pulse.
# A camera whose longest pulse covers (nearly) that way goes it in one step, others by thirds.
TILT_SEARCH_PULSES = 6
TILT_SEARCH_STEP_FOV = 1 / 3
TILT_SEARCH_LOOK_FOV = 2 / 3
TILT_SEARCH_ONE_PULSE = 0.8  # shorter single steps would need more searches than two thirds together


def tilt_up_search(s: Session, m: KeyframeMap, model: MotionModel, failed: Any,
                   near: tuple[float, float] | None = None) -> tuple[Any, list[dict[str, Any]]]:
    """Lost at the wide stop: tilt up in bounded steps, localize after each; stops at
    the upper end stop. Returns the localization (failed if none) and the steps.
    The whole map is searched only every ``TILT_SEARCH_LOOK_FOV`` (15 s per frame on a small
    computer). With ``near``, the direction the search starts from by calculation, every
    look begins around the calculated direction; it does not replace the search of the
    whole map: the calculation can be wrong, and the camera would tilt past the map."""
    third, reach = TILT_SEARCH_STEP_FOV * m.vfov(), TILT_SEARCH_LOOK_FOV * m.vfov()
    one_pulse = model.fit_for("tilt", 1).angle(s.driver.capabilities.max_pulse_ms)
    longest = min(reach, one_pulse) if one_pulse >= TILT_SEARCH_ONE_PULSE * reach else third
    left = TILT_SEARCH_PULSES * third
    unsearched = 0.0  # way since the last search of the whole map
    steps: list[dict[str, Any]] = []
    loc = failed
    while left > 1e-6:
        step = min(longest, left)
        left -= step
        unsearched += step
        mv = move_by(s, model, 0.0, step, detect_stall=True, label="restore:tilt-up")
        due = bool(mv.get("stalled")) or left <= 1e-6 or unsearched + min(longest, left) > reach + 1e-6
        tried: list[dict[str, Any]] = []
        if near is not None:
            near = (near[0], near[1] + step)
            loc, tried = stable_localization(s, m, prior=near, where="restore:tilt-up")
            # a weak match there may be a similar-looking spot: the whole map decides
            due = (due or loc.success) and not (
                loc.success and limits.count("localize.strong", loc.inliers, NEAR_STRONG_INLIERS))
        if due:
            loc, tried = stable_localization(s, m, where="restore:tilt-up")
            unsearched = 0.0
        steps.append({"tilt_deg": step, "stalled": mv.get("stalled"), "frames": tried, "success": loc.success})
        if loc.success or mv.get("stalled"):
            break
    return loc, steps


def run_restore(
    rig: Rig,
    m: KeyframeMap,
    model: MotionModel,
    *,
    wide_pose: tuple[float, float],
    reference: Path,
    start_zoom: float,
    sim: bool = False,
    out: Path | None = None,
    idle_watch_s: float = 0.0,
    cancel_event: Any = None,
    near: tuple[float, float] | None = None,
    on_located: Callable[[Session, tuple[float, float]], None] | None = None,
    choose: Callable[[Session], Reference] | None = None,
    on_restored: Callable[[Session, Reference, np.ndarray, np.ndarray | None], None] | None = None,
) -> dict[str, Any]:
    """``choose``: picks the reference picture at the wide view of the home direction (a
    learned one may match better); ``on_restored`` gets the picks, the final and the wide picture."""
    ref = cv2.imread(str(reference))
    if ref is None:
        raise FileNotFoundError(reference)
    report: dict[str, Any] = {"stage": "restore", "started_utc": utc_now(), "wide_pose": list(wide_pose),
                              "start_zoom": start_zoom, "reference": reference.name}
    settle = max(1.0, float(model.notes.get("settle_s", 1.5) or 1.5))
    out_dir = out or report_dir("restore", sim=sim)
    try:
        with Session(rig.driver, rig.frames, name="restore", clock=rig.clock, settle_s=settle, return_home=False,
                     allow_textureless_start=True, guard_external=False, recovery_start=True,
                     cancel_event=cancel_event) as s:
            if idle_watch_s > 0:
                report["idle_watch"] = idle_watch(s, idle_watch_s)
            zoom_to_stop(s, -1, quick=model)  # the start zoom does not matter: the end is the home view
            if s.start_unverified:
                # the start view could not be judged (a real-camera run: zoomed onto a
                # near object swinging in the wind); zooming out was harmless - confirm stillness before any pan/tilt
                report["start_unverified"] = True
                report["stationarity_recheck"] = s.require_still().evidence
            loc, tried = confirmed_localization(s, m, near, where="restore")
            report["localization_frames"] = tried
            if not loc.success:
                loc, steps = tilt_up_search(s, m, model, loc, near)
                report["tilt_search"] = steps
            report["localization"] = loc.to_dict()
            if not loc.success:
                report["error"] = "global relocalization failed"
                return report
            if on_located is not None:
                on_located(s, (loc.pan, loc.tilt))
            # the wide view is textured and known again: guard against foreign motion
            s.settled_frame()
            s.guard_external = True
            report["guard_reenabled"] = True
            g = goto_pose(s, m, model, wide_pose, current=(loc.pan, loc.tilt))
            report["goto"] = {k: v for k, v in g.items() if not k.endswith("history")}
            used = choose(s) if choose is not None else Reference(ref, ref)
            wide = s.settled_or_new().image if on_restored is not None and start_zoom > 1.05 else None
            if start_zoom > 1.05:  # a wide view (zoom 1 = wide stop) needs no zoom pulse
                report["zoom"] = _zoom_by(s, model, math.log(start_zoom))
            res = visual_align(s, used.image, model, anchor=used.anchor, focal_px=model.focal_wide_px * start_zoom,
                               tilt_deg=wide_pose[1],
                               cfg=AlignConfig(deadband_px=6.0, max_iterations=16, match_zoom=start_zoom > 1.05),
                               label="restore")
            report["align"] = {k: v for k, v in res.items() if k != "history"}
            report["align_history"] = res["history"]
            # the full wait where the picture may be kept as a further reference
            final = s.settled_frame(s.settle_s if on_restored is not None else None)
            fr = s.aligner.align(used.image, final.image, reference_anchor=used.anchor)
            report["final_check"] = {"success": fr.success, "dx": fr.pixel_dx, "dy": fr.pixel_dy, "scale": fr.scale,
                                     "quality": fr.quality}
            if on_restored is not None:
                on_restored(s, used, final.image, wide)
    except SafetyAbort as exc:
        report["error"] = f"aborted: {exc}"
    finally:
        report["finished_utc"] = utc_now()
        write_json(out_dir / f"restore_{report['started_utc'].replace(':', '')}.json", report)
    return report


class HomeViewError(RuntimeError):
    """``home.json`` is missing or names no usable view (an error of the setup data, so an
    application can catch it; the command line prints only the message)."""


def load_views(home_file: Path) -> dict[str, Any]:
    """``{"views": {name: view}, "default": name}``; the old flat format
    (one view at the top level) is read as the view ``day1``."""
    if not home_file.exists():
        return {"views": {}, "default": None}
    data = json.loads(home_file.read_text(encoding="utf-8"))
    if "views" not in data:
        return {"views": {"day1": data}, "default": "day1"}
    data.setdefault("default", next(iter(data["views"]), None))
    return data


def save_views(home_file: Path, data: dict[str, Any]) -> None:
    home_file.parent.mkdir(parents=True, exist_ok=True)
    home_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def resolve_view(home_file: Path, target: str | None) -> tuple[str, dict[str, Any]]:
    data = load_views(home_file)
    name = target or data.get("default")
    if not name or name not in data["views"]:
        raise HomeViewError(f"no view {name!r} in {home_file} (known: {sorted(data['views'])})")
    return name, data["views"][name]


def restore_from_home_file(rig: Rig, home_file: Path, m: KeyframeMap | None, model: MotionModel, *,
                           target: str | None = None, sim: bool = False, out: Path | None = None,
                           idle_watch_s: float = 0.0, cancel_event: Any = None,
                           near: tuple[float, float] | None = None,
                           on_located: Callable[[Session, tuple[float, float]], None] | None = None,
                           choose: Callable[[Session], Reference] | None = None,
                           on_restored: Callable[[Session, Reference, np.ndarray, np.ndarray | None], None] | None = None,
                           ) -> dict[str, Any]:
    """Restore a named view of ``home.json`` (reference image relative to the
    file, wide pose, zoom, optionally its own map directory)."""
    if not home_file.exists():
        raise HomeViewError(f"no home definition in {home_file}")
    name, view = resolve_view(home_file, target)
    if view.get("map_dir"):
        own = home_file.parent / view["map_dir"]
        if m is None or m.root.resolve() != own.resolve():  # the given one may know learned views
            m = KeyframeMap.load(own)
    if m is None:
        raise HomeViewError(f"view {name!r} names no map and none was given")
    report = run_restore(rig, m, model, wide_pose=(float(view["wide_pose"][0]), float(view["wide_pose"][1])),
                         reference=home_file.parent / view["reference"], start_zoom=float(view["start_zoom"]),
                         sim=sim, out=out, idle_watch_s=idle_watch_s, cancel_event=cancel_event, near=near,
                         on_located=on_located, choose=choose, on_restored=on_restored)
    report["target"] = name
    report["summary"] = {
        "target": name,
        "idle_watch": report.get("idle_watch"),
        "localization": {k: (report.get("localization") or {}).get(k) for k in ("success", "pan", "tilt", "inliers")},
        "goto_ok": (report.get("goto") or {}).get("ok"),
        "align": {k: (report.get("align") or {}).get(k) for k in ("status", "iterations", "final_dx", "final_dy")},
        "final_check": report.get("final_check"),
        "error": report.get("error"),
    }
    return report
