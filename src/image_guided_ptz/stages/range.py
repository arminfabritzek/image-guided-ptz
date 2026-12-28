"""Mechanical range at the wide zoom stop: tilt stops, pan stops, endless pan?

All angles come from visual odometry: every pulse is matched against the last
settled frame whose pose is known, and the rotation between them (pure-rotation
homography, tilt-aware) is chained. Dead reckoning is recorded alongside.

* Stall (end stop): a matched pulse moved less than ``stall_fraction`` of the
  model's prediction (reversal-aware) -> back off once, never keep driving.
* Blind (textureless view, e.g. a near wall behind the camera): after
  ``blind_limit`` consecutive unmatched pulses the sweep stops, drives back the
  same number of pulses to the last matched view and reports the limit as
  ">= X deg, blind beyond". The external-motion guard is off only while blind
  (it cannot see either) and back on with the next match.
* Endless pan: only what a camera with stops cannot do, more than one full turn
  (:func:`_wrapped`). Seeing the first view again is not enough: a camera with
  350 deg between its stops sees it from the other end. ``cap_deg`` reached
  before that: "cap", and endless stays "unknown".

Pan is measured on the top row only (just below the upper tilt stop): there the
image shift per degree of pan is largest and closest to the calibration.
With a map, the start view is localized first so every angle is in map
coordinates (pan relative to the map's start view, tilt = elevation).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz import limits
from image_guided_ptz.control import return_home, zoom_to_stop
from image_guided_ptz.drivers.base import MIN_PULSE_MS
from image_guided_ptz.frames.base import Frame
from image_guided_ptz.mapping import KeyframeMap, localize, relative_from_homography
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Session
from image_guided_ptz.stages.setup_drive import LookSession
from image_guided_ptz.stages.common import Rig, report_dir, utc_now, write_json

IDX = {"pan": 0, "tilt": 1}
# A step of the odometry is measured by this many agreeing points (as a pair of map views).
# Wrong matches have 8 to 15, and one that stands still reads as an end stop. But two of 668
# steps of a real camera were true with 9 and 16 points, so a weak match still counts when it
# puts the camera where the pulse should have: off by at most this share of the step. That is
# less than an end stop takes away, so a weak match never proves one.
MIN_STEP_INLIERS = 25
WEAK_STEP_MAX_OFF = 0.5


@dataclass
class _Known:
    frame: Frame
    pose: tuple[float, float]  # unwrapped pan, tilt


class Tracker:
    """Pose by chained visual odometry; dead reckoning alongside."""

    def __init__(self, session: Session, model: MotionModel, pose: tuple[float, float], frame: Frame) -> None:
        self.s = session
        self.model = model
        self.known = _Known(frame, pose)
        # older known frames: a weakly textured newest frame (edge of a blind
        # sector) must not break the chain when an earlier one still overlaps
        self.history: list[_Known] = [self.known]
        self.pose = pose
        self.dr_pose = pose
        h, w = frame.image.shape[:2]
        self.K = geo.intrinsics(model.focal_wide_px, w, h)
        self.last_dir: dict[str, int | None] = {"pan": None, "tilt": None}
        self.guard_default = session.guard_external
        self.matched_last = True

    def step(self, axis: str, d: int, ms: int, note: str) -> dict[str, Any]:
        rev = self.last_dir[axis] is not None and self.last_dir[axis] != d
        predicted = self.model.fit_for(axis, d, reversal=rev).angle(ms)
        before = self.pose
        prev_matched = self.matched_last
        self.s.pulse(duration_ms=ms, note=note, **{axis: d})
        self.last_dir[axis] = d
        cur = self.s.settled_frame()
        delta = [0.0, 0.0]
        delta[IDX[axis]] = d * predicted
        self.dr_pose = (self.dr_pose[0] + delta[0], self.dr_pose[1] + delta[1])
        row: dict[str, Any] = {"axis": axis, "dir": d, "ms": ms, "kind": "reversal" if rev else "same",
                               "predicted_deg": predicted, "matched": False}
        rel, new, reason = None, before, ""
        for back, ref in enumerate(reversed(self.history)):
            r = self.s.aligner.align(ref.frame.image, cur.image)
            if r.success and r.homography is not None:
                rel = relative_from_homography(np.asarray(r.homography), ref.pose, self.K, self.K)
            if rel is not None:
                new = (ref.pose[0] + rel[0], ref.pose[1] + rel[1])
                off = math.hypot(new[0] - before[0] - delta[0], new[1] - before[1] - delta[1])
                if (limits.count("range.step_points", r.inliers or 0, MIN_STEP_INLIERS)
                        or limits.under("range.weak_step", off, WEAK_STEP_MAX_OFF * predicted)):
                    break
                rel, reason = None, reason or f"only {int(r.inliers or 0)} points agree, {off:.1f} deg off the expected pose"
            reason = reason or r.reason
        if rel is not None:
            row.update(matched=True, pose=[new[0], new[1]], inliers=int(r.inliers or 0), matched_back=back,
                       observed_deg=d * (new[IDX[axis]] - before[IDX[axis]]), clean=prev_matched and back == 0)
            self.known = _Known(cur, new)
            self.history = (self.history + [self.known])[-4:]
            self.pose = new
            self.matched_last = True
            self.s.guard_external = self.guard_default
        else:
            self.pose = (before[0] + delta[0], before[1] + delta[1])
            row.update(reason=reason, pose_dr=[self.pose[0], self.pose[1]])
            self.matched_last = False
            self.s.guard_external = False  # blind view: the guard cannot tell motion either
        return row


WRAP_LOOK_AFTER_DEG = 300.0  # from here on the first view can come into the picture again
# a full turn as the odometry counts it. Its scale is the calibrated focal length: ten pan
# ranges of one real camera were 212.6 to 220.8 deg, its focal lengths up to 3.6 % apart
WRAP_SCALE_TOL = 0.08
WRAP_MIN_INLIERS = 25  # as a pair of map views; wrong matches have 8 to 15
WRAP_AGREE_DEG = 2.0  # two looks at the first view give the same full turn
WRAP_BEYOND_DEG = 10.0  # past the first view, in the picture: 370 deg turned, no end stop
# never seen again (no texture, another light): the odometry alone, its error included
WRAP_TRAVEL_DEG = 360.0 * (1 + WRAP_SCALE_TOL)
# a real camera turned 0.87 to 0.98 of what its model predicts: the cap counts what the picture
# shows, and by the model only this much more (else an endless camera ended at 350 deg)
CAP_OVER_MODEL = 1.25


def _look_at_first(tr: Tracker, axis: str, d: int, first: _Known, travel: float) -> dict[str, float] | None:
    """The first view in the current picture: how far the camera is past it, and how long a
    full turn is on the odometry by that. None: no match, or one that cannot be true."""
    r = tr.s.aligner.align(first.frame.image, tr.known.frame.image)
    if not r.success or r.homography is None or not limits.count("range.first_view", r.inliers or 0, WRAP_MIN_INLIERS):
        return None
    rel = relative_from_homography(np.asarray(r.homography), first.pose, tr.K, tr.K)
    if rel is None:
        return None
    past = d * rel[IDX[axis]]
    turn = travel - past
    if limits.over("range.full_turn", abs(turn - 360.0), 360.0 * WRAP_SCALE_TOL, strict=True):
        return None
    return {"past_first_deg": past, "full_turn_deg": turn, "inliers": int(r.inliers or 0)}


def _wrapped(looks: list[dict[str, float]], travel: float) -> str | None:
    """How it is known that the camera has turned more than once around, or None."""
    if looks and limits.over("range.past_first", looks[-1]["past_first_deg"], WRAP_BEYOND_DEG) and any(
            limits.under("range.looks_agree", abs(k["full_turn_deg"] - looks[-1]["full_turn_deg"]), WRAP_AGREE_DEG)
            for k in looks[:-1]):
        return "first view passed"
    return "travel" if limits.over("range.travel", travel, WRAP_TRAVEL_DEG, strict=True) else None


def _stands(tr: Tracker, axis: str, d: int, ms: int, stall_fraction: float, label: str) -> tuple[bool, dict[str, Any]]:
    """A pulse did not move the picture: does another short one not move it either? Gear slack
    larger than the model knows looks like an end stop once. An unmatched picture counts as still."""
    row = {**tr.step(axis, d, ms, note=f"{label}:{axis}:stop-check"), "stop_check": True}
    moved = row["matched"] and limits.over("range.stop_check", row["observed_deg"], stall_fraction * row["predicted_deg"])
    return not moved, row


def sweep(tr: Tracker, axis: str, d: int, *, ms: int, max_pulses: int, cap_deg: float, blind_limit: int = 2,
          stall_fraction: float = 0.4, backoff_ms: int = 600, blind_probe_ms: int = 600, wrap_check: bool = False,
          deadline: float | None = None, m: KeyframeMap | None = None) -> dict[str, Any]:
    """Drive one axis in one direction until a stop, blindness, a wrap or a cap.

    While blind a stop cannot be seen, so after the first unmatched pulse the
    probes are short (``blind_probe_ms``): at most one full and a few short
    pulses can push into an unseen stop."""
    start = tr.pose
    first = tr.known if tr.matched_last else None
    looks: list[dict[str, float]] = []
    rows: list[dict[str, Any]] = []
    out: dict[str, Any] = {"axis": axis, "direction": d, "start_deg": start[IDX[axis]], "end": "pulses"}
    blind = 0
    blind_ms: list[int] = []
    dr0 = tr.dr_pose[IDX[axis]]
    for _ in range(max_pulses):
        if deadline is not None and tr.s.clock.now() > deadline:
            out["end"] = "time"
            break
        if (abs(tr.dr_pose[IDX[axis]] - dr0) >= CAP_OVER_MODEL * cap_deg
                or abs(tr.pose[IDX[axis]] - start[IDX[axis]]) >= cap_deg):
            out["end"] = "cap"
            break
        this_ms = min(ms, blind_probe_ms) if blind else ms
        row = tr.step(axis, d, this_ms, note=f"range:{axis}{d:+d}")
        rows.append(row)
        if row["matched"]:
            blind = 0
            blind_ms = []
            if row["clean"] and limits.under("range.end_stop", row["observed_deg"],
                                             stall_fraction * row["predicted_deg"], strict=True):
                limit = tr.pose[IDX[axis]]
                stands, check = _stands(tr, axis, d, min(this_ms, blind_probe_ms), stall_fraction, "range")
                rows.append(check)
                if not stands:
                    continue
                row["end_stop"] = True
                out["end"] = "stop"
                out["limit_deg"] = tr.pose[IDX[axis]] if check["matched"] else limit
                if m is not None:
                    out["stop_localization"] = localize(m, tr.s.aligner, tr.known.frame.image).to_dict()
                rows.append({**tr.step(axis, -d, backoff_ms, note=f"range:{axis}:backoff"), "backoff": True})
                break
            travel = abs(tr.pose[IDX[axis]] - start[IDX[axis]])
            if wrap_check and first is not None and travel > WRAP_LOOK_AFTER_DEG:
                look = _look_at_first(tr, axis, d, first, travel)
                if look is not None:
                    looks.append(look)
                    out["first_view_seen"] = looks
            wrapped = _wrapped(looks, travel) if wrap_check else None
            if wrapped:
                out["end"], out["wrapped_by"] = "wrap", wrapped
                break
        else:
            blind += 1
            blind_ms.append(this_ms)
            if blind >= blind_limit:
                out["end"] = "blind"
                out["at_least_deg"] = tr.known.pose[IDX[axis]]
                # back to the last matched view: the same pulses reversed, +1 for gear slack
                for back_ms in list(reversed(blind_ms)) + [min(ms, 2 * backoff_ms)]:
                    back = tr.step(axis, -d, back_ms, note=f"range:{axis}:blind-back")
                    rows.append({**back, "blind_back": True})
                    if back["matched"]:
                        break
                out["chain_restored"] = tr.matched_last
                break
    if out["end"] in ("cap", "time", "pulses", "wrap"):
        out["at_least_deg"] = tr.pose[IDX[axis]]
    out["travel_vo_deg"] = tr.pose[IDX[axis]] - start[IDX[axis]]
    out["pulses"] = len(rows)
    out["steps"] = rows
    return out


def drive_to(tr: Tracker, axis: str, target: float, *, ms_max: int, tol_deg: float = 0.8, max_pulses: int = 60,
             label: str = "range:drive") -> list[dict[str, Any]]:
    """Closed loop on odometry: pulses toward ``target`` (stops on a stall)."""
    rows: list[dict[str, Any]] = []
    for _ in range(max_pulses):
        rem = target - tr.pose[IDX[axis]]
        if abs(rem) < tol_deg:
            break
        d = 1 if rem > 0 else -1
        rev = tr.last_dir[axis] is not None and tr.last_dir[axis] != d
        fit = tr.model.fit_for(axis, d, reversal=rev)
        min_ms = max(MIN_PULSE_MS, fit.min_effective_ms)
        dur = fit.duration_ms(abs(rem))
        if dur < min_ms:
            if abs(rem) < 0.6 * fit.angle(min_ms):
                break
            dur = min_ms
        row = tr.step(axis, d, int(round(min(ms_max, dur))), note=f"{label}:{axis}")
        rows.append(row)
        if row["matched"] and row["clean"] and row["predicted_deg"] > 1.0 and limits.under(
                "range.back_end_stop", row["observed_deg"], 0.4 * row["predicted_deg"], strict=True):
            stands, check = _stands(tr, axis, d, min(row["ms"], 600), 0.4, label)
            rows.append(check)
            if not stands:
                continue
            row["end_stop"] = True  # do not keep pushing
            rows.append(tr.step(axis, -d, 600, note=f"{label}:{axis}:backoff"))
            break
    return rows


def run_range(
    rig: Rig,
    model: MotionModel,
    *,
    m: KeyframeMap | None = None,
    axes: str = "both",
    pulse_ms: int = 1500,
    cap_pan_deg: float = 400.0,
    cap_tilt_deg: float = 180.0,
    max_total_pulses: int = 220,
    top_margin_fraction: float = 0.25,
    max_seconds: float | None = None,
    sim: bool = False,
    out: Path | None = None,
) -> dict[str, Any]:
    if axes not in ("both", "tilt", "pan"):
        raise ValueError("axes must be both, tilt or pan")
    out_dir = out or report_dir("range", sim=sim)
    report: dict[str, Any] = {"stage": "range", "started_utc": utc_now(), "rig": rig.info, "axes": axes,
                              "pulse_ms": pulse_ms, "frame": "map" if m is not None else "start-relative"}
    sweeps: dict[str, Any] = {}
    t_wall = time.monotonic()
    with LookSession.for_model(rig.driver, rig.frames, name="range", clock=rig.clock, model=model,
                               home_fn=lambda s: return_home(s, model)) as s:
        deadline = s.clock.now() + max_seconds if max_seconds else None
        wide = zoom_to_stop(s, -1)
        if not wide.get("chain_gap"):  # a gap leaves the zoom unknown, not wrong
            s.start_zoom_estimate = math.exp(-wide["total_ln_scale"]) if wide["total_ln_scale"] else 1.0
        report["zoom_to_wide"] = {k: v for k, v in wide.items() if k != "chain"}
        frame = s.settled_or_new()
        start = (0.0, model.tilt_offset_deg)
        if m is not None:
            loc = localize(m, s.aligner, frame.image)
            report["start_localization"] = loc.to_dict()
            if loc.success:
                start = (loc.pan, loc.tilt)
            else:
                report["frame"] = "start-relative (map localization failed)"
        report["start_pose"] = list(start)
        tr = Tracker(s, model, start, frame)
        step_deg = model.fit_for("pan", 1).angle(pulse_ms)
        vfov = 2 * math.degrees(math.atan(frame.image.shape[0] / 2 / model.focal_wide_px))

        def budget(cap: float) -> int:
            return max(1, min(int(CAP_OVER_MODEL * cap / max(step_deg, 0.5)) + 6, max_total_pulses - len(s.pulses)))

        # tilt: confirm the upper stop (mechanical reference), then the lower stop
        sweeps["tilt_up"] = sweep(tr, "tilt", 1, ms=pulse_ms, max_pulses=budget(cap_tilt_deg), cap_deg=cap_tilt_deg,
                                  deadline=deadline, m=m)
        if axes in ("both", "tilt"):
            sweeps["tilt_down"] = sweep(tr, "tilt", -1, ms=pulse_ms, max_pulses=budget(cap_tilt_deg),
                                        cap_deg=cap_tilt_deg, deadline=deadline, m=m)
        if axes in ("both", "pan"):
            upper = sweeps["tilt_up"].get("limit_deg")
            top = (upper if upper is not None else tr.pose[1]) - top_margin_fraction * vfov
            report["top_row_tilt_deg"] = top
            report["drive_to_top_row"] = drive_to(tr, "tilt", top, ms_max=pulse_ms)
            sweeps["pan_plus"] = sweep(tr, "pan", 1, ms=pulse_ms, max_pulses=budget(cap_pan_deg), cap_deg=cap_pan_deg,
                                       wrap_check=True, deadline=deadline, m=m)
            if sweeps["pan_plus"]["end"] != "wrap":
                sweeps["pan_minus"] = sweep(tr, "pan", -1, ms=pulse_ms, max_pulses=budget(cap_pan_deg),
                                            cap_deg=cap_pan_deg, wrap_check=True, deadline=deadline, m=m)
        endless = _endless(sweeps)
        # back towards the start view on odometry, then the regular visual return home
        pan_target = start[0]
        if endless is True:
            pan_target = tr.pose[0] + geo.wrap_deg(start[0] - tr.pose[0])
        report["drive_back"] = {
            "pan": drive_to(tr, "pan", pan_target, ms_max=pulse_ms, max_pulses=80, label="range:back"),
            "tilt": drive_to(tr, "tilt", start[1], ms_max=pulse_ms, max_pulses=40, label="range:back"),
        }
        s.guard_external = tr.guard_default
        s.pose_estimate = (geo.wrap_deg(tr.pose[0] - start[0]) if endless is True else tr.pose[0] - start[0],
                           tr.pose[1] - start[1])
        report["pulses_total"] = len(s.pulses)
    report["sweeps"] = sweeps
    report["return_home"] = {k: v for k, v in (s.home_result or {}).items() if k != "history"}
    report["seconds"] = time.monotonic() - t_wall
    report["finished_utc"] = utc_now()
    report["summary"] = summarize(report, endless)
    write_json(out_dir / f"range_{report['started_utc'].replace(':', '')}.json", report)
    return report


def _endless(sweeps: dict[str, Any]) -> bool | str:
    plus, minus = sweeps.get("pan_plus"), sweeps.get("pan_minus")
    if plus is None:
        return "not measured"
    if plus["end"] == "wrap" or (minus is not None and minus["end"] == "wrap"):
        return True
    if plus["end"] == "stop" and minus is not None and minus["end"] == "stop":
        return False
    return "unknown"


def _limit(sw: dict[str, Any] | None) -> dict[str, Any] | None:
    if sw is None:
        return None
    d: dict[str, Any] = {"end": sw["end"], "pulses": sw["pulses"]}
    if sw["end"] == "stop":
        d["limit_deg"] = sw["limit_deg"]
        loc = sw.get("stop_localization") or {}
        if loc.get("success"):
            d["map_pose_at_stop"] = [loc.get("pan"), loc.get("tilt")]
    else:
        d["at_least_deg"] = sw.get("at_least_deg")
        if sw["end"] == "blind":
            d["note"] = f">= {sw.get('at_least_deg'):.1f} deg, blind beyond"
            d["chain_restored"] = sw.get("chain_restored")
    return d


def summarize(report: dict[str, Any], endless: bool | str) -> dict[str, Any]:
    sw = report["sweeps"]
    up, down = _limit(sw.get("tilt_up")), _limit(sw.get("tilt_down"))
    plus, minus = _limit(sw.get("pan_plus")), _limit(sw.get("pan_minus"))
    tilt_range = (up["limit_deg"] - down["limit_deg"]) if up and down and "limit_deg" in up and "limit_deg" in down else None
    pan_range = (plus["limit_deg"] - minus["limit_deg"]) if plus and minus and "limit_deg" in plus and "limit_deg" in minus else None
    rh = report.get("return_home") or {}
    return {
        "frame": report["frame"],
        "start_pose": report.get("start_pose"),
        "tilt_up": up,
        "tilt_down": down,
        "tilt_range_deg": tilt_range,
        "top_row_tilt_deg": report.get("top_row_tilt_deg"),
        "pan_plus": plus,
        "pan_minus": minus,
        "pan_range_deg": pan_range,
        "pan_endless": endless,
        "pulses_total": report.get("pulses_total"),
        "seconds": report.get("seconds"),
        "return_home_ok": rh.get("ok"),
        "return_home_final": rh.get("final_check"),
    }
