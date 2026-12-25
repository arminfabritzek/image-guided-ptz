"""Closed-loop visual correction and return-to-start.

Everything here only uses the PtzDriver protocol (through a Session), the
motion model and image matching, so it works for any camera.

Pulse response of a cheap pulse-only camera has two states per axis: a pulse in
the same direction as the previous one, and a reversal that first has to take
up the gear slack. The controller therefore tracks the last direction per axis
and predicts with the matching fit. Same-direction pulses also coast for a
while after the stop, so they cannot make small moves; fine corrections are made
with reversal pulses (back off, then re-approach).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz import limits
from image_guided_ptz.drivers.base import MIN_PULSE_MS
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import SafetyAbort, Session
from image_guided_ptz.vision.align import AlignmentResult


# lowest zoom (1 = wide stop) a match may imply in visual_align; below it the match is degenerate
MIN_PLAUSIBLE_ZOOM = 0.5
# A zoom step scales the image about (nearly) its centre and never rotates it. A match
# of two frames of one zoom step that rotates them by more than this is a false match
# (OpenCV 5: 13 inliers at 64 deg and scale 1.43 for a 2.67x step at a map edge)
ZOOM_MAX_ROTATION_DEG = 10.0


# A match against a view of known zoom may differ from it by at most this much (|ln|): true
# matches at 4.8x differed by up to 0.07, and the zoom loop may hold 0.25 of unmeasured zoom
KNOWN_SCALE_TOL_LN = 0.25


def zoom_match_ok(r: Any) -> bool:
    """A match between two frames of a zoom step: successful, with a scale, not rotated."""
    rot = getattr(r, "rotation_deg", None)
    return bool(r.success and r.scale and rot is not None and abs(rot) <= ZOOM_MAX_ROTATION_DEG)


@dataclass
class AlignConfig:
    deadband_px: float = 3.0
    max_iterations: int = 14
    min_quality: float = 0.30
    zoom_tolerance: float = 0.02  # |ln scale|
    match_zoom: bool = True
    max_stagnant: int = 4
    settle_s: float | None = None
    min_quantum_fraction: float = 0.6  # use a min pulse only if error > this * its displacement
    overshoot_px: float = 6.0  # same-direction pulses aim past the target: the last correction is a reversal
    backoff_px: float = 25.0  # back-off size before a fine re-approach
    inter_axis_pause_s: float = 0.7  # let the previous axis coast out before the next command
    adapt_gain: bool = True  # per-axis scale correction (unknown zoom / prior model)
    home_tolerance_px: float = 8.0  # floor of the return_home "ok" threshold (1 % of an 800 px frame)
    home_tolerance_max_px: float = 25.0  # cap of that threshold: a coarse camera must not accept a wrong view
    max_backoffs: int = 2  # per axis; then the residual is accepted (a target just beyond an end stop)
    # after this many corrections an error within the return tolerance is good enough; None: never
    accept_return_after: int | None = None
    stall_fraction: float = 0.25  # a same-direction pulse moving less than this of its prediction: end stop


def pixel_error_to_angles(
    dx: float, dy: float, focal_px: float, width: int, height: int, tilt_deg: float
) -> tuple[float, float]:
    """Pan/tilt change that brings image point (cx+dx, cy+dy) to the centre."""
    pan, tilt = geo.pixel_to_pose(width / 2.0 + dx, height / 2.0 + dy, (0.0, tilt_deg), focal_px, width, height)
    return pan, tilt - tilt_deg


def last_directions(session: Session) -> dict[str, int | None]:
    out: dict[str, int | None] = {"pan": None, "tilt": None}
    for rec in reversed(session.pulses):
        for axis in ("pan", "tilt"):
            v = getattr(rec, axis)
            if v and out[axis] is None:
                out[axis] = 1 if v > 0 else -1
        if all(v is not None for v in out.values()):
            break
    return out


def _observed_px(axis: str, direction: int, before: AlignmentResult, after: AlignmentResult) -> float:
    """Signed displacement along ``direction`` (pan+ moves content left, tilt+ moves it down)."""
    assert before.pixel_dx is not None and after.pixel_dx is not None
    assert before.pixel_dy is not None and after.pixel_dy is not None
    if axis == "pan":
        return direction * (before.pixel_dx - after.pixel_dx)
    return direction * (after.pixel_dy - before.pixel_dy)


def classify_final(
    status: str, final: dict[str, Any], quantum: dict[str, float], deadband_px: float
) -> tuple[str, bool | None]:
    """A residual no larger than the smallest step the camera can make on each axis
    means the camera cannot do better: report ``quantized`` instead of
    ``no_progress``/``max_iterations``. Not a success by itself - callers still
    apply their own error threshold (goto: 2 % of the field of view)."""
    if status not in ("no_progress", "max_iterations") or final.get("dx") is None or final.get("dy") is None:
        return status, None
    within = all(abs(final[k]) <= max(deadband_px, quantum.get(axis, 0.0)) for axis, k in (("pan", "dx"), ("tilt", "dy")))
    return ("quantized" if within else status), within


RETURN_TOLERANCE_QUANTUM_FACTOR = 1.1  # just above one smallest step


def return_tolerance_px(quantum: dict[str, float] | None, cfg: AlignConfig | None = None) -> dict[str, float]:
    """Per-axis threshold for "back at the start view": never smaller than the smallest
    step the camera can make on that axis (a residual below one step cannot be
    corrected; a real camera with ~20 px tilt steps failed a fixed 8 px threshold four
    times), at least ``home_tolerance_px``, at most ``home_tolerance_max_px``.
    ``quantum`` is the ``quantum_px`` of the last alignment (from the motion model)."""
    cfg = cfg or AlignConfig()
    q = quantum or {}
    return {axis: round(min(cfg.home_tolerance_max_px,
                            max(cfg.home_tolerance_px, RETURN_TOLERANCE_QUANTUM_FACTOR * float(q.get(axis) or 0.0))), 2)
            for axis in ("pan", "tilt")}


def within_return_tolerance(final_check: dict[str, Any], tolerance: dict[str, float]) -> bool:
    """A final check (success, dx, dy) within the per-axis tolerance of :func:`return_tolerance_px`."""
    dx, dy = final_check.get("dx"), final_check.get("dy")
    return bool(final_check.get("success") and dx is not None and dy is not None
                and limits.under("home.residual", abs(dx), tolerance["pan"])
                and limits.under("home.residual", abs(dy), tolerance["tilt"]))


def visual_align(
    session: Session,
    reference: np.ndarray,
    model: MotionModel,
    *,
    anchor: tuple[float, float] = (0.5, 0.5),
    focal_px: float | None = None,
    tilt_deg: float | None = None,
    cfg: AlignConfig | None = None,
    label: str = "align",
    known_scale: float | None = None,
) -> dict[str, Any]:
    """Iterate: match -> pulse until the reference anchor sits in the image centre.

    ``known_scale``: the scale a true match has, when the zoom between the reference and the
    camera was just measured. A match that contradicts it, or is rotated, counts as lost."""
    cfg = cfg or AlignConfig()
    t0 = time.monotonic()
    tilt_est = model.tilt_offset_deg if tilt_deg is None else tilt_deg
    zoom_est = 1.0 if focal_px is None else focal_px / model.focal_wide_px
    history: list[dict[str, Any]] = []
    best_err = math.inf
    stagnant = 0
    pulses = 0
    last: AlignmentResult | None = None
    prev: AlignmentResult | None = None
    status = "max_iterations"
    max_pulse = session.driver.capabilities.max_pulse_ms
    gain = {"pan": 1.0, "tilt": 1.0}
    last_dir = last_directions(session)
    pending: list[tuple[str, int, float, float, str]] = []  # (axis, direction, predicted px, quantum px, same|reversal)
    zoom_gain = 1.0
    zoom_iters = 0
    prev_ln: float | None = None
    zoom_accepted = False
    quantum: dict[str, float] = {}  # smallest same-direction step per axis [px], last seen
    backoffs = {"pan": 0, "tilt": 0}
    at_stop: dict[str, int] = {}  # axis -> direction it cannot move any further (seen in this alignment)
    stalls = {"pan": 0, "tilt": 0}  # consecutive same-direction pulses that did not move the image
    lost_reason = ""
    for iteration in range(cfg.max_iterations + 1):
        frame = session.settled_frame(cfg.settle_s)
        r = session.aligner.align(reference, frame.image, reference_anchor=anchor)
        last = r
        entry: dict[str, Any] = {
            "iteration": iteration,
            "success": r.success,
            "quality": r.quality,
            "dx": r.pixel_dx,
            "dy": r.pixel_dy,
            "scale": r.scale,
        }
        history.append(entry)
        if not r.success or r.quality < cfg.min_quality:
            status = "lost"
            break
        assert r.pixel_dx is not None and r.pixel_dy is not None and r.scale is not None
        if focal_px is not None and zoom_est * r.scale < MIN_PLAUSIBLE_ZOOM:
            # the match says the camera sees a far wider view than its wide stop: a
            # degenerate match (a real camera drove 2 s pulses on such matches and
            # then divided by a zero scale), never something to steer on
            entry["implausible_zoom"] = zoom_est * r.scale
            lost_reason = f"match implies zoom {zoom_est * r.scale:.3g} (below {MIN_PLAUSIBLE_ZOOM}): degenerate match"
            status = "lost"
            break
        if known_scale is not None and not (zoom_match_ok(r)
                                            and limits.under("align.known_scale", abs(math.log(r.scale / known_scale)),
                                                             KNOWN_SCALE_TOL_LN)):
            lost_reason = f"match at scale {r.scale:.3g}, rotated {r.rotation_deg or 0.0:.0f} deg; expected {known_scale:.3g}: wrong match"
            status = "lost"
            break
        if prev is not None and pending:
            obs = {}
            for axis, direction, predicted, step_quantum, kind in pending:
                observed = _observed_px(axis, direction, prev, r)
                obs[axis] = {"predicted_px": predicted, "observed_px": observed, "quantum_px": step_quantum}
                # a same-direction pulse (no backlash in play) that did not move the image:
                # the axis sits at its end stop. A big pulse says so at once; a small one
                # could be onset jitter, so it takes two in a row.
                if kind == "same" and limits.over("align.stall_expected", predicted, max(6.0, 0.75 * step_quantum)):
                    if limits.under("align.stall_moved", observed, cfg.stall_fraction * predicted, strict=True):
                        stalls[axis] += 1
                        if (limits.count("align.stall_twice", stalls[axis], 2)
                                or limits.over("align.stall_at_once", predicted, 2.0 * step_quantum)):
                            at_stop[axis] = direction
                            obs[axis]["end_stop"] = True
                            session.log("end_stop_suspected", axis=axis, direction=direction, observed_px=observed,
                                        predicted_px=predicted, label=label)
                    else:
                        stalls[axis] = 0
                # short pulses scatter by about one quantum (onset/coast jitter): their
                # response ratio says nothing about the scale -> only learn from big moves
                if cfg.adapt_gain and predicted >= max(10.0, 3.0 * cfg.deadband_px, 3.0 * step_quantum):
                    ratio = min(2.0, max(0.5, observed / predicted)) if observed > 0 else 0.5
                    gain[axis] = min(4.0, max(0.25, gain[axis] * ratio**0.75))
            entry["response"] = obs
        pending = []
        prev = r
        entry["gain"] = dict(gain)
        # the reference zoom is known relative to the current view: track it
        if focal_px is not None:
            zoom_now = zoom_est * r.scale
        else:
            zoom_now = r.scale
        err = math.hypot(r.pixel_dx, r.pixel_dy)
        ln_s = math.log(max(r.scale, 1e-6))
        zoom_ok = (not cfg.match_zoom) or zoom_accepted or limits.under("align.zoom", abs(ln_s), cfg.zoom_tolerance)
        if not zoom_ok and limits.count("align.zoom_tries", zoom_iters, 5):
            # zoom pulses coast: below some step size the zoom cannot be matched better
            zoom_ok = zoom_accepted = True
            entry["zoom_accepted_ln"] = ln_s
        if (limits.under("align.centred", abs(r.pixel_dx), cfg.deadband_px)
                and limits.under("align.centred", abs(r.pixel_dy), cfg.deadband_px) and zoom_ok):
            status = "aligned"
            break
        if (cfg.accept_return_after is not None and iteration >= cfg.accept_return_after and zoom_ok
                and within_return_tolerance({"success": True, "dx": r.pixel_dx, "dy": r.pixel_dy},
                                            return_tolerance_px(quantum, cfg))):
            status = "quantized"
            break
        if iteration == cfg.max_iterations:
            break
        if not zoom_ok:
            pass  # zoom iterations do not count towards stagnation
        elif limits.under("align.progress", err, best_err * 0.9, strict=True):
            best_err = err
            stagnant = 0
        elif not history[-2:-1] or not history[-2].get("backoff"):
            stagnant += 1
            if stagnant >= cfg.max_stagnant:
                status = "no_progress"
                break
        if not zoom_ok:
            if prev_ln is not None and prev_ln * ln_s < 0:
                zoom_gain *= 0.5  # overshoot: shorter pulses from now on
            prev_ln = ln_s
            zoom_iters += 1
            dur = int(round(min(max_pulse, max(MIN_PULSE_MS, zoom_gain * model.zoom.duration_ms(-ln_s)))))
            session.pulse(zoom=-1 if ln_s > 0 else 1, duration_ms=dur, note=f"{label}:zoom")
            pulses += 1
            entry["zoom_ms"] = dur
            prev = None  # zoom changes the pixel scale; no response bookkeeping
            continue
        sent_any = False
        quantized = []
        blocked: list[str] = []
        for axis, err_px in (("pan", r.pixel_dx), ("tilt", r.pixel_dy)):
            if abs(err_px) <= cfg.deadband_px:
                continue
            f_cur = model.focal_wide_px * zoom_now * gain[axis]
            d_pan, d_tilt = pixel_error_to_angles(r.pixel_dx, r.pixel_dy, f_cur, frame.width, frame.height, tilt_est)
            delta = d_pan if axis == "pan" else d_tilt
            if abs(delta) < 1e-9:
                continue
            direction = 1 if delta > 0 else -1
            if at_stop.get(axis) == direction:
                # never keep driving into a stop: the rest of this error is out of reach
                blocked.append(axis)
                entry[f"{axis}_at_stop"] = True
                continue
            px_per_deg = f_cur * math.pi / 180.0
            need_px = abs(delta) * px_per_deg
            same = last_dir[axis] == direction
            q_fit = model.fit_for(axis, direction, reversal=False, zoom=zoom_now)
            quantum[axis] = q_fit.angle(max(MIN_PULSE_MS, q_fit.min_effective_ms)) * px_per_deg
            fit = model.fit_for(axis, direction, reversal=not same, zoom=zoom_now)
            min_ms = max(MIN_PULSE_MS, fit.min_effective_ms)
            min_px = fit.angle(min_ms) * px_per_deg
            move_dir = direction
            too_long = same and limits.over("align.shortest_pulse", min_px, 2.0 * need_px, strict=True)
            if too_long and backoffs[axis] >= cfg.max_backoffs:
                # backed off and re-approached twice without getting closer (real SV3C: a
                # target a few px beyond the tilt stop) - accept the residual
                quantized.append(axis)
                entry[f"{axis}_quantum_px"] = min_px
                entry[f"{axis}_backoff_limit"] = True
                continue
            if too_long:
                # even the shortest same-direction pulse would overshoot by more than
                # the current error: back off (reversal), re-approach next iteration
                backoffs[axis] += 1
                move_dir = -direction
                fit = model.fit_for(axis, move_dir, reversal=True, zoom=zoom_now)
                target_px = cfg.backoff_px
                entry[f"{axis}_backoff"] = True
                entry["backoff"] = True
            elif same:
                target_px = need_px + cfg.overshoot_px
            else:
                if need_px < cfg.min_quantum_fraction * min_px:
                    quantized.append(axis)
                    entry[f"{axis}_quantum_px"] = min_px
                    continue
                target_px = need_px
            dur = fit.duration_ms(target_px / px_per_deg)
            dur = int(round(min(max_pulse, max(min_ms, dur))))
            if sent_any:
                session.clock.sleep(cfg.inter_axis_pause_s)
            session.pulse(duration_ms=dur, note=f"{label}:{axis}", **{axis: move_dir})
            pulses += 1
            sent_any = True
            predicted = fit.angle(dur) * px_per_deg
            if move_dir == direction:
                move_quantum = quantum[axis]
            else:  # back-off: the quantum of the direction actually driven
                mq_fit = model.fit_for(axis, move_dir, reversal=False, zoom=zoom_now)
                move_quantum = mq_fit.angle(max(MIN_PULSE_MS, mq_fit.min_effective_ms)) * px_per_deg
            pending.append((axis, move_dir, predicted, move_quantum, "same" if last_dir[axis] == move_dir else "reversal"))
            entry[f"{axis}_ms"] = dur
            entry[f"{axis}_dir"] = move_dir
            entry[f"{axis}_kind"] = "same" if last_dir[axis] == move_dir else "reversal"
            entry[f"{axis}_predicted_px"] = predicted
            last_dir[axis] = move_dir
        if not sent_any:
            status = "end_stop" if blocked else ("quantized" if quantized else "aligned")
            break
    final = history[-1] if history else {}
    status, within_quantum = classify_final(status, final, quantum, cfg.deadband_px)
    return {
        "status": status,
        "within_quantum": within_quantum,
        "quantum_px": {k: round(v, 2) for k, v in quantum.items()},
        "ok": status in ("aligned", "quantized", "end_stop"),  # callers apply their own error threshold
        "end_stop": dict(at_stop),
        "backoffs": dict(backoffs),
        "iterations": len(history) - 1,
        "pulses": pulses,
        "final_dx": final.get("dx"),
        "final_dy": final.get("dy"),
        "final_scale": final.get("scale"),
        "final_quality": final.get("quality"),
        "seconds": time.monotonic() - t0,
        "history": history,
        "last_reason": lost_reason or (last.reason if last is not None else ""),
    }


def _zoom_by(session: Session, model: MotionModel, ln_delta: float) -> dict[str, Any]:
    """Open-loop zoom change by ``ln_delta`` (settles between chunks)."""
    max_pulse = session.driver.capabilities.max_pulse_ms
    total = model.zoom.duration_ms(ln_delta)
    n = max(1, math.ceil(total / max_pulse))
    for i in range(n):
        if i:
            session.settle()
        session.pulse(zoom=1 if ln_delta > 0 else -1, duration_ms=int(round(min(max_pulse, max(MIN_PULSE_MS, total / n)))), note="zoom-by")
    if session.zoom_estimate is not None:
        session.zoom_estimate *= math.exp(ln_delta)
    return {"ln": ln_delta, "pulses": n, "total_ms": total}


def predicted_net_motion(session: Session, model: MotionModel) -> tuple[dict[str, float], float]:
    """Dead-reckoned net pan/tilt (deg) and ln(zoom) of the session's pulses."""
    net_deg = {"pan": 0.0, "tilt": 0.0}
    net_ln_zoom = 0.0
    last: dict[str, int | None] = {"pan": None, "tilt": None}
    for rec in session.pulses:
        for axis in ("pan", "tilt"):
            v = getattr(rec, axis)
            if v:
                d = 1 if v > 0 else -1
                fit = model.fit_for(axis, d, reversal=last[axis] is not None and last[axis] != d)
                window_ms = rec.effective_window_s * 1000.0 - fit.overhead_s * 1000.0
                net_deg[axis] += d * fit.angle(window_ms)
                last[axis] = d
        if rec.zoom:
            net_ln_zoom += model.zoom.ln_change(1 if rec.zoom > 0 else -1, rec.duration_ms)
    return net_deg, net_ln_zoom


def reverse_dead_reckoning(session: Session, model: MotionModel, *, include_zoom: bool = True) -> dict[str, Any]:
    """Undo the session's net motion open-loop (zoom first, then pan/tilt).

    Unreliable after deliberate pushes into a stop (e.g. zoom to the wide stop):
    callers skip the zoom part when the zoom is known otherwise.
    """
    net_deg, net_ln_zoom = predicted_net_motion(session, model)
    max_pulse = session.driver.capabilities.max_pulse_ms
    sent: list[dict[str, Any]] = []
    if include_zoom and abs(net_ln_zoom) > 0.02:
        total = model.zoom.duration_ms(-net_ln_zoom)
        n = max(1, math.ceil(total / max_pulse))
        for _ in range(n):
            session.pulse(zoom=-1 if net_ln_zoom > 0 else 1, duration_ms=int(round(min(max_pulse, max(MIN_PULSE_MS, total / n)))), note="home:dr-zoom")
            session.settle()
        sent.append({"axis": "zoom", "ln": -net_ln_zoom, "pulses": n})
    last = last_directions(session)
    for axis in ("pan", "tilt"):
        want = -net_deg[axis]
        if abs(want) < 1e-6:
            continue
        d = 1 if want > 0 else -1
        durations = model.plan(axis, want, max_pulse, reversal=last[axis] is not None and last[axis] != d)
        for i, dur in enumerate(durations):
            if i:
                session.settle()
            session.pulse(duration_ms=dur, note=f"home:dr-{axis}", **{axis: d})
        sent.append({"axis": axis, "deg": want, "pulses": len(durations)})
    return {"net_deg": net_deg, "net_ln_zoom": net_ln_zoom, "sent": sent}


def return_home(session: Session, model: MotionModel | None = None, cfg: AlignConfig | None = None) -> dict[str, Any]:
    """Visually return to the session's start keyframe (zoom first, then pan/tilt)."""
    assert session.start_frame is not None
    reference = session.start_frame.image
    h, w = reference.shape[:2]
    model = model or MotionModel.prior(w, h)
    cfg = cfg or AlignConfig(deadband_px=2.0, max_iterations=16)
    t0 = time.monotonic()
    out: dict[str, Any] = {"used_dead_reckoning": False}
    session.guard_external = False  # our own last pulses may still be coasting
    session.settle_strict = False  # a return must finish: an unsettled frame is better than a stranded camera
    frame = session.settled_frame()
    r = session.aligner.align(reference, frame.image)
    start_zoom_known = session.start_zoom_estimate or 1.0
    use_wide_path = session.wide_start_frame is not None and start_zoom_known > 1.3
    if use_wide_path or ((not r.success or r.quality < cfg.min_quality) and session.wide_start_frame is not None):
        # robust path: back to the start direction at the wide stop, then zoom in.
        # A match between a zoomed start view and a wide view is not trusted
        # (a spurious match once skipped this path on the real camera).
        if session.zoom_estimate != 1.0:
            out["zoom_to_wide"] = {k: v for k, v in zoom_to_stop(session, -1).items() if k != "chain"}
        if session.pose_estimate is not None:
            pe = session.pose_estimate
            out["pose_estimate_move"] = {k: v for k, v in move_by(
                session, model, -pe[0], -pe[1], zoom=1.0, detect_stall=False, label="home:estimate"
            ).items() if k != "chunks"}
            session.pose_estimate = (0.0, 0.0)
        wres = visual_align(session, session.wide_start_frame.image, model, focal_px=model.focal_wide_px,
                            cfg=AlignConfig(deadband_px=2.0, max_iterations=10), label="home:wide")
        out["wide_align"] = {k: v for k, v in wres.items() if k != "history"}
        if start_zoom_known > 1.05:
            out["zoom_first"] = _zoom_by(session, model, math.log(start_zoom_known))
        frame = session.settled_frame()
        r = session.aligner.align(reference, frame.image)
    if (not r.success or r.quality < cfg.min_quality) and session.pose_estimate is not None:
        pe = session.pose_estimate
        out["pose_estimate_move"] = {k: v for k, v in move_by(
            session, model, -pe[0], -pe[1], zoom=session.zoom_estimate or 1.0, detect_stall=False, label="home:estimate"
        ).items() if k != "chunks"}
        session.pose_estimate = (0.0, 0.0)
        frame = session.settled_frame()
        r = session.aligner.align(reference, frame.image)
    if (not r.success or r.quality < cfg.min_quality) and session.start_zoom_estimate and session.zoom_estimate:
        # large zoom difference (e.g. wide stop vs zoomed start view): zoom first, then match
        ln = math.log(session.start_zoom_estimate / session.zoom_estimate)
        if abs(ln) > 0.05:
            out["zoom_first"] = _zoom_by(session, model, ln)
            frame = session.settled_frame()
            r = session.aligner.align(reference, frame.image)
    if (not r.success or r.quality < cfg.min_quality) and "pose_estimate_move" not in out:
        out["used_dead_reckoning"] = True
        out["dead_reckoning"] = reverse_dead_reckoning(session, model, include_zoom="zoom_first" not in out and session.zoom_estimate is None)
    start_zoom = session.start_zoom_estimate or float(model.notes.get("start_zoom_estimate", 1.0) or 1.0)
    result = visual_align(
        session, reference, model, focal_px=model.focal_wide_px * start_zoom, cfg=cfg, label="home"
    )
    out.update({k: v for k, v in result.items() if k != "history"})
    out["history"] = result["history"]
    final = session.settled_frame()
    fr = session.aligner.align(reference, final.image)
    out["final_check"] = {
        "success": fr.success,
        "dx": fr.pixel_dx,
        "dy": fr.pixel_dy,
        "scale": fr.scale,
        "quality": fr.quality,
    }
    tol = return_tolerance_px(result.get("quantum_px"), cfg)
    out["tolerance_px"] = tol
    out["ok"] = within_return_tolerance(out["final_check"], tol) and abs((fr.scale or 0) - 1) < 0.03
    out["seconds"] = time.monotonic() - t0
    if not fr.success:
        out["error"] = "could not verify return to start view"
    return out


# Zoom steps of ``zoom_to_stop``: each image pair of the chain changes the zoom by at
# most about 1.4x. A fixed 1.5 s pulse changes it by ~1.7x on the real camera and ~2x in
# the simulator; with OpenCV 5.1 a 2x pair from 3x gave 10 ratio-test matches (minimum
# 12) and the start zoom stayed unknown (docs/decisions.md, smaller zoom steps).
ZOOM_STEP_TARGET_LN = 0.35
ZOOM_FIRST_PULSE_MS = 600  # before any rate is measured
ZOOM_MIN_PULSE_MS = 300


def _next_zoom_pulse_ms(scale: float | None, window_s: float, chunk_ms: int, current_ms: int) -> int:
    """Pulse length for the next step from the zoom rate the last step measured."""
    if scale is None:
        return min(current_ms, chunk_ms)  # no measurement: stay small, a match failed
    ln = abs(math.log(scale))
    if window_s <= 0 or ln < 1e-6:
        return chunk_ms
    ms = ZOOM_STEP_TARGET_LN / (ln / window_s) * 1000.0
    return int(max(ZOOM_MIN_PULSE_MS, min(chunk_ms, ms)))


def zoom_to_stop(session: Session, direction: int, *, chunk_ms: int = 1500, max_pulses: int = 30) -> dict[str, Any]:
    """Zoom until the image scale stops changing (two pulses below 0.4 %).

    The first pulse is short; each next pulse is sized from the zoom rate the last step
    measured so that one step stays near ``ZOOM_STEP_TARGET_LN`` (``chunk_ms`` is the
    upper limit, reached at the stop where the image no longer changes).
    """
    chain: list[dict[str, Any]] = []
    stalled = 0
    before = session.settled_or_new()
    pulse_ms = min(chunk_ms, ZOOM_FIRST_PULSE_MS)
    for _ in range(max_pulses):
        rec = session.pulse(zoom=direction, duration_ms=pulse_ms, note="zoom-stop")
        after = session.settled_frame()
        r = session.aligner.align(before.image, after.image)
        retried = False
        if not zoom_match_ok(r):
            # one more capture of the same settled view (fresh sensor/JPEG noise): a big
            # zoom step can sit at the edge of what features match, and a dropped step
            # makes the start zoom silently wrong (sim: 1.42 instead of 3.0)
            again = session.read()
            r2 = session.aligner.align(before.image, again.image)
            retried = True
            if zoom_match_ok(r2):
                r, after = r2, again
        scale = r.scale if zoom_match_ok(r) else None
        chain.append({"window_s": rec.effective_window_s, "scale": scale, "dx": r.pixel_dx, "dy": r.pixel_dy,
                      "quality": r.quality, "retried": retried, "pulse_ms": pulse_ms})
        before = after
        if direction < 0 and session.zoom_estimate is not None:
            # follow the measured steps on the way out: a job that takes the camera over
            # mid zoom-out gets the zoom (a step without a measured scale: unknown again)
            session.zoom_estimate = session.zoom_estimate * scale if scale else None
        pulse_ms = _next_zoom_pulse_ms(scale, rec.effective_window_s or pulse_ms / 1000.0, chunk_ms, pulse_ms)
        if scale is not None and limits.under("zoom_stop.still", abs(math.log(scale)), 0.004, strict=True):
            stalled += 1
            if stalled >= 2:
                break
        else:
            stalled = 0
    total_ln = sum(math.log(c["scale"]) for c in chain if c["scale"])
    gap = any(c["scale"] is None for c in chain)
    if stalled >= 2 and direction < 0:
        session.zoom_estimate = 1.0
        if session.wide_start_frame is None and not any(rec.pan or rec.tilt for rec in session.pulses):
            session.wide_start_frame = before
            # first zoom-out of the session: the measured scale chain is the start zoom.
            # Every stage needs it for the wide return path; set it here so none can forget it
            # (paramcheck once did on a real camera and the return fell back to dead-reckoned zoom).
            if session.start_zoom_estimate is None and not any((rec.zoom or 0) > 0 for rec in session.pulses):
                if gap:  # a step without a measured scale: the chain does not tell the start zoom
                    session.log("zoom_chain_gap", chain=[c.get("scale") for c in chain])
                else:
                    session.start_zoom_estimate = math.exp(-total_ln) if total_ln else 1.0
                    session.log("start_zoom", value=session.start_zoom_estimate)  # for a later recovery
    elif direction > 0 and session.zoom_estimate is not None:
        session.zoom_estimate *= math.exp(total_ln)
    # zooming out without reaching the stop: the estimate already followed every step
    return {"direction": direction, "pulses": len(chain), "chain": chain, "total_ln_scale": total_ln,
            "reached_stop": stalled >= 2, "chain_gap": gap}


def move_by(
    session: Session,
    model: MotionModel,
    d_pan: float,
    d_tilt: float,
    *,
    zoom: float = 1.0,
    detect_stall: bool = True,
    stall_fraction: float = 0.5,
    label: str = "move",
    tilt_deg: float | None = None,
) -> dict[str, Any]:
    """Open-loop relative move (degrees) with the two-state model.

    Chunks longer than the max pulse are sent one at a time with a settle in
    between. With ``detect_stall`` every chunk is checked visually: if the image
    moved less than ``stall_fraction`` of the prediction the axis is at an end
    stop; the move on that axis is stopped and a short reverse pulse backs off.
    The first pulse of a session on an axis alone does not show an end stop.
    ``tilt_deg`` (elevation during the pan part) scales the expected pan image
    shift by cos(tilt): looking steeply down, a pan moves the image less and
    would otherwise look like an end stop.
    Returns the predicted (dead-reckoned) motion actually commanded.
    """
    max_pulse = session.driver.capabilities.max_pulse_ms
    last = last_directions(session)
    px_per_deg = model.px_per_deg(zoom)
    predicted = {"pan": 0.0, "tilt": 0.0}
    stalled: dict[str, int] = {}
    chunks: list[dict[str, Any]] = []
    for axis, delta in (("pan", d_pan), ("tilt", d_tilt)):
        if abs(delta) < 1e-3:
            continue
        d = 1 if delta > 0 else -1
        remaining = abs(delta)
        while remaining > 1e-3:
            rev = last[axis] is not None and last[axis] != d
            first = last[axis] is None
            fit = model.fit_for(axis, d, reversal=rev, zoom=zoom)
            min_ms = max(MIN_PULSE_MS, fit.min_effective_ms)
            dur = fit.duration_ms(remaining)
            if dur < min_ms:
                if limits.under("drive.shortest_pulse", remaining, 0.6 * fit.angle(min_ms), strict=True):
                    break
                dur = min_ms
            dur = int(round(min(max_pulse, dur)))
            before = session.settled_or_new() if detect_stall else None
            session.pulse(duration_ms=dur, note=f"{label}:{axis}", **{axis: d})
            step = fit.angle(dur)
            last[axis] = d
            after = session.settled_frame()
            chunk = {"axis": axis, "dir": d, "ms": dur, "kind": "reversal" if rev else "same", "predicted_deg": step}
            if before is not None:
                r = session.aligner.align(before.image, after.image)
                if r.success and r.pixel_dx is not None and r.pixel_dy is not None:
                    observed_px = -d * r.pixel_dx if axis == "pan" else d * r.pixel_dy
                    chunk["observed_px"] = observed_px
                    predicted_px = step * px_per_deg
                    if axis == "pan" and tilt_deg is not None:
                        predicted_px *= max(0.1, math.cos(math.radians(tilt_deg)))
                    chunk["predicted_px"] = predicted_px
                    suspect = (limits.over("drive.end_stop_expected", predicted_px, 20)
                               and limits.under("drive.end_stop", observed_px, stall_fraction * predicted_px, strict=True)
                               and not rev)
                    if suspect and first:
                        # the last direction before this session is unknown: the pulse may have run
                        # in the gear slack. What is missing is driven again, and that decides
                        chunk["maybe_slack"] = True
                        step *= max(0.0, observed_px / predicted_px)
                    elif suspect:
                        stalled[axis] = d
                        session.log("end_stop_suspected", axis=axis, direction=d, observed_px=observed_px, predicted_px=predicted_px)
                        back = model.fit_for(axis, -d, reversal=True, zoom=zoom)
                        back_ms = int(round(min(max_pulse, max(min_ms, back.duration_ms(2.0)))))
                        session.pulse(duration_ms=back_ms, note=f"{label}:{axis}:backoff", **{axis: -d})
                        last[axis] = -d
                        step = max(0.0, observed_px / px_per_deg) - back.angle(back_ms)
                        session.settled_frame()
                        chunk["backoff_ms"] = back_ms
                        predicted[axis] += d * step
                        chunks.append(chunk)
                        break
            predicted[axis] += d * step
            remaining -= step
            chunks.append(chunk)
    return {"predicted_deg": predicted, "stalled": stalled, "chunks": chunks}


__all__ = [
    "AlignConfig",
    "SafetyAbort",
    "last_directions",
    "move_by",
    "_zoom_by",
    "zoom_to_stop",
    "pixel_error_to_angles",
    "predicted_net_motion",
    "return_home",
    "reverse_dead_reckoning",
    "visual_align",
]
