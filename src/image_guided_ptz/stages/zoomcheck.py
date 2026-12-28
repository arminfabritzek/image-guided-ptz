"""Zoom check: pan AND tilt angular speed at an intermediate zoom.

The calibration measured the zoom slowdown with pan pulses only and the motion
model applied it to tilt as well. On a real camera the zoomed goto trials stalled
almost only in tilt, so this stage measures both axes at the same zoom:

* zoom out to the wide stop (reference frame), zoom in to ``mid_zoom``,
* the zoom actually reached (match scale vs the wide frame) vs the commanded one,
* per axis and direction a take-up pulse sized to the gear slack (repeated until it
  moves, and then one short pulse must move too), then two short and (in the
  setup) three long pulses (80/80/800/800/800 ms) as clean same-direction steps; a
  line through them gives speed (slope) and the fixed part of a pulse (intercept);
  tilt goes down first (the start view sits near the upper tilt stop),
* end-stop safety: a clean pulse that moves less than a quarter of the expected
  angle is repeated once with the short pulse; only if that repeat stays still
  as well (judged against the measured pulse, not the guess) is it an end stop,
  and one reverse pulse as long as both backs off. A long pulse clearly shorter than
  another long one is judged the same way; if it was the stop, that pulse is left out,
  and the level still counts if enough whole ones remain.

The pulse pattern is symmetric, so the net pan/tilt motion is about zero.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from image_guided_ptz import limits
from image_guided_ptz.control import _zoom_by, return_home, zoom_match_ok, zoom_to_stop
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Session
from image_guided_ptz.stages.common import Rig, report_dir, utc_now, write_json

AXIS_FIRST_DIR: dict[str, int] = {"pan": 1, "tilt": -1}  # tilt down first (upper stop near the start view)
LONG_PULSE_MIN_MS = 200  # a long pulse is halved (once per level) down to this when its shift cannot be matched
# The line through short and long pulses needs their real lengths this far apart (the fit
# itself refuses below LINE_MIN_SPAN_S). A connection that delays the Stop makes short pulses
# longer than ordered (80 ms became 145 ms on a Linux loopback at three times the speed);
# the long pulse then has to be longer, too.
LINE_MIN_SPAN_S = 0.1
LONG_ABOVE_SHORT_S = 0.12
# long pulses per direction in the setup. One per direction left a 10-20 % difference
# between the two directions of one level unexplained (real camera: pan +1.26 deg in
# a check run, 1.17-1.20 at the same spot in two other runs); with three the scatter
# of a direction is visible in the report
ZOOM_LONG_REPEATS = 3
# a level's row of an axis counts only with at least this many matched long pulses (and
# one short pulse) in each direction; a real setup run's tilt row at 3.80x came from one
# halved long pulse per direction (400 and 200 ms) and was wrong (jump 0.54 deg)
ZOOM_LEVEL_MIN_LONG = 2
# a long pulse more than this share off the median of its direction (same length) is
# left out; the SV3C's two directions of one level differed by 10-20 %
LONG_AGREE_FRACTION = 0.35
# a long pulse is shortened (halved, down to LONG_PULSE_MIN_MS) before a level until the
# model's predicted shift stays below this share of the field of view along the axis: in
# a world without zoom slow-down, 800 ms at 4.1x (~6.7 deg of a ~8.6 deg tall view)
# "matched" twice with wrong shifts (3.7 and 2.0 deg) and bent the line. The model holds
# the rows of the lower levels by then; on the SV3C 800 ms at 3.8x is ~1.2 deg of ~9 deg
LONG_MAX_FOV_FRACTION = 0.4
# after an axis, back to its start within this (two tries)
RECENTRE_TOL_DEG = 0.5
RECENTRE_TRIES = 2
TAKEUP_MOVED_PX = 3.0  # a take-up pulse that shifts the image more than this has moved
SMALL_MOVE_FRACTION = 0.25  # a clean pulse below this share of the expected angle is suspect
# a long pulse shorter than the longest one of the axis by more than this share is suspect, too:
# it may have ended in the stop after most of its way. The two directions differ by 10-20 % (SV3C).
# Only the repeat decides, so a harmless suspect costs one short pulse
CUT_SHORT_FRACTION = 0.2
# the repeat of a suspect pulse "stays still" below this many pixels or below this share of
# the suspect pulse (scaled to the repeat's length); a slow axis repeats its small move
STILL_PX = 1.5
STILL_FRACTION = 0.5


def _line_fit(xs: list[float], ys: list[float]) -> tuple[float, float] | None:
    """Least-squares angle = intercept + slope * window (needs two distinct windows)."""
    if len(xs) < 2 or max(xs) - min(xs) < LINE_MIN_SPAN_S:
        return None
    slope, intercept = np.polyfit(np.asarray(xs), np.asarray(ys), 1)
    return float(slope), float(intercept)


def _least_long_ms(rows: list[dict[str, Any]], short_ms: int) -> int:
    """How long a long pulse has to be at least, after how long the short ones really were."""
    lasted = [r["window_s"] for r in rows if r["duration_ms"] == short_ms and r.get("window_s")]
    return 10 * math.ceil(100.0 * (max(lasted) + LONG_ABOVE_SHORT_S)) if lasted else 0


def _recentre(session: Session, model: MotionModel, axis: str, zoom: float, ref: Any, *,
                last_dir: int, fit: tuple[float, float] | None) -> dict[str, Any]:
    """Pulse the axis back to where its measurement started (image against ``ref``).

    The rounds go one way and back, but the two directions do not move exactly alike
    (SV3C pan at 2.35x: +1.26 / -1.27 deg, at 2.31x +1.17 / -1.26) and the take-ups
    differ; over six levels with three rounds each that adds up, and the simulator
    crept into the tilt stop 3 deg away by the fifth level. Not a measurement. The
    pulse length comes from ``fit`` (the line just measured at this zoom: angle =
    intercept + slope * window), else the model; the gear slack is added on a
    reversal; after each pulse the image is measured again and the next pulse is
    scaled by what the last one moved."""
    f_z = model.focal_wide_px * zoom
    out: dict[str, Any] = {"before_deg": None, "after_deg": None, "pulses": []}

    def displacement() -> float | None:
        cur = session.settled_frame()
        r = session.aligner.align(ref.image, cur.image)
        if not (r.success and r.pixel_dx is not None and r.pixel_dy is not None):
            return None
        px = -r.pixel_dx if axis == "pan" else r.pixel_dy  # camera displacement, + = direction +1
        return math.copysign(math.degrees(math.atan(abs(px) / f_z)), px)

    disp = displacement()
    out["before_deg"] = disp
    scale = 1.0
    for _ in range(RECENTRE_TRIES):
        if disp is None:
            out["error"] = "no image match with the start of the axis"
            break
        if abs(disp) <= RECENTRE_TOL_DEG:
            break
        d = -1 if disp > 0 else 1
        key = f"{axis}{'+' if d > 0 else '-'}"
        slack = model.backlash_deg(key) if d != last_dir else 0.0
        want = abs(disp) / scale + slack
        if fit is not None and fit[0] > 0:
            ms = (want - fit[1]) / fit[0] * 1000.0
        else:
            ms = model.fit_for(axis, d, zoom=zoom).duration_ms(want)
        ms = int(min(session.driver.capabilities.max_pulse_ms, max(80.0, ms)))
        session.pulse(duration_ms=ms, note=f"zoomcheck:{axis}:recentre", **{axis: d})
        new = displacement()
        out["pulses"].append({"direction": d, "duration_ms": ms, "after_deg": new})
        if new is not None:
            moved = (new - disp) * d
            if moved > 0.05:
                scale = min(4.0, max(0.25, scale * moved / abs(disp)))
        disp, last_dir = new, d
    out["after_deg"] = disp
    return out


def measure_axis_speeds(session: Session, model: MotionModel, zoom: float, *,
                        durations: tuple[int, int] = (80, 800), long_repeats: int = 1,
                        tilt_first: int = AXIS_FIRST_DIR["tilt"]) -> dict[str, Any]:
    """Per axis, in rounds one way and back: take-up, then (first round only) short,
    short, then one long pulse per direction. The take-up includes the gear slack;
    the others are clean same-direction steps. ``long_repeats`` rounds give that many
    long pulses per direction without travelling further than one round; long pulses
    of a direction that disagree with their median are left out (``long_spread``), and
    ``long_confirmed`` says whether there were two to compare. Short pulses less than half or more
    than twice their median are left out too. Each axis gets ``valid``:
    false (with ``invalid``, the reason) after an end stop, a direction without motion,
    or fewer than ``ZOOM_LEVEL_MIN_LONG`` matched long pulses in a direction.
    A line through the clean steps (two durations) separates speed (slope) from
    the fixed part of a pulse (intercept) - a real-camera run showed short pulses at
    7x moving ~2.7x further and long ones ~0.7x as far as the zoom-scaled model
    predicted."""
    short_ms, long_ms = durations
    f_z = model.focal_wide_px * zoom
    out: dict[str, Any] = {}
    prev = session.settled_frame()
    long_planned = long_ms
    for axis, first_dir in {**AXIS_FIRST_DIR, "tilt": tilt_first}.items():
        rows: list[dict[str, Any]] = []
        stopped = False
        blind = False
        last_dir = 0
        axis_ref = prev
        long_ms = long_planned
        half_px = (model.width if axis == "pan" else model.height) / 2.0
        fov = 2.0 * math.degrees(math.atan(half_px / f_z))
        while (long_ms // 2 >= LONG_PULSE_MIN_MS
               and limits.over("zoom_level.long_pulse",
                               max(model.fit_for(axis, dd, zoom=zoom).angle(long_ms) for dd in (1, -1)),
                               LONG_MAX_FOV_FRACTION * fov, strict=True)):
            long_ms //= 2
        # rounds: each round goes one way and back, so the camera never travels further
        # from the measuring pose than with one long pulse per direction (the geometry the
        # 3 deg margin below the tilt stop was checked with on the SV3C, in a check run).
        # Three long pulses in a row per direction swept ~8 deg one way at 1.8x
        for rnd in range(max(1, long_repeats)):
            for d in (first_dir, -first_dir):
                # take up the gear slack first (on every reversal): at zoom one short pulse
                # may not cover it (simulator: 1.8 deg slack vs 0.2 deg per 80 ms), and the
                # next "clean" pulse would still run in the slack
                key = f"{axis}{'+' if d > 0 else '-'}"
                takeup_deg = 1.5 * model.backlash_deg(key) + 0.2
                takeup_ms = int(min(session.driver.capabilities.max_pulse_ms,
                                    max(300.0, model.fit_for(axis, d, zoom=zoom).duration_ms(takeup_deg))))

                def step(ms: int, kind: str) -> float | None:
                    """One pulse in direction d; the image shift along it (px), None if unmatched."""
                    nonlocal prev
                    session.pulse(duration_ms=ms, note=f"zoomcheck:{axis}{d:+d}:{kind}", **{axis: d})
                    cur = session.settled_frame()
                    r = session.aligner.align(prev.image, cur.image)
                    prev = cur
                    signed = None
                    if r.success and r.pixel_dx is not None and r.pixel_dy is not None:
                        signed = -d * r.pixel_dx if axis == "pan" else d * r.pixel_dy
                    rows.append({"direction": d, "duration_ms": ms, "kind": kind, "success": r.success,
                                 "signed_px": signed, "round": rnd})
                    return signed

                engaged = False
                for _ in range(4):  # until the image visibly moves in direction d: gears engaged
                    signed = step(takeup_ms, "takeup")
                    if signed is not None and limits.over("zoom_level.takeup", signed, TAKEUP_MOVED_PX, strict=True):
                        # a move alone does not prove the gears engaged: pressed into a stop, the
                        # camera springs back on a reversal before the slack starts (a real setup run:
                        # tilt-up into the stop, then down: the take-up moved, the next 80 ms pulse
                        # 0.148 deg instead of ~0.45). One short pulse must move as well.
                        check = step(short_ms, "takeup_check")
                        if check is not None and limits.over("zoom_level.engaged", check, STILL_PX, strict=True):
                            engaged = True
                            break
                if not engaged:
                    # nothing moved: end stop or blind view - back off once, skip the rest
                    rows[-1]["end_stop_or_blind"] = True
                    session.pulse(duration_ms=takeup_ms, note=f"zoomcheck:{axis}:backoff", **{axis: -d})
                    prev = session.settled_frame()
                    blind = True
                    break
                long_ms = max(long_ms, _least_long_ms(rows, short_ms))
                last_dir = d
                queue = ([short_ms, short_ms] if rnd == 0 else []) + [long_ms]
                while queue:
                    ms = queue.pop(0)
                    rec = session.pulse(duration_ms=ms, note=f"zoomcheck:{axis}{d:+d}:{ms}", **{axis: d})
                    cur = session.settled_frame()
                    r = session.aligner.align(prev.image, cur.image)
                    kind = "clean"
                    prev = cur
                    row: dict[str, Any] = {"direction": d, "duration_ms": ms, "kind": kind, "success": r.success,
                                           "round": rnd}
                    rows.append(row)
                    if not r.success:
                        # a long pulse that shifted the image too far to match (a camera that
                        # does not slow down at zoom): once more at half the length
                        half = max(ms // 2, _least_long_ms(rows, short_ms))
                        if ms > short_ms and ms // 2 >= LONG_PULSE_MIN_MS and ms == long_ms and half < ms:
                            long_ms = half
                            queue = [long_ms if q == ms else q for q in queue] + [long_ms]
                            row["retry_ms"] = long_ms
                        continue
                    px = abs((r.pixel_dx if axis == "pan" else r.pixel_dy) or 0.0)
                    deg = math.degrees(math.atan(px / f_z))
                    row.update(px=px, deg=deg, window_s=float(rec.effective_window_s or ms / 1000.0))
                    if ms == short_ms and (least := _least_long_ms(rows, short_ms)) > long_ms:
                        queue = [least if q == long_ms else q for q in queue]
                        long_ms = least
                    expected = model.fit_for(axis, d, zoom=zoom).angle(ms)
                    longest = max((r["deg"] for r in rows[:-1] if r["kind"] == "clean" and r["duration_ms"] == ms > short_ms
                                   and r.get("deg") is not None), default=0.0)
                    cut_short = limits.under("zoom_level.cut_short", deg, (1.0 - CUT_SHORT_FRACTION) * longest, strict=True)
                    small = expected > 0.05 and limits.under("zoom_level.small_move", deg, SMALL_MOVE_FRACTION * expected,
                                                             strict=True)
                    if small or cut_short:
                        # an end stop, or an axis slower than the guess / the last of the gear
                        # slack. A real setup run: tilt at 1.83x moved 0.148 deg per
                        # 80 ms against 0.593 expected (limit 0.148) and lost its row. The guess
                        # is only a guess at the first zoom level, so one short repeat decides,
                        # judged against what this pulse moved.
                        row.update(small_move=True, expected_deg=expected)
                        idx = len(rows) - 1
                        rec2 = session.pulse(duration_ms=short_ms, note=f"zoomcheck:{axis}{d:+d}:confirm", **{axis: d})
                        cur2 = session.settled_frame()
                        r2 = session.aligner.align(prev.image, cur2.image)
                        prev = cur2
                        crow: dict[str, Any] = {"direction": d, "duration_ms": short_ms, "kind": "confirm",
                                                "success": r2.success, "confirm_of": idx, "round": rnd}
                        rows.append(crow)
                        still = True  # an unmatched repeat counts as still: safe side
                        if r2.success:
                            px2 = abs((r2.pixel_dx if axis == "pan" else r2.pixel_dy) or 0.0)
                            deg2 = math.degrees(math.atan(px2 / f_z))
                            crow.update(px=px2, deg=deg2, window_s=float(rec2.effective_window_s or short_ms / 1000.0))
                            ref = deg * min(1.0, short_ms / ms)
                            still = (limits.under("zoom_level.repeat_still", px2, STILL_PX, strict=True)
                                     or limits.under("zoom_level.repeat_moved", deg2, STILL_FRACTION * ref, strict=True))
                        if still:
                            # end stop (image stops shifting): back off both pulses, do not keep driving into it
                            row["end_stop"] = crow["end_stop"] = True
                            back_ms = min(session.driver.capabilities.max_pulse_ms, ms + short_ms)
                            session.pulse(duration_ms=back_ms, note=f"zoomcheck:{axis}:backoff", **{axis: -d})
                            prev = session.settled_frame()
                            last_dir = -d
                            stopped = small  # after most of its way: the pulses before were whole, and may be enough
                            break
                        # it moves: the repeat is a clean same-direction step. A same-length
                        # suspect that moved clearly less than its repeat ran partly in the slack
                        crow["kind"] = "clean"
                        if ms == short_ms and limits.under("zoom_level.in_slack", deg, STILL_FRACTION * crow["deg"],
                                                           strict=True):
                            row["excluded"] = "moved less than half of its repeat: partly in the gear slack"
                if rnd == 0:
                    # the first clean short pulse against the second, independent of the guess:
                    # one that moved less than half as far ran partly in the slack
                    shorts = [r for r in rows if r["direction"] == d and r.get("kind") == "clean"
                              and r["duration_ms"] == short_ms and r.get("deg") is not None
                              and not r.get("excluded") and not r.get("end_stop")]
                    if len(shorts) >= 2 and limits.under("zoom_level.in_slack", shorts[0]["deg"],
                                                         STILL_FRACTION * shorts[1]["deg"], strict=True):
                        shorts[0]["excluded"] = "moved less than half of the next short pulse: partly in the gear slack"
                if stopped:
                    break
            if stopped or blind:
                break
        # the long pulses of one direction must agree: "matched" is not "right" (a wrong
        # match read 0.38 deg next to 7.5 deg for the same 800 ms in the simulator)
        spread: dict[str, float | None] = {}
        for dd in (first_dir, -first_dir):
            longs = [r for r in rows if r["direction"] == dd and r.get("kind") == "clean" and r.get("deg") is not None
                     and r["duration_ms"] > short_ms and not r.get("end_stop") and not r.get("excluded")]
            by_ms: dict[int, list[dict[str, Any]]] = {}
            for r in longs:
                by_ms.setdefault(r["duration_ms"], []).append(r)
            worst = None
            for group in by_ms.values():
                if len(group) < 2:
                    continue
                med = float(np.median([r["deg"] for r in group]))
                for r in group:
                    dev = abs(r["deg"] - med) / med if med > 0 else math.inf
                    if limits.over("zoom_level.long_agree", dev, LONG_AGREE_FRACTION, strict=True):
                        r["excluded"] = f"long pulse {dev:.0%} off the median of its direction ({med:.3f} deg)"
                vals = [r["deg"] for r in group]
                sp = (max(vals) - min(vals)) / med if med > 0 else None
                worst = sp if worst is None or (sp is not None and sp > worst) else worst
            spread[f"{dd:+d}"] = worst
        # the short pulses as well, over both directions (two each): one wrong match among them
        # tilts the line through short and long pulses (simulator: 1.7 instead of 3.25 deg/s).
        # On a real camera they were 0.75 to 1.12 of their median
        shorts = [r for r in rows if r.get("kind") == "clean" and r["duration_ms"] == short_ms
                  and r.get("deg") is not None and not r.get("end_stop")]
        if len(shorts) >= 3:
            med = float(np.median([r["deg"] for r in shorts]))
            for r in shorts:
                if (limits.under("zoom_level.short_agree", r["deg"], STILL_FRACTION * med, strict=True)
                        or limits.over("zoom_level.short_agree", r["deg"], med / STILL_FRACTION, strict=True)):
                    r.setdefault("excluded", f"short pulse of {r['deg']:.3f} deg, the median is {med:.3f}")
        clean = [r for r in rows if r.get("kind") == "clean" and r.get("deg") is not None
                 and not r.get("end_stop") and not r.get("excluded")]
        fit = _line_fit([r["window_s"] for r in clean], [r["deg"] for r in clean])
        recentre = None
        # only with several rounds (one round: the sequence zoomcheck used on the camera);
        # after an end stop the level does not count and the back-off is enough
        if long_repeats > 1 and not (stopped or blind):
            recentre = _recentre(session, model, axis, zoom, axis_ref, last_dir=last_dir, fit=fit)
            prev = session.settled_frame()
        need_long = min(ZOOM_LEVEL_MIN_LONG, long_repeats)
        invalid = None
        if stopped:
            invalid = "end stop"
        elif blind or any(r.get("end_stop_or_blind") for r in rows):
            invalid = "no motion seen in one direction (end stop or no image match)"
        else:
            for dd in (first_dir, -first_dir):
                n_long = sum(1 for r in clean if r["direction"] == dd and r["duration_ms"] > short_ms)
                n_short = sum(1 for r in clean if r["direction"] == dd and r["duration_ms"] == short_ms)
                if n_long < need_long and any(r["direction"] == dd and r.get("end_stop") for r in rows):
                    invalid = "end stop"
                    break
                if n_long < need_long or n_short < 1:
                    invalid = (f"direction {dd:+d}: {n_long} matched long and {n_short} short pulse(s), "
                               f"need {need_long} and 1")
                    break
        if invalid is None and fit is None:
            invalid = "no line through the pulses"
        if invalid is None and fit is not None and fit[0] <= 0:
            invalid = "speed not positive"
        wide = float(np.mean([model.fit_for(axis, 1).speed_dps, model.fit_for(axis, -1).speed_dps]))
        short = [r["deg"] for r in clean if r["duration_ms"] == short_ms]
        out[axis] = {
            "pulses": rows,
            "speed_dps_wide": wide,
            "speed_dps_at_zoom": fit[0] if fit else None,
            "intercept_deg_at_zoom": fit[1] if fit else None,
            "factor": fit[0] / wide if fit else None,
            "valid": invalid is None,
            "invalid": invalid,
            "long_spread": spread,
            # one long pulse per direction has none to be compared with: a wrong match goes unnoticed
            "long_confirmed": all(v is not None for v in spread.values()),
            "long_ms": long_ms,
            "recentre": recentre,
            "model_factor": model.speed_factor(zoom, axis),
            f"step_{short_ms}ms_deg": float(np.median(short)) if short else None,
            f"step_{short_ms}ms_deg_model": float(np.mean([model.fit_for(axis, dd, zoom=zoom).angle(short_ms) for dd in (1, -1)])),
            f"step_{short_ms}ms_deg_wide_model": float(np.mean([model.fit_for(axis, dd).angle(short_ms) for dd in (1, -1)])),
        }
    return out


# zoom levels for the setup's speed measurement. On the SV3C the pan/tilt speed falls in
# a step between 1.8x and 2.2x and is flat above; every pulse at zoom also makes a fixed
# jump of 0.3-0.4 deg. Three real-camera runs measured tilt 0.31-0.32 and pan 0.32-0.35
# of the wide speed at 1.82-1.89x, above the hand curve through 1.77x and 2.19x (0.25 and
# 0.30 at 1.85x): the step lies above 1.9x, and a near object sits at 1.93x. So the setup
# measures every 0.1x from 1.8x to 2.2x, and once above the step.
ZOOM_SPEED_LEVELS: tuple[float, ...] = (1.8, 1.9, 2.0, 2.1, 2.2, 3.8)
# Where the speed of neighbouring rows (the wide view included) differs by more than this
# factor and they lie further apart than the gap (ln), a row in between is worth its three
# minutes: the model draws a straight line there, and a camera that changes its speed in a
# step is then up to that factor off. At most so many extra rows; one that fails is left out.
ZOOM_JUMP_FACTOR = 1.35
ZOOM_JUMP_PULSE_MS = 400
ZOOM_JUMP_MIN_GAP_LN = 0.15
ZOOM_JUMP_LEVELS = 3
ZOOM_JUMP_SAME_LN = 0.15  # an extra row this close to the straight line (ln): no step in that gap
# closed-loop zoom tolerance per level (ln). The levels need not be hit exactly: each
# row holds the zoom measured in the image. The SV3C's smallest zoom step is not
# measured; the real-like simulator coasts ~12 % per zoom pulse, so neighbouring fine
# levels can land on the same zoom (a simulated setup: 1.74/1.83/1.86/1.98/2.04x)
ZOOM_SPEED_BAND_LN = 0.08
ZOOM_FINE_MAX = 2.2  # levels up to this are the fine ones
# the fine levels must give at least this many distinct measured zooms in this range
# (the step near 1.9x, a near object at 1.93x); bunched levels retry with small zoom steps
ZOOM_FINE_RANGE: tuple[float, float] = (1.75, 2.25)
ZOOM_FINE_MIN_DISTINCT = 3
ZOOM_BUNCH_RETRIES = 2  # minimal zoom pulses for a level that lands on a measured zoom
ZOOM_FILL_TRIES = 4  # extra levels in the widest gap of the fine range (one zoom move each)
# a level further than this (ln) above the current zoom is approached in measured steps
ZOOM_STEP_MAX_LN = 0.5
ZOOM_WAYPOINT_LN = 0.4
# a level that lands within this (ln) of a zoom already measured is not measured again
ZOOM_LEVEL_MIN_GAP_LN = 0.02


def distinct_zooms(zooms: list[float], lo: float = ZOOM_FINE_RANGE[0], hi: float = ZOOM_FINE_RANGE[1]) -> list[float]:
    """The zooms in [lo, hi] at least ``ZOOM_LEVEL_MIN_GAP_LN`` apart (greedy, ascending)."""
    out: list[float] = []
    for z in sorted(z for z in zooms if lo <= z <= hi):
        if not out or limits.over("zoom_level.distinct", math.log(z / out[-1]), ZOOM_LEVEL_MIN_GAP_LN):
            out.append(z)
    return out


def _jump_pulse(model: MotionModel, axis: str, zoom: float) -> float:
    return float(np.mean([model.fit_for(axis, d, zoom=zoom).angle(ZOOM_JUMP_PULSE_MS) for d in (1, -1)]))


def same_pulses(a: MotionModel, b: MotionModel, zoom: float) -> bool:
    """Both models turn the camera about as far there: the row in between added nothing."""
    return all(limits.under("zoom_level.no_jump",
                            abs(math.log(max(_jump_pulse(a, axis, zoom), 1e-6) / max(_jump_pulse(b, axis, zoom), 1e-6))),
                            ZOOM_JUMP_SAME_LN) for axis in ("pan", "tilt"))


def jump_level(model: MotionModel, rows: dict[str, list[list[float]]], tried: list[float],
               fine: list[float] | None = None) -> float | None:
    """The zoom for one more row: the middle of the neighbours between which a pulse of
    ``ZOOM_JUMP_PULSE_MS`` changes its angle most, if that is a jump; None if the table
    needs none (or one was tried there). Next to a row of ``fine`` the straight line between
    the rows was right: the speed changes evenly there, not in a step. ``model`` holds ``rows`` already. The angle, not
    the slope: at tele the slope comes from short pulses and scatters far more."""
    best: tuple[float, float] | None = None
    for axis, rr in rows.items():
        zooms = [1.0] + sorted(r[0] for r in rr)
        for z0, z1 in zip(zooms, zooms[1:]):
            if limits.under("zoom_level.jump_gap", math.log(z1 / z0), ZOOM_JUMP_MIN_GAP_LN):
                continue
            if any(abs(math.log(z / f)) < 1e-6 for f in fine or [] for z in (z0, z1)):
                continue
            a0, a1 = _jump_pulse(model, axis, z0), _jump_pulse(model, axis, z1)
            if min(a0, a1) <= 0:
                continue
            change = abs(math.log(a1 / a0))
            mid = math.sqrt(z0 * z1)
            if limits.over("zoom_level.jump", change, math.log(ZOOM_JUMP_FACTOR), strict=True) and (best is None or change > best[0]) \
                    and all(abs(math.log(mid / t)) > ZOOM_JUMP_MIN_GAP_LN / 2 for t in tried):
                best = (change, mid)
    return best[1] if best else None


def _zoom_from_wide(session: Session, model: MotionModel, wide: np.ndarray, target: float,
                    gain: float) -> tuple[float, list[dict[str, Any]], float]:
    """From the wide stop, one zoom-in move sized for ``target`` (the move is continuous
    in pulse length, unlike the ~12 % a closed-loop correction pulse coasts), measured
    against the wide frame. Returns (zoom, steps, gain learned from this move)."""
    zoom_to_stop(session, -1)
    session.zoom_estimate = 1.0
    predicted = math.log(target) / gain
    _zoom_by(session, model, predicted)
    frame = session.settled_frame()
    r = session.aligner.align(wide, frame.image)
    if zoom_match_ok(r) and 0.5 < r.scale / target < 2.0:
        z, how = float(r.scale), "wide"
        gain = min(3.0, max(0.33, math.log(z) / predicted)) if z > 1.0 else gain
    else:
        z, how = target, "model"
    session.zoom_estimate = z
    return z, [{"dir": 1, "ms": None, "zoom": z, "how": how, "from_wide": True}], gain


def _zoom_unverified(steps: list[dict[str, Any]]) -> bool:
    """True if a zoom step of this level fell back to the model: the zoom is not known
    from the image from there on (a later "chain" step builds on the guess)."""
    return any(st.get("how") == "model" for st in steps)


def _small_zoom_step(session: Session, wide: np.ndarray, z: float, direction: int) -> tuple[float, str]:
    """One minimal zoom pulse; the new zoom measured against the wide frame (else
    against the previous frame, else unchanged and "model")."""
    from image_guided_ptz.drivers.base import MIN_PULSE_MS

    prev = session.settled_or_new()
    session.pulse(zoom=direction, duration_ms=MIN_PULSE_MS, note="zoomspeed:small-step")
    frame = session.settled_frame()
    r = session.aligner.align(wide, frame.image)
    if zoom_match_ok(r) and 0.67 < r.scale / z < 1.5:
        z_new, how = float(r.scale), "wide"
    else:
        rc = session.aligner.align(prev.image, frame.image)
        if zoom_match_ok(rc) and 0.67 < rc.scale < 1.5:
            z_new, how = z * float(rc.scale), "chain"
        else:
            z_new, how = z, "model"
    session.zoom_estimate = z_new
    return z_new, how


# points of the 1/zoom guess; the model interpolates linearly in ln(zoom), so two end
# points [[1, 1], [8, 0.125]] gave 0.75 at 1.83x instead of 0.55 (a real setup run)
ZOOM_PRIOR_POINTS: tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)


def zoom_prior(model: MotionModel) -> None:
    """Cautious stand-in before anything is measured at zoom: angular speed ~ 1/zoom.

    Only used to size the take-up pulses and to flag suspect small moves during the
    measurement (with the wide speed an 800 ms pulse at 3.8x would be expected to
    move ~5 deg, the SV3C moves ~1.2 deg). It does not decide an end stop: a repeat
    pulse does (``measure_axis_speeds``)."""
    for axis in ("pan", "tilt"):
        if not model.speed_scale_axis.get(axis):
            model.speed_scale_axis[axis] = [[z, 1.0 / z] for z in ZOOM_PRIOR_POINTS]


def store_zoom_rows(model: MotionModel, rows: dict[str, list[list[float]]], source: str) -> list[str]:
    """Write measured [zoom, factor, intercept] rows per axis as the model's zoom tables
    (slope factor in ``speed_scale_axis``, intercept in ``intercept_axis``) and drop the
    old single-pulse ``speed_scale`` table, which conflated slope and intercept."""
    updated = []
    for axis, rr in rows.items():
        if not rr:
            continue
        rr = sorted(rr)
        model.speed_scale_axis[axis] = [[1.0, 1.0]] + [[z, f] for z, f, _ in rr]
        model.intercept_axis[axis] = [[z, i] for z, _, i in rr]
        model.notes.setdefault("speed_scale_sources", {})[axis] = (
            f"{source}: slope+intercept at " + ", ".join(f"{z:.2f}x" for z, _, _ in rr))
        updated.append(axis)
    if updated:
        model.speed_scale = [[1.0, 1.0]]
    return updated


def measure_zoom_speeds(session: Session, model: MotionModel, *, levels: tuple[float, ...] = ZOOM_SPEED_LEVELS,
                        durations: tuple[int, int] = (80, 800), long_repeats: int = ZOOM_LONG_REPEATS,
                        source: str = "setup zoom", rows: dict[str, list[list[float]]] | None = None,
                        stop_on_failure: bool = False,
                        before_level: Callable[[float], bool] | None = None,
                        fine_check: bool | None = None, tilt_first: int = AXIS_FIRST_DIR["tilt"]) -> dict[str, Any]:
    """Pan/tilt speed and fixed jump per pulse at several zooms, like ``zoomcheck``.

    Starts at the wide stop. For each level (increasing): closed-loop zoom to the
    level (measured against the wide frame, chain fallback), then
    ``measure_axis_speeds`` with two short and ``long_repeats`` long pulses per
    direction. A level counts only as a whole: the zoom measured in the image and a
    valid row for both axes; otherwise it is ``failed`` and adds no row. ``rows``
    carries rows of levels measured earlier (another spot or an earlier chunk); all
    rows so far go into ``model`` before the next level, so take-up pulses and the
    end-stop check use the best current knowledge. ``stop_on_failure`` returns at the
    first failed level (``failed_level``); ``before_level(target)`` returning True
    stops before that level (``paused``). ``ok``: every level of ``levels`` measured.

    The levels need not be hit: a row holds the zoom measured in the image. A fine
    level that lands on a zoom already measured retries with minimal zoom pulses;
    after the last fine level (``fine_check``) at least ``ZOOM_FINE_MIN_DISTINCT``
    distinct zooms must lie in ``ZOOM_FINE_RANGE``, else up to ``ZOOM_FILL_TRIES``
    extra levels go into the widest gap, and if that is not enough the last fine
    level fails (``fine``). Leaves the camera zoomed in (the caller zooms out)."""
    from image_guided_ptz.stages.places import zoom_closed_loop  # late: places imports control/goto

    zoom_prior(model)
    rows = {a: [list(r) for r in (rows or {}).get(a, [])] for a in ("pan", "tilt")}
    if any(rows.values()):
        store_zoom_rows(model, rows, source)
    wide = session.settled_or_new().image
    session.zoom_estimate = 1.0
    out_levels: list[dict[str, Any]] = []
    done: list[float] = []
    failed: list[float] = []
    paused = False
    # the fine range is checked after its last level - in the setup's level set (also when
    # resumed with only some levels left), or when asked for
    if fine_check is None:
        fine_check = any(abs(t - ZOOM_FINE_MAX) < 1e-9 for t in levels)
    fine_last = max((t for t in levels if t <= ZOOM_FINE_MAX + 1e-9), default=None) if fine_check else None
    fine: dict[str, Any] | None = None

    def measure_here(entry: dict[str, Any], reached: float, steps: list[dict[str, Any]]) -> bool:
        """Pan/tilt at the current zoom into ``entry``; True if the level counts."""
        if _zoom_unverified(steps):
            entry["error"] = "zoom not measured in the image (a zoom step fell back to the model)"
        else:
            sp = measure_axis_speeds(session, model, reached, durations=durations, long_repeats=long_repeats,
                                     tilt_first=tilt_first)
            entry["speeds"] = {}
            entry["pulses"] = {axis: (sp.get(axis) or {}).get("pulses") or [] for axis in ("pan", "tilt")}
            bad = []
            for axis in ("pan", "tilt"):
                a = sp.get(axis) or {}
                entry["speeds"][axis] = {"factor": a.get("factor"), "intercept_deg": a.get("intercept_deg_at_zoom"),
                                         f"step_{durations[0]}ms_deg": a.get(f"step_{durations[0]}ms_deg"),
                                         "valid": bool(a.get("valid")), "invalid": a.get("invalid"),
                                         "long_spread": a.get("long_spread"), "recentre": a.get("recentre"),
                                         "clean": [{k: r.get(k) for k in ("direction", "duration_ms", "deg", "window_s",
                                                                          "excluded")}
                                                   for r in a.get("pulses") or [] if r.get("kind") == "clean"]}
                if not a.get("valid"):
                    bad.append(f"{axis}: {a.get('invalid')}")
            if bad:
                entry["error"] = "; ".join(bad)
        if entry.get("error"):
            entry["failed"] = True
            return False
        for axis in ("pan", "tilt"):
            sp_axis = entry["speeds"][axis]
            rows[axis].append([reached, float(sp_axis["factor"]), float(sp_axis["intercept_deg"])])
        store_zoom_rows(model, rows, source)
        return True

    def bunched(z: float, *, counts: bool = False) -> float | None:
        """The measured zoom ``z`` sits on. ``counts``: only one that counts as a fine level. A row just above
        the fine range (2.262x) does not, so a further try beside it (2.226x) does add a fine level."""
        have = [r[0] for r in rows["pan"]]
        return next((m for m in (distinct_zooms(have) if counts else have)
                     if limits.under("zoom_level.bunched", abs(math.log(z / m)), ZOOM_LEVEL_MIN_GAP_LN, strict=True)), None)

    def widest_gap() -> tuple[float, float]:
        lo, hi = ZOOM_FINE_RANGE
        edges = [lo] + distinct_zooms([r[0] for r in rows["pan"]]) + [hi]
        return max(zip(edges, edges[1:]), key=lambda ab: math.log(ab[1] / ab[0]))

    def towards_gap(z: float) -> int:
        a, b = widest_gap()
        return 1 if math.sqrt(a * b) > z else -1

    def unbunch(z: float, steps: list[dict[str, Any]], *, in_range: bool) -> float:
        """Small zoom steps towards the widest fine gap while ``z`` sits on a measured
        zoom (or, with ``in_range``, outside the fine range)."""
        lo, hi = ZOOM_FINE_RANGE
        for _ in range(ZOOM_BUNCH_RETRIES):
            if bunched(z, counts=in_range) is None and (not in_range or lo <= z <= hi):
                break
            direction = towards_gap(z)
            z, how = _small_zoom_step(session, wide, z, direction)
            steps.append({"dir": direction, "ms": None, "zoom": z, "how": how, "small_step": True})
        return z

    for target in levels:
        if before_level is not None and before_level(target):
            paused = True
            break
        zoom_retry = False
        for attempt in range(2):
            steps = []
            # a big zoom step cannot be measured in the image (wide frame too far away, the
            # previous frame scaled too much): measured intermediate steps. A bunched fine
            # level can leave the zoom at ~1.8x before 3.8x (the old order came from ~2.2x)
            z_now = float(session.zoom_estimate or 1.0)
            while math.log(target / z_now) > ZOOM_STEP_MAX_LN:
                zw = zoom_closed_loop(session, model, wide, z_now * math.exp(ZOOM_WAYPOINT_LN), under=0.1, over=0.1,
                                      label=f"zoomspeed:{target:g}:waypoint")
                steps += zw["steps"]
                if float(zw["reached"]) <= z_now * 1.05:
                    break
                z_now = float(zw["reached"])
            zr = zoom_closed_loop(session, model, wide, target, under=ZOOM_SPEED_BAND_LN, over=ZOOM_SPEED_BAND_LN,
                                  label=f"zoomspeed:{target:g}")
            steps += list(zr["steps"])
            if not _zoom_unverified(steps) or attempt:
                break
            # a zoom step was not measured in the image: the zoom is unknown from there on
            # (a simulated 3.8x level read 3.16x and its pulses 3x too far). Once more from
            # the wide stop, in measured steps
            zoom_retry = True
            zoom_to_stop(session, -1)
            session.zoom_estimate = 1.0
        reached = float(zr["reached"])
        entry: dict[str, Any] = {"target": target, "reached": reached, "zoom_within": zr["within"],
                                 "zoom_band_ln": ZOOM_SPEED_BAND_LN, "zoom_retry_from_wide": zoom_retry}
        out_levels.append(entry)
        same = bunched(reached)
        if same is not None and target <= ZOOM_FINE_MAX + 1e-9:
            # landed on a zoom already measured: small zoom steps towards the target
            entry["bunched_with"] = same
            reached = unbunch(reached, steps, in_range=False)
            same = bunched(reached)
            entry["reached"] = reached
        entry["zoom_how"] = [st["how"] for st in steps]
        entry["zoom_steps"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()} for st in steps]
        if same is not None:
            # the zoom could not be set apart from a level already measured: nothing new here
            entry["same_zoom_as"] = same
            done.append(target)
        elif measure_here(entry, reached, steps):
            done.append(target)
        else:
            failed.append(target)
            if stop_on_failure:
                break
            continue
        if target == fine_last:
            # enough distinct zooms around the step? else fill the widest gap
            lo, hi = ZOOM_FINE_RANGE
            fine = {"tries": []}
            fill_gain = 1.0
            for k in range(ZOOM_FILL_TRIES):
                have = distinct_zooms([r[0] for r in rows["pan"]])
                if limits.count("zoom_level.enough", len(have), ZOOM_FINE_MIN_DISTINCT):
                    break
                if before_level is not None and before_level(target):
                    # out of time: the last fine level counts again after the pause (it will
                    # land on its measured zoom and go straight on to the fill)
                    paused = True
                    done.remove(target)
                    break
                a, b = widest_gap()
                mid = math.sqrt(a * b)
                band = max(ZOOM_LEVEL_MIN_GAP_LN, math.log(b / a) / 2 - ZOOM_LEVEL_MIN_GAP_LN)
                # one move from the wide stop: a closed loop hops over a gap narrower
                # than its ~12 % correction steps (simulated: 1.91 and 2.16x, three tries)
                zreached, fsteps, fill_gain = _zoom_from_wide(session, model, wide, mid, fill_gain)
                zreached = unbunch(zreached, fsteps, in_range=True)
                zf = {"within": abs(math.log(zreached / mid)) <= band}
                fentry: dict[str, Any] = {"target": round(mid, 3), "fill": True, "reached": zreached,
                                          "zoom_within": zf["within"], "zoom_band_ln": band, "zoom_gain": fill_gain,
                                          "zoom_how": [st["how"] for st in fsteps]}
                out_levels.append(fentry)
                fine["tries"].append(round(mid, 3))
                if bunched(zreached, counts=True) is not None or not lo <= zreached <= hi:
                    fentry["error"] = "fill zoom landed on a measured zoom or outside the fine range"
                    continue
                measure_here(fentry, zreached, fsteps)
            if paused:
                break
            have = distinct_zooms([r[0] for r in rows["pan"]])
            fine.update(distinct=have, ok=limits.count("zoom_level.enough", len(have), ZOOM_FINE_MIN_DISTINCT))
            if not fine["ok"]:
                # the fine range does not resolve the step: the last fine level does not count
                done.remove(target)
                failed.append(target)
                entry["failed"] = True
                entry["error"] = (f"fine levels bunched: {len(have)} distinct zoom(s) in "
                                  f"{lo:g}-{hi:g}x ({', '.join(f'{z:.2f}' for z in have) or '-'}), "
                                  f"need {ZOOM_FINE_MIN_DISTINCT}")
                if stop_on_failure:
                    break
    ok = not failed and not paused and len(done) == len(levels)
    return {"ok": ok, "levels": out_levels, "rows": rows, "done": done, "fine": fine,
            "failed_level": failed[0] if failed else None, "paused": paused}


def apply_zoomcheck(mdl: MotionModel, speeds: dict[str, Any], reached_zoom: float, source: str) -> list[str]:
    """Store slope factor and intercept per axis measured at ``reached_zoom``.

    Replaces the axis' zoom tables (the older entries conflated slope and
    intercept: one pulse length per zoom). Returns the axes updated."""
    updated = []
    for axis in ("pan", "tilt"):
        sp = speeds.get(axis) or {}
        factor, intercept = sp.get("factor"), sp.get("intercept_deg_at_zoom")
        if factor is None or intercept is None or factor <= 0:
            continue
        mdl.speed_scale_axis[axis] = [[1.0, 1.0], [reached_zoom, float(factor)]]
        mdl.intercept_axis[axis] = [[reached_zoom, float(intercept)]]
        mdl.notes.setdefault("speed_scale_sources", {})[axis] = f"{source}: slope+intercept at {reached_zoom:.2f}x"
        updated.append(axis)
    return updated


def run_zoomcheck(
    rig: Rig,
    *,
    model: MotionModel | None = None,
    sim: bool = False,
    mid_zoom: float = 3.0,
    durations: tuple[int, int] = (80, 800),
    update_calibration: bool = False,
    save_to: Path | None = None,
    out: Path | None = None,
) -> dict[str, Any]:
    from image_guided_ptz.stages.calibrate import CALIBRATION_FILE

    if model is None:
        if not CALIBRATION_FILE.exists():
            raise SystemExit("no calibration: run `image-guided-ptz calibrate` first")
        model = MotionModel.load(CALIBRATION_FILE)
    mdl: MotionModel = model
    out_dir = out or report_dir("zoomcheck", sim=sim)
    settle = max(1.0, float(mdl.notes.get("settle_s", 1.5) or 1.5))
    report: dict[str, Any] = {"stage": "zoomcheck", "started_utc": utc_now(), "mid_zoom_commanded": mid_zoom,
                              "durations_ms": list(durations)}
    with Session(rig.driver, rig.frames, name="zoomcheck", clock=rig.clock, settle_s=settle,
                 home_fn=lambda s: return_home(s, mdl)) as s:
        wide = zoom_to_stop(s, -1)
        if not wide.get("chain_gap"):  # a gap leaves the zoom unknown, not wrong
            s.start_zoom_estimate = math.exp(-wide["total_ln_scale"]) if wide["total_ln_scale"] else 1.0
        report["start_zoom_estimate"] = s.start_zoom_estimate
        a0 = s.settled_or_new()
        report["zoom_in"] = _zoom_by(s, mdl, math.log(mid_zoom))
        rz = s.aligner.align(a0.image, s.settled_frame().image)
        zoom = float(rz.scale) if zoom_match_ok(rz) else None
        report["mid_zoom_reached"] = zoom
        if zoom is None:
            report["error"] = f"zoomed view does not match the wide view: {rz.reason}"
        else:
            report["speeds"] = measure_axis_speeds(s, mdl, zoom, durations=durations)
        zoom_to_stop(s, -1)
        s.pose_estimate = (0.0, 0.0)  # symmetric pulse pattern: net pan/tilt ~ 0
    report["return_home"] = {k: v for k, v in (s.home_result or {}).items() if k != "history"}
    sp = report.get("speeds") or {}
    report["summary"] = {
        "mid_zoom_commanded": mid_zoom,
        "mid_zoom_reached": report.get("mid_zoom_reached"),
        **{f"{axis}_factor_at_zoom": (sp.get(axis) or {}).get("factor") for axis in ("pan", "tilt")},
        **{f"{axis}_model_factor": (sp.get(axis) or {}).get("model_factor") for axis in ("pan", "tilt")},
        **{f"{axis}_intercept_deg": (sp.get(axis) or {}).get("intercept_deg_at_zoom") for axis in ("pan", "tilt")},
        **{f"{axis}_step_{durations[0]}ms_deg": (sp.get(axis) or {}).get(f"step_{durations[0]}ms_deg") for axis in ("pan", "tilt")},
        # one round: nothing here checks the long pulses, so look at the factors before you use them
        "long_pulses_confirmed": bool(sp) and all((sp.get(a) or {}).get("long_confirmed") for a in ("pan", "tilt")),
        "return_home_ok": report["return_home"].get("ok"),
        "error": report.get("error"),
    }
    tilt_factor = (sp.get("tilt") or {}).get("factor")
    reached = report.get("mid_zoom_reached")
    if update_calibration and reached is not None:
        updated = apply_zoomcheck(mdl, report.get("speeds") or {}, float(reached), f"zoomcheck {report['started_utc']}")
        if updated:
            mdl.save(save_to or CALIBRATION_FILE)
            report["summary"]["calibration_updated"] = {"file": str((save_to or CALIBRATION_FILE).name), "axes": updated}
    report["finished_utc"] = utc_now()
    write_json(out_dir / f"zoomcheck_{report['started_utc'].replace(':', '')}.json", report)
    return report

