"""Stage 1 - bring-up: connect, grab frames, one tiny pulse per axis and direction.

Confirms from the image (not from the camera's claims) that each axis moves and
in which direction, whether the speed argument has any effect, whether the
ONVIF ContinuousMove ``Timeout`` field acts as a camera-side dead-man, and
whether GetStatus reports anything useful.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

from image_guided_ptz.control import return_home, zoom_to_stop
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Session
from image_guided_ptz.stages.common import Rig, report_dir, save_image, utc_now, write_json
from image_guided_ptz.vision.align import FeatureAligner, brightness_stats

MOTION_PX = 2.0
ZOOM_SCALE = 0.005
# pulses in one direction before an axis counts as not moving: the first after a reversal
# only takes up the gear slack, and one pulse may not be enough for it
MOVE_TRIES = 3


def observed_motion(axis: str, result: Any) -> float | None:
    """Camera motion in the commanded convention: pan>0 right, tilt>0 up, zoom>0 in.

    Pan right moves the scene left (dx<0); tilt up moves it down (dy>0).
    """
    if not result.success:
        return None
    if axis == "pan":
        return -float(result.pixel_dx)
    if axis == "tilt":
        return float(result.pixel_dy)
    return float(result.scale) - 1.0


def _measure(session: Session, aligner: FeatureAligner, before: Any, axis: str, direction: int, duration_ms: int, out: Path, tag: str, **pulse_kwargs: Any) -> tuple[dict[str, Any], Any]:
    rec = session.pulse(duration_ms=duration_ms, note=f"bringup:{tag}", **{axis: direction}, **pulse_kwargs)
    after = session.settled_frame()
    r = aligner.align(before.image, after.image, debug_path=out / f"{tag}.jpg")
    motion = observed_motion(axis, r)
    threshold = ZOOM_SCALE if axis == "zoom" else MOTION_PX
    moved = motion is not None and abs(motion) >= threshold
    entry = {
        "tag": tag,
        "axis": axis,
        "direction": direction,
        "duration_ms": duration_ms,
        "effective_window_s": rec.effective_window_s,
        "move_rtt_s": rec.t_move_ack - rec.t_move_sent,
        "stop_rtt_s": rec.t_stop_ack - rec.t_stop_sent,
        "stop_attempts": rec.stop_attempts,
        "match_success": r.success,
        "quality": r.quality,
        "inliers": r.inliers,
        "pixel_dx": r.pixel_dx,
        "pixel_dy": r.pixel_dy,
        "scale": r.scale,
        "rotation_deg": r.rotation_deg,
        "observed_motion": motion,
        "moved": moved,
        "sign_matches_command": bool(moved and motion * direction > 0),
        **{k: v for k, v in pulse_kwargs.items()},
    }
    return entry, after


def run_bringup(rig: Rig, *, pulse_ms: int = 300, out: Path | None = None, sim: bool = False) -> dict[str, Any]:
    out = out or report_dir("bringup", sim=sim)
    aligner = FeatureAligner()
    report: dict[str, Any] = {"stage": "bringup", "started_utc": utc_now(), "rig": rig.info, "pulse_ms": pulse_ms}

    # 1) frames
    grabs = [rig.frames.read() for _ in range(5)]
    report["frames"] = {
        "source": rig.frames.name,
        "width": grabs[-1].width,
        "height": grabs[-1].height,
        "fetch_s": [g.fetch_s for g in grabs],
        "fetch_s_median": statistics.median(g.fetch_s for g in grabs),
        "brightness": brightness_stats(grabs[-1].image),
    }
    save_image(out / "first_frame.jpg", grabs[-1].image)

    # 2) camera claims (ONVIF only, read-only)
    client = getattr(rig.driver, "client", None)
    if client is not None and hasattr(client, "get_device_info"):
        info = client.get_device_info()
        report["device"] = {"manufacturer": info.manufacturer, "model": info.model, "firmware": info.firmware_version}
        try:
            report["declared_capabilities"] = client.get_capabilities()
        except Exception as exc:  # noqa: BLE001
            report["declared_capabilities"] = {"error": type(exc).__name__}
        try:
            report["profiles"] = client.list_profiles()
        except Exception as exc:  # noqa: BLE001
            report["profiles"] = {"error": type(exc).__name__}
        report["status_before"] = [client.get_status().__dict__ for _ in range(3)]

    w, h = grabs[-1].width, grabs[-1].height
    model = MotionModel.prior(w, h)
    pulses: list[dict[str, Any]] = []
    with Session(rig.driver, rig.frames, name="bringup", clock=rig.clock, aligner=aligner,
                 home_fn=lambda s: return_home(s, model)) as session:
        save_image(out / "start_keyframe.jpg", session.start_frame.image)
        report["start_brightness"] = brightness_stats(session.start_frame.image)
        # start at the wide stop: a camera left zoomed (real camera: ~2x on a place after a
        # visit) moves ~0.6 deg per 300 ms pulse there, and the reversal slack eats the
        # second pulse of each axis. The session still returns to the zoomed start view.
        chunk = min(1500, int(getattr(rig.driver.capabilities, "max_pulse_ms", 1500)))
        wide = zoom_to_stop(session, -1, chunk_ms=chunk, max_pulses=30)
        start_zoom = math.exp(-wide["total_ln_scale"]) if wide.get("total_ln_scale") else 1.0
        report["start_zoom_estimate"] = start_zoom
        report["zoom_to_wide"] = {k: wide.get(k) for k in ("reached_stop", "total_ln_scale")}
        session.start_zoom_estimate = start_zoom
        session.log("start_zoom", value=start_zoom)
        if wide.get("reached_stop"):
            session.zoom_estimate = 1.0
            if session.wide_start_frame is None:
                session.wide_start_frame = session.settled_or_new()
        before = session.settled_or_new()
        for axis in ("pan", "tilt", "zoom"):
            for direction in (1, -1):
                tag = f"{axis}{'+' if direction > 0 else '-'}"
                entry, before = _measure(session, aligner, before, axis, direction, pulse_ms, out, tag)
                pulses.append(entry)
            plus_moved = pulses[-2]["moved"]
            for _ in range(MOVE_TRIES - 1):
                if pulses[-1]["moved"]:
                    break
                entry, before = _measure(session, aligner, before, axis, -1, pulse_ms, out, f"{axis}-")
                pulses.append(entry)
            if not plus_moved and pulses[-1]["moved"]:
                # '+' was blocked by an end stop (the SV3C home view sits at the upper
                # tilt stop). One more '-' pulse first (same direction, no slack), so the
                # camera is two pulses off the stop, then '+' again, at most MOVE_TRIES times: the
                # first '+' is a reversal and may only take up the gear slack (3 deg in
                # the setup tests' simulator; one '-' pulse there leaves the camera ~1 deg
                # off the stop and '+' runs straight back into it)
                entry, before = _measure(session, aligner, before, axis, -1, pulse_ms, out, f"{axis}-away")
                pulses.append(entry)
                for _ in range(MOVE_TRIES):
                    entry, before = _measure(session, aligner, before, axis, 1, pulse_ms, out, f"{axis}+")
                    entry["retry_after_end_stop"] = True
                    pulses.append(entry)
                    if entry["moved"]:
                        break
        report["pulses"] = pulses

        # 3) does the speed argument change anything? (pan, 500 ms, there and back)
        speed_tests = []
        for speed in (0.2, 1.0):
            for direction in (1, -1):
                entry, before = _measure(session, aligner, before, "pan", direction, 500, out, f"speed{speed}_{direction:+d}", speed=speed)
                speed_tests.append(entry)
        report["speed_tests"] = speed_tests

        # 4) ONVIF Timeout as camera-side dead-man: Timeout 0.2 s, held 500 ms
        timeout_tests = []
        if client is not None:
            entry, before = _measure(session, aligner, before, "pan", 1, 500, out, "timeout0.2_hold500", timeout_s=0.2)
            timeout_tests.append(entry)
            entry, before = _measure(session, aligner, before, "pan", -1, 500, out, "timeout_return", timeout_s=None)
            timeout_tests.append(entry)
            report["status_after"] = [client.get_status().__dict__ for _ in range(3)]
        report["timeout_tests"] = timeout_tests

    report["return_home"] = session.home_result
    report["finished_utc"] = utc_now()
    report["summary"] = summarize(report)
    write_json(out / "bringup.json", report)
    return report


def not_moving(summary: dict[str, Any], axes: tuple[str, ...] = ("pan", "tilt")) -> str:
    """Which axes did not move in both directions, for a message; empty if all did."""
    dead = [axis for axis in axes if not (summary.get(axis) or {}).get("moves")]
    return f"{' and '.join(dead)}: no visible movement after {MOVE_TRIES} pulses" if dead else ""


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    pulses = report.get("pulses", [])
    by_tag = {p["tag"]: p for p in pulses}
    s: dict[str, Any] = {}
    for axis in ("pan", "tilt", "zoom"):
        plus, minus = by_tag.get(f"{axis}+"), by_tag.get(f"{axis}-")  # last entry per tag: the retry if any
        s[axis] = {
            "started_at_end_stop": bool(plus and plus.get("retry_after_end_stop")),
            "moves": bool(plus and minus and plus["moved"] and minus["moved"]),
            "sign_ok": bool(plus and minus and plus["sign_matches_command"] and minus["sign_matches_command"]),
            "plus": plus and plus["observed_motion"],
            "minus": minus and minus["observed_motion"],
        }
    sp = report.get("speed_tests", [])
    if len(sp) == 4 and all(e["observed_motion"] is not None for e in sp):
        slow = (abs(sp[0]["observed_motion"]) + abs(sp[1]["observed_motion"])) / 2
        fast = (abs(sp[2]["observed_motion"]) + abs(sp[3]["observed_motion"])) / 2
        s["speed_ratio_fast_over_slow"] = fast / slow if slow else None
        s["speed_px_500ms"] = {"0.2": slow, "1.0": fast}
    tt = report.get("timeout_tests", [])
    if tt and sp and tt[0]["observed_motion"] is not None:
        ref500 = statistics.mean(abs(e["observed_motion"]) for e in sp)
        s["timeout_hold_500_px"] = abs(tt[0]["observed_motion"])
        s["timeout_ref_500_px"] = ref500
        s["timeout_honoured"] = abs(tt[0]["observed_motion"]) < 0.7 * ref500
    home = report.get("return_home") or {}
    s["return_home_ok"] = home.get("ok")
    s["return_home_final"] = home.get("final_check")
    return s
