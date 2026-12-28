"""Safe measurement session.

* Installs SIGINT/SIGTERM/SIGHUP handlers that stop the camera.
* Checks that the camera is stationary before the first pulse (another
  controller - e.g. a second program on another computer - must not be moving it).
* Saves the start view as a keyframe to disk before anything moves.
* Journals every pulse (intent before sending, result after) so a crashed
  session can still be reversed by ``image-guided-ptz return-home``.
* Returns to the start view visually when the session ends.
"""

from __future__ import annotations

import json
import math
import logging
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz import limits
from image_guided_ptz.clock import Clock, RealClock
from image_guided_ptz.config import DATA_DIR
from image_guided_ptz.drivers.base import PtzDriver, PulseRecord
from image_guided_ptz.frames.base import Frame, FrameSource
from image_guided_ptz.safety import describe_exception, sanitize
from image_guided_ptz.vision.align import AlignmentResult, FeatureAligner, brightness_stats

logger = logging.getLogger(__name__)

SESSIONS_DIR = DATA_DIR / "sessions"


START_EXTRA_PAIRS = 2  # further frame pairs (1 s apart) before the start check gives up


class SafetyAbort(RuntimeError):
    """Stop the experiment (unexplained motion, end stop misuse, darkness...)."""


class _Interrupted(BaseException):
    pass


class Cancelled(KeyboardInterrupt):
    """A stop request from another thread (web page, Python API): behaves like
    Ctrl-C - the session stops the camera and its return runs (not cancellable)."""


class Preempted(BaseException):
    """Another job takes the camera over (target following during a patrol visit):
    the session stops the camera at the next pulse and does not run its return;
    the camera stays where it is for the job that takes over. A BaseException, so
    that no ``except Exception`` along the way mistakes it for a failed step."""


@dataclass
class StillCheck:
    still: bool
    shift_px: float | None
    quality: float
    reason: str = ""
    evidence: str = ""


def measure_shift(aligner: FeatureAligner, a: np.ndarray, b: np.ndarray) -> AlignmentResult:
    return aligner.align(a, b)


class Session:
    def __init__(
        self,
        driver: PtzDriver,
        frames: FrameSource,
        *,
        name: str,
        clock: Clock | None = None,
        aligner: FeatureAligner | None = None,
        out_dir: Path | None = None,
        settle_s: float = 1.5,
        settle_check: bool = True,
        settle_max_extra_s: float | None = None,
        still_wait_s: float = 2.0,
        still_threshold_px: float = 1.5,
        min_brightness: float = 25.0,
        return_home: bool = True,
        home_fn: Callable[[Session], dict[str, Any]] | None = None,
        install_signals: bool = True,
        guard_external: bool = True,
        external_threshold_px: float = 2.5,
        abort_on_external: bool = True,
        allow_textureless_start: bool = False,
        recovery_start: bool = False,
        cancel_event: Any = None,
        preempt: Callable[[], bool] | None = None,
        known_start: bool = False,
    ) -> None:
        self.driver = driver
        self.frames = frames
        self.name = name
        self.clock = clock or RealClock()
        self.aligner = aligner or FeatureAligner()
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.out_dir = out_dir or (SESSIONS_DIR / f"{stamp}_{name}")
        self.settle_s = settle_s  # measured minimum wait after a move
        # wait for a real "settled" image (two consecutive frames without shift and
        # with stable sharpness) instead of trusting the fixed wait; capped
        self.settle_check = settle_check
        self.settle_max_extra_s = settle_max_extra_s
        self.settle_log: list[dict[str, Any]] = []
        self.still_wait_s = still_wait_s
        self.still_threshold_px = still_threshold_px
        self.min_brightness = min_brightness
        self.return_home_enabled = return_home
        self.home_fn = home_fn
        self.install_signals = install_signals
        self.guard_external = guard_external
        self.external_threshold_px = external_threshold_px
        self.abort_on_external = abort_on_external
        # only for recovery sessions (restore): a textureless start view cannot be
        # checked for stationarity; it is logged and accepted instead of aborting
        self.allow_textureless_start = allow_textureless_start
        # recovery sessions (restore, return after a failed stage) start wherever a
        # failure left the camera - possibly zoomed onto a near object swinging in the
        # wind that fills the frame. Their start check may stay unverified; the session then settles
        # leniently, the caller zooms out (harmless) and calls ``require_still`` at
        # the wide stop before any pan/tilt.
        self.recovery_start = recovery_start
        # threading.Event set by another thread: the next pulse raises Cancelled.
        # Signal handlers only exist in the main thread; this is the stop path
        # for sessions run from a worker thread (Python API, web page)
        self.cancel_event = cancel_event
        # ``preempt()`` true: the next pulse raises Preempted (checked after a stop
        # request, so a stop always wins)
        self.preempt = preempt
        self.preempted = False
        # the caller knows where the still camera looks: no start check (two frames 2 s
        # apart) and no start view to return to; one frame proves light and connection
        self.known_start = known_start
        self._exiting = False
        self.start_unverified = False
        # strict: a settle timeout raises NotSettled. Returns home and recoveries
        # set it False: they continue with the last frame instead of stranding the camera
        self.settle_strict = True
        self.external_events: list[dict[str, Any]] = []
        self.last_settled: Frame | None = None
        self._pulses_at_settled = -1
        self._settle_proven = False  # ``last_settled`` really stood still (not a lenient timeout)
        self.start_zoom_estimate: float | None = None  # zoom of the start view (1 = wide stop)
        self.zoom_estimate: float | None = None  # current zoom if known (e.g. after reaching the wide stop)
        # (pan, tilt) offset from the start view in degrees, if a stage knows it visually
        self.pose_estimate: tuple[float, float] | None = None
        # follows every pan/tilt pulse by calculation (stages.fast.DriveProgress), once
        # the start is located; None: nobody asks
        self.progress: Any = None
        # view at the wide stop in the start direction (taken right after zooming out,
        # before any pan/tilt): lets the return home align at wide zoom first
        self.wide_start_frame: Frame | None = None
        self.start_frame: Frame | None = None
        self.pulses: list[PulseRecord] = []
        self.events: list[dict[str, Any]] = []
        self.home_result: dict[str, Any] | None = None
        self._journal = None
        self._limits = limits.Tally(self.log)
        self._old_handlers: dict[int, Any] = {}
        self.started_at = time.time()

    # ----------------------------------------------------------- lifecycle
    def __enter__(self) -> Session:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.install_signals:
            self._install_signal_handlers()
        self._journal = (self.out_dir / "journal.jsonl").open("a", encoding="utf-8")
        first = self.frames.read()
        self._check_light(first, "start")
        if self.known_start:
            self.log("known_start")
            self._limits.open()
            return self
        self.clock.sleep(self.still_wait_s)
        second = self.frames.read()
        check = self.still_check(first.image, second.image)
        for _ in range(START_EXTRA_PAIRS):  # a swinging object can hide the stable majority for a moment
            if check.still:
                break
            self.clock.sleep(1.0)
            first, second = second, self.frames.read()
            check = self.still_check(first.image, second.image)
        self.log("stationarity", shift_px=check.shift_px, quality=check.quality, still=check.still,
                 evidence=check.evidence, reason=check.reason)
        textureless = not check.still and check.shift_px is None and "not enough image features" in check.reason
        if textureless and self.allow_textureless_start:
            self.log("stationarity_unverifiable", reason=check.reason)
        elif not check.still and self.recovery_start:
            self.start_unverified = True
            self.settle_strict = False
            # the guard cannot judge this view either; it comes back with require_still
            self._guard_wanted, self.guard_external = self.guard_external, False
            self.log("stationarity_unverified", reason=check.reason)
        elif not check.still:
            raise SafetyAbort(f"camera not stationary before start: {check.reason}")
        self.start_frame = second
        self.last_settled = second
        self._pulses_at_settled = 0
        self._settle_proven = check.still
        cv2.imwrite(str(self.out_dir / "start_keyframe.jpg"), second.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (self.out_dir / "start_keyframe.json").write_text(
            json.dumps(
                sanitize(
                    {
                        "session": self.name,
                        "captured_utc": datetime.now(UTC).isoformat(),
                        "brightness": brightness_stats(second.image),
                        "width": second.width,
                        "height": second.height,
                        "driver": self.driver.name,
                        "frames": self.frames.name,
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        latest = SESSIONS_DIR / "LATEST"
        latest.parent.mkdir(parents=True, exist_ok=True)
        latest.write_text(str(self.out_dir), encoding="utf-8")
        self._limits.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._exiting = True  # the return is not cancelled by the same request
        try:
            self.driver.stop()
        except Exception as stop_exc:  # noqa: BLE001
            self.log("stop_failed", error=describe_exception(stop_exc))
        if exc is not None:
            self.log("session_error", error=describe_exception(exc))
        try:
            if isinstance(exc, Preempted):
                self.log("return_home", skipped="preempted: the camera stays for the job that takes over")
            elif self.return_home_enabled and self.home_fn is not None and self.start_frame is not None:
                try:
                    self.home_result = self.home_fn(self)
                except BaseException as home_exc:  # noqa: BLE001
                    self.home_result = {"ok": False, "error": describe_exception(home_exc)}
                    try:
                        self.driver.stop()
                    except Exception:  # noqa: BLE001
                        pass
                self.log("return_home", **(self.home_result or {}))
        finally:
            if self.progress is not None:
                self.progress.end()
            try:
                self._limits.close()
            finally:
                if self._journal:
                    self._journal.close()
                    self._journal = None
                self._restore_signal_handlers()

    # -------------------------------------------------------------- signals
    def _install_signal_handlers(self) -> None:
        def handler(signum: int, _frame: Any) -> None:
            try:
                self.driver.stop()
            finally:
                raise KeyboardInterrupt(f"signal {signum}")

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            try:
                self._old_handlers[sig] = signal.signal(sig, handler)
            except (ValueError, OSError):  # not in main thread
                pass

    def _restore_signal_handlers(self) -> None:
        for sig, old in self._old_handlers.items():
            try:
                signal.signal(sig, old)
            except (ValueError, OSError):
                pass
        self._old_handlers.clear()

    # ---------------------------------------------------------------- io
    def log(self, event: str, **data: Any) -> None:
        entry = {"t": self.clock.now(), "wall": time.time(), "event": event, **data}
        entry = sanitize(entry)
        self.events.append(entry)
        if self._journal:
            self._journal.write(json.dumps(entry) + "\n")
            self._journal.flush()

    def pulse(
        self,
        pan: float = 0.0,
        tilt: float = 0.0,
        zoom: float = 0.0,
        duration_ms: int = 200,
        speed: float | None = None,
        *,
        note: str = "",
        **kwargs: Any,
    ) -> PulseRecord:
        if self.cancel_event is not None and self.cancel_event.is_set() and not self._exiting:
            self.log("cancelled", note=note)
            raise Cancelled("stop requested")
        if self.preempt is not None and not self._exiting and self.preempt():
            self.preempted = True
            self.log("preempted", note=note)
            raise Preempted("another job takes the camera over")
        self.check_external_motion()
        self.log("pulse_intent", pan=pan, tilt=tilt, zoom=zoom, duration_ms=duration_ms, speed=speed, note=note)
        # Until the pulse is on the list nothing else tells that the camera may have moved: a
        # Ctrl-C or a failed command must not leave the old picture standing for the view now.
        settled_at, self._pulses_at_settled, self._settle_proven = self._pulses_at_settled, -1, False
        turning = self.progress is not None and bool(pan or tilt)
        if turning:
            self.progress.begin_pulse(pan, tilt, duration_ms)
        try:
            record = self.driver.pulse(pan=pan, tilt=tilt, zoom=zoom, duration_ms=duration_ms, speed=speed, **kwargs)
        except BaseException as exc:
            last = getattr(self.driver, "last_record", None)
            self.log("pulse_failed", error=describe_exception(exc), record=last.to_dict() if last else None)
            raise
        if turning:
            self.progress.finish(record.effective_window_s)
        self.pulses.append(record)
        self._pulses_at_settled = settled_at  # now older than the last pulse
        self.log("pulse_done", record=record.to_dict(), note=note)
        return record

    def settle(self, seconds: float | None = None) -> None:
        self.clock.sleep(self.settle_s if seconds is None else seconds)

    def read(self, *, check_light: bool = True) -> Frame:
        frame = self.frames.read()
        if check_light:
            self._check_light(frame, "read")
        return frame

    def settled_frame(self, seconds: float | None = None) -> Frame:
        """Wait the minimum (``settle_s`` or ``seconds``), then until the image
        has settled (:mod:`image_guided_ptz.settle`); a timeout raises NotSettled.

        The minimum is for a move that has just ended. If the picture has settled since the
        last pulse, that wait is over: two fresh frames without motion are enough."""
        min_s = self.settle_s if seconds is None else seconds
        if (seconds is None and self.settle_check and self._settle_proven
                and self._pulses_at_settled == len(self.pulses)):
            min_s = 0.0
        if not self.settle_check:
            self.settle(min_s)
            frame = self.read()
        else:
            from image_guided_ptz import settle

            extra = settle.MAX_EXTRA_S if self.settle_max_extra_s is None else self.settle_max_extra_s
            last = self.pulses[-1] if self.pulses else None
            # the sharpness before the move is a fair reference only if the zoom stayed (a
            # zoom step changes the sharpness of the view itself), over every pulse since
            moved = self.pulses[self._pulses_at_settled:] if self._pulses_at_settled >= 0 else []
            ref = (settle.sharpness(self.last_settled.image)
                   if self.last_settled is not None and moved and not any(p.zoom for p in moved) else None)
            res = settle.wait_settled(self.read, self.clock.sleep, self.clock.now, min_s=min_s, max_extra_s=extra,
                                      ref_sharpness=ref)
            entry = {"pulses_so_far": len(self.pulses), "min_s": min_s, **res.summary(),
                     "last_pulse": {k: getattr(last, k) for k in ("pan", "tilt", "zoom", "duration_ms")} if last else None}
            self.settle_log.append(entry)
            self.log("settle", **entry)
            if not res.settled:
                self.log("settle_history", history=res.history[-6:])
                self._save_unsettled(res)
                if not self.settle_strict:
                    self.log("settle_lenient", note="return/recovery continues with the last frame")
                    self.last_settled = res.frame
                    self._pulses_at_settled = len(self.pulses)
                    self._settle_proven = False
                    return res.frame
                raise settle.NotSettled(
                    f"image not settled {res.seconds:.1f} s after the move (cap {min_s + extra:.1f} s): "
                    f"last shift {entry['last_shift_px']} px, sharpness change {entry['last_sharpness_change']}")
            frame = res.frame
        self.last_settled = frame
        self._pulses_at_settled = len(self.pulses)
        self._settle_proven = True
        return frame

    def _save_unsettled(self, res: Any) -> None:
        """Keep the last two frames of a settle timeout (an earlier real-camera run kept none)."""
        try:
            n = sum(1 for e in self.events if e.get("event") == "settle_history")
            for tag, fr in (("a", res.prev_frame), ("b", res.frame)):
                if fr is not None:
                    cv2.imwrite(str(self.out_dir / f"unsettled_{n:02d}_{tag}.jpg"), fr.image,
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
        except Exception:  # noqa: BLE001 - diagnostics only
            pass

    def settled_or_new(self) -> Frame:
        """The last settled frame if no pulse was sent since, else settle and read."""
        if self.last_settled is not None and self._pulses_at_settled == len(self.pulses):
            return self.last_settled
        return self.settled_frame()

    def check_external_motion(self) -> dict[str, Any] | None:
        """Compare fresh frames with the last settled one when no pulse was sent
        in between: a shift means another controller (or a bump) moved the camera.

        Rule (``image_guided_ptz.guard``): a frame that matches without shift ends the
        check; two "moved" verdicts in a row (feature shift, or a changed/shifted
        thumbnail when features fail) raise; anything else is inconclusive and only
        logged. A failed feature match alone is no evidence of motion: on a real camera
        it aborted 6 of 8 zoomed sessions of a still camera."""
        if not self.guard_external or self.last_settled is None or self._pulses_at_settled != len(self.pulses):
            return None
        from image_guided_ptz import guard

        if guard.ACTIVE_RECORDER is not None:
            guard.ACTIVE_RECORDER.check(self)
            return None
        verdicts: list[guard.GuardVerdict] = []
        frame = self.last_settled
        for attempt in range(3):
            if attempt:
                self.clock.sleep(0.5 if attempt == 1 else 1.0)
            frame = self.read()
            verdicts.append(guard.classify(self.aligner, self.last_settled.image, frame.image, self.external_threshold_px))
            if verdicts[-1].evidence == "textureless":
                break  # blind: more frames of a plain wall do not help
            state = guard.decide(verdicts)
            if state == "still":
                return None
            if state == "moved":
                break
        if guard.decide(verdicts) != "moved":
            self.log("guard_blind", reason="inconclusive", verdicts=[v.to_dict() for v in verdicts],
                     pulses_so_far=len(self.pulses))
            return None
        last = verdicts[-1]
        event: dict[str, Any] = {"evidence": last.evidence, **{k: v for k, v in last.details.items()
                                                               if k in ("dx", "dy", "scale", "shift_px", "ncc0")}}
        event["pulses_so_far"] = len(self.pulses)
        self.external_events.append(event)
        self.log("external_motion", **event)
        self.last_settled = frame
        self._settle_proven = False
        if self.abort_on_external:
            raise SafetyAbort(f"camera moved without our command ({event}); another controller active?")
        return event

    def _check_light(self, frame: Frame, where: str) -> None:
        stats = brightness_stats(frame.image)
        if stats["mean"] < self.min_brightness:
            self.log("too_dark", where=where, **stats)
            raise SafetyAbort(f"image too dark to match (mean brightness {stats['mean']:.1f})")

    def still_check(self, a: np.ndarray, b: np.ndarray) -> StillCheck:
        """Features first (sub-pixel on a textured, mostly static view); if they
        do not say still, the stable-majority verdict of :mod:`image_guided_ptz.settle`
        decides, so one swinging object that dominates the feature matches cannot
        fake a moving camera. Real camera motion moves every cell: both say no."""
        from image_guided_ptz import settle

        r = self.aligner.align(a, b)
        if r.success:
            shift = float(np.hypot(r.pixel_dx or 0.0, r.pixel_dy or 0.0))
            if shift <= self.still_threshold_px and abs((r.scale or 1.0) - 1.0) < 0.01:
                return StillCheck(True, shift, r.quality, "", "features")
            reason = f"shift {shift:.1f}px scale {r.scale:.4f}"
        else:
            shift = None
            reason = f"frames do not match: {r.reason}"
        c = settle.compare(a, b)
        v = settle.verdict(c, shift_max_px=min(self.still_threshold_px, 1.5))
        if v == "still":
            return StillCheck(True, c.get("shift_px"), r.quality, "", "stable majority")
        reason += (f"; stable majority: {v} (cells {c.get('cells_agree')}/{c.get('cells_reliable')} agree, "
                   f"shift {c.get('shift_px') if c.get('shift_px') is None else round(c['shift_px'], 2)} px)")
        return StillCheck(False, shift, r.quality, reason, "none")

    def require_still(self, pairs: int = 4) -> StillCheck:
        """A recovery session that started unverified: confirm now (after zooming
        out) that nothing else moves the camera, or abort before any pan/tilt."""
        prev = self.read()
        check = StillCheck(False, None, 0.0, "not checked")
        for _ in range(pairs):
            self.clock.sleep(1.0)
            cur = self.read()
            check = self.still_check(prev.image, cur.image)
            if check.still:
                break
            prev = cur
        self.log("stationarity_recheck", still=check.still, reason=check.reason, evidence=check.evidence)
        if not check.still:
            raise SafetyAbort(f"camera not stationary at the wide stop: {check.reason}")
        self.start_unverified = False
        self.settle_strict = True
        self.guard_external = getattr(self, "_guard_wanted", self.guard_external)
        self.last_settled = cur
        self._pulses_at_settled = len(self.pulses)
        self._settle_proven = True
        return check

    def net_pulse_seconds(self) -> dict[str, float]:
        """Signed net commanded window per axis (for reverse dead reckoning)."""
        net = {"pan": 0.0, "tilt": 0.0, "zoom": 0.0}
        for rec in self.pulses:
            for axis in net:
                value = getattr(rec, axis)
                if value:
                    net[axis] += (1 if value > 0 else -1) * rec.effective_window_s
        return net


def load_journal(session_dir: Path) -> list[dict[str, Any]]:
    path = session_dir / "journal.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def net_from_journal(entries: list[dict[str, Any]]) -> dict[str, float]:
    """Net signed seconds per axis from a journal, counting failed pulses too."""
    net = {"pan": 0.0, "tilt": 0.0, "zoom": 0.0}
    for e in entries:
        rec = e.get("record") if e.get("event") in ("pulse_done", "pulse_failed") else None
        if not rec:
            continue
        window = float(rec.get("effective_window_s") or rec.get("duration_ms", 0) / 1000.0)
        for axis in net:
            value = rec.get(axis) or 0.0
            if value:
                net[axis] += (1 if value > 0 else -1) * window
    return net
