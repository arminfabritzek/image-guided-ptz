"""What makes the setup quicker without measuring less: shorter waits after a pulse
where the pictures themselves prove that the camera stands still, and position searches
that begin where the camera should be."""

from __future__ import annotations

from typing import Any

import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz import limits, settle
from image_guided_ptz.control import zoom_to_stop
from image_guided_ptz.drivers.base import PulseRecord
from image_guided_ptz.frames.base import Frame
from image_guided_ptz.mapping import KeyframeMap, LocalizationResult, localize
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Session
from image_guided_ptz.stages.goto import NEAR_STRONG_INLIERS, confirmed_localization, goto_pose, map_return_home, near_localization

# The still check compares two pictures; what it cannot see is that both are older than
# the pulse (a delayed picture shows the camera still, but at its old place). So the wait
# before it has to cover the picture delay and nothing more: the coast and a smeared or
# refocusing picture are what the check itself is for.
LOOK_WAIT_MIN_S = 0.4  # never less; 24 waits of fast drives on a real camera used this and settled after 1.1 s
LOOK_WAIT_MARGIN_S = 0.1  # the delay is read from a picture about every 0.08 s
# the second of two still pictures comes one interval and two reads after the end of the wait
# (0.4 s with a camera that takes 0.08 s a picture); a little more is on the safe side
FULL_LOOK_S = 0.5
# shift of matched features that proves a move; a little more than the 2.5 px from which the
# guard against foreign moves (guard.classify) takes two pictures for moved
MOVED_PX = 3.0
LOOK_MIN_TIMINGS = 2  # one early false onset (wind) alone must not set the delay


def picture_delay_s(timing: list[dict[str, Any]]) -> float | None:
    """Longest time from sending a move until a picture shows it, over the timed moves of
    the calibration: the picture delay plus the start of the motor, so an upper limit."""
    onsets = [float(t["onset_after_move_s"]) for t in timing if t.get("onset_after_move_s") is not None]
    return max(onsets) if len(onsets) >= LOOK_MIN_TIMINGS else None


def look_wait_s(delay_s: float | None, settle_s: float) -> float:
    """Wait after a pan or tilt pulse before the still check; ``settle_s`` without a measured delay."""
    if not delay_s or delay_s <= 0:
        return settle_s
    return min(settle_s, max(LOOK_WAIT_MIN_S, delay_s + LOOK_WAIT_MARGIN_S))


def shows_the_move(before: np.ndarray, after: np.ndarray, aligner: Any) -> bool:
    """Whether ``after`` is certainly newer than the pulse sent after ``before``: the view has
    shifted, and it is not much less sharp (a smear that clears very slowly looks alike in
    every picture at its beginning). A changed sharpness alone proves nothing, nor do two
    pictures that cannot be compared."""
    if settle.sharpness(after) < settle.SMEAR_SUSPECT_RATIO * settle.sharpness(before):
        return False
    # the features of both are needed for the result of the pulse anyway, and they also
    # measure long moves; the still check compares cells and cannot
    r = aligner.align(before, after)
    if r.success and r.pixel_dx is not None and r.pixel_dy is not None:
        # their answer counts alone: a camera that sways in the wind shifts by a pixel or two
        return limits.over("setup.move_seen", np.hypot(r.pixel_dx, r.pixel_dy), MOVED_PX, strict=True)
    c = settle.compare(before, after)
    shift = c.get("shift_px")
    return settle.verdict(c) == "moving" and shift is not None and limits.over(
        "setup.move_seen", shift, MOVED_PX, strict=True)


class LookSession(Session):
    """A session that waits ``look_s`` instead of ``settle_s`` before the still check.

    The delay of the pictures can grow at any time (a busy network). Two pictures from before
    the pulse then look still, so the short wait counts only if the picture shows that the
    camera moved; otherwise the rest of ``settle_s`` is waited and the check done again. That
    also happens after a pulse that moved nothing, as at an end stop.

    No short wait after a zoom pulse: the lens may begin to focus only after a while, and a
    picture taken before that would pass the check. The check gives up at the same time after
    the pulse as before."""

    def __init__(self, *args: Any, look_s: float | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.look_s = look_s
        self._looked_at = float("-inf")
        self._pulse_failed = False

    @classmethod
    def for_model(cls, *args: Any, model: MotionModel, **kwargs: Any) -> LookSession:
        settle_s = max(1.0, float(model.notes.get("settle_s", 1.5) or 1.5))
        return cls(*args, settle_s=settle_s, look_s=look_wait_s(model.notes.get("picture_delay_s"), settle_s), **kwargs)

    def pulse(self, *args: Any, **kwargs: Any) -> PulseRecord:
        # a pulse that fails (Ctrl-C, a lost connection) is not on the list, but the camera
        # may have moved or zoomed: the next look waits as long as before
        failed_before, self._pulse_failed = self._pulse_failed, True
        record = super().pulse(*args, **kwargs)
        self._pulse_failed = failed_before  # stays until the next look
        return record

    def settled_frame(self, seconds: float | None = None) -> Frame:
        frame = self._settled_frame(self.settle_s if seconds is None and self._pulse_failed else seconds)
        self._pulse_failed = False
        return frame

    def _settled_frame(self, seconds: float | None) -> Frame:
        since = self.pulses[self._pulses_at_settled:] if self._pulses_at_settled >= 0 else []
        # short only for one pan or tilt pulse since the last settled picture: that picture is
        # what shows below whether the new one is newer than the pulse
        short = (seconds is None and self.look_s is not None and self.look_s < self.settle_s and self.settle_check
                 and self.last_settled is not None and self._pulses_at_settled >= 0
                 and len(since) <= 1 and not any(p.zoom for p in since))
        if not short:
            frame = super().settled_frame(seconds)
        else:
            before, settled_at, proven = self.last_settled, self._pulses_at_settled, self._settle_proven
            extra = self.settle_max_extra_s
            self.settle_max_extra_s = ((settle.MAX_EXTRA_S if extra is None else extra) + self.settle_s - self.look_s)
            try:
                frame = super().settled_frame(self.look_s)
            finally:
                self.settle_max_extra_s = extra
            if since:
                gone = self.clock.now() - since[-1].t_stop_ack
                # both still pictures were taken after the full wait anyway: nothing to add
                if gone < self.settle_s + FULL_LOOK_S and not shows_the_move(before.image, frame.image, self.aligner):
                    # look again as if there had been no short look
                    self.last_settled, self._pulses_at_settled, self._settle_proven = before, settled_at, proven
                    self.log("look_again", after_s=round(gone, 3))
                    frame = super().settled_frame(max(0.0, self.settle_s - gone))
        self._looked_at = self.clock.now()
        return frame

    def rested_frame(self) -> Frame:
        """A settled frame taken at least ``settle_s`` after the last pulse: for pictures that
        are kept (keyframes)."""
        frame = self.settled_or_new()
        if not self.pulses:
            return frame
        stopped = self.pulses[-1].t_stop_ack
        if self._looked_at - stopped >= self.settle_s:
            return frame
        return self.settled_frame(max(0.0, self.settle_s - (self.clock.now() - stopped)))


def known_pose(s: Session, m: KeyframeMap, near: tuple[float, float] | None, *,
               where: str) -> tuple[float, float] | None:
    """Where the camera looks, by two agreeing pictures: near ``near`` if they match strongly
    there, else on the whole map. None: not found."""
    loc, _ = confirmed_localization(s, m, None if near is None else (near[0], near[1]), where=where)
    return (loc.pan, loc.tilt) if loc.success else None


def look_near(m: KeyframeMap, aligner: Any, image: Any, near: tuple[float, float]) -> LocalizationResult:
    """One picture located near ``near`` if it matches strongly there, else on the whole map."""
    loc = localize(m, aligner, image, prior=near)
    return loc if loc.success and limits.count("localize.strong", loc.inliers, NEAR_STRONG_INLIERS) else localize(m, aligner, image)


def return_from(s: Session, m: KeyframeMap, model: MotionModel, start_pose: tuple[float, float] | None,
                here: tuple[float, float] | None) -> dict[str, Any]:
    """``map_return_home``, but looking for the camera near ``here`` first. Whatever
    that does not find or reach is left to ``map_return_home``."""
    if start_pose is None or here is None:
        return map_return_home(s, m, model, start_pose)
    s.settle_strict = False  # a return must finish (see control.return_home)
    s.guard_external = False  # our own last pulses may still be coasting
    try:
        zoom_to_stop(s, -1)
        loc = near_localization(s, m, here, where="return:near")
        if not loc.success or not limits.count("localize.strong", loc.inliers, NEAR_STRONG_INLIERS):
            return map_return_home(s, m, model, start_pose)
        g = goto_pose(s, m, model, start_pose, current=(loc.pan, loc.tilt))
    except Exception as exc:  # noqa: BLE001 - the regular return searches the whole map
        s.log("return_near_failed", error=type(exc).__name__)
        return map_return_home(s, m, model, start_pose)
    after = g.get("pose_after")
    if not g.get("ok") and not (g.get("final_localization") or {}).get("success"):
        return map_return_home(s, m, model, start_pose)
    s.pose_estimate = (0.0, 0.0) if g.get("ok") else (geo.wrap_deg(after[0] - start_pose[0]), after[1] - start_pose[1])
    res = map_return_home(s, m, model, None)
    res["map_prestep"] = {"localization": loc.to_dict(), "goto": {k: v for k, v in g.items() if not k.endswith("history")}}
    return res


__all__ = ["LookSession", "known_pose", "look_near", "look_wait_s", "picture_delay_s", "return_from", "shows_the_move"]
