"""Target following: keep a caller's box centred at a requested size.

The caller (an application with its own object detector) sends one box per
analysed frame and the wanted size; the package moves and zooms the camera.
The package does not know what it follows: it only sees boxes.

- :class:`TargetSlot` keeps the latest box (``follow``) or "nothing seen"
  (``no_target``). It is thread-safe and never blocks the caller.
- :func:`plan_step` is the pure decision for one box: which pulses (axis,
  direction, length) bring it towards the centre and the wanted size.
- :class:`Follower` owns the camera while following: it reads the slot, sends
  bounded pulses through a :class:`~image_guided_ptz.session.Session` (every
  pulse stops in ``finally``) and ends when the target is lost (timeout), when
  it is stopped, or on an error; the caller then drives home.

Design notes and what differs from the follow mode this was taken from:
``docs/decisions.md`` ("Target following in the package").
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from image_guided_ptz.control import pixel_error_to_angles, zoom_match_ok
from image_guided_ptz.drivers.base import MIN_PULSE_MS
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Cancelled


@dataclass
class FollowConfig:
    # |centre offset| per axis as a fraction of the frame width/height that is
    # left alone (no jitter around the centre)
    dead_zone: float = 0.04
    # |ln(box area / target area)| that is left alone; 0.28 is about the band
    # 0.13-0.23 around a target area of 0.18
    zoom_dead_zone_ln: float = 0.28
    # boxes that arrive sooner than this after a pulse ended are not used: they
    # can show the view during the move or the coast after the stop
    frame_delay_s: float = 0.8
    # no usable box for this long: the target is lost and following ends
    lost_timeout_s: float = 10.0
    # a box at most this old (when the camera is free) starts following
    start_within_s: float = 2.0
    max_pulse_ms: int = 1000  # pan/tilt; the driver's own ceiling (2 s) still applies
    max_zoom_pulse_ms: int = 1000
    inter_axis_pause_s: float = 0.3  # pan then tilt: let the first axis coast out
    poll_s: float = 0.1
    # a pulse that moved the box less than this fraction of its prediction is a
    # stall; two in a row on the same axis and direction mean an end stop
    stall_fraction: float = 0.25
    # zoom in only while the box stays this far inside the frame (fraction of the
    # half frame) after the zoom step
    zoom_keep_inside: float = 0.8
    max_seconds: float | None = None  # overall limit of one following run (None: until lost or stopped)


@dataclass(frozen=True)
class Observation:
    """One box of the caller, normalized to its frame."""

    cx: float  # box centre, fraction of the frame width (0 left, 1 right)
    cy: float  # box centre, fraction of the frame height (0 top, 1 bottom)
    area: float  # box area as a fraction of the frame area
    target_size: float  # wanted box area as a fraction of the frame area
    t: float  # when the box arrived (clock of the rig)

    @classmethod
    def from_box(cls, box: tuple[float, float, float, float], frame_shape: tuple[int, ...], target_size: float,
                 t: float) -> Observation:
        if len(frame_shape) < 2 or int(frame_shape[0]) <= 0 or int(frame_shape[1]) <= 0:
            raise ValueError(f"frame_shape must be (height, width[, channels]), not {frame_shape!r}")
        h, w = float(frame_shape[0]), float(frame_shape[1])
        x0, y0, x1, y1 = (float(v) for v in box)
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            raise ValueError(f"box must be finite, not {box!r}")
        x0, x1 = max(0.0, min(w, x0)), max(0.0, min(w, x1))
        y0, y1 = max(0.0, min(h, y0)), max(0.0, min(h, y1))
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"box {box!r} is empty inside a frame of {frame_shape!r} (x0 < x1 and y0 < y1)")
        if not 0.0 < float(target_size) <= 1.0:
            raise ValueError(f"target_size is a fraction of the frame area in (0, 1], not {target_size!r}")
        return cls((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) * (y1 - y0) / (w * h), float(target_size), t)

    @property
    def offset(self) -> tuple[float, float]:
        return self.cx - 0.5, self.cy - 0.5


class TargetSlot:
    """The latest box from the caller, or "nothing seen". Thread-safe, never blocks."""

    KEEP = 8  # times of the most recent boxes (for "seen in several frames")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._obs: Observation | None = None
        self._nothing_since: float | None = None
        self._times: list[float] = []  # box times since the last "nothing seen"

    def put(self, obs: Observation) -> None:
        with self._lock:
            self._obs = obs
            self._nothing_since = None
            self._times = (self._times + [obs.t])[-self.KEEP:]

    def nothing(self, t: float) -> None:
        with self._lock:
            if self._nothing_since is None:
                self._nothing_since = t
            self._times = []

    def latest(self) -> Observation | None:
        """The last box, unless the caller reported "nothing seen" after it."""
        with self._lock:
            return None if self._nothing_since is not None else self._obs

    def wanted(self, now: float, within_s: float, min_boxes: int = 1) -> bool:
        """A target was seen in at least ``min_boxes`` frames within the last
        ``within_s`` seconds, and no frame without it came after."""
        with self._lock:
            if self._nothing_since is not None or self._obs is None:
                return False
            return sum(1 for t in self._times if now - t <= within_s) >= max(1, min_boxes)

    def clear(self) -> None:
        with self._lock:
            self._obs = None
            self._nothing_since = None
            self._times = []


@dataclass(frozen=True)
class Move:
    axis: str  # "pan" | "tilt" | "zoom"
    direction: int  # pan + right, tilt + up, zoom + in
    duration_ms: int
    predicted: float  # pan/tilt: fraction of the frame the box should move; zoom: ln change


@dataclass
class FollowState:
    """What the follower knows about the camera between boxes."""

    zoom: float | None = None  # 1 = wide stop; None = unknown (then never zoom in)
    tilt: float = 0.0  # elevation estimate (deg), only for the image geometry
    zoom_max: float = 10.0
    last_dir: dict[str, int | None] = field(default_factory=lambda: {"pan": None, "tilt": None})
    at_stop: dict[str, int] = field(default_factory=dict)  # axis -> direction blocked by an end stop
    stalls: dict[str, int] = field(default_factory=lambda: {"pan": 0, "tilt": 0})


def plan_step(obs: Observation, state: FollowState, model: MotionModel, cfg: FollowConfig) -> list[Move]:
    """Pulses for one box: centre it first, zoom only once it is centred."""
    zoom = state.zoom or 1.0
    focal = model.focal_wide_px * zoom
    ox, oy = obs.offset
    d_pan, d_tilt = pixel_error_to_angles(ox * model.width, oy * model.height, focal, model.width, model.height,
                                          state.tilt)
    px_per_deg = focal * math.pi / 180.0
    moves: list[Move] = []
    off_centre: dict[str, float] = {}
    for axis, off, delta, size in (("pan", ox, d_pan, model.width), ("tilt", oy, d_tilt, model.height)):
        if abs(off) <= cfg.dead_zone or abs(delta) < 1e-9:
            continue
        direction = 1 if delta > 0 else -1
        if state.at_stop.get(axis) == direction:
            off_centre[axis] = off  # out of reach behind an end stop: hold this axis
            continue
        fit = model.fit_for(axis, direction, reversal=state.last_dir.get(axis) not in (None, direction), zoom=zoom)
        min_ms = max(MIN_PULSE_MS, fit.min_effective_ms)
        if fit.angle(min_ms) > 2.0 * abs(delta):
            continue  # the shortest pulse would overshoot by more than the error: close enough
        dur = int(round(min(cfg.max_pulse_ms, max(min_ms, fit.duration_ms(abs(delta))))))
        moves.append(Move(axis, direction, dur, fit.angle(dur) * px_per_deg / size))
    if moves:
        return moves
    # centred (or held at an end stop): zoom towards the wanted size
    ln_area = math.log(max(obs.area, 1e-9) / obs.target_size)
    if abs(ln_area) <= cfg.zoom_dead_zone_ln:
        return []
    ln_zoom = -0.5 * ln_area  # the box area grows with the square of the zoom
    if ln_zoom > 0:
        if state.zoom is None:
            return []  # zoom unknown: never zoom in blind
        ln_zoom = min(ln_zoom, math.log(state.zoom_max / zoom))
        # an off-centre box (held at an end stop) must stay in the frame
        for off in off_centre.values():
            if abs(off) > 1e-9:
                ln_zoom = min(ln_zoom, math.log(cfg.zoom_keep_inside * 0.5 / abs(off)))
    elif state.zoom is not None:
        ln_zoom = max(ln_zoom, math.log(1.0 / zoom))  # not past the wide stop
    if abs(ln_zoom) < 0.02:
        return []
    dur = int(round(min(cfg.max_zoom_pulse_ms, max(MIN_PULSE_MS, model.zoom.duration_ms(ln_zoom)))))
    direction = 1 if ln_zoom > 0 else -1
    return [Move("zoom", direction, dur, model.zoom.ln_change(direction, dur))]


def observe_response(state: FollowState, cfg: FollowConfig, pending: list[Move],
                     shift: tuple[float, float] | None) -> dict[str, Any]:
    """Book-keeping after pan/tilt pulses. ``shift`` is how far the background moved
    (|dx|, |dy| as fractions of the frame), measured on two camera frames, not on the
    box: a moving target must not look like a stalled camera. A pulse that moved the
    background less than ``stall_fraction`` of its prediction is a stall; two in a row
    on one axis and direction mean an end stop. No measurement, no verdict."""
    out: dict[str, Any] = {}
    if shift is None:
        return out
    for mv in pending:
        if mv.axis not in ("pan", "tilt"):
            continue
        observed = shift[0 if mv.axis == "pan" else 1]
        out[mv.axis] = {"predicted": round(mv.predicted, 4), "observed": round(observed, 4)}
        if observed < cfg.stall_fraction * mv.predicted:
            state.stalls[mv.axis] += 1
            if state.stalls[mv.axis] >= 2:
                state.at_stop[mv.axis] = mv.direction
                out[mv.axis]["end_stop"] = True
        else:
            state.stalls[mv.axis] = 0
    return out


class Follower:
    """Follows the boxes of ``source`` until the target is lost, ``stop`` is set, or an
    error; it owns the camera for that time and leaves it stopped (``finally``).

    ``source`` needs ``latest() -> Observation | None`` (:class:`TargetSlot`)."""

    def __init__(self, session: Any, model: MotionModel, source: Any, cfg: FollowConfig | None = None, *,
                 state: FollowState | None = None, stop_event: threading.Event | None = None,
                 on_step: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.s = session
        self.model = model
        self.source = source
        self.cfg = cfg or FollowConfig()
        self.state = state or FollowState(tilt=model.tilt_offset_deg)
        self.stop_event = stop_event or threading.Event()
        self.on_step = on_step
        self.steps: list[dict[str, Any]] = []

    def run(self) -> dict[str, Any]:
        s, cfg, clock = self.s, self.cfg, self.s.clock
        t0 = clock.now()
        ready_at = t0  # boxes that arrived before this are not used
        last_used: float | None = None
        last_seen: float | None = None
        before: Any = None  # camera image before the last pulses
        zoom_before: float | None = None
        pending: list[Move] = []
        pulses = 0
        reason = "?"
        try:
            while True:
                now = clock.now()
                if self.stop_event.is_set():
                    reason = "stopped"
                    break
                cancel = getattr(s, "cancel_event", None)
                if cancel is not None and cancel.is_set():
                    raise Cancelled("stop requested")
                if cfg.max_seconds is not None and now - t0 >= cfg.max_seconds:
                    reason = "time limit"
                    break
                obs = self.source.latest()
                if obs is not None and obs.t >= ready_at and (last_used is None or obs.t > last_used):
                    last_used = last_seen = obs.t
                    step: dict[str, Any] = {"t": now, "cx": obs.cx, "cy": obs.cy, "area": obs.area}
                    if before is not None and pending:
                        step["response"] = self._measure(before, pending, zoom_before)
                    before, pending = None, []
                    moves = plan_step(obs, self.state, self.model, cfg)
                    if moves:
                        before = s.read().image  # the view before the pulses: measure what they did
                        zoom_before = self.state.zoom
                    for i, mv in enumerate(moves):
                        if i:
                            clock.sleep(cfg.inter_axis_pause_s)
                        s.pulse(duration_ms=mv.duration_ms, note=f"follow:{mv.axis}", **{mv.axis: mv.direction})
                        pulses += 1
                        self._book(mv)
                    step["moves"] = [(mv.axis, mv.direction, mv.duration_ms) for mv in moves]
                    step["zoom"] = self.state.zoom
                    self.steps.append(step)
                    if self.on_step is not None:
                        self.on_step(step)
                    pending = list(moves)
                    if moves:
                        ready_at = clock.now() + cfg.frame_delay_s
                    continue
                since = last_seen if last_seen is not None else t0
                if now - since >= cfg.lost_timeout_s:
                    reason = "target lost"
                    break
                clock.sleep(cfg.poll_s)
        finally:
            s.driver.stop()  # whatever happened above, the camera does not keep moving
        return {"reason": reason, "seconds": clock.now() - t0, "pulses": pulses, "steps": len(self.steps),
                "zoom": self.state.zoom, "end_stops": dict(self.state.at_stop)}

    def _measure(self, before: Any, pending: list[Move], zoom_before: float | None) -> dict[str, Any]:
        """What the last pulses did, measured on two camera frames (the background, not
        the box: a moving target must not look like a stalled camera). Pan/tilt: end-stop
        book-keeping. Zoom: the measured scale replaces the open-loop zoom estimate
        (zoom pulses coast; open loop drifts)."""
        after = self.s.read().image
        r = self.s.aligner.align(before, after)
        ok = bool(r.success and r.pixel_dx is not None and r.pixel_dy is not None and r.scale)
        h, w = after.shape[:2]
        out = observe_response(self.state, self.cfg, pending,
                               (abs(r.pixel_dx) / w, abs(r.pixel_dy) / h) if ok else None)
        zm = [mv for mv in pending if mv.axis == "zoom"]
        if zm and zoom_before is not None:
            # against what the pulse should do, not flat: a pulse of 1 s can zoom by more than 2
            fits = ok and zoom_match_ok(r) and 0.5 < r.scale / math.exp(zm[0].predicted) < 2.0
            if fits and (r.scale > 1.0) == (zm[0].direction > 0):
                self.state.zoom = min(self.state.zoom_max * 1.25, max(1.0, zoom_before * float(r.scale)))
                out["zoom"] = {"measured_scale": round(float(r.scale), 4), "predicted_ln": round(zm[0].predicted, 4)}
            else:
                out["zoom"] = {"measured_scale": None}  # keep the open-loop estimate
        return out

    def _book(self, mv: Move) -> None:
        st = self.state
        if mv.axis == "zoom":
            if st.zoom is not None:
                st.zoom = min(st.zoom_max, max(1.0, st.zoom * math.exp(mv.predicted)))
            return
        if st.last_dir.get(mv.axis) != mv.direction:
            st.stalls[mv.axis] = 0
            if st.at_stop.get(mv.axis) not in (None, mv.direction):
                st.at_stop.pop(mv.axis)  # driving away from the stop
        st.last_dir[mv.axis] = mv.direction
        if mv.axis == "tilt":
            fit = self.model.fit_for("tilt", mv.direction, zoom=st.zoom or 1.0)
            st.tilt += mv.direction * fit.angle(mv.duration_ms)


__all__ = ["FollowConfig", "FollowState", "Follower", "Move", "Observation", "TargetSlot", "observe_response",
           "plan_step"]
