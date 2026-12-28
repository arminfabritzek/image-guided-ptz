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
    # aim where a steadily moving target will be at the next look. Off: it keeps walking
    # targets nearer to the centre and costs hopping ones their size (docs/decisions.md)
    lead: bool = False
    # after following: zoom out in one go, look near the calculated direction, fast drive
    # home; if a picture does not confirm it, the careful way home follows
    fast_home: bool = True


# A target counts as moving after this many boxes over this long, if it covered a good part
# of the way in both halves of that time (one hop does not count) and clearly more than the
# boxes scatter around the straight line.
TRACK_BOXES = 6
TRACK_MIN_BOXES = 3
TRACK_MIN_S = 1.5
TRACK_STEP_S = 0.3  # a fast detector's boxes in between add only scatter
TRACK_MAX_AGE_S = 10.0
TRACK_HALF_SHARE = 0.25
TRACK_MIN_RATIO = 3.0
# the aim lies at most this far beyond the box (fraction of the frame)
LEAD_MAX_FRAME = 0.25
ZOOM_GAIN_LIMITS = (0.33, 3.0)  # observed / predicted zoom change, as in the visits' zoom loop
ZOOM_END_MARGIN = 1.05  # this near (factor) to the end of the zoom range a pulse teaches nothing


@dataclass(frozen=True)
class Observation:
    """One box of the caller, normalized to its frame."""

    cx: float  # box centre, fraction of the frame width (0 left, 1 right)
    cy: float  # box centre, fraction of the frame height (0 top, 1 bottom)
    area: float  # box area as a fraction of the frame area
    target_size: float  # wanted box area as a fraction of the frame area
    # when the picture was taken if the caller told its age, else when the box arrived
    # (clock of the rig)
    t: float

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
            if self._obs is not None and obs.t < self._obs.t:
                return  # an older picture whose analysis took longer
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
    pan: float = 0.0  # map degrees if ``pose_known``, else counted from the start
    pose_known: bool = False
    zoom_gain: float = 1.0  # observed / predicted zoom change of this camera, learned on the way
    last_dir: dict[str, int | None] = field(default_factory=lambda: {"pan": None, "tilt": None})
    at_stop: dict[str, int] = field(default_factory=dict)  # axis -> direction blocked by an end stop
    stalls: dict[str, int] = field(default_factory=lambda: {"pan": 0, "tilt": 0})


class TargetTrack:
    """Where the target was in the world, from the boxes and the camera's direction."""

    def __init__(self) -> None:
        self.points: list[tuple[float, float, float]] = []  # time, pan, tilt
        self.gaps: list[float] = []  # between the last boxes that arrived, used or not
        self.last_t: float | None = None

    def saw(self, t: float) -> None:
        """A box of a picture taken at ``t`` arrived (also one that is not used)."""
        if self.last_t is not None and t > self.last_t:
            self.gaps = [*self.gaps[-8:], t - self.last_t]
        self.last_t = t

    def add(self, obs: Observation, state: FollowState, model: MotionModel) -> None:
        if self.points and obs.t - self.points[-1][0] < TRACK_STEP_S:
            return
        d_pan, d_tilt = _offset_angles(obs.offset, state, model)
        self.points = [p for p in self.points if obs.t - p[0] <= TRACK_MAX_AGE_S][-(TRACK_BOXES - 1):]
        self.points.append((obs.t, state.pan + d_pan, state.tilt + d_tilt))

    def velocity(self) -> tuple[float, float] | None:
        """Degrees per second (pan, tilt) of a target that moves steadily, else None."""
        pts = self.points
        if len(pts) < TRACK_MIN_BOXES or pts[-1][0] - pts[0][0] < TRACK_MIN_S:
            return None
        t = [p[0] - pts[0][0] for p in pts]
        mid_t = sum(t) / len(t)
        spread = sum((x - mid_t) ** 2 for x in t)
        v, rest = [], 0.0
        for k in (1, 2):
            values = [p[k] for p in pts]
            mean = sum(values) / len(values)
            slope = sum((x - mid_t) * (y - mean) for x, y in zip(t, values, strict=True)) / spread
            v.append(slope)
            rest += sum((y - mean - slope * (x - mid_t)) ** 2 for x, y in zip(t, values, strict=True))
        speed = math.hypot(*v)
        way = speed * t[-1]
        if speed < 1e-6 or way < TRACK_MIN_RATIO * math.sqrt(rest / len(pts)):
            return None
        along = [(p[1] * v[0] + p[2] * v[1]) / speed for p in pts]
        middle = min(range(1, len(pts) - 1), key=lambda i: abs(t[i] - t[-1] / 2))
        halves = (along[middle] - along[0], along[-1] - along[middle])
        return (v[0], v[1]) if min(halves) >= TRACK_HALF_SHARE * way else None

    def interval(self) -> float:
        """Usual time between two boxes (s): one of the shorter gaps, because boxes that
        came during a pulse were not looked at and the detector misses some."""
        return sorted(self.gaps)[len(self.gaps) // 4] if self.gaps else 0.0


def _offset_angles(offset: tuple[float, float], state: FollowState, model: MotionModel) -> tuple[float, float]:
    """Pan and tilt from the camera's direction to a point of the frame (fractions from the centre)."""
    return pixel_error_to_angles(offset[0] * model.width, offset[1] * model.height,
                                 model.focal_wide_px * (state.zoom or 1.0), model.width, model.height, state.tilt)


def _zoom_move(ln_zoom: float, state: FollowState, model: MotionModel, cfg: FollowConfig) -> list[Move]:
    """One zoom pulse for ``ln_zoom``, sized by what earlier ones did (a setup without a
    measured zoom does not know how far this camera zooms on after a stop)."""
    direction = 1 if ln_zoom > 0 else -1
    shortest = abs(model.zoom.ln_change(direction, MIN_PULSE_MS)) * state.zoom_gain
    if shortest > 2.0 * abs(ln_zoom):
        return []  # as for pan and tilt: close enough
    dur = int(round(min(cfg.max_zoom_pulse_ms, max(MIN_PULSE_MS, model.zoom.duration_ms(ln_zoom / state.zoom_gain)))))
    return [Move("zoom", direction, dur, model.zoom.ln_change(direction, dur) * state.zoom_gain)]


def plan_step(obs: Observation, state: FollowState, model: MotionModel, cfg: FollowConfig, *,
              velocity: tuple[float, float] | None = None, late_s: float = 0.0, interval: float = 0.0) -> list[Move]:
    """Pulses for one box: centre it first, zoom only once it is centred. With a
    ``velocity`` (deg/s) the aim is where the target will be at the next look
    (``late_s``: age of the box now)."""
    zoom = state.zoom or 1.0
    focal = model.focal_wide_px * zoom
    ox, oy = obs.offset
    if velocity is not None:
        # half the time to the next look: the target is then as far behind the centre
        # before the look as ahead of it after the pulses
        ahead = late_s + 0.5 * (cfg.max_pulse_ms / 1000.0 + cfg.frame_delay_s + interval)
        scale = model.px_per_deg(zoom)
        ox += max(-LEAD_MAX_FRAME, min(LEAD_MAX_FRAME, velocity[0] * math.cos(math.radians(state.tilt)) * ahead
                                       * scale / model.width))
        oy -= max(-LEAD_MAX_FRAME, min(LEAD_MAX_FRAME, velocity[1] * ahead * scale / model.height))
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
        # not below 0: a pulse may have passed the limit, and zooming out for that would swing for ever
        ln_zoom = min(ln_zoom, max(0.0, math.log(state.zoom_max / zoom)))
        # an off-centre box (held at an end stop) must stay in the frame
        for off in off_centre.values():
            if abs(off) > 1e-9:
                ln_zoom = min(ln_zoom, math.log(cfg.zoom_keep_inside * 0.5 / abs(off)))
    elif state.zoom is not None:
        ln_zoom = max(ln_zoom, math.log(1.0 / zoom))  # not past the wide stop
    if abs(ln_zoom) < 0.02:
        return []
    return _zoom_move(ln_zoom, state, model, cfg)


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
                 on_step: Callable[[dict[str, Any]], None] | None = None, still_since: float | None = None) -> None:
        self.s = session
        self.model = model
        self.source = source
        self.cfg = cfg or FollowConfig()
        self.state = state or FollowState(tilt=model.tilt_offset_deg)
        self.stop_event = stop_event or threading.Event()
        self.on_step = on_step
        self.steps: list[dict[str, Any]] = []
        # the camera has not moved since then: boxes from before the start count too
        self.still_since = still_since
        self.track = TargetTrack()
        self.pose_before: tuple[float, float, float] | None = None  # pan, tilt, zoom before the last pulses

    def run(self) -> dict[str, Any]:
        s, cfg, clock = self.s, self.cfg, self.s.clock
        t0 = clock.now()
        ready_at = t0 if self.still_since is None else self.still_since  # older boxes are not used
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
                if obs is not None:
                    self.track.saw(obs.t)
                if obs is not None and obs.t >= ready_at and (last_used is None or obs.t > last_used):
                    last_used = last_seen = obs.t
                    step: dict[str, Any] = {"t": now, "cx": obs.cx, "cy": obs.cy, "area": obs.area}
                    if before is not None and pending:
                        step["response"] = self._measure(before, pending, zoom_before)
                    before, pending = None, []
                    self.track.add(obs, self.state, self.model)
                    velocity = self.track.velocity() if cfg.lead else None
                    moves = plan_step(obs, self.state, self.model, cfg, velocity=velocity, late_s=now - obs.t,
                                      interval=self.track.interval())
                    if velocity is not None:
                        step["velocity"] = [round(v, 3) for v in velocity]
                    if moves:
                        before = s.read().image  # the view before the pulses: measure what they did
                        zoom_before = self.state.zoom
                        self.pose_before = (self.state.pan, self.state.tilt, self.state.zoom or 1.0)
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
                "zoom": self.state.zoom, "end_stops": dict(self.state.at_stop),
                "pose": [self.state.pan, self.state.tilt] if self.state.pose_known else None}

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
        if ok and self.pose_before is not None:
            self._correct_pose(r.pixel_dx, r.pixel_dy, pending)
        zm = [mv for mv in pending if mv.axis == "zoom"]
        if zm and zoom_before is not None:
            # against what the pulse should do, not flat: a pulse of 1 s can zoom by more than 2
            fits = ok and zoom_match_ok(r) and 0.5 < r.scale / math.exp(zm[0].predicted) < 2.0
            if fits and (r.scale > 1.0) == (zm[0].direction > 0):
                self.state.zoom = min(self.state.zoom_max * 1.25, max(1.0, zoom_before * float(r.scale)))
                ratio = math.log(float(r.scale)) / zm[0].predicted if zm[0].predicted else 0.0
                ends = (self.state.zoom, zoom_before * math.exp(zm[0].predicted))
                # a pulse that ran (or should have run) into the end of the zoom range says
                # nothing about how far one goes
                free = ZOOM_END_MARGIN < min(ends) and max(ends) < self.state.zoom_max / ZOOM_END_MARGIN
                if free and abs(zm[0].predicted) > 0.04 and ratio > 0:
                    low, high = ZOOM_GAIN_LIMITS
                    self.state.zoom_gain = min(high, max(low, self.state.zoom_gain * ratio**0.75))
                out["zoom"] = {"measured_scale": round(float(r.scale), 4), "predicted_ln": round(zm[0].predicted, 4)}
            else:
                out["zoom"] = {"measured_scale": None}  # keep the open-loop estimate
        return out

    def _book(self, mv: Move) -> None:
        st = self.state
        reversal = st.last_dir.get(mv.axis) not in (None, mv.direction)
        if mv.axis == "zoom":
            if st.zoom is not None:
                st.zoom = min(st.zoom_max, max(1.0, st.zoom * math.exp(mv.predicted)))
            return
        if st.last_dir.get(mv.axis) != mv.direction:
            st.stalls[mv.axis] = 0
            if st.at_stop.get(mv.axis) not in (None, mv.direction):
                st.at_stop.pop(mv.axis)  # driving away from the stop
        st.last_dir[mv.axis] = mv.direction
        angle = mv.direction * self.model.fit_for(mv.axis, mv.direction, reversal=reversal,
                                                  zoom=st.zoom or 1.0).angle(mv.duration_ms)
        if mv.axis == "tilt":
            st.tilt += angle
        else:
            st.pan += angle

    def _correct_pose(self, dx: float, dy: float, pending: list[Move]) -> None:
        """The direction from the background's shift instead of the calculated angle, unless
        the shift is far beyond what the pulses can do (a false match)."""
        assert self.pose_before is not None
        st = self.state
        pan, tilt, zoom = self.pose_before
        d_pan, d_tilt = pixel_error_to_angles(dx, dy, self.model.focal_wide_px * zoom, self.model.width,
                                              self.model.height, st.tilt)
        for mv in pending:
            if mv.axis == "zoom":
                continue
            moved = -(d_pan if mv.axis == "pan" else d_tilt)
            size = self.model.width if mv.axis == "pan" else self.model.height
            limit = 1.5 * mv.predicted * size / self.model.px_per_deg(zoom) + 0.5
            if not -0.5 <= moved * mv.direction <= limit:
                continue
            if mv.axis == "pan":
                st.pan = pan + moved
            else:
                st.tilt = tilt + moved


__all__ = ["FollowConfig", "FollowState", "Follower", "Move", "Observation", "TargetSlot", "TargetTrack",
           "observe_response", "plan_step"]
