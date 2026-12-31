"""Target following: keep a caller's box centred at a requested size.

The caller (an application with its own object detector) sends one box per
analysed frame and the wanted size; the package moves and zooms the camera.
The package does not know what it follows: it only sees boxes.

- :class:`TargetSlot` keeps the latest box (``follow``) or "nothing seen"
  (``no_target``). It is thread-safe and never blocks the caller.
- :func:`plan_step` is the pure decision for one box: which pulses (axis,
  direction, length) bring it to the wanted size and towards the centre. Near the
  centre (``calm_zone``) the camera is left alone.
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
from dataclasses import dataclass, field, replace
from typing import Any

from image_guided_ptz import limits
from image_guided_ptz.control import pixel_error_to_angles, zoom_match_ok
from image_guided_ptz.drivers.base import MIN_PULSE_MS
from image_guided_ptz.motion_model import AxisFit, MotionModel
from image_guided_ptz.session import Cancelled


@dataclass
class FollowConfig:
    # Two zones around the centre, as |offset| per axis in fractions of the frame width/height.
    # Outside ``calm_zone`` a correction begins. It goes on in its direction until the box is
    # within ``dead_zone``; back the other way it only goes from outside ``calm_zone`` again.
    dead_zone: float = 0.04
    calm_zone: float = 0.2
    # |ln(box area / target area)| that is left alone; 0.28 is about the band
    # 0.13-0.23 around a target area of 0.18
    zoom_dead_zone_ln: float = 0.28
    # the same once the size was reached: only then the zoom moves again
    zoom_calm_ln: float = 1.0
    # boxes that arrive sooner than this after a pulse ended are not used: they
    # can show the view during the move or the coast after the stop
    frame_delay_s: float = 0.8
    # no usable box for this long: the target is lost and following ends
    lost_timeout_s: float = 10.0
    # nothing seen for this share of that time after zooming in: zoom out once, as it may only have
    # left the narrow picture
    widen_after: float = 0.4
    # a box at most this old (when the camera is free) starts following
    start_within_s: float = 2.0
    max_pulse_ms: int = 1000  # pan/tilt; the driver's own ceiling (2 s) still applies
    # where the zoom slows the camera down, one axis alone may take this long, for no larger angle
    # than ``max_pulse_ms`` turns at the widest view, and only once the picture showed what a
    # pulse does at this zoom
    max_slow_pulse_ms: int = 2000
    max_zoom_pulse_ms: int = 1000
    inter_axis_pause_s: float = 0.3  # pan then tilt: let the first axis coast out
    poll_s: float = 0.1
    # a pulse that moved the box less than this fraction of its prediction is a
    # stall; two in a row on the same axis and direction mean an end stop
    stall_fraction: float = 0.25
    # zoom in only while the whole box stays this far inside the frame (fraction of the
    # half frame) after the zoom step; it need not be centred for that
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
DRIFT_MIN_S = 1.0  # two boxes of the same moment are no speed
SCATTER = 0.02  # boxes of a still target differ by about this much of the frame
JUST_OUTSIDE = 1.25  # up to this far (factor) outside the calm zone a settled target is looked at twice
WORTH_ZOOM_LN = 0.1  # a smaller change of the zoom is not worth a pulse of its own
# the aim lies at most this far beyond the box (fraction of the frame)
LEAD_MAX_FRAME = 0.25
ZOOM_GAIN_LIMITS = (0.33, 3.0)  # observed / predicted zoom change, as in the visits' zoom loop
# observed / predicted turn of a pulse without gear slack; it holds for zooms within this factor
# (ln) of the one it was measured at, because the speed can fall in a step on the way in
TURN_GAIN_LIMITS = (0.4, 2.5)
TURN_GAIN_REACH_LN = 0.1
TURN_LEARN_MIN_DEG = 0.15  # a shorter turn is mostly scatter
BLIND_SHARE = 0.5  # nobody could measure the last pulse and the box is on the other side now
EDGE = 0.01  # a box this near to the edge of the frame may be cut off there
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
    w: float | None = None  # box width, fraction of the frame width; None: as for a square share
    h: float | None = None  # box height, fraction of the frame height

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
        return cls((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) * (y1 - y0) / (w * h), float(target_size), t,
                   (x1 - x0) / w, (y1 - y0) / h)

    @property
    def offset(self) -> tuple[float, float]:
        return self.cx - 0.5, self.cy - 0.5

    @property
    def reach(self) -> tuple[float, float]:
        """How far the box extends from the centre of the frame, per axis (0.5: to the edge)."""
        side = math.sqrt(max(self.area, 0.0))
        return (abs(self.cx - 0.5) + (side if self.w is None else self.w) / 2,
                abs(self.cy - 0.5) + (side if self.h is None else self.h) / 2)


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

    def last_box(self) -> Observation | None:
        """The last box, also when the target was not seen in the frames after it."""
        with self._lock:
            return self._obs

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
    calibrated: float | None = None  # pan/tilt: the same without what was learned on the way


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
    # axis -> [(zoom, observed / predicted turn)], learned on the way
    turn_gain: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    correcting: dict[str, int] = field(default_factory=dict)  # axis -> direction of the correction under way
    # axis -> direction to the last box, if that touched the edge or was outside the calm zone
    at_edge: dict[str, int] = field(default_factory=dict)
    outside: dict[str, int] = field(default_factory=dict)
    sized: bool = False  # the box had the wanted size, or as much of it as is possible
    last_zoom_dir: int = 0  # of the last zoom for the size; 0: none yet
    blind: dict[str, float] = field(default_factory=dict)  # axis -> share of the way to go, after unmeasured pulses

    def gain(self, axis: str, zoom: float) -> float:
        near = [(abs(math.log(zoom / z)), g) for z, g in self.turn_gain.get(axis, [])]
        distance, gain = min(near, default=(math.inf, 1.0))
        return gain if distance <= TURN_GAIN_REACH_LN else 1.0

    def measured(self, axis: str, zoom: float) -> bool:
        return any(abs(math.log(zoom / z)) <= TURN_GAIN_REACH_LN for z, _ in self.turn_gain.get(axis, []))

    def learn(self, axis: str, zoom: float, gain: float) -> None:
        low, high = TURN_GAIN_LIMITS
        rows = [r for r in self.turn_gain.get(axis, []) if abs(math.log(zoom / r[0])) > TURN_GAIN_REACH_LN]
        self.turn_gain[axis] = [*rows, (zoom, min(high, max(low, gain)))]


class TargetTrack:
    """Where the target was in the world, from the boxes and the camera's direction."""

    def __init__(self) -> None:
        self.points: list[tuple[float, float, float]] = []  # time, pan, tilt
        self.scatter = (0.0, 0.0)  # deg, at the zoom of the last box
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
        px_per_deg = model.px_per_deg(state.zoom or 1.0)
        self.scatter = (SCATTER * model.width / px_per_deg, SCATTER * model.height / px_per_deg)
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

    def drift(self) -> tuple[float, float] | None:
        """Degrees per second (pan, tilt, without sign) the target went lately, steadily or not;
        None: seen only once."""
        if len(self.points) < 2:
            return None
        last = self.points[-1]
        pan, tilt = (max(max(0.0, abs(last[k] - p[k]) - self.scatter[k - 1]) / max(last[0] - p[0], DRIFT_MIN_S)
                         for p in self.points[:-1]) for k in (1, 2))
        return pan, tilt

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


def _turn_fit(state: FollowState, model: MotionModel, axis: str, direction: int, zoom: float, *,
              reversal: bool) -> AxisFit:
    """The calibrated turn per pulse, with what this camera was seen to do at this zoom."""
    gain = state.gain(axis, zoom)
    if gain == 1.0:
        return model.fit_for(axis, direction, reversal=reversal, zoom=zoom)
    fit = replace(model.fit_for(axis, direction, zoom=zoom))
    fit.speed_dps *= gain
    if reversal:  # the slack is an angle; it does not grow with the speed
        fit.dead_time_s += model.backlash_deg(f"{axis}{'+' if direction > 0 else '-'}") / max(fit.speed_dps, 1e-6)
    return fit


def _wanted_zoom(obs: Observation, state: FollowState, cfg: FollowConfig) -> float:
    """ln of the zoom change towards the wanted size within the zoom range; 0: leave it."""
    ln_area = math.log(max(obs.area, 1e-9) / obs.target_size)
    alone = max(cfg.zoom_calm_ln, cfg.zoom_dead_zone_ln) if state.sized else cfg.zoom_dead_zone_ln
    if abs(ln_area) <= alone or state.zoom is None and ln_area < 0:
        return 0.0  # also with an unknown zoom: never zoom in blind
    ln_zoom = -0.5 * ln_area  # the box area grows with the square of the zoom
    if ln_zoom > 0:
        # not below 0: a pulse may have passed the limit, and zooming out for that would swing for ever
        return min(ln_zoom, max(0.0, math.log(state.zoom_max / (state.zoom or 1.0))))
    return ln_zoom if state.zoom is None else max(ln_zoom, math.log(1.0 / state.zoom))  # not past the wide stop


def _has_its_size(obs: Observation, state: FollowState, cfg: FollowConfig) -> bool:
    """The box has the wanted size, or the frame or the zoom range has no room for more."""
    wanted = _wanted_zoom(obs, state, cfg)
    room = math.log(cfg.zoom_keep_inside * 0.5 / max(*obs.reach, 1e-6))
    centred = max(abs(v) for v in obs.offset) <= cfg.dead_zone
    return abs(wanted) < 0.02 or (wanted > 0 and centred and room < 0.02)


def _keeps_up(drift: tuple[float, float], zoom: float, look_s: float, state: FollowState, model: MotionModel,
              cfg: FollowConfig) -> bool:
    """At this zoom one pulse per look still turns as far as the target went lately."""
    turns = {axis: _turn_fit(state, model, axis, 1, zoom, reversal=False).angle(cfg.max_pulse_ms)
             for axis in ("pan", "tilt")}
    return all(limits.under("follow.keeps_up", v * look_s, turns[axis])
               for axis, v in zip(("pan", "tilt"), drift, strict=True))


def _longer(mv: Move, delta: float, state: FollowState, model: MotionModel, cfg: FollowConfig) -> Move:
    """One long pulse instead of several short ones, where the zoom makes the camera slow."""
    zoom = state.zoom or 1.0
    if mv.duration_ms < cfg.max_pulse_ms or not state.measured(mv.axis, zoom):
        return mv
    fit = _turn_fit(state, model, mv.axis, mv.direction, zoom,
                    reversal=state.last_dir.get(mv.axis) not in (None, mv.direction))
    wide = model.fit_for(mv.axis, mv.direction).angle(cfg.max_pulse_ms)
    dur = int(round(max(cfg.max_pulse_ms, min(cfg.max_slow_pulse_ms, fit.duration_ms(min(abs(delta), wide))))))
    size = model.width if mv.axis == "pan" else model.height
    grows = fit.angle(dur) / max(fit.angle(mv.duration_ms), 1e-6)
    return replace(mv, duration_ms=dur, predicted=mv.predicted * grows,
                   calibrated=None if mv.calibrated is None else mv.calibrated * grows)


def plan_step(obs: Observation, state: FollowState, model: MotionModel, cfg: FollowConfig, *,
              velocity: tuple[float, float] | None = None, late_s: float = 0.0, interval: float = 0.0,
              drift: tuple[float, float] | None = (0.0, 0.0), steady: tuple[float, float] | None = None) -> list[Move]:
    """Pulses for one box: zoom in as soon as the whole box stays inside the frame for it,
    else turn towards it if it is outside the calm zone. With a ``velocity`` (deg/s) the aim
    is where the target will be at the next look (``late_s``: age of the box now).
    ``drift`` (deg/s): what it did lately; it must still be inside when a move after the zoom
    is done. None: seen only once, so nobody knows, and the zoom waits for the next box.
    ``steady`` (deg/s): it moves steadily; what the camera cannot keep up with it zooms out on."""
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
    ln_zoom = _wanted_zoom(obs, state, cfg)
    if abs(ln_zoom) < 0.02:
        ln_zoom = 0.0
    zooms = _zoom_move(ln_zoom, state, model, cfg) if ln_zoom else []
    ahead = late_s + 2.0 * (cfg.max_pulse_ms / 1000.0 + cfg.frame_delay_s) + interval
    scale = model.px_per_deg(zoom) * ahead
    level = math.cos(math.radians(state.tilt))  # a degree of pan is shorter in the picture when looking down
    fast = drift or (0.0, 0.0)
    reach = (obs.reach[0] + fast[0] * level * scale / model.width, obs.reach[1] + fast[1] * scale / model.height)
    room = math.log(cfg.zoom_keep_inside * 0.5 / max(*reach, 1e-6))  # the most the box can grow
    walks_off = steady is not None and room < 0 and max(abs(v) for v in obs.offset) > cfg.calm_zone
    if walks_off and not _keeps_up((abs(steady[0]), abs(steady[1])), zoom, 0.5 * ahead, state, model, cfg):
        # it walks out of the frame faster than the camera turns at this zoom: further out it
        # stays inside, and most cameras turn faster there
        out = max(room, math.log(1.0 / zoom))
        if out <= -WORTH_ZOOM_LN:
            return _zoom_move(out, state, model, cfg)
    if ln_zoom > 0 and zooms:
        if drift is None and zooms[0].predicted <= room:
            return []
        if not _keeps_up(fast, zoom * math.exp(zooms[0].predicted), 0.5 * ahead, state, model, cfg):
            zooms, ln_zoom = [], 0.0
    if zooms and zooms[0].predicted > 0 and limits.under("follow.zoom_room", zooms[0].predicted, room):
        return zooms
    d_pan, d_tilt = pixel_error_to_angles(ox * model.width, oy * model.height, focal, model.width, model.height,
                                          state.tilt)
    px_per_deg = focal * math.pi / 180.0
    moves: list[Move] = []
    grown = cfg.zoom_keep_inside * 0.5 / math.exp(zooms[0].predicted) if zooms and ln_zoom > 0 else math.inf
    half = [obs.reach[k] - abs(obs.offset[k]) + reach[k] - obs.reach[k] for k in (0, 1)]
    more_room = math.log(cfg.zoom_keep_inside * 0.5 / max(*half, 1e-6)) - max(room, 0.0)  # once it is centred
    for axis, off, delta, size, k in (("pan", ox, d_pan, model.width, 0), ("tilt", oy, d_tilt, model.height, 1)):
        if abs(off) <= cfg.dead_zone or abs(delta) < 1e-9:
            continue
        direction = 1 if delta > 0 else -1
        reversal = state.last_dir.get(axis) not in (None, direction)
        # a box that is in the way of the zoom, or may be cut off, is not in a good place either; but
        # rather zoom a little less than turn back for it
        alone = max(cfg.calm_zone, cfg.dead_zone)
        going_on = state.correcting.get(axis) == direction
        still = reach[k] - obs.reach[k] <= SCATTER
        helps = more_room >= WORTH_ZOOM_LN and not (reversal and still and room >= WORTH_ZOOM_LN)
        in_the_way = helps and reach[k] > grown
        cut_off = obs.reach[k] >= 0.5 - EDGE and state.at_edge.get(axis) == direction
        if in_the_way or going_on or velocity is not None or cut_off:
            alone = cfg.dead_zone
        if not limits.over("follow.alone", abs(off), alone, strict=True) or state.at_stop.get(axis) == direction:
            continue  # near enough, or out of reach behind an end stop
        barely = alone > cfg.dead_zone and abs(off) <= JUST_OUTSIDE * alone
        if state.sized and barely and state.outside.get(axis) != direction:
            continue  # it stood well so far, and one box may be off by that much
        fit = _turn_fit(state, model, axis, direction, zoom, reversal=reversal)
        min_ms = max(MIN_PULSE_MS, fit.min_effective_ms)
        if fit.angle(min_ms) > 2.0 * abs(delta):
            continue  # the shortest pulse would overshoot by more than the error: close enough
        turn = abs(delta) * state.blind.get(axis, 1.0)
        dur = int(round(min(cfg.max_pulse_ms, max(min_ms, fit.duration_ms(turn)))))
        plain = model.fit_for(axis, direction, reversal=reversal, zoom=zoom)
        share = px_per_deg / size
        moves.append(Move(axis, direction, dur, fit.angle(dur) * share, plain.angle(dur) * share))
    if len(moves) == 1 and steady is None:
        return [_longer(moves[0], d_pan if moves[0].axis == "pan" else d_tilt, state, model, cfg)]
    if moves:
        return moves
    if ln_zoom > 0 and drift is None:
        return []
    if ln_zoom > 0:  # as centred as it gets (or held at an end stop): what the frame has room for
        ln_zoom = min(ln_zoom, room)
        return _zoom_move(ln_zoom, state, model, cfg) if ln_zoom >= 0.02 else []
    return zooms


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
        # against the calibration if that expects less: a turn learned from one false match must not
        # make every later pulse look like a stall
        if observed < cfg.stall_fraction * min(mv.predicted, mv.calibrated or mv.predicted):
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
        longest = getattr(getattr(getattr(session, "driver", None), "capabilities", None), "max_pulse_ms", None)
        if longest is not None:
            self.cfg = replace(self.cfg, max_slow_pulse_ms=min(self.cfg.max_slow_pulse_ms, longest))
        self.state = state or FollowState(tilt=model.tilt_offset_deg)
        self.stop_event = stop_event or threading.Event()
        self.on_step = on_step
        self.steps: list[dict[str, Any]] = []
        # the camera has not moved since then: boxes from before the start count too
        self.still_since = still_since
        self.track = TargetTrack()
        # did the last pulse on this axis have to take up the gear slack; None: not known
        self.reversed: dict[str, bool | None] = {}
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
        looked = False  # since the last pulses, before the next box
        pulses = 0
        widened = False  # since the last box
        widened_by = 0.0  # factor
        zooming_s = 0.0  # that and the next look: until then nobody could see it, so it does not count as gone
        # Not again once the target was found where it had been: then the narrow picture showed it all the
        # time, it was only not recognized, and zooming in and out would never end.
        worth_widening = True
        zoom_from = self.state.zoom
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
                if before is not None and pending and not looked and now >= ready_at:
                    self._look_where(before, pending)
                    looked = True
                obs = self.source.latest()
                if obs is not None:
                    self.track.saw(obs.t)
                if obs is not None and obs.t >= ready_at and (last_used is None or obs.t > last_used):
                    last_used = last_seen = obs.t
                    if widened_by and self._did_not_move(obs, widened_by):
                        worth_widening = False
                    widened, widened_by, zooming_s = False, 0.0, 0.0
                    step: dict[str, Any] = {"t": now, "cx": obs.cx, "cy": obs.cy, "area": obs.area}
                    if before is not None and pending:
                        step["response"] = self._measure(before, pending, zoom_before)
                    before, pending = None, []
                    self.track.add(obs, self.state, self.model)
                    steady = self.track.velocity()
                    velocity = steady if cfg.lead else None
                    moves = plan_step(obs, self.state, self.model, cfg, velocity=velocity, late_s=now - obs.t,
                                      interval=self.track.interval(), drift=self.track.drift(),
                                      steady=steady)
                    self.state.correcting = {mv.axis: mv.direction for mv in moves if mv.axis != "zoom"}
                    self._note_box(obs)
                    zoom_moves = [mv for mv in moves if mv.axis == "zoom"]
                    if zoom_moves:
                        self.state.sized = self._settles(zoom_moves[0], obs)
                    elif _has_its_size(obs, self.state, cfg) and self.track.drift() is not None:
                        self.state.sized = True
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
                    pending, looked = list(moves), False
                    if moves:
                        ready_at = clock.now() + cfg.frame_delay_s
                    continue
                since = last_seen if last_seen is not None else t0
                quiet = now - max(since, ready_at)
                long_gone = last_seen is not None and quiet >= cfg.widen_after * cfg.lost_timeout_s
                if long_gone and worth_widening and not widened:
                    widened = True
                    out = self._widen(zoom_from)
                    if out:
                        self.pose_before, zoom_before = None, self.state.zoom
                        before, pending, looked = s.read().image, out, False
                        s.pulse(duration_ms=out[0].duration_ms, note="follow:widen", zoom=-1)
                        pulses += 1
                        self._book(out[0])
                        self.state.sized, self.state.last_zoom_dir = False, 0
                        ready_at = clock.now() + cfg.frame_delay_s
                        zooming_s = ready_at - now + self.track.interval()
                        widened_by = zoom_before / self.state.zoom
                        continue
                if now - since - zooming_s >= cfg.lost_timeout_s:
                    reason = "target lost"
                    break
                clock.sleep(cfg.poll_s)
        finally:
            s.driver.stop()  # whatever happened above, the camera does not keep moving
        return {"reason": reason, "seconds": clock.now() - t0, "pulses": pulses, "steps": len(self.steps),
                "zoom": self.state.zoom, "end_stops": dict(self.state.at_stop),
                "pose": [self.state.pan, self.state.tilt] if self.state.pose_known else None}

    def nearest(self, offsets: list[tuple[float, float]], last: Observation | None = None) -> int | None:
        """Which of these boxes (centres, fractions from the middle of the picture as it is now) is
        nearest to where the target was last, however the camera moved since. ``last``: the box to
        go by as long as none was used."""
        st = self.state
        points = self.track.points
        if points:
            pan, tilt = points[-1][1:]
        elif last is not None:
            right, up = _offset_angles(last.offset, st, self.model)
            pan, tilt = st.pan + right, st.tilt + up
        else:
            return None

        def distance(i: int) -> float:
            right, up = _offset_angles(offsets[i], st, self.model)
            return math.hypot((st.pan + right - pan) * math.cos(math.radians(tilt)), st.tilt + up - tilt)

        return min(range(len(offsets)), key=distance, default=None)

    def _did_not_move(self, obs: Observation, closer: float) -> bool:
        """Is the target where it was last? As seen at ``closer`` times this zoom, within the calm zone."""
        if not self.track.points:
            return False
        st, (_, pan, tilt) = self.state, self.track.points[-1]
        right, up = _offset_angles(obs.offset, st, self.model)
        scale = self.model.px_per_deg(st.zoom or 1.0) * closer
        level = math.cos(math.radians(tilt))
        return (abs(st.pan + right - pan) * level * scale < self.cfg.calm_zone * self.model.width
                and abs(st.tilt + up - tilt) * scale < self.cfg.calm_zone * self.model.height)

    def _settles(self, mv: Move, obs: Observation) -> bool:
        """Zooming back after zooming the other way, all the way to the wanted size: that is enough. A
        box that shrinks and grows would else swing the zoom for ever."""
        st = self.state
        back, st.last_zoom_dir = st.last_zoom_dir == -mv.direction, mv.direction
        wanted = _wanted_zoom(obs, st, self.cfg)  # 0: it zooms out for another reason
        return back and wanted != 0.0 and abs(mv.predicted) >= 0.9 * abs(wanted)

    def _note_box(self, obs: Observation) -> None:
        """What the next look asks about this one."""
        st, (right, down) = self.state, obs.offset
        ways = {"pan": (right, obs.reach[0]), "tilt": (-down, obs.reach[1])}
        st.at_edge = {axis: 1 if off > 0 else -1 for axis, (off, reach) in ways.items() if reach >= 0.5 - EDGE}
        st.outside = {axis: 1 if off > 0 else -1 for axis, (off, _) in ways.items() if abs(off) > self.cfg.calm_zone}

    def _widen(self, zoom_from: float | None) -> list[Move]:
        """One zoom pulse back towards the zoom that following began with."""
        zoom = self.state.zoom
        if zoom is None or zoom_from is None or zoom < zoom_from * math.exp(WORTH_ZOOM_LN):
            return []
        return _zoom_move(-math.log(zoom / zoom_from), self.state, self.model, self.cfg)

    def _look_where(self, before: Any, pending: list[Move]) -> None:
        """Where the camera looks after the last pulses, for :meth:`nearest`: it is asked before the next
        box comes. This early a picture may still show the end of the move, so nothing is learned from
        it; :meth:`_measure` looks again with that box."""
        if self.pose_before is None or all(mv.axis == "zoom" for mv in pending):
            return
        r = self.s.aligner.align(before, self.s.read().image)
        if r.success and r.pixel_dx is not None and r.pixel_dy is not None and r.scale:
            self._correct_pose(r.pixel_dx, r.pixel_dy, pending)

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
        if self.pose_before is not None:
            measured = self._correct_pose(r.pixel_dx, r.pixel_dy, pending) if ok else {}
            for mv in pending:
                if mv.axis != "zoom":
                    self._learn_turn(mv, measured.get(mv.axis))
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
        known = st.last_dir.get(mv.axis) is not None
        reversal = known and st.last_dir[mv.axis] != mv.direction
        if mv.axis == "zoom":
            if st.zoom is not None:
                st.zoom = min(st.zoom_max, max(1.0, st.zoom * math.exp(mv.predicted)))
            return
        if st.last_dir.get(mv.axis) != mv.direction:
            st.stalls[mv.axis] = 0
            if st.at_stop.get(mv.axis) not in (None, mv.direction):
                st.at_stop.pop(mv.axis)  # driving away from the stop
        st.last_dir[mv.axis] = mv.direction
        self.reversed[mv.axis] = reversal if known else None
        angle = mv.direction * _turn_fit(st, self.model, mv.axis, mv.direction, st.zoom or 1.0,
                                         reversal=reversal).angle(mv.duration_ms)
        if mv.axis == "tilt":
            st.tilt += angle
        else:
            st.pan += angle

    def _correct_pose(self, dx: float, dy: float, pending: list[Move]) -> dict[str, float]:
        """The direction from the background's shift instead of the calculated angle, unless
        the shift is far beyond what the pulses can do (a false match). Returns the turns
        (deg, along the pulse) that were believed."""
        assert self.pose_before is not None
        st = self.state
        pan, tilt, zoom = self.pose_before
        d_pan, d_tilt = pixel_error_to_angles(dx, dy, self.model.focal_wide_px * zoom, self.model.width,
                                              self.model.height, st.tilt)
        believed: dict[str, float] = {}
        for mv in pending:
            if mv.axis == "zoom":
                continue
            moved = -(d_pan if mv.axis == "pan" else d_tilt)
            free = self.model.fit_for(mv.axis, mv.direction, zoom=zoom).angle(mv.duration_ms)
            if not -0.5 <= moved * mv.direction <= TURN_GAIN_LIMITS[1] * free + 0.5:
                continue
            believed[mv.axis] = moved * mv.direction
            if mv.axis == "pan":
                st.pan = pan + moved
            else:
                st.tilt = tilt + moved
        return believed

    def _learn_turn(self, mv: Move, turned: float | None) -> None:
        """How far this camera turns per pulse at this zoom, from what the picture showed."""
        assert self.pose_before is not None
        st, zoom = self.state, self.pose_before[2]
        if turned is None:
            # one step in the dark is as planned, the way back from it is not; one more the same way
            # fell short
            share = st.blind.get(mv.axis, 1.0) * (BLIND_SHARE if self.reversed.get(mv.axis) else 1.0 / BLIND_SHARE)
            st.blind[mv.axis] = min(1.0, max(BLIND_SHARE**2, share))
            return
        st.blind.pop(mv.axis, None)
        slack = self.model.backlash_deg(f"{mv.axis}{'+' if mv.direction > 0 else '-'}")
        took_up = self.reversed.get(mv.axis)
        free = self.model.fit_for(mv.axis, mv.direction, zoom=zoom).angle(mv.duration_ms)
        if turned < TURN_LEARN_MIN_DEG or free < TURN_LEARN_MIN_DEG or st.stalls[mv.axis]:
            return
        # Not known whether the first pulse took the slack up: as if it did. Too fast is the better
        # guess, a move that falls short goes on and one that goes too far has to turn back. But the
        # slack alone does not make a camera fast.
        ratio = (turned + (0.0 if took_up is False else slack)) / free
        if took_up is None and turned < free:
            ratio = min(1.0, ratio)
        st.learn(mv.axis, zoom, ratio)


__all__ = ["FollowConfig", "FollowState", "Follower", "Move", "Observation", "TargetSlot", "TargetTrack",
           "observe_response", "plan_step"]
