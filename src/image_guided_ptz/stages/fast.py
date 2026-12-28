"""Fast drive: from a pose the caller knows to a pose of the map.

The careful drive (:mod:`image_guided_ptz.stages.goto`) stops, waits and matches after
every pulse. This one plans the whole way first and sends its pulses back to back:
every pulse keeps the driver's length limit and ends with its own confirmed stop, only
the waiting in between is gone. The picture is located once at the end, near the
expected pose, and at most ``max_corrections`` short moves follow.

It never searches the whole map and never raises the pulse limit. Whatever it cannot
confirm ends with ``ok`` false, and the caller uses the careful drive.

Measured on a real pulse-only camera: 0.03 s between two pulses of a chain, a still
picture 0.4-0.7 s after the stop, moves 5-15 % shorter than the motion model says (the
gain below learns that), and no motion at all for a pan and tilt command in one.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from image_guided_ptz import geometry as geo
from image_guided_ptz import limits
from image_guided_ptz.drivers.base import MIN_PULSE_MS
from image_guided_ptz.mapping import KeyframeMap, LocalizationResult
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Session
from image_guided_ptz.settle import NotSettled
from image_guided_ptz.stages.goto import near_localization

GAIN_FILE = "drive_gain.json"
GAIN_LIMITS = (0.7, 1.3)  # outside: a wrong match or an end stop, nothing to learn from
GAIN_LEARN_FROM_DEG = 5.0  # shorter moves scatter by the pulse jitter
GAIN_WEIGHT = 0.5  # of a new observation, once there is an old one


@dataclass
class FastConfig:
    tolerance_deg: float = 2.0  # the drive is ok within this distance of the target
    good_enough_deg: float = 2.0  # no correction within this distance; each one costs 2 to 3 s
    # an axis closer than this is not corrected: small steps are less exact than that (a
    # real camera tilted 3.4 degrees when 1.0 was asked and left the tolerance)
    aim_deg: float = 1.0
    max_corrections: int = 2
    settle_s: float = 0.4  # minimum wait after a stop; the still check follows
    # a drive that runs further than planned must still end inside the map: near its
    # border the plan is shortened by this share
    overrun_share: float = 0.10


@dataclass(frozen=True)
class Step:
    axis: str
    direction: int
    duration_ms: int
    degrees: float  # expected, positive


def _key(axis: str, direction: int) -> str:
    return f"{axis}{'+' if direction > 0 else '-'}"


@dataclass
class DriveGain:
    """What the camera taught beyond its motion model: observed / predicted angle per axis
    and direction, from finished moves."""

    path: Path | None = None
    values: dict[str, float] = field(default_factory=dict)
    # the way each axis turned last, across drives: a reversal first takes up the gear slack
    directions: dict[str, int] = field(default_factory=dict)
    # axes whose last move surely took up all of the slack. After small corrections, a careful
    # drive or somebody else's move part of it may be open, and the next move takes it up
    engaged: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, path: Path) -> DriveGain:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            low, high = GAIN_LIMITS
            values = {str(k): min(high, max(low, float(v))) for k, v in data.items()}
        except (OSError, ValueError, AttributeError, TypeError):
            values = {}
        return cls(path, values)

    def get(self, axis: str, direction: int) -> float:
        return self.values.get(_key(axis, direction), 1.0)

    def learn(self, axis: str, direction: int, ratio: float) -> None:
        if not (limits.over("fast.gain", ratio, GAIN_LIMITS[0]) and limits.under("fast.gain", ratio, GAIN_LIMITS[1])):
            return
        key = _key(axis, direction)
        old = self.values.get(key)
        self.values[key] = ratio if old is None else old + GAIN_WEIGHT * (ratio - old)
        if self.path is not None:
            try:
                self.path.write_text(json.dumps(self.values, indent=2) + "\n", encoding="utf-8")
            except OSError:
                pass  # learned again next time


class DriveProgress:
    """Where the camera should be right now, calculated from the running pulse."""

    def __init__(self, start: tuple[float, float], target: tuple[float, float], now: Callable[[], float],
                 model: MotionModel | None = None, directions: dict[str, int] | None = None) -> None:
        self.target = target
        self._model = model  # for begin_pulse
        # the way each axis turned last, kept up to date by begin_pulse
        self._directions = {} if directions is None else directions
        self.running = True
        self._now = now
        self._base = start
        self._running: tuple[Step, float] | None = None

    def begin(self, step: Step) -> None:
        self._running = (step, self._now())

    def begin_pulse(self, pan: float, tilt: float, duration_ms: float) -> None:
        """A pulse of a careful drive: its angle comes from the motion model. After a change of
        direction the gear slack comes first, and the camera turns by that much less."""
        assert self._model is not None
        axis, value = ("pan", pan) if pan else ("tilt", tilt)
        direction = 1 if value > 0 else -1
        last = self._directions.get(axis)
        angle = self._model.fit_for(axis, direction, reversal=last is not None and last != direction).angle(duration_ms)
        self._directions[axis] = direction
        self.begin(Step(axis, direction, int(duration_ms), angle))

    def finish(self, ran_s: float | None = None) -> None:
        """The pulse ended; ``ran_s`` is shorter than planned after a stop request."""
        if self._running is not None:
            step = self._running[0]
            self._base = self._add(step, 1.0 if ran_s is None else min(1.0, ran_s / (step.duration_ms / 1000.0)))
            self._running = None

    def correct(self, pose: tuple[float, float]) -> None:
        self._running, self._base = None, pose

    def end(self) -> None:
        """The drive is over, or was cut short in the middle of a pulse."""
        self._base, self._running, self.running = self.pose(), None, False

    def pose(self) -> tuple[float, float]:
        running = self._running
        if running is None:
            return self._base
        step, since = running
        return self._add(step, min(1.0, max(0.0, (self._now() - since) / (step.duration_ms / 1000.0))))

    def _add(self, step: Step, share: float) -> tuple[float, float]:
        moved = step.direction * step.degrees * share
        pan, tilt = self._base
        return (pan + moved, tilt) if step.axis == "pan" else (pan, tilt + moved)


def map_range(m: KeyframeMap) -> tuple[tuple[float, float], tuple[float, float]]:
    """Pan and tilt the camera has been at while the map was made."""
    pans, tilts = [k.pan for k in m.keyframes], [k.tilt for k in m.keyframes]
    return (min(pans), max(pans)), (min(tilts), max(tilts))


def _split(total_ms: float, max_ms: int, min_ms: int) -> list[int]:
    n = max(1, math.ceil(total_ms / max_ms - 1e-9))
    if n == 1:
        return [int(round(min(max_ms, total_ms)))]
    full, rest = [max_ms] * (n - 1), total_ms - (n - 1) * max_ms
    if rest < min_ms:  # too short a tail would not move: share it with the pulse before
        shared = (max_ms + rest) / 2
        return [int(v) for v in [*full[:-1], shared, shared]]
    return [int(v) for v in [*full, rest]]


def plan_axis(model: MotionModel, gain: DriveGain, axis: str, delta_deg: float, *, last: int | None,
              max_pulse_ms: int) -> list[Step]:
    """Pulses for one axis at the widest zoom; empty if the camera cannot move so little."""
    if abs(delta_deg) < 1e-6:
        return []
    direction = 1 if delta_deg > 0 else -1
    factor = gain.get(axis, direction)
    first = model.fit_for(axis, direction, reversal=last is not None and last != direction)
    same = model.fit_for(axis, direction)
    wanted = abs(delta_deg) / factor
    min_ms = max(MIN_PULSE_MS, first.min_effective_ms)
    single = first.duration_ms(wanted)
    if single < min_ms:
        if wanted < 0.6 * first.angle(min_ms):
            return []
        single = min_ms
    # Start delay, coast and gear slack count once for the whole chain: the camera is
    # still turning when the next pulse of the chain begins.
    follow_on_ms = same.overhead_s * 1000.0
    n = max(1, math.ceil((single + follow_on_ms) / (max_pulse_ms + follow_on_ms) - 1e-9))
    durations = _split(single - (n - 1) * follow_on_ms, max_pulse_ms, max(MIN_PULSE_MS, same.min_effective_ms))
    steps = [Step(axis, direction, durations[0], first.angle(durations[0]) * factor)]
    for ms in durations[1:]:
        steps.append(Step(axis, direction, ms, same.speed_dps * (ms / 1000.0 + same.overhead_s) * factor))
    return steps


def _bounded(start: float, end: float, span: tuple[float, float], share: float) -> float:
    """The end of a move that stays inside ``span`` even when it runs ``share`` too far."""
    low, high = span
    delta = end - start
    room = (high - start) if delta > 0 else (start - low)
    return start + math.copysign(min(abs(delta), max(0.0, room) / (1.0 + share)), delta)


def fast_move(s: Session, m: KeyframeMap, model: MotionModel, target: tuple[float, float], *,
              start: tuple[float, float], gain: DriveGain | None = None, cfg: FastConfig | None = None,
              on_progress: Callable[[DriveProgress], None] | None = None,
              on_look: Callable[[LocalizationResult, tuple[float, float], float], None] | None = None,
              start_by_map: bool = True) -> dict[str, Any]:
    """Drive from ``start`` (known, widest zoom) to ``target``. The result holds ``ok``,
    ``pose`` (located at the end, or None), ``error_deg``, ``corrections``, ``clamped``
    (the target lies beyond where the camera has been; the drive goes to the border) and,
    when not ok, ``reason``: "not located", "not settled" or "off target". The drive factors
    are only corrected between two positions of the setup map (``start_by_map``: the start
    is one), never by a learned view, which may be taken back later."""
    cfg = cfg or FastConfig()
    gain = gain or DriveGain()
    pans, tilts = map_range(m)
    aim = (min(max(target[0], pans[0]), pans[1]), min(max(target[1], tilts[0]), tilts[1]))
    out: dict[str, Any] = {"ok": False, "target": list(target), "start": list(start), "pose": None,
                           "clamped": geo.angular_distance(aim, target) > 1e-6, "corrections": 0, "moves": []}
    t0 = s.clock.now()
    progress = DriveProgress(start, aim, s.clock.now)
    if on_progress is not None:
        on_progress(progress)
    pose = start
    max_pulse = s.driver.capabilities.max_pulse_ms
    for attempt in range(cfg.max_corrections + 1):
        # pan first: both ends of the way are then inside the map, so is the corner
        steps: list[Step] = []
        for axis, i, span in (("pan", 0, pans), ("tilt", 1, tilts)):
            if attempt and abs(aim[i] - pose[i]) <= cfg.aim_deg:
                continue
            end = _bounded(pose[i], aim[i], span, cfg.overrun_share)
            steps += plan_axis(model, gain, axis, end - pose[i], last=gain.directions.get(axis), max_pulse_ms=max_pulse)
        if attempt == 0:
            s.log("fast_plan", start=list(start), aim=list(aim), steps=[vars(x) for x in steps])
        elif not steps:
            break  # close enough on both axes, or closer than the smallest step
        else:
            out["corrections"] = attempt
        expected = pose
        moving = {x.axis: x.direction for x in steps}
        reversed_ = {a for a, d in moving.items() if gain.directions.get(a, d) != d}
        engaged = gain.engaged & set(moving)
        gain.engaged -= engaged
        for step in steps:
            progress.begin(step)
            gain.directions[step.axis] = step.direction
            rec = s.pulse(duration_ms=step.duration_ms, note=f"fast:{step.axis}", **{step.axis: step.direction})
            progress.finish(rec.effective_window_s)
            moved = step.direction * step.degrees
            expected = (expected[0] + moved, expected[1]) if step.axis == "pan" else (expected[0], expected[1] + moved)
        gain.engaged |= {a for a, d in moving.items()
                         if sum(x.degrees for x in steps if x.axis == a) >= max(model.backlash_deg(_key(a, d)), 0.01)}
        try:
            s.settled_frame(cfg.settle_s)
        except NotSettled:
            out["reason"] = "not settled"
            break
        distance = geo.angular_distance(pose, expected)
        trust = 5.0 + 0.25 * distance
        loc = near_localization(s, m, expected, where="fast:end", trust_within_deg=trust)
        if on_look is not None:
            on_look(loc, expected, trust)
        if not loc.success:
            out["reason"], out["pose"] = "not located", None
            break
        found = (float(loc.pan), float(loc.tilt))
        if start_by_map and loc.view is None:
            _learn(gain, model, steps, pose, found, reversed_=reversed_, engaged=engaged)
        start_by_map = loc.view is None
        out["moves"].append({"expected": list(expected), "found": list(found), "inliers": loc.inliers})
        pose = found
        progress.correct(found)
        out["pose"], out["zoom"] = list(found), loc.zoom
        out["error_deg"] = geo.angular_distance(found, aim)
        if limits.under("fast.good_enough", out["error_deg"], min(cfg.good_enough_deg, cfg.tolerance_deg)):
            break
    if out["pose"] is not None:
        out["ok"] = limits.under("fast.arrived", out["error_deg"], cfg.tolerance_deg)
        if not out["ok"]:
            out["reason"] = "off target"
    out["seconds"] = s.clock.now() - t0
    s.log("fast_result", **out)
    return out


def _learn(gain: DriveGain, model: MotionModel, steps: list[Step], before: tuple[float, float],
           after: tuple[float, float], *, reversed_: set[str], engaged: set[str]) -> None:
    """``reversed_``: axes planned with the gear slack first; ``engaged``: axes whose gears
    were surely engaged before the move."""
    for i, axis in enumerate(("pan", "tilt")):
        own = [x for x in steps if x.axis == axis]
        planned = sum(x.degrees for x in own)
        if planned < GAIN_LEARN_FROM_DEG:
            continue
        direction = own[0].direction
        observed = direction * (after[i] - before[i])
        used = gain.get(axis, direction)
        slack = model.backlash_deg(_key(axis, direction))
        # what the motor turned by the model: the slack of a reversal is in it, not in the plan
        turned = planned / used + (slack if axis in reversed_ else 0.0)
        # The slack that went into this move lies between these two. What it explains says
        # nothing about the speed; only the rest does (a camera 30 % slower than its model).
        if axis in engaged:
            low = high = slack if axis in reversed_ else 0.0
        elif slack > 0.0:
            low, high = 0.0, slack
        else:
            continue  # never measured: no telling how much it explains
        slowest, fastest = (observed + low) / turned, (observed + high) / turned
        if not slowest <= used <= fastest:
            gain.learn(axis, direction, fastest if fastest < used else slowest)


__all__ = ["DriveGain", "DriveProgress", "FastConfig", "fast_move", "map_range", "plan_axis"]
