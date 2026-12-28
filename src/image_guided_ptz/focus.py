"""A focus of its own for a place.

Zoomed onto a near object (a sign, a post), an autofocus often goes for the
scenery behind it. So a place can have a focus rectangle: the focus is moved once
through its range, the position where that rectangle is sharpest is stored, and every
visit sets it. The autofocus is back on before the camera drives anywhere else.

Two kinds of cameras: with absolute focus positions, or with short focus moves only. A
position is then a number of steps from the end the negative direction leads to, always
approached from that end: open loop, but the same way each time.

Pure lens control and arithmetic; :class:`image_guided_ptz.stages.places.PlaceRunner`
decides when it is used.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz import limits
from image_guided_ptz.drivers.base import FOCUS_MAX_STEPS, FocusDriver, FocusInfo, UnsupportedOperation
from image_guided_ptz.safety import describe_exception, sanitize

logger = logging.getLogger(__name__)

SWEEP_POSITIONS = 25  # looks over the range of a camera with absolute positions
SWEEP_STEPS = 40  # steps from end to end at most (steps only); ends earlier at the far end
END_MARGIN_STEPS = 5  # pushed further than counted to be sure of the end
STILL_PICTURE = 0.03  # sharpness of the whole picture changes less than this: the far end
STILL_LOOKS = 5
SETTLE_S = 0.8  # from the end of a focus move to a picture that shows it
SLOW_TRAVEL_S = 15.0  # end to end, for a camera that does not say when its lens arrived
FINE_STEPS = 0.25  # of a step: what F+ and F- move
APPROACH_STEPS = 2.0  # F-: this much further back, then forward again (play in the lens gear)
MIN_PEAK = 1.3  # the best sharpness must be this many times the median of the sweep
AUTOFOCUS_BACK_S = 1.5  # the autofocus needs a moment before the next picture is used

# while the camera stays at a place
GUARD_EVERY_S = 5.0
GUARD_LOW = 0.6  # "clearly less sharp": below this part of what the visit started with
GUARD_LOW_FOR_S = 20.0  # something passing or a gust in the rectangle is gone by then
GUARD_PAUSE_S = 15 * 60.0  # per place
GUARD_HELPED = 1.2  # refocusing counts as needed only if it made the rectangle sharper
# over the visits of a day
GIVE_UP_AFTER_VISITS = 6
GIVE_UP_SHARE = 0.5
HISTORY_S = 24 * 3600.0
STATE_FILE = "focus_state.json"
HOLD_FILE = "autofocus_off.json"  # exists while the autofocus is off
UNCONFIRMED_FILE = "autofocus_unconfirmed.json"  # how often in a row the camera took "on" without confirming it
UNCONFIRMED_MAX = 3  # then this camera is one that never confirms it


class FocusError(RuntimeError):
    """The focus of a place could not be measured or set."""


def valid_rect(rect: Any) -> tuple[float, float, float, float]:
    """Fractions (x0, y0, x1, y1) of the picture, in order and inside it."""
    x0, y0, x1, y1 = (float(v) for v in rect)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x0 < 0 or y0 < 0 or x1 > 1 or y1 > 1:
        raise ValueError("a focus rectangle is given in fractions 0..1 of the picture")
    if x1 - x0 < 0.02 or y1 - y0 < 0.02:
        raise ValueError("the focus rectangle is too small")
    return x0, y0, x1, y1


def sharpness(image: np.ndarray, rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)) -> float:
    """Edge strength inside ``rect``, independent of the brightness (x1000)."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = rect
    part = image[int(y0 * h):max(int(y0 * h) + 8, math.ceil(y1 * h)), int(x0 * w):max(int(x0 * w) + 8, math.ceil(x1 * w))]
    gray = (cv2.cvtColor(part, cv2.COLOR_BGR2GRAY) if part.ndim == 3 else part).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)  # sensor noise is no edge
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return float(np.mean(gx * gx + gy * gy) / (float(np.mean(gray)) + 1.0) ** 2 * 1000.0)


def peaking(image: np.ndarray) -> np.ndarray:
    """The picture in grey with its sharpest edges coloured."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detail = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 0.8), cv2.CV_32F))
    out = cv2.cvtColor((gray * 0.75).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    # the noise floor of the picture itself, so that a blurred picture stays uncoloured
    out[detail > max(14.0, 6.0 * float(np.median(detail)))] = (200, 40, 255)
    return out


def _peak(values: list[float]) -> float:
    """Index of the maximum, between two looks if its neighbours say so."""
    i = int(np.argmax(values))
    if 0 < i < len(values) - 1:
        a, b, c = values[i - 1], values[i], values[i + 1]
        bend = a - 2 * b + c
        if bend < 0:
            return i + 0.5 * (a - c) / bend
    return float(i)


@dataclass
class PlaceFocus:
    """What is stored with a place."""

    rect: tuple[float, float, float, float]
    position: float
    sharpness: float
    kind: str
    steps: float = 0.0  # steps from end to end ("steps" only)

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "rect": list(self.rect)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlaceFocus:
        return cls(valid_rect(d["rect"]), float(d["position"]), float(d["sharpness"]), str(d["kind"]),
                   float(d.get("steps") or 0.0))


class Lens:
    """Moves the focus of one camera and measures. ``check()`` runs before every move and
    may raise (a stop by the user)."""

    def __init__(self, rig: Any, check: Callable[[], None] = lambda: None) -> None:
        if not isinstance(rig.driver, FocusDriver):
            raise FocusError("this camera driver offers no focus control")
        info = rig.driver.focus_info()
        if info is None:
            raise FocusError("this camera offers no focus control")
        self.driver, self.frames, self.clock, self.check = rig.driver, rig.frames, rig.clock, check
        self.info: FocusInfo = info
        self._at: float | None = None  # last position asked for; None: the autofocus chose it

    def look(self, rect: tuple[float, float, float, float]) -> tuple[float, np.ndarray]:
        self.clock.sleep(SETTLE_S)
        image = self.frames.read().image
        return sharpness(image, rect), image

    def _to(self, position: float) -> None:
        """Absolute move, and wait until the lens is there. A camera that does not say so
        gets the time a slow lens needs for the distance."""
        self.check()
        began, before, self._at = self.clock.now(), self._at, None
        if not self.driver.focus_to(position):
            span = max(self.info.high - self.info.low, 1e-9)
            share = 1.0 if before is None else min(1.0, abs(position - before) / span)
            while (left := began + share * SLOW_TRAVEL_S - self.clock.now()) > 0:
                self.clock.sleep(min(0.5, left))
                self.check()
        self._at = position

    def _step(self, steps: float) -> None:
        left = abs(steps)
        while left > 1e-3:
            self.check()
            part = min(left, FOCUS_MAX_STEPS)
            self.driver.focus_step(math.copysign(part, steps))
            left -= part

    def to_end(self, steps: float) -> None:
        self._step(-(steps + END_MARGIN_STEPS))

    def go(self, focus: PlaceFocus) -> None:
        if self.info.kind != focus.kind:
            raise FocusError("the stored focus was measured with another kind of focus control")
        if focus.kind == "absolute":
            self._to(focus.position)
            return
        self.to_end(focus.steps)
        for _ in range(int(focus.position)):  # as in the sweep: one move per step
            self._step(1.0)
        self._step(focus.position - int(focus.position))

    def nudge(self, focus: PlaceFocus, direction: int) -> PlaceFocus:
        """F+ / F-: one small move from where the focus stands."""
        d = 1 if direction > 0 else -1
        if focus.kind == "absolute":
            self._at = focus.position
            fine = d * (self.info.high - self.info.low) / (SWEEP_POSITIONS - 1) * FINE_STEPS
            position = max(self.info.low, min(self.info.high, focus.position + fine))
            self._to(position)
        else:
            position = max(0.0, focus.position + d * FINE_STEPS)
            if d < 0:
                self._step(-(FINE_STEPS + APPROACH_STEPS))
                self._step(APPROACH_STEPS)
            else:
                self._step(FINE_STEPS)
        value, _ = self.look(focus.rect)
        return PlaceFocus(focus.rect, position, value, focus.kind, focus.steps)

    def sweep(self, rect: tuple[float, float, float, float]) -> tuple[PlaceFocus, dict[str, Any]]:
        """Once through the range; ends at the sharpest position. Also returns the curve."""
        kind = self.info.kind
        values: list[float] = []
        whole: list[float] = []

        def measure() -> None:
            value, image = self.look(rect)
            values.append(value)
            whole.append(sharpness(image))

        if kind == "absolute":
            grid = np.linspace(self.info.low, self.info.high, SWEEP_POSITIONS)
            for position in grid:
                self._to(float(position))
                measure()
            steps = 0.0
        else:
            self.to_end(SWEEP_STEPS)
            measure()
            while len(values) <= SWEEP_STEPS:
                self._step(1.0)
                measure()
                last = whole[-STILL_LOOKS:]
                if len(whole) > 2 * STILL_LOOKS and max(last) - min(last) < STILL_PICTURE * max(last) \
                        and max(values[-STILL_LOOKS:]) < max(values):
                    break
            steps = float(len(values) - 1)
        curve = {"values": [round(v, 3) for v in values]}
        if limits.under("focus.peak", max(values), MIN_PEAK * float(np.median(values)), strict=True):
            raise FocusError("nothing in the focus rectangle gets clearly sharper at any position; "
                             "draw it on an edge or a texture of the object")
        at = _peak(values)
        focus = None
        for candidate in (at, float(np.argmax(values))):
            position = float(np.interp(candidate, range(SWEEP_POSITIONS), grid)) if kind == "absolute" else candidate
            trial = PlaceFocus(rect, position, 0.0, kind, steps)
            self.go(trial)
            trial.sharpness, _ = self.look(rect)
            if focus is None or trial.sharpness > focus.sharpness:
                focus = trial
            if trial.sharpness >= 0.9 * max(values):
                break
        assert focus is not None
        if limits.under("focus.found_again", focus.sharpness, GUARD_LOW * max(values), strict=True):
            raise FocusError("the sharpest position was not found again; the focus of this camera does not repeat")
        return focus, curve


class FocusHold:
    """The autofocus is off, or was not confirmed to be back. Kept in a file, written before
    the autofocus is switched off and removed when the camera confirmed it is on again: a
    program that was killed leaves the camera with a fixed focus, and the next one finds
    the file.

    Some cameras switch the autofocus on and never report it. After ``UNCONFIRMED_MAX``
    commands in a row that were accepted without an error the command itself is believed,
    until the camera confirms one again; ``on_give_up`` is called once. Lost requests do
    not count. The number is kept across places and programs."""

    def __init__(self, data_dir: Path, on_give_up: Callable[[dict[str, Any]], None] = lambda _: None) -> None:
        self.path = Path(data_dir) / HOLD_FILE
        self.unconfirmed = Path(data_dir) / UNCONFIRMED_FILE
        self.on_give_up = on_give_up

    @property
    def active(self) -> bool:
        return self.path.exists()

    def begin(self, slug: str) -> None:
        from image_guided_ptz.places import _atomic_write

        _atomic_write(self.path, json.dumps({"place": slug}) + "\n")

    def give_back(self, rig: Any) -> bool:
        """Switch the autofocus on; False (and still active) if it stays owed."""
        try:
            if not isinstance(rig.driver, FocusDriver):
                raise UnsupportedOperation("this camera driver offers no focus control")
            confirmed = bool(rig.driver.set_autofocus(True))
            rig.clock.sleep(AUTOFOCUS_BACK_S)
            if confirmed:
                self.path.unlink(missing_ok=True)
                self.unconfirmed.unlink(missing_ok=True)
                return True
            if self._count_unconfirmed():
                return True
            why = "the camera did not confirm it"
        except UnsupportedOperation as exc:  # another camera's folder, or a changed driver: nobody can pay this
            logger.warning("autofocus no longer owed: %s", describe_exception(exc))
            self.path.unlink(missing_ok=True)
            return True
        except Exception as exc:  # noqa: BLE001 - a blurred picture is noticed by the drive itself
            why = describe_exception(exc)
        logger.warning("autofocus not switched back on, tried again before the next drive: %s", why)
        return False

    def _count_unconfirmed(self) -> bool:
        """One more command without an answer; True: enough, the autofocus counts as on."""
        from image_guided_ptz.places import _atomic_write

        try:
            n = int(json.loads(self.unconfirmed.read_text())["commands"])
        except (OSError, ValueError, KeyError, TypeError):
            n = 0
        n += 1
        if n <= UNCONFIRMED_MAX:
            _atomic_write(self.unconfirmed, json.dumps({"commands": n}) + "\n")
        if n < UNCONFIRMED_MAX:
            return False
        self.path.unlink(missing_ok=True)
        if n == UNCONFIRMED_MAX:
            logger.warning("the camera accepted 'autofocus on' %d times and never confirmed it; taken as on from now on", n)
            self.on_give_up({"event": "autofocus_unconfirmed", "commands": n})
        return True


class FocusHistory:
    """How often refocusing was needed at each place over the last day; stops the focus
    control of a place where it is needed again and again."""

    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / STATE_FILE

    def _load(self) -> dict[str, Any]:
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        state.setdefault("visits", {})
        state.setdefault("stopped", {})
        return state

    def _save(self, state: dict[str, Any]) -> None:
        from image_guided_ptz.places import _atomic_write

        _atomic_write(self.path, json.dumps(sanitize(state), indent=2) + "\n")

    def stopped(self, slug: str) -> str | None:
        return self._load()["stopped"].get(slug)

    def last_refocus(self, slug: str) -> float | None:
        times = [v["t"] for v in self._load()["visits"].get(slug, []) if v.get("moved")]
        return max(times) if times else None

    def add(self, slug: str, wall: float, *, needed: bool, moved: bool) -> str | None:
        """One visit is over; returns the note if focus control ends for this place."""
        state = self._load()
        visits = [v for v in state["visits"].get(slug, []) if 0 <= wall - v["t"] < HISTORY_S]
        visits.append({"t": wall, "needed": needed, "moved": moved})
        state["visits"][slug] = visits
        n = sum(1 for v in visits if v["needed"])
        if len(visits) >= GIVE_UP_AFTER_VISITS and limits.over("focus.give_up", n, GIVE_UP_SHARE * len(visits), strict=True):
            state["stopped"][slug] = (f"the camera changed the focus itself in {n} of {len(visits)} visits within a day; "
                                      "the stored focus is no longer used here")
        self._save(state)
        return state["stopped"].get(slug)

    def forget(self, slug: str) -> None:
        state = self._load()
        changed = [state[k].pop(slug, None) for k in ("visits", "stopped")]
        if any(c is not None for c in changed):
            self._save(state)


class FocusGuard:
    """While the camera stays at a place: looks at the rectangle now and then (no lens
    movement), and sets the stored focus again if it stays clearly less sharp."""

    def __init__(self, lens: Lens, focus: PlaceFocus, start: float, wall: Callable[[], float],
                 last_refocus: float | None) -> None:
        self.lens, self.focus, self.wall = lens, focus, wall
        self.reference = start
        self.last_refocus = last_refocus
        self.next_look = lens.clock.now() + GUARD_EVERY_S
        self.low_since: float | None = None
        self.needed = self.moved = False
        self.lowest = start

    def tick(self) -> None:
        now = self.lens.clock.now()
        if now < self.next_look:
            return
        self.next_look = now + GUARD_EVERY_S
        value = sharpness(self.lens.frames.read().image, self.focus.rect)
        self.lowest = min(self.lowest, value)
        if limits.over("focus.still_sharp", value, GUARD_LOW * self.reference):
            self.low_since = None
            return
        if self.low_since is None:
            self.low_since = now
        if now - self.low_since < GUARD_LOW_FOR_S:
            return
        if self.last_refocus is not None and self.wall() - self.last_refocus < GUARD_PAUSE_S:
            return
        self.last_refocus = self.wall()
        self.moved = True
        self.lens.driver.set_autofocus(False)
        self.lens.go(self.focus)
        after, _ = self.lens.look(self.focus.rect)
        if limits.over("focus.helped", after, GUARD_HELPED * value):
            self.needed = True
        else:
            self.reference = after  # fog, rain, something in front of it: not the focus
        self.low_since = None


__all__ = ["FocusError", "FocusGuard", "FocusHistory", "FocusHold", "Lens", "PlaceFocus", "peaking", "sharpness", "valid_rect"]
