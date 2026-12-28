"""Camera-independent PTZ driver protocol.

Calibration, mapping, localization and goto only talk to this protocol. A new
camera (SDK, CGI, position feedback, ...) is added by writing one class that
implements it; nothing else changes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

# Absolute ceiling for any single pulse, whatever the configuration says.
HARD_MAX_PULSE_MS = 2000
MIN_PULSE_MS = 20


class UnsupportedOperation(RuntimeError):
    """The driver does not implement an optional operation."""


@dataclass(frozen=True)
class Capabilities:
    variable_speed: bool
    position_feedback: bool
    absolute_move: bool
    zoom: bool
    # driver-level ceiling (may be lower than HARD_MAX_PULSE_MS)
    max_pulse_ms: int = HARD_MAX_PULSE_MS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PulseRecord:
    """What was commanded and when (monotonic clock of the driver)."""

    pan: float
    tilt: float
    zoom: float
    duration_ms: int
    speed: float | None
    t_move_sent: float
    t_move_ack: float
    t_stop_sent: float
    t_stop_ack: float
    ok: bool = True
    error: str | None = None
    stop_attempts: int = 1

    @property
    def effective_window_s(self) -> float:
        """Midpoint of the stop exchange minus midpoint of the move exchange.

        With symmetric network delay this is the time the motor was commanded
        on, independent of frame latency.
        """
        return ((self.t_stop_sent + self.t_stop_ack) - (self.t_move_sent + self.t_move_ack)) / 2

    @property
    def overhead_s(self) -> float:
        return self.effective_window_s - self.duration_ms / 1000.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["effective_window_s"] = self.effective_window_s
        return d


@dataclass(frozen=True)
class FocusInfo:
    """How a camera's focus can be moved. ``steps``: only by short moves; a position is
    then a number of steps from the end the negative direction leads to."""

    kind: str  # "absolute" | "steps"
    low: float = 0.0  # range of positions ("absolute" only)
    high: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class FocusDriver(Protocol):
    """Optional: a driver that can also move the focus. Drivers without these methods
    work as before; nothing calls them unless a place has a focus of its own."""

    def focus_info(self) -> FocusInfo | None:
        """None: this camera offers no focus control."""
        ...

    def focus_step(self, steps: float) -> None:
        """Move the focus by up to ``FOCUS_MAX_STEPS`` steps (the sign is the direction),
        then stop it (always, even on error)."""
        ...

    def focus_to(self, position: float) -> bool:
        """Absolute move, or UnsupportedOperation. True: the lens is there and stands still.
        False: the command was sent, and the camera does not tell when the lens arrives."""
        ...

    def set_autofocus(self, on: bool) -> bool:
        """False: the camera did not confirm the change. UnsupportedOperation: this camera has
        no focus control (not: it did not answer), so nothing is owed to it either."""
        ...


FOCUS_MAX_STEPS = 2.5


@runtime_checkable
class PtzDriver(Protocol):
    name: str

    @property
    def capabilities(self) -> Capabilities: ...

    def pulse(
        self,
        pan: float = 0.0,
        tilt: float = 0.0,
        zoom: float = 0.0,
        duration_ms: int = 200,
        speed: float | None = None,
    ) -> PulseRecord:
        """Move for ``duration_ms`` then stop (always, even on error).

        ``pan``/``tilt``/``zoom`` are directions in [-1, 1]; for drivers without
        variable speed only the sign matters. pan>0 = right, tilt>0 = up,
        zoom>0 = tele (in).
        """
        ...

    def stop(self) -> None: ...

    def get_position(self) -> tuple[float, float, float]:
        """(pan_deg, tilt_deg, zoom) from the device, or UnsupportedOperation."""
        ...

    def goto_position(self, pan: float, tilt: float, zoom: float | None = None) -> None:
        """Absolute move (blocking), or UnsupportedOperation."""
        ...

    def close(self) -> None: ...


def validate_pulse(
    pan: float, tilt: float, zoom: float, duration_ms: int, max_pulse_ms: int
) -> tuple[float, float, float, int]:
    """Clamp directions and refuse durations outside the safety envelope."""
    for name, value in (("pan", pan), ("tilt", tilt), ("zoom", zoom)):
        if not -1.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} direction must be in [-1, 1], got {value}")
    cap = min(int(max_pulse_ms), HARD_MAX_PULSE_MS)
    duration_ms = int(round(duration_ms))
    if not MIN_PULSE_MS <= duration_ms <= cap:
        raise ValueError(f"duration_ms must be in [{MIN_PULSE_MS}, {cap}], got {duration_ms}")
    if pan == 0 and tilt == 0 and zoom == 0:
        raise ValueError("pulse without any axis")
    return float(pan), float(tilt), float(zoom), duration_ms
