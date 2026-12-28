"""ONVIF ContinuousMove driver (built for the SV3C, works for similar cameras).

Only ContinuousMove + Stop are ever sent to move the camera; the focus is touched
only for places with a focus of their own. Every pulse is bounded and the Stop
is issued in ``finally`` (with retries), whatever happens in between.
"""

from __future__ import annotations

import logging
from typing import Any

from image_guided_ptz.clock import Clock, RealClock
from image_guided_ptz.config import CameraSettings
from image_guided_ptz.drivers.base import (
    FOCUS_MAX_STEPS,
    Capabilities,
    FocusInfo,
    PulseRecord,
    UnsupportedOperation,
    validate_pulse,
)
from image_guided_ptz.drivers.onvif_client import PtzClient, soap_fault_codes
from image_guided_ptz.drivers.onvif_focus import FocusClient
from image_guided_ptz.safety import describe_exception

logger = logging.getLogger(__name__)

# Prior findings for the SV3C (verified/overridden by bring-up + calibration).
SV3C_CAPABILITIES = Capabilities(
    variable_speed=False, position_feedback=False, absolute_move=False, zoom=True
)


FOCUS_STEP_S = 0.2  # one focus step of a camera that knows only continuous focus moves
FOCUS_MIN_MOVE_S = 0.04
FOCUS_STEPS_PER_RANGE = 40  # for relative moves: one step is this part of the declared range
FOCUS_POLL_S = 0.2
FOCUS_NO_ANSWER_S = 1.0  # no sign of a move for this long: the status does not follow the lens
FOCUS_MAX_TRAVEL_S = 45.0  # longer than any lens takes from end to end


class OnvifDriver:
    name = "onvif"

    def __init__(
        self,
        settings: CameraSettings,
        *,
        clock: Clock | None = None,
        max_pulse_ms: int = 500,
        speed: float = 0.5,
        send_timeout: bool = False,
        invert_pan: bool = False,
        invert_tilt: bool = False,
        invert_zoom: bool = False,
        capabilities: Capabilities = SV3C_CAPABILITIES,
        profile_index: int = 0,
        client: Any | None = None,
        focus_client: Any | None = None,
    ) -> None:
        self.clock = clock or RealClock()
        self.client = client or PtzClient(
            settings.host, settings.onvif_port, settings.user, settings.password, profile_index
        )
        self.max_pulse_ms = int(max_pulse_ms)
        self.speed = float(speed)
        self.send_timeout = bool(send_timeout)
        self.invert = (invert_pan, invert_tilt, invert_zoom)
        self._caps = capabilities
        self.last_record: PulseRecord | None = None
        self._focus: dict[str, tuple[float, float] | None] | None = None
        self._focus_client = focus_client

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(
            variable_speed=self._caps.variable_speed,
            position_feedback=self._caps.position_feedback,
            absolute_move=self._caps.absolute_move,
            zoom=self._caps.zoom,
            max_pulse_ms=min(self._caps.max_pulse_ms, self.max_pulse_ms),
        )

    def pulse(
        self,
        pan: float = 0.0,
        tilt: float = 0.0,
        zoom: float = 0.0,
        duration_ms: int = 200,
        speed: float | None = None,
        *,
        timeout_s: float | None = None,
    ) -> PulseRecord:
        pan, tilt, zoom, duration_ms = validate_pulse(
            pan, tilt, zoom, duration_ms, self.capabilities.max_pulse_ms
        )
        v = self.speed if speed is None else max(0.01, min(1.0, float(speed)))
        sp, st, sz = (-1 if inv else 1 for inv in self.invert)
        if timeout_s is None and self.send_timeout:
            timeout_s = duration_ms / 1000.0 + 0.3
        error: str | None = None
        t_move_sent = self.clock.now()
        t_move_ack = t_move_sent
        attempts = 0
        try:
            self.client.start_continuous(
                pan=sp * pan * v, tilt=st * tilt * v, zoom=sz * zoom * v, timeout_s=timeout_s
            )
            t_move_ack = self.clock.now()
            self.clock.sleep(duration_ms / 1000.0)
        except BaseException as exc:
            code, sub = soap_fault_codes(exc)
            error = f"{describe_exception(exc)} soap={code}/{sub}"
            raise
        finally:
            t_stop_sent = self.clock.now()
            attempts = self._stop_with_retry()
            t_stop_ack = self.clock.now()
            self.last_record = PulseRecord(
                pan=pan,
                tilt=tilt,
                zoom=zoom,
                duration_ms=duration_ms,
                speed=v,
                t_move_sent=t_move_sent,
                t_move_ack=t_move_ack,
                t_stop_sent=t_stop_sent,
                t_stop_ack=t_stop_ack,
                ok=error is None and attempts > 0,
                error=error,
                stop_attempts=abs(attempts),
            )
        if attempts <= 0:
            raise RuntimeError("Stop could not be confirmed after retries")
        return self.last_record

    def _stop_with_retry(self, retries: int = 3) -> int:
        """Returns the attempt number that succeeded, or -retries if none did."""
        for attempt in range(1, retries + 1):
            try:
                self.client.stop(pan_tilt=True, zoom=True)
                return attempt
            except BaseException as exc:  # noqa: BLE001 - keep trying to stop
                logger.error("stop attempt %d failed: %s", attempt, describe_exception(exc))
                if isinstance(exc, KeyboardInterrupt):
                    continue
                self.clock.sleep(0.1)
        return -retries

    def stop(self) -> None:
        if self._stop_with_retry() <= 0:
            raise RuntimeError("Stop could not be confirmed after retries")

    # ------------------------------------------------------------- focus
    @property
    def focus_client(self) -> Any:
        """Created on first use: most cameras never have their focus touched."""
        if self._focus_client is None:
            self._focus_client = FocusClient(self.client)
        return self._focus_client

    def _focus_options(self) -> dict[str, tuple[float, float] | None]:
        if self._focus is None:
            self._focus = self.focus_client.get_focus_options()
        return self._focus

    def focus_info(self) -> FocusInfo | None:
        try:
            options = self._focus_options()
        except Exception as exc:  # noqa: BLE001 - no imaging service: no focus control
            logger.info("no focus control: %s", describe_exception(exc))
            return None
        if options.get("absolute"):
            low, high = options["absolute"]  # type: ignore[misc]
            return FocusInfo("absolute", low, high)
        return FocusInfo("steps") if options.get("continuous") or options.get("relative") else None

    def focus_step(self, steps: float) -> None:
        steps = max(-FOCUS_MAX_STEPS, min(FOCUS_MAX_STEPS, float(steps)))
        options = self._focus_options()
        speeds, distances = options.get("continuous"), options.get("relative")
        if speeds:
            seconds = max(FOCUS_MIN_MOVE_S, abs(steps) * FOCUS_STEP_S)
            speed = max(speeds[0], min(speeds[1], self.speed if steps > 0 else -self.speed))
            try:
                self.focus_client.start_focus(speed)
                self.clock.sleep(seconds)
            finally:
                self._stop_focus_with_retry()
        elif distances:
            part = (distances[1] - distances[0]) / FOCUS_STEPS_PER_RANGE
            self.focus_client.relative_focus(max(distances[0], min(distances[1], steps * part)))
            if not self._wait_for_lens():
                self.clock.sleep(abs(steps) * FOCUS_STEP_S)
        else:
            raise UnsupportedOperation("this camera offers no focus control")

    def _wait_for_lens(self) -> bool:
        """An ONVIF focus move returns at once and the lens travels on, for seconds on a slow
        one. Waits until the camera reports that it arrived. False: no status, or one that
        shows no move at all (some cameras always answer the same)."""
        began = self.clock.now()
        moved, still, before = False, 0, None
        while self.clock.now() - began < FOCUS_MAX_TRAVEL_S:
            try:
                moving, at = self.focus_client.focus_status()
            except Exception as exc:  # noqa: BLE001 - optional in many cameras
                logger.info("no focus status: %s", describe_exception(exc))
                return False
            shifted = before is not None and at is not None and at != before
            before = at
            if moving or shifted:
                moved, still = True, 0
            else:
                still += 1
                if moved and still >= 2:
                    return True
                if not moved and self.clock.now() - began >= FOCUS_NO_ANSWER_S:
                    return False
            self.clock.sleep(FOCUS_POLL_S)
        raise RuntimeError(f"the focus still moves after {FOCUS_MAX_TRAVEL_S:.0f} s")

    def _stop_focus_with_retry(self, retries: int = 3) -> None:
        for attempt in range(1, retries + 1):
            try:
                self.focus_client.stop_focus()
                return
            except Exception as exc:  # noqa: BLE001 - keep trying to stop
                logger.error("focus stop attempt %d failed: %s", attempt, describe_exception(exc))
                self.clock.sleep(0.1)
        raise RuntimeError("the focus stop could not be confirmed after retries")

    def focus_to(self, position: float) -> bool:
        span = self._focus_options().get("absolute")
        if not span:
            raise UnsupportedOperation("absolute focus not available on this camera")
        self.focus_client.absolute_focus(max(span[0], min(span[1], float(position))))
        return self._wait_for_lens()

    def set_autofocus(self, on: bool) -> bool:
        try:
            return bool(self.focus_client.set_autofocus(on))
        except Exception as exc:
            if self._has_no_focus():
                raise UnsupportedOperation("this camera offers no focus control") from exc
            raise

    def _has_no_focus(self) -> bool:
        """The camera is known to have no focus commands; a lost request does not say that."""
        try:
            return not any(self._focus_options().values())
        except Exception as exc:  # noqa: BLE001 - see above
            return "support service" in str(exc).lower()  # the camera lists no imaging service

    def get_position(self) -> tuple[float, float, float]:
        raise UnsupportedOperation("SV3C GetStatus returns constant values")

    def goto_position(self, pan: float, tilt: float, zoom: float | None = None) -> None:
        raise UnsupportedOperation("AbsoluteMove not available on this camera")

    def close(self) -> None:
        try:
            self.client.emergency_stop()
        except Exception:  # noqa: BLE001
            pass
