"""ONVIF ContinuousMove driver (built for the SV3C, works for similar cameras).

Only ContinuousMove + Stop are ever sent. Every pulse is bounded and the Stop
is issued in ``finally`` (with retries), whatever happens in between.
"""

from __future__ import annotations

import logging
from typing import Any

from image_guided_ptz.clock import Clock, RealClock
from image_guided_ptz.config import CameraSettings
from image_guided_ptz.drivers.base import (
    Capabilities,
    PulseRecord,
    UnsupportedOperation,
    validate_pulse,
)
from image_guided_ptz.drivers.onvif_client import PtzClient, soap_fault_codes
from image_guided_ptz.safety import describe_exception

logger = logging.getLogger(__name__)

# Prior findings for the SV3C (verified/overridden by bring-up + calibration).
SV3C_CAPABILITIES = Capabilities(
    variable_speed=False, position_feedback=False, absolute_move=False, zoom=True
)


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

    def get_position(self) -> tuple[float, float, float]:
        raise UnsupportedOperation("SV3C GetStatus returns constant values")

    def goto_position(self, pan: float, tilt: float, zoom: float | None = None) -> None:
        raise UnsupportedOperation("AbsoluteMove not available on this camera")

    def close(self) -> None:
        try:
            self.client.emergency_stop()
        except Exception:  # noqa: BLE001
            pass
