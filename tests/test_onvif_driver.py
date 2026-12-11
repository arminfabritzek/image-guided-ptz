from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from image_guided_ptz.clock import VirtualClock
from image_guided_ptz.config import CameraSettings
from image_guided_ptz.drivers.base import HARD_MAX_PULSE_MS, PtzDriver, UnsupportedOperation
from image_guided_ptz.drivers.onvif_driver import OnvifDriver

SETTINGS = CameraSettings(host="198.51.100.10", onvif_port=8080, user="u", password="p")


def _driver(**kwargs) -> tuple[OnvifDriver, MagicMock, VirtualClock]:
    client = MagicMock()
    clock = VirtualClock()
    driver = OnvifDriver(SETTINGS, clock=clock, client=client, **kwargs)
    return driver, client, clock


def test_driver_satisfies_protocol():
    driver, _client, _clock = _driver()
    assert isinstance(driver, PtzDriver)


def test_pulse_moves_then_stops_and_records_window():
    driver, client, clock = _driver(speed=0.5)
    rec = driver.pulse(pan=1, duration_ms=300)
    client.start_continuous.assert_called_once_with(pan=0.5, tilt=0.0, zoom=0.0, timeout_s=None)
    client.stop.assert_called_once_with(pan_tilt=True, zoom=True)
    assert rec.ok and rec.effective_window_s == pytest.approx(0.3)
    assert clock.now() == pytest.approx(0.3)


def test_stop_is_sent_when_sleep_is_interrupted():
    driver, client, clock = _driver()
    clock.sleep = MagicMock(side_effect=KeyboardInterrupt)  # Ctrl-C during the pulse
    with pytest.raises(KeyboardInterrupt):
        driver.pulse(tilt=-1, duration_ms=200)
    client.stop.assert_called()
    assert driver.last_record is not None and driver.last_record.ok is False


def test_stop_is_sent_when_move_request_fails():
    driver, client, _clock = _driver()
    client.start_continuous.side_effect = TimeoutError("network")
    with pytest.raises(TimeoutError):
        driver.pulse(pan=-1, duration_ms=100)
    client.stop.assert_called()


def test_stop_is_retried():
    driver, client, _clock = _driver()
    client.stop.side_effect = [RuntimeError("1"), None]
    rec = driver.pulse(pan=1, duration_ms=100)
    assert client.stop.call_count == 2 and rec.stop_attempts == 2


def test_unconfirmed_stop_raises():
    driver, client, _clock = _driver()
    client.stop.side_effect = RuntimeError("down")
    with pytest.raises(RuntimeError, match="Stop could not be confirmed"):
        driver.pulse(pan=1, duration_ms=100)


def test_pulse_duration_is_bounded_by_session_cap_and_hard_cap():
    driver, client, _clock = _driver(max_pulse_ms=500)
    with pytest.raises(ValueError):
        driver.pulse(pan=1, duration_ms=501)
    driver2, _c, _k = _driver(max_pulse_ms=10_000)
    with pytest.raises(ValueError):
        driver2.pulse(pan=1, duration_ms=HARD_MAX_PULSE_MS + 1)
    client.start_continuous.assert_not_called()


def test_inversion_and_timeout_field():
    driver, client, _clock = _driver(invert_tilt=True, speed=1.0)
    driver.pulse(tilt=1, duration_ms=100, timeout_s=0.2)
    client.start_continuous.assert_called_once_with(pan=0.0, tilt=-1.0, zoom=0.0, timeout_s=0.2)


def test_no_position_feedback_or_absolute_move():
    driver, _client, _clock = _driver()
    assert not driver.capabilities.position_feedback
    with pytest.raises(UnsupportedOperation):
        driver.get_position()
    with pytest.raises(UnsupportedOperation):
        driver.goto_position(0, 0)
