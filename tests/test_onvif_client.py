"""PtzClient tests. XAddr/transport tests copied from WatchMyBirds
``tests/test_ptz_client_xaddr_rewrite.py`` (Apache-2.0); motion tests new."""

from __future__ import annotations

import datetime as dt
from unittest.mock import MagicMock, patch

from image_guided_ptz.drivers.onvif_client import _ZEEP_TRANSPORT, PtzClient, _rewrite_xaddrs_to_host


def _camera_with_xaddrs(xaddrs: dict[str, str]) -> MagicMock:
    camera = MagicMock()
    camera.xaddrs = dict(xaddrs)
    return camera


def test_rewrite_replaces_foreign_host_keeping_path_and_port():
    camera = _camera_with_xaddrs({"ns/media": "http://203.0.113.88:8080/onvif/media_service"})
    assert _rewrite_xaddrs_to_host(camera, "198.51.100.10", 8080) == 1
    assert camera.xaddrs["ns/media"] == "http://198.51.100.10:8080/onvif/media_service"


def test_rewrite_covers_every_advertised_service():
    camera = _camera_with_xaddrs(
        {
            "ns/analytics": "http://203.0.113.88:8080/onvif/Analytics",
            "ns/events": "http://203.0.113.88:8080/onvif/event_service",
            "ns/media": "http://203.0.113.88:8080/onvif/media_service",
            "ns/ptz": "http://203.0.113.88:8080/onvif/ptz_service",
        }
    )
    assert _rewrite_xaddrs_to_host(camera, "198.51.100.10", 8080) == 4
    assert not any("203.0.113.88" in url for url in camera.xaddrs.values())


def test_rewrite_preserves_port_advertised_by_camera():
    camera = _camera_with_xaddrs({"ns/media": "http://203.0.113.88:8899/onvif/media_service"})
    _rewrite_xaddrs_to_host(camera, "198.51.100.10", 8080)
    assert camera.xaddrs["ns/media"] == "http://198.51.100.10:8899/onvif/media_service"


def test_rewrite_is_noop_when_host_already_correct_and_tolerates_empty():
    camera = _camera_with_xaddrs({"ns/media": "http://198.51.100.10:8080/onvif/media_service"})
    assert _rewrite_xaddrs_to_host(camera, "198.51.100.10", 8080) == 0
    assert _rewrite_xaddrs_to_host(_camera_with_xaddrs({}), "192.0.2.1", 80) == 0
    none_camera = MagicMock()
    none_camera.xaddrs = None
    assert _rewrite_xaddrs_to_host(none_camera, "192.0.2.1", 80) == 0


def test_rewrite_uses_fallback_port_when_url_omits_one():
    camera = _camera_with_xaddrs({"ns/media": "http://203.0.113.88/onvif/media_service"})
    _rewrite_xaddrs_to_host(camera, "198.51.100.10", 8080)
    assert camera.xaddrs["ns/media"] == "http://198.51.100.10:8080/onvif/media_service"


def test_shared_transport_declares_finite_timeouts():
    assert _ZEEP_TRANSPORT.operation_timeout and _ZEEP_TRANSPORT.operation_timeout > 0
    assert _ZEEP_TRANSPORT.load_timeout and _ZEEP_TRANSPORT.load_timeout > 0


def test_ensure_services_rewrites_xaddrs_before_creating_media_service():
    camera = _camera_with_xaddrs({"ns/media": "http://203.0.113.88:8080/onvif/media_service"})
    seen: dict[str, str] = {}

    def _capture_media_service():
        seen.update(camera.xaddrs)
        return MagicMock(GetProfiles=lambda: [MagicMock(token="ProfileToken")])  # privacy-check: allow (fake test credential)

    camera.create_media_service.side_effect = _capture_media_service
    client = PtzClient(ip="198.51.100.10", port=8080, username="u", password="p")
    with patch.object(client, "_create_camera", return_value=camera):
        client._ensure_services()
    assert seen["ns/media"] == "http://198.51.100.10:8080/onvif/media_service"


def _client_with_ptz() -> tuple[PtzClient, MagicMock]:
    client = PtzClient(ip="198.51.100.10", port=8080, username="u", password="p")
    ptz = MagicMock()
    ptz.create_type.side_effect = lambda name: MagicMock(name=name)
    client._ptz = ptz
    client._profile_token = "tok"
    return client, ptz


def test_start_continuous_sends_clamped_velocity_and_optional_timeout():
    client, ptz = _client_with_ptz()
    client.start_continuous(pan=2.0, tilt=-0.5, zoom=0.0, timeout_s=0.25)
    request = ptz.ContinuousMove.call_args.args[0]
    assert request.Velocity == {"PanTilt": {"x": 1.0, "y": -0.5}, "Zoom": {"x": 0.0}}
    assert request.Timeout == dt.timedelta(seconds=0.25)
    ptz.Stop.assert_not_called()  # the driver owns timing and stop


def test_emergency_stop_swallows_errors():
    client, ptz = _client_with_ptz()
    ptz.Stop.side_effect = RuntimeError("boom")
    assert client.emergency_stop() is False


def test_dangerous_operations_are_not_available():
    for name in ("relative_move", "absolute_move", "goto_preset", "set_preset", "remove_preset",
                 "set_home_position", "set_autofocus", "continuous_focus", "relative_focus"):
        assert not hasattr(PtzClient, name), name


def test_repr_does_not_leak_host_or_credentials():
    client = PtzClient(ip="198.51.100.10", port=8080, username="admin", password="secret123")  # privacy-check: allow (fake test credential)
    text = repr(client)
    assert "198.51.100.10" not in text and "admin" not in text and "secret123" not in text
