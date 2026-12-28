"""Low-level ONVIF PTZ client.

Copied from WatchMyBirds ``camera/ptz_client.py`` (Apache-2.0, see NOTICE)
and reduced on purpose. Removed because they are dangerous on the SV3C or
would change state that another controller relies on: RelativeMove (runs to the
end stop), AbsoluteMove, presets (set/remove/goto), SetHomePosition, focus
moves and autofocus/imaging settings (the focus of a place has its own client,
``onvif_focus.py``, created only when a place asks for it). Added: ContinuousMove without the
built-in sleep (the driver owns timing), optional ONVIF ``Timeout`` field,
stream-URI and profile listing.
"""

from __future__ import annotations

import datetime as _dt
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

from onvif import ONVIFCamera
from zeep.cache import InMemoryCache
from zeep.exceptions import Fault
from zeep.transports import Transport

from image_guided_ptz.safety import safe_log_value as _slv

logger = logging.getLogger(__name__)

_ONVIF_TIMEOUT_SEC = 8

_ZEEP_TRANSPORT = Transport(
    cache=InMemoryCache(),
    timeout=_ONVIF_TIMEOUT_SEC,
    operation_timeout=_ONVIF_TIMEOUT_SEC,
)


def _rewrite_xaddrs_to_host(camera: Any, host: str, port: int) -> int:
    """Point every advertised service XAddr at ``host``, returning the count.

    ``GetCapabilities`` may report URLs built from an address the camera has
    configured internally rather than the one it answers on. Only the host is
    replaced; the camera remains the authority on port and path.
    """
    xaddrs = getattr(camera, "xaddrs", None)
    if not xaddrs:
        return 0
    rewritten = 0
    for namespace, url in list(xaddrs.items()):
        try:
            parsed = urlparse(url)
            if not parsed.hostname or parsed.hostname == host:
                continue
            netloc = f"{host}:{parsed.port or port}"
            xaddrs[namespace] = urlunparse(parsed._replace(netloc=netloc))
            rewritten += 1
        except ValueError:
            continue
    if rewritten:
        logger.warning("camera advertises services on another host; rewrote %d XAddr(s)", rewritten)
    return rewritten


def soap_fault_codes(exc: BaseException) -> tuple[str, str]:
    """Structured fault codes only; never the envelope or message text."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, Fault):
            return _slv(current.code or "unknown"), _slv(
                ",".join(str(code) for code in (current.subcodes or []))
            )
        current = current.__cause__ or current.__context__
    return "unknown", ""


@dataclass(frozen=True)
class StatusSample:
    pan: float | None
    tilt: float | None
    zoom: float | None
    move_status_pan_tilt: str | None
    move_status_zoom: str | None
    utc_time: str | None
    error: str | None = None


@dataclass(frozen=True)
class DeviceInfo:
    manufacturer: str
    model: str
    firmware_version: str
    serial_number: str
    hardware_id: str


def _resolve_onvif_wsdl_dir() -> str | None:
    candidates: list[Path] = []
    env_wsdl = os.getenv("ONVIF_WSDL_DIR", "").strip()
    if env_wsdl:
        candidates.append(Path(env_wsdl))
    try:
        import onvif as onvif_module

        candidates.append(Path(onvif_module.__file__).resolve().parent.parent / "wsdl")
        candidates.append(Path(onvif_module.__file__).resolve().parent / "wsdl")
    except (ImportError, AttributeError, OSError):
        pass
    for candidate in candidates:
        try:
            if (candidate / "ptz.wsdl").exists():
                return str(candidate)
        except OSError:
            continue
    return None


def _get_value(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class PtzClient:
    """Small ONVIF camera-control adapter for one camera/profile."""

    def __init__(
        self, ip: str, port: int, username: str, password: str, profile_index: int = 0
    ) -> None:
        self.ip = ip
        self.port = int(port or 80)
        self.username = username or ""
        self.password = password or ""
        self.profile_index = max(0, int(profile_index or 0))
        self._camera: ONVIFCamera | None = None
        self._media: Any | None = None
        self._ptz: Any | None = None
        self._profile_token: str | None = None
        self._profiles: list[Any] = []

    def __repr__(self) -> str:
        return f"PtzClient(port={self.port}, profile_index={self.profile_index})"

    def _create_camera(self) -> ONVIFCamera:
        wsdl_dir = _resolve_onvif_wsdl_dir()
        kwargs: dict[str, Any] = {"transport": _ZEEP_TRANSPORT}
        if wsdl_dir:
            kwargs["wsdl_dir"] = wsdl_dir
        return ONVIFCamera(self.ip, self.port, self.username, self.password, **kwargs)

    def _ensure_services(self) -> tuple[Any, str]:
        if self._ptz is not None and self._profile_token:
            return self._ptz, self._profile_token
        self._camera = self._create_camera()
        _rewrite_xaddrs_to_host(self._camera, self.ip, self.port)
        self._media = self._camera.create_media_service()
        self._ptz = self._camera.create_ptz_service()
        profiles = self._media.GetProfiles()
        if not profiles:
            raise RuntimeError("Camera returned no media profiles")
        self._profiles = list(profiles)
        index = min(self.profile_index, len(profiles) - 1)
        token = _get_value(profiles[index], "token")
        if not token:
            raise RuntimeError("Selected media profile has no token")
        self._profile_token = str(token)
        return self._ptz, self._profile_token

    # ---------------------------------------------------------------- motion
    def start_continuous(
        self, *, pan: float = 0.0, tilt: float = 0.0, zoom: float = 0.0, timeout_s: float | None = None
    ) -> None:
        """Send ContinuousMove only. The caller MUST call stop() in a finally block."""
        ptz, profile_token = self._ensure_services()
        request = ptz.create_type("ContinuousMove")
        request.ProfileToken = profile_token
        request.Velocity = {
            "PanTilt": {"x": max(-1.0, min(1.0, float(pan))), "y": max(-1.0, min(1.0, float(tilt)))},
            "Zoom": {"x": max(-1.0, min(1.0, float(zoom)))},
        }
        if timeout_s is not None:
            request.Timeout = _dt.timedelta(seconds=float(timeout_s))
        ptz.ContinuousMove(request)

    def stop(self, *, pan_tilt: bool = True, zoom: bool = True) -> None:
        ptz, profile_token = self._ensure_services()
        request = ptz.create_type("Stop")
        request.ProfileToken = profile_token
        request.PanTilt = bool(pan_tilt)
        request.Zoom = bool(zoom)
        ptz.Stop(request)

    def emergency_stop(self) -> bool:
        """Best-effort stop of both axes; never raises."""
        try:
            self.stop(pan_tilt=True, zoom=True)
            return True
        except Exception as exc:  # noqa: BLE001 - emergency path must not raise
            logger.error("emergency stop failed: %s", _slv(type(exc).__name__))
            return False

    # ------------------------------------------------------------- read-only
    def get_status(self) -> StatusSample:
        try:
            ptz, profile_token = self._ensure_services()
            request = ptz.create_type("GetStatus")
            request.ProfileToken = profile_token
            status = ptz.GetStatus(request)
        except Exception as exc:  # noqa: BLE001
            return StatusSample(None, None, None, None, None, None, error=type(exc).__name__)
        position = _get_value(status, "Position")
        pan_tilt = _get_value(position, "PanTilt") if position else None
        zoom_pos = _get_value(position, "Zoom") if position else None

        def _as_float(obj: Any, attr: str) -> float | None:
            if obj is None:
                return None
            val = _get_value(obj, attr)
            try:
                return float(val) if val is not None else None
            except (TypeError, ValueError):
                return None

        move = _get_value(status, "MoveStatus")
        move_pt = _get_value(move, "PanTilt") if move else None
        move_zoom = _get_value(move, "Zoom") if move else None
        return StatusSample(
            pan=_as_float(pan_tilt, "x"),
            tilt=_as_float(pan_tilt, "y"),
            zoom=_as_float(zoom_pos, "x"),
            move_status_pan_tilt=str(move_pt) if move_pt is not None else None,
            move_status_zoom=str(move_zoom) if move_zoom is not None else None,
            utc_time=str(_get_value(status, "UtcTime") or "") or None,
        )

    def get_device_info(self) -> DeviceInfo:
        try:
            self._ensure_services()
            assert self._camera is not None
            info = self._camera.create_devicemgmt_service().GetDeviceInformation()
        except Exception as exc:  # noqa: BLE001
            logger.debug("GetDeviceInformation failed: %s", _slv(type(exc).__name__))
            return DeviceInfo("", "", "", "", "")
        return DeviceInfo(
            manufacturer=str(_get_value(info, "Manufacturer") or ""),
            model=str(_get_value(info, "Model") or ""),
            firmware_version=str(_get_value(info, "FirmwareVersion") or ""),
            serial_number=str(_get_value(info, "SerialNumber") or ""),
            hardware_id=str(_get_value(info, "HardwareId") or ""),
        )

    def list_profiles(self) -> list[dict[str, Any]]:
        self._ensure_services()
        out = []
        for i, profile in enumerate(self._profiles):
            enc = _get_value(profile, "VideoEncoderConfiguration")
            res = _get_value(enc, "Resolution")
            out.append(
                {
                    "index": i,
                    "token": str(_get_value(profile, "token") or ""),
                    "name": str(_get_value(profile, "Name") or ""),
                    "encoding": str(_get_value(enc, "Encoding") or ""),
                    "width": int(_get_value(res, "Width") or 0),
                    "height": int(_get_value(res, "Height") or 0),
                    "has_ptz": _get_value(profile, "PTZConfiguration") is not None,
                }
            )
        return out

    def get_snapshot_uri(self, profile_token: str | None = None) -> str:
        _ptz, token = self._ensure_services()
        assert self._media is not None
        request = self._media.create_type("GetSnapshotUri")
        request.ProfileToken = profile_token or token
        uri = _get_value(self._media.GetSnapshotUri(request), "Uri")
        if not uri:
            raise RuntimeError("Camera did not return a snapshot URI")
        return str(uri)

    def get_stream_uri(self, profile_token: str | None = None) -> str:
        _ptz, token = self._ensure_services()
        assert self._media is not None
        request = self._media.create_type("GetStreamUri")
        request.ProfileToken = profile_token or token
        request.StreamSetup = {"Stream": "RTP-Unicast", "Transport": {"Protocol": "RTSP"}}
        uri = _get_value(self._media.GetStreamUri(request), "Uri")
        if not uri:
            raise RuntimeError("Camera did not return a stream URI")
        return str(uri)

    def get_capabilities(self) -> dict[str, Any]:
        """Declared PTZ capabilities (GetServiceCapabilities + GetNodes); read-only."""
        ptz, _token = self._ensure_services()
        declared: dict[str, Any] = {
            "continuous_pan_tilt": False,
            "continuous_zoom": False,
            "relative_pan_tilt": False,
            "absolute_pan_tilt": False,
            "absolute_zoom": False,
            "home_position": False,
            "max_presets": 0,
            "move_status": False,
            "status_position": False,
        }
        errors = []
        try:
            caps = ptz.GetServiceCapabilities()
            declared["move_status"] = bool(_get_value(caps, "MoveStatus", False))
            declared["status_position"] = bool(_get_value(caps, "StatusPosition", False))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"service_capabilities: {type(exc).__name__}")
        try:
            for node in ptz.GetNodes() or []:
                spaces = _get_value(node, "SupportedPTZSpaces") or {}
                declared["continuous_pan_tilt"] |= bool(_get_value(spaces, "ContinuousPanTiltVelocitySpace"))
                declared["continuous_zoom"] |= bool(_get_value(spaces, "ContinuousZoomVelocitySpace"))
                declared["relative_pan_tilt"] |= bool(_get_value(spaces, "RelativePanTiltTranslationSpace"))
                declared["absolute_pan_tilt"] |= bool(_get_value(spaces, "AbsolutePanTiltPositionSpace"))
                declared["absolute_zoom"] |= bool(_get_value(spaces, "AbsoluteZoomPositionSpace"))
                declared["home_position"] |= bool(_get_value(node, "HomeSupported", False))
                declared["max_presets"] = max(
                    declared["max_presets"], int(_get_value(node, "MaximumNumberOfPresets", 0) or 0)
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"nodes: {type(exc).__name__}")
        return {"declared": declared, "errors": errors}
