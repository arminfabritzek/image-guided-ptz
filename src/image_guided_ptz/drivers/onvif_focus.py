"""ONVIF focus moves and the autofocus switch, apart from the motion client.

:class:`~image_guided_ptz.drivers.onvif_client.PtzClient` cannot touch the focus, on
purpose. This client is created only when a place has a focus of its own (or gets one),
and it writes no other imaging setting. The stop that some cameras do not implement
(a move at zero speed then does it) is taken from WatchMyBirds ``camera/ptz_client.py``
(Apache-2.0, see NOTICE).
"""

from __future__ import annotations

from typing import Any

from image_guided_ptz.drivers.onvif_client import PtzClient, _get_value


class FocusClient:
    """Focus of the camera and profile a :class:`PtzClient` is connected to."""

    def __init__(self, client: PtzClient) -> None:
        self.client = client
        self._imaging: Any | None = None
        self._video_source: str | None = None
        self._focus_stop_by_zero_speed = False

    def _ensure_imaging(self) -> tuple[Any, str]:
        """Imaging service and the video source of the selected profile."""
        c = self.client
        _ptz, token = c._ensure_services()
        assert c._camera is not None
        if self._imaging is None:
            self._imaging = c._camera.create_imaging_service()
        if not self._video_source:
            profile = next((p for p in c._profiles if str(_get_value(p, "token")) == token), None)
            source = _get_value(_get_value(profile, "VideoSourceConfiguration"), "SourceToken")
            if not source:
                assert c._media is not None
                sources = c._media.GetVideoSources() or []
                source = _get_value(sources[0], "token") if sources else None
            if not source:
                raise RuntimeError("Selected media profile has no video source")
            self._video_source = str(source)
        return self._imaging, self._video_source

    def get_focus_options(self) -> dict[str, tuple[float, float] | None]:
        """Declared focus moves with their range: absolute position, relative distance,
        continuous speed (None: not offered). Read-only."""
        imaging, source = self._ensure_imaging()
        request = imaging.create_type("GetMoveOptions")
        request.VideoSourceToken = source
        response = imaging.GetMoveOptions(request)
        options = _get_value(response, "MoveOptions", response)
        out: dict[str, tuple[float, float] | None] = {}
        for kind, field_name in (("Absolute", "Position"), ("Relative", "Distance"), ("Continuous", "Speed")):
            span = _get_value(_get_value(options, kind), field_name)
            low, high = _get_value(span, "Min"), _get_value(span, "Max")
            ok = low is not None and high is not None and float(high) > float(low)
            out[kind.lower()] = (float(low), float(high)) if ok else None
        return out

    def _move_focus(self, focus: dict[str, Any]) -> None:
        imaging, source = self._ensure_imaging()
        request = imaging.create_type("Move")
        request.VideoSourceToken = source
        request.Focus = focus
        imaging.Move(request)

    def start_focus(self, speed: float) -> None:
        """Continuous focus move. The caller MUST call stop_focus() in a finally block."""
        self._move_focus({"Continuous": {"Speed": float(speed)}})

    def relative_focus(self, distance: float) -> None:
        self._move_focus({"Relative": {"Distance": float(distance)}})

    def absolute_focus(self, position: float) -> None:
        self._move_focus({"Absolute": {"Position": float(position)}})

    def focus_status(self) -> tuple[bool | None, float | None]:
        """What the camera says about its lens now: (moving, position), None where it says
        nothing. Read-only."""
        imaging, source = self._ensure_imaging()
        request = imaging.create_type("GetStatus")
        request.VideoSourceToken = source
        response = imaging.GetStatus(request)
        status = _get_value(response, "Status", response)
        focus = _get_value(status, "FocusStatus20") or _get_value(status, "FocusStatus")
        word = str(_get_value(focus, "MoveStatus") or "").upper()
        position = _get_value(focus, "Position")
        return {"MOVING": True, "IDLE": False}.get(word), None if position is None else float(position)

    def stop_focus(self) -> None:
        imaging, source = self._ensure_imaging()
        if not self._focus_stop_by_zero_speed:
            request = imaging.create_type("Stop")
            request.VideoSourceToken = source
            try:
                imaging.Stop(request)
                return
            except Exception as exc:
                if "not implemented" not in str(exc).lower():
                    raise
                self._focus_stop_by_zero_speed = True
        self.start_focus(0.0)

    def set_autofocus(self, on: bool) -> bool:
        """Switch the autofocus; True if the camera then reports the wanted mode."""
        imaging, source = self._ensure_imaging()
        wanted = "AUTO" if on else "MANUAL"
        request = imaging.create_type("SetImagingSettings")
        request.VideoSourceToken = source
        request.ImagingSettings = {"Focus": {"AutoFocusMode": wanted}}
        request.ForcePersistence = False
        imaging.SetImagingSettings(request)
        request = imaging.create_type("GetImagingSettings")
        request.VideoSourceToken = source
        settings = imaging.GetImagingSettings(request)
        return str(_get_value(_get_value(settings, "Focus"), "AutoFocusMode") or "").upper() == wanted
