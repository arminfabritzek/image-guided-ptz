"""Shared helpers for the stages: rig construction and report writing."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz.clock import Clock, RealClock, VirtualClock
from image_guided_ptz.config import DATA_DIR, REPORTS_DIR, load_camera_settings
from image_guided_ptz.drivers.base import PtzDriver
from image_guided_ptz.frames.base import Frame, FrameSource
from image_guided_ptz.safety import describe_exception, sanitize

logger = logging.getLogger(__name__)

RIG_FILE = DATA_DIR / "rig.json"


@dataclass
class Rig:
    driver: PtzDriver
    frames: FrameSource
    clock: Clock
    kind: str
    sim_camera: Any | None = None
    info: dict[str, Any] = field(default_factory=dict)

    def close(self) -> None:
        try:
            self.driver.close()
        finally:
            self.frames.close()


class ResizingSource:
    """Downscale frames to a fixed working width (keeps all stages consistent)."""

    def __init__(self, inner: FrameSource, max_width: int = 800) -> None:
        self.inner = inner
        self.max_width = max_width
        self.name = f"{inner.name}@{max_width}"

    def read(self) -> Frame:
        frame = self.inner.read()
        w = frame.image.shape[1]
        if w > self.max_width:
            h = round(frame.image.shape[0] * self.max_width / w)
            frame.image = cv2.resize(frame.image, (self.max_width, h), interpolation=cv2.INTER_AREA)
        return frame

    def close(self) -> None:
        self.inner.close()


def load_rig_config() -> dict[str, Any]:
    if RIG_FILE.exists():
        return json.loads(RIG_FILE.read_text(encoding="utf-8"))
    return {}


def save_rig_config(cfg: dict[str, Any]) -> None:
    RIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    RIG_FILE.write_text(json.dumps(sanitize(cfg), indent=2), encoding="utf-8")


def open_onvif_rig(*, max_pulse_ms: int = 500, source: str = "snapshot", work_width: int = 800) -> Rig:
    from image_guided_ptz.drivers.onvif_client import PtzClient
    from image_guided_ptz.drivers.onvif_driver import OnvifDriver
    from image_guided_ptz.frames.snapshot import SnapshotSource

    settings = load_camera_settings()
    cfg = load_rig_config()
    clock = RealClock()
    client = PtzClient(settings.host, settings.onvif_port, settings.user, settings.password, cfg.get("ptz_profile_index", 0))
    driver = OnvifDriver(
        settings,
        clock=clock,
        client=client,
        max_pulse_ms=max_pulse_ms,
        speed=float(cfg.get("speed", 0.5)),
        invert_pan=bool(cfg.get("invert_pan", False)),
        invert_tilt=bool(cfg.get("invert_tilt", False)),
        invert_zoom=bool(cfg.get("invert_zoom", False)),
        send_timeout=bool(cfg.get("send_timeout", False)),
    )
    info: dict[str, Any] = {"kind": "onvif", "rig_config": cfg}
    if source == "rtsp":
        from image_guided_ptz.frames.rtsp import RtspSource, with_credentials

        from image_guided_ptz.frames.snapshot import rewrite_uri_host

        url = settings.rtsp_url or client.get_stream_uri(cfg.get("stream_profile_token"))
        # credentials only ever go to the configured host, never an advertised one
        url = rewrite_uri_host(url, settings.host)
        frames: FrameSource = RtspSource(with_credentials(url, settings.user, settings.password))
    else:
        uri = client.get_snapshot_uri(cfg.get("snapshot_profile_token"))
        frames = SnapshotSource(uri, settings.host, settings.user, settings.password, clock=clock)
    return Rig(driver, ResizingSource(frames, work_width), clock, "onvif", None, info)


def open_sim_rig(params: Any = None, *, real_time: bool = False, max_pulse_ms: int = 2000, world: Any = None) -> Rig:
    from image_guided_ptz.drivers.simulated import SimParams, make_sim

    params = params or SimParams()
    clock: Clock = RealClock() if real_time else VirtualClock()
    cam, driver, frames = make_sim(params, clock=clock, world=world, max_pulse_ms=max_pulse_ms)
    return Rig(driver, frames, clock, "sim", cam, {"kind": "sim", "params": params.__dict__})


# ------------------------------------------------------------------ reports
def report_dir(stage: str, *, sim: bool = False, root: Path | None = None) -> Path:
    base = root or REPORTS_DIR
    path = base / (f"sim_{stage}" if sim else stage)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize(data), indent=2, default=str), encoding="utf-8")
    return path


def save_image(path: Path, image: np.ndarray, *, max_width: int = 1600, quality: int = 85) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = image
    if img.shape[1] > max_width:
        h = round(img.shape[0] * max_width / img.shape[1])
        img = cv2.resize(img, (max_width, h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return path


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def error_entry(exc: BaseException) -> dict[str, str]:
    return {"error": describe_exception(exc)}
