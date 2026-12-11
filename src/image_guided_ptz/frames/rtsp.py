"""RTSP frame source with a background grabber.

OpenCV buffers several frames; a background thread drains the stream
continuously so ``read()`` can wait for a frame that arrived *after* the
request instead of returning a stale buffered one.
"""

from __future__ import annotations

import os
import threading
import time
from urllib.parse import quote, urlsplit, urlunsplit

# Keep FFmpeg/OpenCV quiet: their stderr messages can contain the stream URL.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from image_guided_ptz.frames.base import Frame  # noqa: E402


def with_credentials(url: str, user: str, password: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    netloc = f"{quote(user, safe='')}:{quote(password, safe='')}@{host}"
    if parsed.port is not None:
        netloc += f":{parsed.port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


class RtspSource:
    name = "rtsp"

    def __init__(self, url_with_credentials: str, *, open_timeout_s: float = 10.0) -> None:
        self._capture = cv2.VideoCapture()
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            self._capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(open_timeout_s * 1000))
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            self._capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(open_timeout_s * 1000))
        if not self._capture.open(url_with_credentials, cv2.CAP_FFMPEG):
            self._capture.release()
            raise RuntimeError("could not open RTSP stream")
        self._lock = threading.Condition()
        self._latest: tuple[np.ndarray, float, int] | None = None
        self._seq = 0
        self._running = True
        self._error: str | None = None
        self._thread = threading.Thread(target=self._loop, name="rtsp-grabber", daemon=True)
        self._thread.start()
        self.arrival_times: list[float] = []

    def __repr__(self) -> str:
        return "RtspSource(<redacted>)"

    def _loop(self) -> None:
        failures = 0
        while self._running:
            ok = self._capture.grab()
            if not ok:
                failures += 1
                if failures > 50:
                    self._error = "RTSP grab failed repeatedly"
                    with self._lock:
                        self._lock.notify_all()
                    return
                time.sleep(0.02)
                continue
            ok, image = self._capture.retrieve()
            if not ok or image is None:
                continue
            failures = 0
            t = time.monotonic()
            with self._lock:
                self._seq += 1
                self._latest = (image, t, self._seq)
                self.arrival_times.append(t)
                if len(self.arrival_times) > 500:
                    del self.arrival_times[:250]
                self._lock.notify_all()

    def read(self, *, min_delay_s: float = 0.0, timeout_s: float = 5.0) -> Frame:
        """Frame that arrived at least ``min_delay_s`` after this call."""
        t_request = time.monotonic()
        deadline = t_request + timeout_s
        with self._lock:
            while True:
                if self._error:
                    raise RuntimeError(self._error)
                if self._latest is not None and self._latest[1] > t_request + min_delay_s:
                    image, t_received, seq = self._latest
                    return Frame(image.copy(), t_request, t_received, seq, self.name)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("no fresh RTSP frame before timeout")
                self._lock.wait(remaining)

    def fps(self) -> float | None:
        with self._lock:
            times = list(self.arrival_times[-100:])
        if len(times) < 10:
            return None
        return (len(times) - 1) / (times[-1] - times[0])

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=3)
        self._capture.release()
