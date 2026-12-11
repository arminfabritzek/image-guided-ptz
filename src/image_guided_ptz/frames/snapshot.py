"""HTTP snapshot frame source (fresh by construction: one request per frame).

Snapshot fetching adapted from WatchMyBirds ``scripts/ptz_lab/motion.py``
(Apache-2.0, see NOTICE). ``requests`` is a hard dependency of zeep, which
onvif-zeep requires.
"""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
import requests
from requests.auth import HTTPBasicAuth, HTTPDigestAuth

from image_guided_ptz.clock import Clock, RealClock
from image_guided_ptz.frames.base import Frame


def rewrite_uri_host(uri: str, host: str) -> str:
    """Replace a stale advertised host (and any userinfo) keeping port and path."""
    parsed = urlsplit(uri)
    clean_host = host
    if ":" in clean_host and not clean_host.startswith("["):
        clean_host = f"[{clean_host}]"
    netloc = clean_host
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


class SnapshotSource:
    name = "snapshot"

    def __init__(
        self,
        uri: str,
        host: str,
        user: str,
        password: str,
        *,
        clock: Clock | None = None,
        timeout_s: float = 8.0,
    ) -> None:
        self._uri = rewrite_uri_host(uri, host)
        self._auths = [HTTPDigestAuth(user, password), HTTPBasicAuth(user, password)]
        self._auth_index: int | None = None
        self._session = requests.Session()
        self.clock = clock or RealClock()
        self.timeout_s = timeout_s
        self._seq = 0

    def __repr__(self) -> str:
        return "SnapshotSource(<redacted>)"

    def _request(self, index: int) -> requests.Response:
        return self._session.get(
            self._uri,
            auth=self._auths[index],
            headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
            timeout=self.timeout_s,
        )

    def _get(self) -> requests.Response:
        if self._auth_index is not None:
            response = self._request(self._auth_index)
            if response.status_code == 200:
                return response
            raise RuntimeError(f"snapshot request failed: HTTP {response.status_code}")
        response = self._request(0)  # digest first
        if response.status_code == 200:
            self._auth_index = 0
            return response
        # Basic sends the password in clear text: only over https, or when the
        # server explicitly offers Basic in its challenge.
        offered = response.headers.get("WWW-Authenticate", "").lower()
        if response.status_code == 401 and (self._uri.startswith("https://") or "basic" in offered):
            response = self._request(1)
            if response.status_code == 200:
                self._auth_index = 1
                return response
        raise RuntimeError(f"snapshot request failed: HTTP {response.status_code}")

    def read(self) -> Frame:
        t_request = self.clock.now()
        response = self._get()
        t_received = self.clock.now()
        image = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise RuntimeError("snapshot response is not a decodable image")
        self._seq += 1
        return Frame(image, t_request, t_received, self._seq, self.name)

    def close(self) -> None:
        self._session.close()
