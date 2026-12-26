"""rewrite_uri_host test adapted from WatchMyBirds ``tests/test_ptz_lab_motion.py`` (Apache-2.0)."""

from __future__ import annotations

from image_guided_ptz.frames.rtsp import with_credentials
from image_guided_ptz.frames.snapshot import rewrite_uri_host


def test_rewrite_uri_host_preserves_camera_port_and_path_and_drops_userinfo():
    uri = "http://u:p@203.0.113.88:8080/cgi-bin/snapshot.cgi?chn=1"  # privacy-check: allow (fake test credential)
    assert rewrite_uri_host(uri, "198.51.100.10") == "http://198.51.100.10:8080/cgi-bin/snapshot.cgi?chn=1"


def test_with_credentials_quotes_special_characters():
    url = with_credentials("rtsp://198.51.100.10:554/stream1", "ad min", "p@ss:w/rd")
    assert url == "rtsp://ad%20min:p%40ss%3Aw%2Frd@198.51.100.10:554/stream1"  # privacy-check: allow (fake test credential)
