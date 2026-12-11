from __future__ import annotations

import pytest

from image_guided_ptz.config import MissingSettingsError, load_camera_settings, parse_env_file
from image_guided_ptz.safety import describe_exception, register_secret, sanitize, scrub


def test_sanitize_removes_url_userinfo_and_sensitive_keys():
    data = {
        "url": "rtsp://admin:hunter2@198.51.100.10:554/stream1",  # privacy-check: allow (fake test credential)
        "password": "hunter2",  # privacy-check: allow (fake test credential)
        "nested": [{"user": "admin"}, "http://x:y@host/snap?pwd=abc&ch=1"],  # privacy-check: allow (fake test credential)
    }
    clean = sanitize(data)
    text = str(clean)
    assert "hunter2" not in text and "admin" not in text and "abc" not in text
    assert clean["password"] == "<redacted>"
    assert "ch=1" in clean["nested"][1]


def test_registered_secrets_are_scrubbed_everywhere():
    register_secret("Sup3rSecretPw")
    assert "Sup3rSecretPw" not in scrub("login failed for Sup3rSecretPw at host")
    assert "Sup3rSecretPw" not in describe_exception(RuntimeError("bad Sup3rSecretPw"))


def test_env_parsing_and_missing_values(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# c\nPTZ_HOST=198.51.100.7\nexport PTZ_ONVIF_PORT='8899'\nPTZ_USER=\"u\"\nPTZ_PASSWORD=pw1234\n")
    assert parse_env_file(env)["PTZ_ONVIF_PORT"] == "8899"
    settings = load_camera_settings(env)
    assert settings.onvif_port == 8899
    assert "198.51.100.7" not in repr(settings) and "pw1234" not in str(settings)
    assert "pw1234" not in scrub("x pw1234 y")  # registered on load
    env.write_text("PTZ_HOST=1.2.3.4\n")
    with pytest.raises(MissingSettingsError, match="PTZ_PASSWORD"):
        load_camera_settings(env)
