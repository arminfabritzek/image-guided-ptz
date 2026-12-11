"""Credential hygiene for logs, reports and exception text.

Adapted from WatchMyBirds ``utils/log_safety.py`` and
``scripts/ptz_lab/common.py`` (Apache-2.0, see NOTICE).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_SENSITIVE_KEYS = {
    "authorization",
    "credential",
    "credentials",
    "password",
    "passwd",
    "secret",
    "username",
    "user",
    "ptz_user",
    "ptz_password",
}
_CREDENTIAL_IN_URL = re.compile(r"(?P<scheme>[a-z][a-z0-9+.-]*://)[^/@\s]+@", re.I)
_SENSITIVE_QUERY_MARKERS = ("auth", "credential", "pass", "pwd", "secret", "token", "user")

# Values registered at runtime (password, user, host) that must never appear
# in any text we persist or print.
_SECRETS: set[str] = set()


def register_secret(value: str | None) -> None:
    """Remember a value that must be scrubbed from every sanitized string."""
    if value and len(value) >= 3:
        _SECRETS.add(str(value))


def safe_log_value(value: object, max_len: int = 200) -> str:
    """Neutralize CR/LF/tab so device-controlled data cannot forge log lines."""
    text = scrub(str(value))
    text = text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    text = "".join(c if (c.isprintable() or c == " ") else "?" for c in text)
    if len(text) > max_len:
        text = text[:max_len] + "...[truncated]"
    return text


def scrub(text: str) -> str:
    """Remove URL userinfo, sensitive query values and registered secrets."""
    text = _CREDENTIAL_IN_URL.sub(r"\g<scheme><redacted>@", text)
    # longest first so a password containing the user name is fully removed
    for secret in sorted(_SECRETS, key=len, reverse=True):
        if secret in text:
            text = text.replace(secret, "<redacted>")
    return text


def _sanitize_url(value: str) -> str:
    try:
        parsed = urlsplit(value)
    except ValueError:
        return scrub(value)
    if not parsed.scheme or not parsed.netloc:
        return scrub(value)
    host = parsed.hostname or ""
    netloc = host
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    query = urlencode(
        [
            (
                key,
                "<redacted>"
                if any(marker in key.lower() for marker in _SENSITIVE_QUERY_MARKERS)
                else item,
            )
            for key, item in parse_qsl(parsed.query, keep_blank_values=True)
        ]
    )
    return scrub(urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment)))


def sanitize_text(value: str) -> str:
    if "://" in value:
        return _sanitize_url(value) if " " not in value.strip() else scrub(value)
    return scrub(value)


def sanitize(value: Any, *, _depth: int = 0) -> Any:
    """Convert nested data to JSON-safe values and remove credentials."""
    if _depth > 20:
        return "<maximum depth reached>"
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return sanitize(asdict(value), _depth=_depth + 1)
    try:  # numpy scalars / arrays without importing numpy here
        import numpy as np

        if isinstance(value, np.generic):
            return sanitize(value.item(), _depth=_depth + 1)
        if isinstance(value, np.ndarray):
            return sanitize(value.tolist(), _depth=_depth + 1)
    except ImportError:  # pragma: no cover
        pass
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text.lower() in _SENSITIVE_KEYS:
                output[key_text] = "<redacted>"
            else:
                output[key_text] = sanitize(item, _depth=_depth + 1)
        return output
    if isinstance(value, list | tuple | set):
        return [sanitize(item, _depth=_depth + 1) for item in value]
    return sanitize_text(str(value))


def describe_exception(exc: BaseException) -> str:
    """Exception text safe for logs: type plus scrubbed, truncated message."""
    return f"{type(exc).__name__}: {safe_log_value(exc, 300)}"
