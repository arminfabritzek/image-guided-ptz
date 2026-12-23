"""Settings from a gitignored ``.env`` file. No third-party dotenv dependency."""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from image_guided_ptz.safety import register_secret

logger = logging.getLogger(__name__)

APP_DIR = "image-guided-ptz"
HOME_ENV = "IMAGE_GUIDED_PTZ_HOME"
# the source tree of a checkout; for an installed package a folder of the Python environment
SOURCE_ROOT = Path(__file__).resolve().parents[2]
# what the package itself writes into data/ (tells its data/ from somebody else's)
_DATA_MARKERS = ("calibration.yaml", "home.json", "rig.json", "sessions", "map", "map_full")
_HOST_KEYS = frozenset({"PTZ_HOST", "CAM_IP", "CAM_HOST"})  # the camera address in .env, see ALIASES


def is_source_checkout(root: Path) -> bool:
    """True if ``root`` is a checkout of this project and the package runs from it."""
    if Path(__file__).resolve().parent != root / "src" / "image_guided_ptz":
        return False
    try:
        return f'name = "{APP_DIR}"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return False


def user_data_dir() -> Path:
    """The usual per-user data folder of the operating system (nothing is created)."""
    try:
        home = Path.home()
    except RuntimeError:  # a container user without a home directory
        home = Path.cwd()
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / APP_DIR
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "")
        return (Path(local) if local else home / "AppData" / "Local") / APP_DIR
    xdg = os.environ.get("XDG_DATA_HOME", "")
    return (Path(xdg) if os.path.isabs(xdg) else home / ".local" / "share") / APP_DIR


def _holds_our_files(root: Path) -> bool:
    if any(os.path.exists(root / "data" / name) for name in _DATA_MARKERS):
        return True
    try:
        return not _HOST_KEYS.isdisjoint(parse_env_file(root / ".env"))
    except (OSError, UnicodeDecodeError):
        return False


def resolve_home(env_value: str | None, source_root: Path, *, checkout: bool, user_dir: Path) -> tuple[Path, str]:
    """The folder that holds ``data/``, ``reports/`` and ``.env``, and why it was chosen.

    1. ``IMAGE_GUIDED_PTZ_HOME``, if set.
    2. A source checkout keeps its files in the checkout.
    3. An installed package uses the per-user data folder. Up to 0.2.1 it used a folder
       inside the Python environment: files that are still there are used on, until the
       new folder exists, so an update never hides a calibration or a map."""
    value = (env_value or "").strip()
    if value:
        return Path(value).expanduser().resolve(), HOME_ENV
    if checkout:
        return source_root, "source checkout"
    if not os.path.exists(user_dir) and _holds_our_files(source_root):
        return source_root, "files of an earlier version"
    return user_dir, "user data folder"


def unused_old_folder(source_root: Path, chosen: Path, *, checkout: bool) -> Path | None:
    """The folder an installed version before 0.3.0 used, if it still holds files but another
    folder is in use: its calibration or camera settings would be missed without a word."""
    if checkout or chosen == source_root or not _holds_our_files(source_root):
        return None
    return source_root


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines; ignores comments and blank lines; strips quotes."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


_CHECKOUT = is_source_checkout(SOURCE_ROOT)
REPO_ROOT, HOME_REASON = resolve_home(os.environ.get(HOME_ENV), SOURCE_ROOT, checkout=_CHECKOUT,
                                      user_dir=user_data_dir())
UNUSED_OLD_FOLDER = unused_old_folder(SOURCE_ROOT, REPO_ROOT, checkout=_CHECKOUT)
if HOME_REASON == "files of an earlier version":
    logger.warning("using the files of an earlier version in %s; a new Python environment would lose them: "
                   "move data/, reports/ and .env to %s", REPO_ROOT, user_data_dir())
elif UNUSED_OLD_FOLDER is not None:
    logger.warning("files of an earlier version in %s are not used, the folder in use is %s: move there what is "
                   "missing (data/, reports/, .env), or delete the old files", UNUSED_OLD_FOLDER, REPO_ROOT)
DATA_DIR = REPO_ROOT / "data"
REPORTS_DIR = REPO_ROOT / "reports"


@dataclass(frozen=True)
class CameraSettings:
    host: str
    onvif_port: int
    user: str
    password: str
    rtsp_url: str | None = None

    def __repr__(self) -> str:  # never show credentials
        return f"CameraSettings(host=<redacted>, onvif_port={self.onvif_port})"

    __str__ = __repr__


class MissingSettingsError(RuntimeError):
    pass


# Accepted alternative key names (the WatchMyBirds-style CAM_* names).
ALIASES = {
    "PTZ_HOST": ("CAM_IP", "CAM_HOST"),
    "PTZ_ONVIF_PORT": ("CAM_ONVIF_PORT", "CAM_PORT"),
    "PTZ_USER": ("CAM_USER",),
    "PTZ_PASSWORD": ("CAM_PASSWORD",),
    "PTZ_RTSP_URL": ("CAM_RTSP", "CAM_RTSP_URL"),
}
# Tried in order when no port is configured (8080 first: the port of earlier WatchMyBirds setups).
ONVIF_PORT_CANDIDATES = (8080, 80, 8899, 8000, 2020)


def discover_onvif_port(host: str, candidates: tuple[int, ...] = ONVIF_PORT_CANDIDATES, timeout_s: float = 1.5) -> int | None:
    import socket

    for port in candidates:
        try:
            with socket.create_connection((host, port), timeout=timeout_s):
                return port
        except OSError:
            continue
    return None


def load_camera_settings(env_path: Path | None = None, *, discover_port: bool = True) -> CameraSettings:
    """Load camera settings from ``.env`` (process environment as fallback)."""
    path = env_path or (REPO_ROOT / ".env")
    file_values = parse_env_file(path)

    def get(name: str) -> str:
        for key in (name, *ALIASES.get(name, ())):
            value = (file_values.get(key) or os.environ.get(key) or "").strip()
            if value:
                return value
        return ""

    host, port, user, password = (
        get("PTZ_HOST"),
        get("PTZ_ONVIF_PORT"),
        get("PTZ_USER"),
        get("PTZ_PASSWORD"),
    )
    for secret in (host, user, password):
        register_secret(secret)
    if host and not port and discover_port:
        found = discover_onvif_port(host)
        port = str(found) if found else ""
    missing = [
        name
        for name, value in (
            ("PTZ_HOST", host),
            ("PTZ_ONVIF_PORT", port),
            ("PTZ_USER", user),
            ("PTZ_PASSWORD", password),
        )
        if not value
    ]
    if missing:
        raise MissingSettingsError(
            f"missing camera settings: {', '.join(missing)}. Write them as NAME=value lines into {path}, "
            "or set them as environment variables"
        )
    rtsp = get("PTZ_RTSP_URL") or None
    if rtsp and "://" not in rtsp:
        rtsp = None  # not a URL (e.g. a flag); fall back to ONVIF GetStreamUri
    return CameraSettings(
        host=host, onvif_port=int(port), user=user, password=password, rtsp_url=rtsp
    )
