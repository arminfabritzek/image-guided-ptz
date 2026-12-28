"""Named places and their schedule, the overview mosaic and rectangle geometry.

Pure code: no camera. The camera side (create, visit, patrol) is in
:mod:`image_guided_ptz.stages.places`.

A place is stored next to the map of a setup data directory::

    <data-dir>/places.json            list of places (name, pose, zoom, schedule)
    <data-dir>/places/<slug>.jpg      reference image at the place's zoom
    <data-dir>/places/<slug>_wide.jpg the same direction at the widest zoom
    <data-dir>/patrol_state.json      last visit per place (patrol resumes from it)
    <data-dir>/visits/visits.jsonl    one line per visit, one frame per visit

Map poses follow :mod:`image_guided_ptz.mapping`: pan relative to the map origin,
tilt as elevation; zoom 1 = the wide stop.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz.mapping import KeyframeMap

PLACES_FILE = "places.json"
PLACES_DIR = "places"
PATROL_STATE_FILE = "patrol_state.json"
VISITS_DIR = "visits"
VISITS_LOG = "visits.jsonl"

# a keyframe whose map pose lies this far from where dead reckoning put it is
# misplaced (a real setup run: five views of a corner close to the camera at
# dead-reckoned pan -72..-112, tilt -31..-39 sit in the map near home, 88-96 deg
# away; all others: median 2, max 33 deg - dead reckoning drifts, but not by 45 deg)
MISPLACED_DR_DEG = 45.0

_SLUG_OK = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "Ä": "ae", "Ö": "oe", "Ü": "ue"})


def slugify(name: str) -> str:
    """File-safe id of a place name ("Tür Süd" -> "tuer-sued")."""
    s = name.strip().translate(_UMLAUTS).lower()
    s = re.sub(r"[^a-z0-9_-]+", "-", s).strip("-_")[:40].strip("-_")
    if not s or not _SLUG_OK.match(s):
        raise ValueError(f"place name {name!r} gives no usable id (letters or digits needed)")
    return s


def valid_slug(slug: str) -> bool:
    return bool(_SLUG_OK.match(slug))


# ------------------------------------------------------------------ schedule
def parse_window(text: str | None) -> list[str] | None:
    """``"07:30-16:00"`` -> ``["07:30", "16:00"]`` (local time; may wrap midnight)."""
    if text is None or str(text).strip() in ("", "-"):
        return None
    parts = [p.strip() for p in str(text).split("-")]
    if len(parts) != 2:
        raise ValueError(f"time window {text!r}: expected HH:MM-HH:MM")
    for p in parts:
        _parse_hm(p)
    return parts


def _parse_hm(text: str) -> dtime:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        raise ValueError(f"time {text!r}: expected HH:MM")
    return dtime(int(m.group(1)), int(m.group(2)))


def in_window(window: list[str] | None, local: datetime) -> bool:
    if not window:
        return True
    a, b = _parse_hm(window[0]), _parse_hm(window[1])
    t = local.time()
    if a <= b:
        return a <= t < b
    return t >= a or t < b  # wraps midnight


@dataclass
class Place:
    name: str
    slug: str
    pan: float  # map pose of the reference image centre
    tilt: float
    zoom: float  # measured zoom of the reference image (1 = wide stop)
    reference: str  # relative to the data dir
    wide_reference: str
    dwell_s: float = 10.0
    interval_s: float | None = 3600.0  # None: only on demand, never in the patrol
    window: list[str] | None = None
    created_utc: str = ""
    source: str = ""
    requested: dict[str, Any] = field(default_factory=dict)
    focus: dict[str, Any] | None = None  # fixed focus (image_guided_ptz.focus.PlaceFocus); None: autofocus
    # its position was read with this learned view (image_guided_ptz.learning), not with the setup map
    learned_view: str | None = None

    @property
    def zoomed(self) -> bool:
        return self.zoom > 1.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Place:
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class PlaceStore:
    """``places.json`` of one setup data directory."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / PLACES_FILE

    def load(self) -> list[Place]:
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return [Place.from_dict(p) for p in data.get("places", [])]

    def save(self, places: list[Place]) -> None:
        _atomic_write(self.path, json.dumps({"version": 1, "places": [p.to_dict() for p in places]}, indent=2) + "\n")

    def get(self, name_or_slug: str) -> Place:
        key = name_or_slug.strip()
        for p in self.load():
            if p.slug == key or p.name == key:
                return p
        try:
            slug = slugify(key)
        except ValueError:
            slug = None
        for p in self.load():
            if p.slug == slug:
                return p
        raise KeyError(f"no place {name_or_slug!r}")

    def upsert(self, place: Place) -> None:
        places = [p for p in self.load() if p.slug != place.slug]
        places.append(place)
        self.save(places)

    def update(self, slug: str, **changes: Any) -> Place:
        places = self.load()
        for p in places:
            if p.slug == slug:
                for k, v in changes.items():
                    if k not in ("dwell_s", "interval_s", "window", "name", "focus"):
                        raise ValueError(f"cannot change {k}")
                    setattr(p, k, v)
                self.save(places)
                return p
        raise KeyError(f"no place {slug!r}")

    def remove(self, slug: str) -> Place:
        places = self.load()
        keep = [p for p in places if p.slug != slug]
        if len(keep) == len(places):
            raise KeyError(f"no place {slug!r}")
        self.save(keep)
        gone = next(p for p in places if p.slug == slug)
        for rel in (gone.reference, gone.wide_reference):
            try:
                (self.data_dir / rel).unlink()
            except OSError:
                pass
        return gone

    def image_path(self, slug: str, wide: bool = False) -> Path:
        if not valid_slug(slug):
            raise ValueError("bad slug")
        return self.data_dir / PLACES_DIR / (f"{slug}_wide.jpg" if wide else f"{slug}.jpg")


# ------------------------------------------------------------- patrol state
def load_patrol_state(data_dir: Path) -> dict[str, Any]:
    path = Path(data_dir) / PATROL_STATE_FILE
    if path.exists():
        st = json.loads(path.read_text(encoding="utf-8"))
    else:
        st = {}
    st.setdefault("last_attempt", {})
    st.setdefault("last_ok", {})
    st.setdefault("counts", {})
    st.setdefault("runs", [])
    return st


def save_patrol_state(data_dir: Path, state: dict[str, Any]) -> None:
    _atomic_write(Path(data_dir) / PATROL_STATE_FILE, json.dumps(state, indent=2, default=str) + "\n")


def due_places(places: list[Place], state: dict[str, Any], now_wall: float, local: datetime) -> list[Place]:
    """Places due now, most urgent first: never visited (in store order), then
    the one whose interval ran out longest ago. A failed attempt counts as a
    visit for the schedule (else a broken place would block the patrol)."""
    never: list[Place] = []
    over: list[tuple[float, Place]] = []
    for p in places:
        if p.interval_s is None or not in_window(p.window, local):
            continue
        last = state["last_attempt"].get(p.slug)
        if last is None:
            never.append(p)
        elif now_wall - float(last) >= float(p.interval_s):
            over.append((now_wall - float(last) - float(p.interval_s), p))
    over.sort(key=lambda t: -t[0])
    return never + [p for _, p in over]


def seconds_until_due(places: list[Place], state: dict[str, Any], now_wall: float, local: datetime) -> float | None:
    """Time until the next place in its window becomes due (None: none scheduled
    or none in its window; the patrol then re-checks on its poll interval)."""
    waits = []
    for p in places:
        if p.interval_s is None or not in_window(p.window, local):
            continue
        last = state["last_attempt"].get(p.slug)
        waits.append(0.0 if last is None else max(0.0, float(last) + float(p.interval_s) - now_wall))
    return min(waits) if waits else None


# ------------------------------------------------------------------ geometry
def zoom_for_extent(width_deg: float, height_deg: float, focal_wide_px: float, width: int, height: int,
                    zoom_max: float) -> float:
    """Largest zoom at which an angular extent still fits completely into the image."""
    zw = (width / 2) / (focal_wide_px * math.tan(math.radians(max(width_deg, 1e-3)) / 2))
    zh = (height / 2) / (focal_wide_px * math.tan(math.radians(max(height_deg, 1e-3)) / 2))
    return float(min(max(min(zw, zh), 1.0), zoom_max))


# a cut below this share is not worth a warning: a created place may be that much wider anyway
ZOOM_CUT_WARN = 1.05


def _zoom_for_rect(width_deg: float, height_deg: float, m: KeyframeMap, zoom_max: float) -> tuple[float, dict[str, Any]]:
    """``zoom_for_extent`` and a warning if the rectangle asked for more than ``zoom_max``."""
    wanted = zoom_for_extent(width_deg, height_deg, m.focal_wide_px, m.width, m.height, math.inf)
    z = min(wanted, float(zoom_max))
    if wanted <= z * ZOOM_CUT_WARN:
        return z, {}
    return z, {"cut_from": wanted, "warnings": [
        f"The rectangle needs {wanted:.1f}× zoom, the camera was measured up to {z:.1f}×: the place is saved "
        f"at {z:.1f}× and shows more than what was drawn"]}


@dataclass
class PlaceTarget:
    """Where a new place should be: a pose, a zoom, and a reference image with an
    anchor pixel that shows the drawn content (visual alignment uses that pixel,
    so the place lands on what was drawn even where the map is off by a degree)."""

    pan: float
    tilt: float
    zoom: float
    ref_kind: str  # "keyframe" | "image"
    ref_keyframe: int | None = None
    ref_image: str | None = None
    ref_zoom: float = 1.0
    anchor: tuple[float, float] = (0.5, 0.5)  # fractions of the reference image
    extent_deg: tuple[float, float] | None = None
    warnings: list[str] = field(default_factory=list)
    source: str = ""
    cut_from: float | None = None  # the zoom a rectangle needed, if it was cut to the largest usable one

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["anchor"] = list(self.anchor)
        return d


def _warn_misplaced(t: PlaceTarget, m: KeyframeMap) -> None:
    """Warn when views taken near the target were misplaced in the map. Dead reckoning
    says where they were taken; within one image width they overlap the target view, so
    that part of the map is missing or bent and a drive there can end beside the target."""
    bad = misplaced_keyframes(m)
    n = sum(1 for k in m.keyframes if k.id in bad
            and geo.angular_distance((t.pan, t.tilt), (k.dr_pan, k.dr_tilt)) <= m.hfov())
    if n:
        t.warnings.append(f"{n} view{'s' if n > 1 else ''} near pan {t.pan:.0f}, tilt {t.tilt:.0f} deg "
                          f"{'are' if n > 1 else 'is'} misplaced in the map; the place may not end where it was drawn")


def rect_on_image(rect: tuple[float, float, float, float], image_pose: tuple[float, float], image_zoom: float,
                  m: KeyframeMap, zoom_max: float, *, image_path: str | None = None,
                  zoom: float | None = None) -> PlaceTarget:
    """Rectangle (fractions x0, y0, x1, y1) on an image taken at ``image_pose`` /
    ``image_zoom`` (e.g. the home view) -> pose of its centre and the zoom at which
    the whole rectangle fills the image."""
    x0, y0, x1, y1 = rect
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("rectangle must be fractions 0..1 with x0 < x1, y0 < y1")
    W, H = m.width, m.height
    f = m.focal_wide_px * image_zoom
    u, v = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H
    pan, tilt = geo.pixel_to_pose(u, v, image_pose, f, W, H)
    wd = math.degrees(math.atan((x1 * W - u) / f) - math.atan((x0 * W - u) / f))
    hd = math.degrees(math.atan((y1 * H - v) / f) - math.atan((y0 * H - v) / f))
    z, cut = (zoom, {}) if zoom is not None else _zoom_for_rect(wd, hd, m, zoom_max)
    t = PlaceTarget(pan, tilt, z, "image", ref_image=image_path, ref_zoom=image_zoom, anchor=((x0 + x1) / 2, (y0 + y1) / 2),
                    extent_deg=(wd, hd), source="rectangle on image", **cut)
    _warn_misplaced(t, m)
    return t


def misplaced_keyframes(m: KeyframeMap) -> set[int]:
    """Keyframes whose map pose contradicts their dead-reckoned pose grossly."""
    out = set()
    for k in m.keyframes:
        if k.dr_pan is not None and k.dr_tilt is not None and \
                geo.angular_distance((k.pan, k.tilt), (k.dr_pan, k.dr_tilt)) > MISPLACED_DR_DEG:
            out.add(k.id)
    return out


def target_from_pose(m: KeyframeMap, pan: float, tilt: float, zoom: float) -> PlaceTarget:
    """A bare map pose: the reference is the keyframe that shows it closest to its
    centre (misplaced keyframes excluded)."""
    bad = misplaced_keyframes(m)
    best = None
    for kf in m.nearest(pan, tilt, n=10):
        if kf.id in bad:
            continue
        px = m.target_pixel(kf, pan, tilt)
        if px is None or not (0.12 * m.width <= px[0] <= 0.88 * m.width and 0.12 * m.height <= px[1] <= 0.88 * m.height):
            continue
        dist = math.hypot(px[0] / m.width - 0.5, px[1] / m.height - 0.5)
        if best is None or dist < best[0]:
            best = (dist, kf, px)
    if best is None:
        raise ValueError(f"pose ({pan:.1f}, {tilt:.1f}) is not inside the map")
    _, kf, (u, v) = best
    t = PlaceTarget(pan, tilt, zoom, "keyframe", ref_keyframe=kf.id, ref_zoom=kf.zoom,
                    anchor=(u / m.width, v / m.height), source="map pose")
    _warn_misplaced(t, m)
    return t


# ------------------------------------------------------------------ overview
@dataclass
class OverviewGeometry:
    """Equirectangular overview: pixel (x, y) <-> map pose."""

    pan0: float  # pan at x = 0 (left edge)
    tilt0: float  # tilt at y = 0 (top edge)
    px_per_deg: float
    width: int
    height: int
    keyframes: int = 0
    excluded: list[int] = field(default_factory=list)  # misplaced keyframes left out

    def pose(self, x: float, y: float) -> tuple[float, float]:
        return self.pan0 + x / self.px_per_deg, self.tilt0 - y / self.px_per_deg

    def pixel(self, pan: float, tilt: float) -> tuple[float, float]:
        return (pan - self.pan0) * self.px_per_deg, (self.tilt0 - tilt) * self.px_per_deg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def render_overview(m: KeyframeMap, px_per_deg: float = 8.0, margin_deg: float = 2.0
                    ) -> tuple[np.ndarray, np.ndarray, OverviewGeometry]:
    """Clean overview mosaic (no grid, no labels) plus, per pixel, the keyframe
    it was taken from (-1 = none). Each pixel comes from the keyframe in which it
    lies closest to the image centre: the least distorted source. Misplaced
    keyframes (:func:`misplaced_keyframes`) are left out."""
    bad = misplaced_keyframes(m)
    kfs = [k for k in m.keyframes if k.id not in bad]
    if not kfs:
        raise ValueError("empty map")
    hf, vf = m.hfov() / 2, m.vfov() / 2
    pans = [k.pan for k in kfs]
    tilts = [k.tilt for k in kfs]
    p0, p1 = min(pans) - hf - margin_deg, max(pans) + hf + margin_deg
    t0, t1 = min(tilts) - vf - margin_deg, max(tilts) + vf + margin_deg
    t1 = min(t1, 89.0)
    t0 = max(t0, -89.0)
    W = int(math.ceil((p1 - p0) * px_per_deg))
    H = int(math.ceil((t1 - t0) * px_per_deg))
    canvas = np.zeros((H, W, 3), np.uint8)
    index = np.full((H, W), -1, np.int16)
    best = np.full((H, W), np.inf, np.float32)
    pan_grid = p0 + (np.arange(W) + 0.5) / px_per_deg
    tilt_grid = t1 - (np.arange(H) + 0.5) / px_per_deg
    P, T = np.meshgrid(np.radians(pan_grid), np.radians(tilt_grid))
    d = np.stack([np.cos(T) * np.sin(P), -np.sin(T), np.cos(T) * np.cos(P)], axis=-1).astype(np.float32)
    cx, cy = m.width / 2, m.height / 2
    for kf in kfs:
        img = m.image(kf)
        R = geo.rotation_world_to_cam(kf.pan, kf.tilt).astype(np.float32)
        c = d @ R.T
        f = m.focal_wide_px * kf.zoom
        z = c[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = f * c[..., 0] / z + cx
            v = f * c[..., 1] / z + cy
        valid = (z > 0) & (u >= 0) & (u < m.width - 1) & (v >= 0) & (v < m.height - 1)
        r = ((u - cx) / m.width) ** 2 + ((v - cy) / m.height) ** 2
        take = valid & (r < best)
        if not take.any():
            continue
        mapx = np.where(take, u, -1).astype(np.float32)
        mapy = np.where(take, v, -1).astype(np.float32)
        warped = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        canvas[take] = warped[take]
        index[take] = kf.id
        best[take] = r[take]
    geom = OverviewGeometry(p0, t1, px_per_deg, W, H, len(m.keyframes), sorted(bad))
    return canvas, index, geom


def overview_paths(data_dir: Path) -> tuple[Path, Path, Path]:
    d = Path(data_dir) / PLACES_DIR
    return d / "overview.jpg", d / "overview_index.npy", d / "overview.json"


def load_or_render_overview(data_dir: Path, m: KeyframeMap, *, px_per_deg: float = 10.0
                            ) -> tuple[Path, np.ndarray, OverviewGeometry]:
    """Cached overview of the data dir's map (re-rendered when the map changed)."""
    img_p, idx_p, geo_p = overview_paths(data_dir)
    map_json = m.root / "map.json"
    stamp = map_json.stat().st_mtime if map_json.exists() else 0.0
    if img_p.exists() and idx_p.exists() and geo_p.exists():
        meta = json.loads(geo_p.read_text(encoding="utf-8"))
        if meta.get("map_mtime") == stamp and meta.get("keyframes") == len(m.keyframes) \
                and meta.get("px_per_deg") == px_per_deg:
            g = OverviewGeometry(**{k: meta[k] for k in OverviewGeometry.__dataclass_fields__ if k in meta})
            return img_p, np.load(idx_p), g
    canvas, index, g = render_overview(m, px_per_deg)
    img_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img_p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    np.save(idx_p, index)
    _atomic_write(geo_p, json.dumps({**g.to_dict(), "map_mtime": stamp}, indent=2))
    return img_p, index, g


def rect_on_overview(rect_px: tuple[float, float, float, float], geom: OverviewGeometry, index: np.ndarray,
                     m: KeyframeMap, zoom_max: float, *, zoom: float | None = None) -> PlaceTarget:
    """Rectangle in overview pixels -> place target. The centre is resolved
    through the keyframe that supplied that overview pixel: alignment then uses
    that keyframe's image at the matching pixel, i.e. exactly what was drawn."""
    x0, y0, x1, y1 = rect_px
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("rectangle too small")
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    xi, yi = int(round(cx)), int(round(cy))
    if not (0 <= xi < geom.width and 0 <= yi < geom.height):
        raise ValueError("rectangle centre outside the overview")
    kid = int(index[yi, xi])
    if kid < 0:  # centre on a gap: nearest covered pixel within 20 px
        ys, xs = np.nonzero(index[max(0, yi - 20):yi + 21, max(0, xi - 20):xi + 21] >= 0)
        if len(xs) == 0:
            raise ValueError("rectangle centre is not covered by the map")
        j = int(np.argmin((xs + max(0, xi - 20) - xi) ** 2 + (ys + max(0, yi - 20) - yi) ** 2))
        kid = int(index[ys[j] + max(0, yi - 20), xs[j] + max(0, xi - 20)])
    pan, tilt = geom.pose(cx, cy)
    kf = next(k for k in m.keyframes if k.id == kid)
    px = m.target_pixel(kf, pan, tilt)
    if px is None:
        raise ValueError("rectangle centre is behind its keyframe")
    u, v = px
    wd = (x1 - x0) / geom.px_per_deg * math.cos(math.radians(tilt))
    hd = (y1 - y0) / geom.px_per_deg
    z, cut = (zoom, {}) if zoom is not None else _zoom_for_rect(wd, hd, m, zoom_max)
    t = PlaceTarget(pan, tilt, z, "keyframe", ref_keyframe=kid, ref_zoom=kf.zoom,
                    anchor=(min(max(u / m.width, 0.0), 1.0), min(max(v / m.height, 0.0), 1.0)),
                    extent_deg=(wd, hd), source="rectangle on the overview", **cut)
    _warn_misplaced(t, m)
    return t


def place_rect_on_overview(p: Place, geom: OverviewGeometry, m: KeyframeMap) -> list[float]:
    """Overview rectangle that a place's image covers (for drawing)."""
    f = m.focal_wide_px * p.zoom
    wd = 2 * math.degrees(math.atan(m.width / 2 / f)) / max(0.1, math.cos(math.radians(p.tilt)))
    hd = 2 * math.degrees(math.atan(m.height / 2 / f))
    x, y = geom.pixel(p.pan, p.tilt)
    return [x - wd / 2 * geom.px_per_deg, y - hd / 2 * geom.px_per_deg,
            x + wd / 2 * geom.px_per_deg, y + hd / 2 * geom.px_per_deg]
