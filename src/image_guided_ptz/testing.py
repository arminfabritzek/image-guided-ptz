"""Exact vision for tests: the simulator says where it looks, nobody has to search for it.

Real image matching gives slightly different numbers on every processor, and somewhere
such a difference decides a comparison. A test of the *driving* must not depend on that.
Inside :func:`installed` the simulated camera hands over a **coded picture**: a normal
BGR array whose cells hold the view it was taken from. The functions that look at
pictures read that code and calculate from it what they would have found. Everything
behind them is the real code: match limits, success rules, map, search, drives, setup.

For projects that test with the simulated camera::

    from image_guided_ptz import testing

    with testing.installed() as vision:
        vision.on("align", nth=3).miss()          # the third comparison finds nothing
        ...                                       # drive the simulated camera

With pytest, once in ``conftest.py``::

    vision = testing.vision_fixture()

What it does not show: whether real pictures can be matched. The package never imports
this module by itself and no setting switches it on: a real camera cannot end up with it.

The coded picture survives what programs do with pictures: JPEG, another size, grey,
darker. A cell that no longer looks as coded (painted over, text on it) hides what lies
under it. A picture that is neither coded nor plain raises :class:`NotASimulatorPicture`.
"""

from __future__ import annotations

import math
import os
import random
import struct
import sys
import threading
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import astuple, dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz import guard, mapping, settle
from image_guided_ptz.drivers import simulated as sim
from image_guided_ptz.stages import setup as setup_stage
from image_guided_ptz.vision import align as al

__all__ = ["NotASimulatorPicture", "RuleError", "View", "Vision", "child_env", "chosen_errors", "dark", "install",
           "installed", "is_installed", "plain", "read_view", "restart", "uninstall", "vision_fixture"]


class NotASimulatorPicture(ValueError):
    """A picture the simulated camera did not take, while the stand-in is installed."""


class RuleError(AssertionError):
    """An error chosen by the test never happened, or cannot happen."""


# ------------------------------------------------------------------ the coded picture
# The same grid for every size, so that a resized picture reads the same. Fields are whole
# numbers: the view is rounded here, so nothing small can add up over a long drive.
COLS, ROWS = 50, 28  # 8 x 8 px in the small test picture (400 x 224), one JPEG block
ANGLE = 1e5  # units per degree and per ln(zoom)
FIELDS = (("world", 24), ("pan", 27), ("tilt", 25), ("ln_zoom", 21), ("time_ms", 43), ("smear", 11), ("lens", 10), ("serial", 20))
SIGNED = {"pan", "tilt", "ln_zoom", "time_ms"}
VIEW_BITS = sum(n for _, n in FIELDS)
BITS = VIEW_BITS + 32  # and a checksum
PILOTS = 100  # cells of known value: they tell the two levels, whatever happened to the brightness
LEVELS = (88, 168)
PLAIN_LEVELS = (126, 130)  # a view without texture: too little contrast to match
CAST = 30  # on the red channel: a grey picture counts as a night picture elsewhere
SAMPLES = (0.25, 0.42, 0.58, 0.75)  # where a cell is looked at, per axis (its rim blurs when resized)
DEVIATION = 0.4  # of the distance between the levels: more than that and the cell is not as coded
COLOUR_DEVIATION = 0.2  # between the channels, over a whole cell: painted grey on a level of the code
MAX_LOST_BITS = 12
NO_LENS = 1023


def _layout() -> tuple[np.ndarray, np.ndarray]:
    """For every cell the bit it shows (from BITS on: pilots) and whether it shows it inverted."""
    rng = random.Random(20260)
    n = COLS * ROWS
    bit = [BITS] * PILOTS + [i % BITS for i in range(n - PILOTS)]
    rng.shuffle(bit)
    return np.array(bit), np.array([rng.getrandbits(1) for _ in range(n)], np.uint8)


_BIT, _FLIP = _layout()
_IS_PILOT = _BIT == BITS


@dataclass(frozen=True)
class View:
    """What a coded picture says about itself, and which of its cells are covered."""

    world: int
    pan: float
    tilt: float
    ln_zoom: float
    time_s: float
    smear: float  # px, Gaussian
    lens: float | None
    serial: int
    width: int
    height: int
    # per cell: 16 bits, one per sample that is not as coded (0 = cell untouched)
    covered: tuple[int, ...] | None = None

    @property
    def zoom(self) -> float:
        return math.exp(self.ln_zoom)


def _pack(values: dict[str, int]) -> int:
    out = 0
    for name, bits in FIELDS:
        v = values[name]
        lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if name in SIGNED else (0, (1 << bits) - 1)
        if not lo <= v <= hi:
            raise ValueError(f"{name}={v} does not fit into the coded picture")
        out = (out << bits) | (v & ((1 << bits) - 1))
    return out


def _unpack(code: int, width: int, height: int, covered: tuple[int, ...] | None = None) -> View:
    v: dict[str, int] = {}
    for name, bits in reversed(FIELDS):
        x = code & ((1 << bits) - 1)
        code >>= bits
        v[name] = x - (1 << bits) if name in SIGNED and x >> (bits - 1) else x
    return View(v["world"], v["pan"] / ANGLE, v["tilt"] / ANGLE, v["ln_zoom"] / ANGLE, v["time_ms"] / 1000.0,
                v["smear"] / 100.0, None if v["lens"] == NO_LENS else v["lens"] / 1000.0, v["serial"], width, height,
                covered)


def _code_of(view: View) -> int:
    return _pack({"world": view.world, "pan": round(view.pan * ANGLE), "tilt": round(view.tilt * ANGLE),
                  "ln_zoom": round(view.ln_zoom * ANGLE), "time_ms": round(view.time_s * 1000.0),
                  "smear": min(round(view.smear * 100.0), 2047),
                  "lens": NO_LENS if view.lens is None else round(view.lens * 1000.0),
                  "serial": view.serial % (1 << 20)})


CODE_BYTES = (VIEW_BITS + 7) // 8


def _with_checksum(code: int) -> int:
    return (code << 32) | zlib.crc32(code.to_bytes(CODE_BYTES, "big"))


def _bits_of(full: int) -> np.ndarray:
    """The bits, and one zero for the pilots."""
    return np.array([(full >> (BITS - 1 - i)) & 1 for i in range(BITS)] + [0], np.uint8)


def _draw(view: View, levels: tuple[int, int] = LEVELS) -> np.ndarray:
    cells = _bits_of(_with_checksum(_code_of(view)))[_BIT] ^ _FLIP
    grid = np.where(cells == 1, levels[1], levels[0]).astype(np.uint8).reshape(ROWS, COLS)
    ys, xs = np.arange(view.height) * ROWS // view.height, np.arange(view.width) * COLS // view.width
    plane = grid[ys][:, xs]
    return np.ascontiguousarray(np.dstack([plane, plane, plane + np.uint8(CAST)]))


def _decode(img: np.ndarray) -> View | None:
    """The view a picture codes; None for a plain picture."""
    if img is None or img.size == 0:
        raise ValueError("image must not be empty")
    plane = np.ascontiguousarray(img)
    key = (img.shape, img.dtype.str, zlib.crc32(plane), zlib.adler32(plane))
    if key not in _READ:  # one comparison asks about the same picture several times
        if len(_READ) > 64:
            _READ.clear()
        _READ[key] = _read(img)
    return _READ[key]


_READ: dict[Any, View | None] = {}


def _read(img: np.ndarray) -> View | None:
    h, w = img.shape[:2]
    view = _decode_cells(img, w, h) if h >= 2 * ROWS and w >= 2 * COLS else None
    if view is None and not _is_plain(img[..., 1] if img.ndim == 3 else img):
        raise NotASimulatorPicture(
            f"a {w}x{h} picture without the simulator's code. With image_guided_ptz.testing installed only pictures "
            "of the simulated camera can be looked at (whole ones: any size, JPEG, grey or darker). For an empty view "
            "use testing.plain() or testing.dark(); for real pictures test without the stand-in.")
    return view


def _is_plain(plane: np.ndarray) -> bool:
    """Without structure, or one small thing in front of a plain wall: nothing to match either way."""
    return float((np.abs(plane.astype(np.float32) - float(np.median(plane))) > settle.MIN_STD).mean()) < 0.05


def _decode_cells(img: np.ndarray, w: int, h: int) -> View | None:
    ys = np.array([int((r + s) * h / ROWS) for r in range(ROWS) for s in SAMPLES])
    xs = np.array([int((c + s) * w / COLS) for c in range(COLS) for s in SAMPLES])
    k = len(SAMPLES)
    planes = img[ys][:, xs].astype(np.float64).reshape(ROWS * k, COLS * k, -1)
    channels = planes.shape[2]
    # (cell, sample, channel)
    s = planes.reshape(ROWS, k, COLS, k, channels).transpose(0, 2, 1, 3, 4).reshape(ROWS * COLS, k * k, channels)
    pilots, flip = np.median(s[_IS_PILOT], axis=1), _FLIP[_IS_PILOT] == 1
    lows, highs = (np.sort(pilots[f], axis=0) for f in (~flip, flip))
    # the middle one, or (much painted over: dark, bright, or something in between) one further out
    for at_low, at_high in ((0.5, 0.5), (0.72, 0.72), (0.28, 0.28), (0.28, 0.72)):
        low, high = lows[int(at_low * len(lows))], highs[int(at_high * len(highs))]
        if float((high - low).min()) >= 1.0:
            view = _read_cells((s - low) / (high - low), w, h)  # 0 and 1 are the two levels now
            if view is not None:
                return view
    return None


def _read_cells(s: np.ndarray, w: int, h: int) -> View | None:
    channels = s.shape[2]
    colour = s.mean(axis=1)
    foreign = colour.max(axis=1) - colour.min(axis=1) > COLOUR_DEVIATION
    green = s[:, :, min(1, channels - 1)]
    # every sample votes that looks like one of the two levels: a cell painted over in part still helps
    clear = ((np.abs(green) < DEVIATION) | (np.abs(green - 1) < DEVIATION)) & ~foreign[:, None]
    votes = (np.where(green > 0.5, 1.0, -1.0) * clear).sum(axis=1) * np.where(_FLIP == 1, -1.0, 1.0)
    total = np.bincount(_BIT, weights=votes, minlength=BITS + 1)[:BITS]
    full = 0
    for t in total:
        full = (full << 1) | (1 if t > 0 else 0)
    lost = [BITS - 1 - i for i in range(BITS) if total[i] == 0]  # painted over in every copy: try both
    if len(lost) > MAX_LOST_BITS:
        return None
    for n in range(1 << len(lost)):
        trial = full
        for i, at in enumerate(lost):
            trial |= ((n >> i) & 1) << at
        if _with_checksum(trial >> 32) == trial:
            break
    else:
        return None
    expected = (_bits_of(trial)[_BIT] ^ _FLIP).astype(np.float64)
    off = (np.abs(s - expected[:, None, None]) > DEVIATION).any(axis=2) | foreign[:, None]
    covered = tuple(int(v) for v in off @ (1 << np.arange(s.shape[1]))) if off.any() else None
    return _unpack(trial >> 32, w, h, covered)


def read_view(img: np.ndarray) -> View | None:
    """What the picture says about itself: pan, tilt, zoom, time, smear. None: a plain picture."""
    return _decode(img)


def plain(like: np.ndarray | None = None, level: int = 128) -> np.ndarray:
    """A view of nothing: a grey wall."""
    return np.full(like.shape if like is not None else (224, 400, 3), level, np.uint8)


def dark(like: np.ndarray | None = None) -> np.ndarray:
    """A picture taken in the dark."""
    return plain(like, 6)


# ------------------------------------------------------------------ the scenery
@dataclass(frozen=True)
class _Scene:
    params: sim.SimParams
    lon_range: tuple[float, float]
    lat_range: tuple[float, float]
    panorama: np.ndarray = field(repr=False, compare=False)

    @cached_property
    def key(self) -> int:
        """The same scenery as in a drawn world: decided by seed and extent, not by how it is looked at."""
        return zlib.crc32(_text((self.params.seed, self.lon_range, self.lat_range)))

    @cached_property
    def usual_level(self) -> int | None:
        """The level of the unchanged scenery; None: nothing was painted into the panorama."""
        if self.panorama.strides == (0, 0, 0):
            return None
        return int(np.bincount(self.panorama[::7, ::7, 1].ravel(), minlength=256).argmax())

    @cached_property
    def number(self) -> int:
        painted = b"" if self.usual_level is None else self.panorama.tobytes()
        return zlib.crc32(_text((astuple(self.params), self.lon_range, self.lat_range)) + painted) & 0xFFFFFF


def _text(x: Any) -> bytes:
    """The same on every machine: a number a test calculated may differ in its last digit."""
    if isinstance(x, tuple):
        return b"(" + b",".join(_text(v) for v in x) + b")"
    return (f"{x:.6g}" if isinstance(x, float) else repr(x)).encode()


_SCENES: dict[int, _Scene] = {}
SPACING = 4.6  # deg between landmarks of the coarsest level: as many matches as SIFT finds in the small test world
OCTAVES = 1.25  # a landmark is seen this far below and above its own zoom
OBJECT, MARK = 64, 120  # kinds of points beside the scenery (top byte of the number)
MAX_POINTS = 2500
# A detector does not find every point again. In the drawn small world 57 % of those that two
# views share match as soon as the views differ by a few degrees, and all in the same view.
FOUND_AGAIN, SAME_VIEW_DEG = 0.57, 3.0
POINTS_MAY_BE_OFF_PX = 0.5  # median distance to where the views put them; untouched points: up to 0.21
MIN_POINTS = 6  # fewer: a view without texture
WHITE, CHANGED = 200, 25  # panorama levels: smooth snow, and a change of the scenery itself
SURROUNDINGS = 1.5  # deg at 1x: how far around a point its descriptor looks


def _scene(view: View) -> _Scene:
    scene = _SCENES.get(view.world)
    if scene is None:
        raise NotASimulatorPicture("a coded picture of a simulated world this process has not looked at yet "
                                   "(render one view of the world first)")
    return scene


def _mix(*parts: Any) -> np.ndarray:
    """A well mixed 64 bit number from whole numbers (splitmix64): the same on every machine."""
    x = np.zeros(np.broadcast_shapes(*(np.shape(p) for p in parts)), np.uint64)
    for p in parts:
        x = x ^ np.asarray(p, np.int64).astype(np.uint64)
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return x


def _project(lon: np.ndarray, lat: np.ndarray, view: View, focal: float) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.radians(lon), np.radians(lat)
    d = np.stack([np.cos(b) * np.sin(a), -np.sin(b), np.cos(b) * np.cos(a)], 1) @ geo.rotation_world_to_cam(view.pan, view.tilt).T
    front = d[:, 2] > 1e-3
    z = np.where(front, d[:, 2], 1.0)
    xy = np.stack([focal * d[:, 0] / z + view.width / 2, focal * d[:, 1] / z + view.height / 2], 1)
    inside = front & (xy[:, 0] >= 4) & (xy[:, 0] < view.width - 4) & (xy[:, 1] >= 4) & (xy[:, 1] < view.height - 4)
    return xy, inside


def _focal(view: View) -> float:
    p = _scene(view).params
    return p.focal_wide * view.zoom * view.width / p.width


def _object_at(p: sim.SimParams, t: float) -> tuple[float, float]:
    lon, lat, _r, amplitude, period = p.swinging_object
    return lon + amplitude * math.sin(2 * math.pi * t / period), lat


def _defocus(p: Any, view: View, sharp_at: float) -> float:
    if view.lens is None or not getattr(p, "focus", None):
        return 0.0
    return p.focus_blur_px * view.zoom * abs(view.lens - sharp_at) * view.width / 800.0


def _smear(view: View) -> float:
    p = _scene(view).params
    return math.hypot(view.smear, _defocus(p, view, getattr(p, "focus_scenery", 0.0)))


_POINTS: dict[Any, tuple[np.ndarray, np.ndarray]] = {}


def _points(view: View) -> tuple[np.ndarray, np.ndarray]:
    """Numbers and pixels of everything a feature detector would find in the view."""
    swings = _scene(view).params.swinging_object is not None
    key = (view.world, view.pan, view.tilt, view.ln_zoom, view.time_s if swings else 0, view.smear, view.lens,
           view.width, view.height)
    found = _POINTS.get(key)
    if found is None:
        if len(_POINTS) > 256:
            _POINTS.clear()
        found = _POINTS[key] = _landmarks(view)
    if view.covered is None:
        return found
    ids, xy = found
    covered = np.array(view.covered)
    cell = (xy[:, 1] * ROWS / view.height).astype(int) * COLS + (xy[:, 0] * COLS / view.width).astype(int)
    free = covered[cell] == 0
    # what covers the picture is itself something to match, at the same pixels in every picture
    # (burnt-in text, a drop); a smooth patch is not
    marks = np.flatnonzero((covered > 0) & (covered < (1 << len(SAMPLES) ** 2) - 1))
    mark_ids = (np.int64(MARK) << 56) | (marks.astype(np.int64) << 16) | covered[marks].astype(np.int64)
    mark_xy = np.stack([(marks % COLS + 0.5) * view.width / COLS, (marks // COLS + 0.5) * view.height / ROWS], 1)
    return np.concatenate([ids[free], mark_ids]), np.concatenate([xy[free], mark_xy])


def _as_changed(scene: _Scene, ids: np.ndarray, lon: np.ndarray, lat: np.ndarray, around: float) -> tuple[np.ndarray, np.ndarray]:
    """What a test painted into the panorama: a point keeps its number while its surroundings are
    as before, gets another one where they are changed in part, and is gone under smooth snow."""
    usual = scene.usual_level
    if usual is None:
        return ids, np.ones(len(ids), bool)
    rows, cols = scene.panorama.shape[:2]
    per_lon = cols / (scene.lon_range[1] - scene.lon_range[0])
    per_lat = rows / (scene.lat_range[1] - scene.lat_range[0])
    looks = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x = ((lon + dx * around - scene.lon_range[0]) * per_lon).astype(int).clip(0, cols - 1)
            y = ((scene.lat_range[1] - lat - dy * around) * per_lat).astype(int).clip(0, rows - 1)
            level = scene.panorama[y, x, 1].astype(int)
            looks.append(np.where(level >= WHITE, 9, np.where(np.abs(level - usual) < CHANGED, 0, 1 + level // 32)))
    look = np.stack(looks)
    number = (look * (10 ** np.arange(9))[:, None]).sum(axis=0)
    other = (_mix(ids, number) & np.uint64((1 << 56) - 1)).astype(np.int64) | (ids >> 56 << 56)
    return np.where(number == 0, ids, other), ~(look == 9).all(axis=0)


def _landmarks(view: View) -> tuple[np.ndarray, np.ndarray]:
    scene = _scene(view)
    p, f, octave = scene.params, _focal(view), view.ln_zoom / math.log(2)
    half = math.degrees(math.atan(math.hypot(view.width, view.height) / 2 / f)) + 1
    numbers, pixels = [], []
    for level in range(max(0, int(octave) - 2), int(octave) + 3):
        step = SPACING / 2 ** level
        t0, t1 = max(-88.0, view.tilt - half), min(88.0, view.tilt + half)
        narrow = max(0.05, min(math.cos(math.radians(t0)), math.cos(math.radians(t1))))
        half_pan = min(180.0, half / narrow)
        i = np.arange(math.floor((view.pan - half_pan) / step), math.ceil((view.pan + half_pan) / step) + 1)
        j = np.arange(math.floor(t0 / step), math.ceil(t1 / step) + 1)
        if p.pan_endless:
            around = round(360 / step)
            i, step_pan = np.unique(i % around), 360 / around
        else:
            step_pan = step
        ii, jj = (a.ravel() for a in np.meshgrid(i, j))
        r = _mix(ii, jj, level, scene.key)
        # whole numbers from the hash: place inside its lattice cell and its own zoom
        part = [((r >> np.uint64(s)) % np.uint64(997)).astype(np.float64) / 997.0 for s in (0, 16, 32)]
        lon, lat = (ii + part[0]) * step_pan, (jj + part[1]) * step
        keep = np.abs(octave - (level + part[2] - 0.5)) < OCTAVES
        if p.pan_endless:
            lon = np.where(lon >= 180, lon - 360, lon)
        else:
            keep &= (lon >= scene.lon_range[0]) & (lon <= scene.lon_range[1])
        keep &= (lat >= scene.lat_range[0]) & (lat <= scene.lat_range[1])
        if p.blind_pan_sector:
            a, b = sorted(p.blind_pan_sector)
            keep &= ~((lon >= a) & (lon <= b))
        blind = p.zoom_blind_region
        if blind and view.zoom >= blind[3]:
            keep &= (lon - blind[0]) ** 2 + (lat - blind[1]) ** 2 > blind[2] ** 2
        ids = ((r & np.uint64((1 << 56) - 1)).astype(np.int64) | (np.int64(level) << 56))[keep]
        lon, lat = lon[keep], lat[keep]
        ids, free = _as_changed(scene, ids, lon, lat, SURROUNDINGS / 2 ** level)
        if p.swinging_object:
            olon, olat = _object_at(p, view.time_s)
            radius = p.swinging_object[2]
            free &= (lon - olon) ** 2 + (lat - olat) ** 2 > radius ** 2
        xy, inside = _project(lon, lat, view, f)
        numbers.append(ids[free & inside])
        pixels.append(xy[free & inside])
        if p.swinging_object:  # its own points swing with it
            # finer texture than the scenery: about 25 points at 1x, 200 at 3.5x, as in the drawn world
            fine = step / 2
            n = math.ceil(radius / fine)
            grid = np.arange(-n, n + 1)
            gi, gj = (q.ravel() for q in np.meshgrid(grid, grid))
            r = _mix(gi, gj, level, OBJECT)
            part = [((r >> np.uint64(s)) % np.uint64(997)).astype(np.float64) / 997.0 for s in (0, 16, 32)]
            gx, gy = (gi + part[0] - 0.5) * fine, (gj + part[1] - 0.5) * fine
            on = (gx ** 2 + gy ** 2 < radius ** 2) & (np.abs(octave - (level + part[2] - 0.5)) < OCTAVES)
            xy, inside = _project(olon + gx[on], olat + gy[on], view, f)
            numbers.append(((np.int64(OBJECT + level) << 56) | np.flatnonzero(on).astype(np.int64))[inside])
            pixels.append(xy[inside])
    ids, xy = np.concatenate(numbers), np.concatenate(pixels)
    smear = _smear(view)
    if smear > 0.3:  # fine detail goes first
        n = int(len(ids) / (1 + smear ** 2))
        ids, xy = ids[:n], xy[:n]
    order = np.argsort(ids, kind="stable")[:MAX_POINTS]
    return ids[order], xy[order]


# ------------------------------------------------------------------ chance and shake
_SHAKE = random.Random(99)


def _seed() -> int:
    return int(os.environ.get("PTZ_TEST_SEED") or 0)


def _chance(what: int, a: View, b: View, n: int) -> list[float]:
    """The error (-1..1) of comparing exactly these two pictures. Asking again gives the same
    answer, as with real matching, and it does not matter who asks first."""
    r = random.Random((((_seed() << 20 | a.serial) << 20 | b.serial) << 4) | what)
    return [2 * r.random() - 1 for _ in range(n)]


def _exact(x: float) -> float:
    """Ten digits. Sine and matrix products differ between processors in the last of sixteen
    digits; the stand-in hands over the same number everywhere. ``PTZ_TEST_SHAKE`` puts a
    difference back in, to prove that nothing decides on it."""
    shake = float(os.environ.get("PTZ_TEST_SHAKE") or 0)
    x = float(f"{x:.9e}") if abs(x) > 1e-14 else 0.0
    return x * (1 + shake * (2 * _SHAKE.random() - 1)) if shake else x


# ------------------------------------------------------------------ what replaces the eyes
def _features(self: al.FeatureAligner, image: np.ndarray) -> al.Features:
    if image is None or image.size == 0:
        raise ValueError("image must not be empty")
    view = _decode(image)
    h, w = image.shape[:2]
    return _features_of(view, w, h, self.method)


def _features_of(view: View | None, w: int, h: int, method: str) -> al.Features:
    ids, xy = _points(view) if view is not None else (np.zeros(0, np.int64), np.zeros((0, 2)))
    if not len(ids):
        return al.Features(np.zeros((0, 2), np.float32), np.zeros(0, np.float32), None, w, h, method)
    code = np.frombuffer(_code_of(view).to_bytes(CODE_BYTES, "big"), np.uint8)
    number = ids.astype("<i8").view(np.uint8).reshape(-1, 8)
    descriptors = np.concatenate([number, np.broadcast_to(code, (len(ids), len(code)))], 1).astype(np.uint8)
    return al.Features(xy.astype(np.float32), np.full(len(ids), 4.0, np.float32), descriptors, w, h, method)


def _numbers(descriptors: np.ndarray) -> np.ndarray:
    if descriptors.ndim != 2 or descriptors.shape[1] != 8 + CODE_BYTES:
        raise NotASimulatorPicture("features that were not found in a picture of the simulated camera")
    return np.ascontiguousarray(descriptors[:, :8].astype(np.uint8)).view("<i8").ravel()


def _view_of(f: al.Features) -> View | None:
    if f.descriptors is None or not len(f):
        return None
    _numbers(f.descriptors)
    return _unpack(int.from_bytes(f.descriptors[0, 8:].astype(np.uint8).tobytes(), "big"), f.width, f.height)


def _pairs(ref: np.ndarray, cur: np.ndarray) -> list[Any]:
    same, i, j = np.intersect1d(_numbers(ref), _numbers(cur), return_indices=True)
    a, b = (_unpack(int.from_bytes(d[0, 8:].astype(np.uint8).tobytes(), "big"), 0, 0) for d in (ref, cur))
    apart = math.hypot(a.pan - b.pan, a.tilt - b.tilt) + 10 * abs(a.ln_zoom - b.ln_zoom)
    share = FOUND_AGAIN + (1 - FOUND_AGAIN) * max(0.0, 1 - apart / SAME_VIEW_DEG)
    again = ((same % 1009) < share * 1009) | (same >> 56 >= OBJECT)
    i, j = i[again], j[again]
    return [cv2.DMatch(int(a), int(b), 100.0) for a, b in zip(i, j)]


def _match(self: al.FeatureAligner, ref: al.Features, cur: al.Features) -> list[Any]:
    if ref.descriptors is None or cur.descriptors is None or len(ref) < 2 or len(cur) < 2:
        return []
    rule = getattr(_NOW, "rule", None)
    if rule is not None and rule.nothing:
        return []
    return _pairs(ref.descriptors, cur.descriptors)


def _ratio_matches(ref: np.ndarray, cur: np.ndarray, ratio: float) -> list[Any]:
    return _pairs(ref, cur)


def _intrinsics(view: View) -> np.ndarray:
    return geo.intrinsics(_focal(view), view.width, view.height)


def _true_homography(a: View, b: View) -> np.ndarray:
    h = geo.homography_between((a.pan, a.tilt), (b.pan, b.tilt), _intrinsics(a), _intrinsics(b))
    return h / h[2, 2]


def _apply(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    q = np.c_[points, np.ones(len(points))] @ h.T
    return q[:, :2] / q[:, 2:]


def _about_centre(view_w: float, view_h: float, *, scale: float = 1.0, turn_deg: float = 0.0, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    c, s = scale * math.cos(math.radians(turn_deg)), scale * math.sin(math.radians(turn_deg))
    x, y = view_w / 2, view_h / 2
    return np.array([[c, -s, x + dx - c * x + s * y], [s, c, y + dy - s * x - c * y], [0.0, 0.0, 1.0]])


def _fit(self: al.FeatureAligner, ref: al.Features, cur: al.Features, points_ref: np.ndarray, points_cur: np.ndarray,
         threshold: float) -> tuple[np.ndarray, np.ndarray, str]:
    a, b = _view_of(ref), _view_of(cur)
    pr, pc = np.asarray(points_ref, float), np.asarray(points_cur, float)
    e = _chance(1, a, b, 4)
    # about what RANSAC leaves in the small test world: 0.15 px, 0.06 % scale, 0.03 deg roll
    error = _about_centre(b.width, b.height, scale=1 + 6e-4 * e[2], turn_deg=0.03 * e[3], dx=0.15 * e[0], dy=0.15 * e[1])
    scenery = error @ _true_homography(a, b)
    rule = getattr(_NOW, "rule", None)
    if rule is not None and rule.warp is not None:
        scenery = rule.warp(b) @ scenery

    def agreeing(h: np.ndarray) -> np.ndarray:
        return np.hypot(*(_apply(h, pr) - pc).T) <= threshold

    # RANSAC follows whatever most points agree on: the scenery, or a swinging object, or
    # something that sticks to the lens
    best, mask = scenery, agreeing(scenery)
    if 2 * int(mask.sum()) < len(pr):
        dx, dy = np.median(pc[~mask] - _apply(scenery, pr[~mask]), axis=0)
        sticking = np.diag([b.width / a.width, b.height / a.height, 1.0])
        for other in (np.array([[1.0, 0, dx], [0, 1.0, dy], [0, 0, 1.0]]) @ scenery, sticking):
            m = agreeing(other)
            if m.sum() > mask.sum():
                best, mask = other, m
    best, mask = _as_the_points_say(best, mask, pr, pc, threshold, e[:2])
    if rule is not None and rule.keep is not None:
        have = np.flatnonzero(mask)
        if len(have) < rule.keep:
            raise RuleError(f"{rule}: only {len(have)} points of this pair agree")
        mask = np.zeros(len(pr), bool)
        mask[have[np.arange(rule.keep) * len(have) // max(1, rule.keep)]] = True
    out = np.array([[_exact(x) for x in row] for row in best / best[2, 2]])
    return out, mask.astype(np.uint8).reshape(-1, 1), "homography"


def _as_the_points_say(h: np.ndarray, mask: np.ndarray, pr: np.ndarray, pc: np.ndarray, threshold: float,
                       chance: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """``h`` comes from the views, not from the points. Points that somebody spoiled on their way
    (rounded, moved, stretched) must spoil the result as they would spoil a real one: what they
    have in common goes into it, and the rest makes it less exact."""
    if not mask.any():
        return h, mask
    where = _apply(h, pr[mask])
    off = pc[mask] - where
    if float(np.median(np.hypot(*off.T))) <= POINTS_MAY_BE_OFF_PX:
        return h, mask
    shift = np.median(off, axis=0)
    turn = np.eye(3)
    if int(mask.sum()) >= 12:  # enough points to tell a stretch or a turn from a shift
        middle = where.mean(axis=0)
        found = np.linalg.lstsq(np.c_[where - middle, np.ones(len(where))], off, rcond=None)[0]
        turn[:2, :2] += found[:2].T
        shift = found[2] + middle - turn[:2, :2] @ middle
    turn[:2, 2] = shift
    left = float(np.median(np.hypot(*(pc[mask] - _apply(turn @ h, pr[mask])).T)))
    if left > POINTS_MAY_BE_OFF_PX:
        turn[:2, 2] += left * np.array(chance)
    h = turn @ h
    return h, np.hypot(*(_apply(h, pr) - pc).T) <= threshold


def _flow(a: View, b: View, x: float, y: float) -> tuple[float, float]:
    """How far the scenery at pixel (x, y) moved from view ``a`` to view ``b``."""
    q = _true_homography(a, b) @ np.array([x, y, 1.0])
    if q[2] <= 1e-6:
        return float(a.width), float(a.height)
    return _exact(q[0] / q[2]) - x, _exact(q[1] / q[2]) - y


def _sharpness(img: np.ndarray) -> float:
    view = _decode(img)
    if view is None:
        return 0.3
    return 45.0 * min(1.0, len(_points(view)[0]) / 120.0) / (1 + 2 * _smear(view) ** 2)


def _two(ga: np.ndarray, gb: np.ndarray) -> tuple[View | None, View | None]:
    return _decode(ga), _decode(gb)


def _swinging(ids: np.ndarray) -> np.ndarray:
    kind = ids >> 56
    return (kind >= OBJECT) & (kind < MARK)


def _phase_shift(ga: np.ndarray, gb: np.ndarray) -> tuple[float, float, float]:
    a, b = _two(ga, gb)
    if a is None or b is None:
        return 0.0, 0.0, 0.0
    dx, dy = _flow(a, b, a.width / 2, a.height / 2)
    ids = _points(a)[0]
    shimmer = _scene(a).params.shimmer_region
    if len(ids) < 8 or float(_swinging(ids).mean()) > 0.5 or math.hypot(dx, dy) >= a.width / 3:
        response = 0.02
    elif shimmer and math.hypot(a.pan - shimmer[0], a.tilt - shimmer[1]) < shimmer[2]:
        response = 0.45
    else:
        response = 0.97
    e = _chance(2, a, b, 2)
    return dx + 0.03 * e[0], dy + 0.03 * e[1], response


def _cell_motion(ga: np.ndarray, gb: np.ndarray) -> list[dict[str, Any]]:
    a, b = _two(ga, gb)
    cells = settle._cells(ga.shape)
    if a is None or b is None:
        return [{"cx": cx, "cy": cy, "reliable": False, "std": 0.0} for _ys, _xs, cx, cy in cells]
    ids, xy = _points(a)
    same = np.isin(ids, _points(b)[0]) if b.covered is not None or a.covered is not None else np.ones(len(ids), bool)
    ids, xy = ids[same], xy[same]
    swinging, e = _swinging(ids), _chance(3, a, b, 2 * len(cells))
    out = []
    for n, (ys, xs, cx, cy) in enumerate(cells):
        here = (xy[:, 0] >= xs.start) & (xy[:, 0] < xs.stop) & (xy[:, 1] >= ys.start) & (xy[:, 1] < ys.stop)
        dx, dy = _flow(a, b, cx + a.width / 2, cy + a.height / 2)
        points = int(here.sum())
        clear = (points >= 2 and math.hypot(dx, dy) < a.width / 12
                 and int((here & swinging).sum()) <= 0.3 * points)
        out.append({"cx": cx, "cy": cy, "dx": dx + 0.05 * e[2 * n], "dy": dy + 0.05 * e[2 * n + 1],
                    "response": 0.9 if clear else 0.1, "std": 30.0, "reliable": clear})
    return out


def _cell_sharpness_change(a: np.ndarray, b: np.ndarray, cells: list[dict[str, Any]]) -> float:
    sa, sb = _sharpness(a), _sharpness(b)
    return (sb - sa) / max(sa, settle.SHARPNESS_FLOOR)


def _dense_compare(a: np.ndarray, b: np.ndarray, width: int = 0) -> dict[str, Any]:
    va, vb = _two(a, b)
    if va is None or vb is None or min(len(_points(va)[0]), len(_points(vb)[0])) < 12:
        return {"textured": False, "std": [0.0, 0.0]}
    dx, dy = _flow(va, vb, va.width / 2, va.height / 2)
    shift = math.hypot(dx, dy)
    return {"textured": True, "ncc0": max(0.0, 0.97 - shift / 30 - 2.25 * abs(va.ln_zoom - vb.ln_zoom)), "dx": dx, "dy": dy,
            "response": 0.8 if shift < va.width / 3 else 0.02}


def _whole(img: np.ndarray, frac: float = 0.0) -> np.ndarray:
    return img  # a cut-out would lose the code; the shift is asked for at the centre anyway


def _centre_features(img: np.ndarray) -> int:
    view = _decode(img)
    if view is None:
        return 0
    xy = _points(view)[1]
    # ORB finds about four corners where the lattice has one point
    return 4 * int(((np.abs(xy[:, 0] - view.width / 2) < view.width / 8)
                    & (np.abs(xy[:, 1] - view.height / 2) < view.height / 8)).sum())


def _focus_sharpness(image: np.ndarray, rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)) -> float:
    view = _decode(image)
    if view is None:
        return 0.0
    if len(_points(view)[0]) < MIN_POINTS:
        return 1.0  # nothing there to focus on: the same at every position of the lens
    p = _scene(view).params
    near = getattr(p, "focus_near_object", None)
    total, f = 0.0, _focal(view)
    places = [(rect[0] + (rect[2] - rect[0]) * (i + 0.5) / 5, rect[1] + (rect[3] - rect[1]) * (j + 0.5) / 5)
              for i in range(5) for j in range(5)]
    for x, y in places:
        sharp_at = getattr(p, "focus_scenery", 0.0)
        if near is not None:
            lon, lat = geo.pan_tilt_of(geo.pixel_to_direction(x * view.width, y * view.height, (view.pan, view.tilt), f,
                                                              view.width, view.height))
            if (lon - near[0]) ** 2 + (lat - near[1]) ** 2 <= near[2] ** 2:
                sharp_at = near[3]
        total += 1.0 / (1 + 2 * (view.smear ** 2 + _defocus(p, view, sharp_at) ** 2))
    return _exact(40.0 * total / len(places))


def _blur(image: np.ndarray) -> float:
    """As real pictures: 0.22 when sharp, and never below the limit from 1.5 px of blur on."""
    view = _decode(image)
    if view is None:
        return 1.0
    return _exact(1.0 - 0.78 / (1 + 0.17 * _smear(view) ** 2))


# ------------------------------------------------------------------ the simulated camera
_SERIAL = [0]


def _panorama(lon_range: tuple[float, float], lat_range: tuple[float, float], deg_per_px: float, seed: int = 0) -> np.ndarray:
    """Nothing is drawn: one level (without memory), as large as the drawn one would be. What a
    test paints into a copy counts (``_as_changed``)."""
    size = [max(48, math.ceil((b - a) / deg_per_px)) for a, b in (lat_range, lon_range)]
    return np.broadcast_to(np.uint8(100), (size[0], size[1], 3))


def _register(world: sim.SimWorld) -> int:
    known = getattr(world, "_standin", None)
    if known is None or known[0] is not world.params or known[1] is not world.panorama or known[2] not in _SCENES:
        scene = _Scene(world.params, tuple(world.lon_range), tuple(world.lat_range), world.panorama)
        number = scene.number
        _SCENES[number] = scene
        world._standin = known = (world.params, world.panorama, number)
    return known[2]


def _render(self: sim.SimWorld, pan: float, tilt: float, zoom: float, *, noise: bool = True, t: float = 0.0,
            lens: float | None = None) -> np.ndarray:
    p = self.params
    if noise:
        _SERIAL[0] += 1
    # rounded here once, so that the picture and what is calculated from it agree
    view = _unpack(_code_of(View(_register(self), geo.wrap_deg(pan) if p.pan_endless else pan, tilt, math.log(zoom), t, 0.0,
                                 lens if getattr(p, "focus", None) else None, _SERIAL[0] if noise else 0, p.width, p.height)),
                   p.width, p.height)
    return _draw(view, LEVELS if len(_points(view)[0]) >= MIN_POINTS else PLAIN_LEVELS)


def _smeared(self: sim.SimWorld, img: np.ndarray, sigma: float) -> np.ndarray:
    view = _decode(img)
    if view is None:
        return img
    view = _unpack(_code_of(replace(view, smear=math.hypot(view.smear, sigma))), view.width, view.height)
    return _draw(view, LEVELS if len(_points(view)[0]) >= MIN_POINTS else PLAIN_LEVELS)


# ------------------------------------------------------------------ chosen errors
_NOW = threading.local()
KINDS = ("align", "localize", "read")


class Rule:
    """One chosen error: when it happens (:meth:`Vision.on`) and what happens (the methods)."""

    def __init__(self, kind: str, nth: int | tuple[int, ...] | range | None, conditions: dict[str, Any]) -> None:
        self.kind, self.conditions = kind, conditions
        self.nth = (nth,) if isinstance(nth, int) else None if nth is None else tuple(nth)
        self.action = ""
        self.calls = self.fired = self.effect = 0
        self.nothing = False
        self.offset: tuple[float, float, float] | None = None
        self.keep: int | None = None
        self.warp: Callable[[View], np.ndarray] | None = None
        self.frame: Callable[[Any, Any], Any] | None = None

    def __str__(self) -> str:
        when = "".join(f", {k}={v!r}" for k, v in ({"nth": self.nth} | self.conditions).items() if v is not None)
        return f'on("{self.kind}"{when}).{self.action or "(no error chosen)"}'

    def _does(self, action: str, kinds: tuple[str, ...]) -> Rule:
        if self.kind not in kinds:
            raise RuleError(f'{action} is not an error of "{self.kind}"')
        self.action = f"{self.action}.{action}" if self.action else action
        return self

    # comparisons ("align": one pair of pictures, "localize": all pairs of one search)
    def miss(self) -> Rule:
        """No match."""
        self.nothing = True
        return self._does("miss()", ("align", "localize"))

    def wrong(self, pan: float = 0.0, tilt: float = 0.0, zoom: float = 1.0, inliers: int | None = None) -> Rule:
        """The picture is taken for one taken so many degrees beside: a good-looking match with a
        reference near the wrong place, none elsewhere."""
        self.offset, self.keep = (pan, tilt, math.log(zoom)), inliers
        return self._does(f"wrong(pan={pan}, tilt={tilt}, zoom={zoom}, inliers={inliers})", ("align", "localize"))

    def shift(self, px: float = 0.0, py: float = 0.0) -> Rule:
        """The match is off by so many pixels."""
        self.warp = lambda v: _about_centre(v.width, v.height, dx=px, dy=py)
        return self._does(f"shift(px={px}, py={py})", ("align", "localize"))

    def rotate(self, deg: float) -> Rule:
        """The match is turned about the picture centre."""
        self.warp = lambda v: _about_centre(v.width, v.height, turn_deg=deg)
        return self._does(f"rotate({deg})", ("align", "localize"))

    def scale(self, factor: float) -> Rule:
        """The match is larger by this factor."""
        self.warp = lambda v: _about_centre(v.width, v.height, scale=factor)
        return self._does(f"scale({factor})", ("align", "localize"))

    def inliers(self, n: int) -> Rule:
        """Only so many of the matched points agree."""
        self.keep = n
        return self._does(f"inliers({n})", ("align", "localize"))

    # frames
    def late(self, frames: int = 0, seconds: float = 0.0) -> Rule:
        """The camera hands out its picture of ``frames`` reads ago once more, or one ``seconds`` older."""
        if bool(frames) == bool(seconds):
            raise RuleError("late() needs either frames or seconds")
        self.frame = lambda source, frame: source._standin_frames[-frames] if frames else source._standin_again(seconds)
        return self._does(f"late(frames={frames}, seconds={seconds})", ("read",))

    def smear(self, sigma: float) -> Rule:
        """The picture is smeared (Gaussian, px)."""
        self.frame = lambda source, frame: source.camera.world.smear(frame.image, sigma)
        return self._does(f"smear({sigma})", ("read",))

    def plain(self) -> Rule:
        """The picture shows nothing."""
        self.frame = lambda source, frame: plain(frame.image)
        return self._does("plain()", ("read",))

    def dark(self) -> Rule:
        """The picture is dark."""
        self.frame = lambda source, frame: dark(frame.image)
        return self._does("dark()", ("read",))

    def _wanted(self, views: dict[str, View | None]) -> bool:
        """Counts the calls that meet the conditions and says whether this is one to spoil."""
        for name, want in self.conditions.items():
            view = views.get(name.split("_", 1)[0])
            what = name.split("_", 1)[1]
            if view is None:
                return False
            if what == "zoom_above" and not view.zoom > want:
                return False
            if what == "zoom_below" and not view.zoom < want:
                return False
            if what == "near" and geo.angular_distance((view.pan, view.tilt), (want[0], want[1])) > want[2]:
                return False
        self.calls += 1
        if self.nth is not None and self.calls not in self.nth:
            return False
        self.fired += 1
        return True


class Vision:
    """The errors a test chooses. Without any the stand-in only has its small seeded error."""

    def __init__(self) -> None:
        self.rules: list[Rule] = []

    def on(self, kind: str, nth: int | tuple[int, ...] | range | None = None, **conditions: Any) -> Rule:
        """Choose when an error happens. ``kind``: "align" (one comparison), "localize" (one search
        in the map), "read" (one frame). ``nth``: which of the calls that meet the conditions, from 1.
        Conditions: ``cur_zoom_above``, ``cur_zoom_below``, ``cur_near=(pan, tilt, deg)`` and, for
        comparisons, the same with ``ref_``: the true view, not what the program believes."""
        if kind not in KINDS:
            raise RuleError(f"unknown kind {kind!r}: one of {', '.join(KINDS)}")
        sides = ("cur", "ref") if kind == "align" else ("cur",)
        allowed = {f"{s}_{c}" for s in sides for c in ("zoom_above", "zoom_below", "near")}
        if set(conditions) - allowed:
            raise RuleError(f"unknown condition for {kind!r}: {', '.join(sorted(set(conditions) - allowed))}")
        rule = Rule(kind, nth, conditions)
        self.rules.append(rule)
        return rule

    def _pick(self, kind: str, views: dict[str, View | None]) -> Rule | None:
        wanted = [r for r in self.rules if r.kind == kind and r._wanted(views)]
        return wanted[0] if wanted else None

    def check(self) -> None:
        """Every chosen error must have happened: a test must not pass because nothing was tested."""
        for r in self.rules:
            if not r.action:
                raise RuleError(f"{r}: no error chosen")
            wanted = len(r.nth) if r.nth is not None else 1
            if r.fired < wanted:
                raise RuleError(f"{r} happened {r.fired} of {wanted} times ({r.calls} calls met the conditions)")
            if (r.offset or r.warp or r.keep is not None) and not r.effect:
                raise RuleError(f"{r} never changed a match: the reference does not show that place")


_VISION: list[Vision] = [Vision()]


def _spoiled_align(self: al.FeatureAligner, ref: al.Features, cur: al.Features, anchor: tuple[float, float]) -> Any:
    outer = getattr(_NOW, "search", None)
    rule = None
    if _VISION[0].rules:
        rule = _VISION[0]._pick("align", {"ref": _view_of(ref), "cur": _view_of(cur)}) or outer
    if rule is None:
        return _REAL["_align_features"](self, ref, cur, anchor)
    view = _view_of(cur)
    if view is not None and rule.offset is not None:
        pan, tilt, ln_zoom = rule.offset
        moved = replace(view, pan=view.pan + pan, tilt=max(-89.0, min(89.0, view.tilt + tilt)), ln_zoom=view.ln_zoom + ln_zoom)
        cur = _features_of(moved, cur.width, cur.height, cur.method)
    if view is not None and rule.warp is not None:
        cur = replace(cur, points=_apply(rule.warp(view), cur.points).astype(np.float32))
    _NOW.rule = rule
    try:
        out = _REAL["_align_features"](self, ref, cur, anchor)
    finally:
        _NOW.rule = None
    if out[0].inliers:
        rule.effect += 1
    return out


def _spoiled_localize(*args: Any, **kwargs: Any) -> Any:
    rule = None
    if any(r.kind == "localize" for r in _VISION[0].rules):
        picture = next((a for a in args[2:] if isinstance(a, np.ndarray)), None)
        rule = _VISION[0]._pick("localize", {"cur": _decode(picture) if picture is not None else None})
    if rule is None:
        return _REAL["localize"](*args, **kwargs)
    before, _NOW.search = getattr(_NOW, "search", None), rule
    try:
        return _REAL["localize"](*args, **kwargs)
    finally:
        _NOW.search = before


def _spoiled_read(self: sim.SimulatedFrameSource) -> Any:
    frame = _REAL["read"](self)
    kept = self.__dict__.setdefault("_standin_frames", [])
    rules = _VISION[0].rules
    if any(r.kind == "read" for r in rules):
        def again(seconds: float) -> np.ndarray:
            camera = self.camera
            t = frame.t_received - camera.params.latency_s - seconds
            return camera.world.render(*camera.pose_at(t), t=t)

        self._standin_again = again
        rule = _VISION[0]._pick("read", {"cur": _decode(frame.image)})
        if rule is not None:
            try:
                frame.image = rule.frame(self, frame)
            except IndexError:
                raise RuleError(f"{rule}: there is no frame that old") from None
            except AttributeError:
                if rule.frame is None:
                    raise RuleError(f"{rule}: no error chosen") from None
                raise
    kept.append(frame.image)
    del kept[:-8]
    return frame


# ------------------------------------------------------------------ switching
_REAL: dict[str, Any] = {}
_UNDO: list[tuple[Any, str, Any]] = []


def _swap(old: Any, new: Any) -> None:
    """Replace a function in every module that imported it by name, tests included."""
    for module in list(sys.modules.values()):
        names = getattr(module, "__dict__", None)
        if type(names) is dict and names is not globals():
            for attribute in [k for k, v in list(names.items()) if v is old]:
                names[attribute] = new


def install() -> Vision:
    """Replace the eyes of the package. Returns the object that chooses errors."""
    if _UNDO:
        raise RuntimeError("the stand-in is already installed")
    aligner, functions = al.FeatureAligner, []

    def method(owner: Any, name: str, new: Any) -> None:
        _REAL[name] = getattr(owner, name)
        _UNDO.append((owner, name, _REAL[name]))
        setattr(owner, name, new)

    method(aligner, "_detect" if hasattr(aligner, "_detect") else "extract", _features)
    method(aligner, "_match", _match)
    method(aligner, "_fit", _fit)
    method(aligner, "_align_features", _spoiled_align)
    method(sim.SimWorld, "render", _render)
    method(sim.SimWorld, "smear", _smeared)
    method(sim.SimulatedFrameSource, "read", _spoiled_read)
    functions += [(settle, "sharpness", _sharpness), (settle, "_phase_shift", _phase_shift),
                  (settle, "cell_motion", _cell_motion), (settle, "_cell_sharpness_change", _cell_sharpness_change),
                  (guard, "dense_compare", _dense_compare), (setup_stage, "centre_features", _centre_features),
                  (setup_stage, "_centre", _whole), (sim, "make_panorama", _panorama), (mapping, "localize", _spoiled_localize)]
    if hasattr(al, "ratio_matches"):
        functions.append((al, "ratio_matches", _ratio_matches))
    try:
        from image_guided_ptz import focus
    except ImportError:
        pass
    else:
        functions.append((focus, "sharpness", _focus_sharpness))
    try:
        from image_guided_ptz import learning
    except ImportError:
        pass
    else:
        functions.append((learning, "blur", _blur))
    for module, name, new in functions:
        old = getattr(module, name)
        if name == "localize":
            _REAL[name] = old
        _UNDO.append((None, name, (new, old)))
        _swap(old, new)
    _VISION[0] = Vision()
    restart()
    return _VISION[0]


def uninstall() -> None:
    """Put the real functions back."""
    while _UNDO:
        owner, name, old = _UNDO.pop()
        if owner is None:
            _swap(*old)
        else:
            setattr(owner, name, old)
    _VISION[0] = Vision()


def is_installed() -> bool:
    return bool(_UNDO)


def restart() -> None:
    """Start chance again: what a picture's small error is must not depend on what ran before."""
    _SERIAL[0] = 0
    _SHAKE.seed(99)


@contextmanager
def installed(seed: int | None = None) -> Iterator[Vision]:
    """The stand-in for a block of code; chosen errors are checked at its end.

    ``seed``: another run of chance (motor scatter and picture errors), as ``PTZ_TEST_SEED``."""
    before = os.environ.get("PTZ_TEST_SEED")
    if seed is not None:
        os.environ["PTZ_TEST_SEED"] = str(seed)
    try:
        vision = install()
        try:
            yield vision
            vision.check()
        finally:
            uninstall()
    finally:
        if before is not None:
            os.environ["PTZ_TEST_SEED"] = before
        elif seed is not None:
            del os.environ["PTZ_TEST_SEED"]


@contextmanager
def chosen_errors() -> Iterator[Vision]:
    """Fresh rules for one test while the stand-in stays installed."""
    if not _UNDO:
        raise RuntimeError("the stand-in is not installed")
    vision = _VISION[0] = Vision()
    try:
        yield vision
        vision.check()
    finally:
        _VISION[0] = Vision()


def vision_fixture() -> Any:
    """The pytest fixture ``vision``: installs the stand-in if it is not, checks the chosen errors."""
    import pytest

    @pytest.fixture
    def vision() -> Iterator[Vision]:
        with chosen_errors() if _UNDO else installed() as v:
            yield v

    return vision


def child_env(folder: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a child process that runs with the stand-in: ``folder`` gets a start file."""
    env = dict(os.environ if env is None else env)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sitecustomize.py").write_text("from image_guided_ptz import testing\n\ntesting.install()\n", encoding="utf-8")
    package = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([str(folder.resolve()), package, *filter(None, [env.get("PYTHONPATH")])])
    return env
