"""Automatic map improvement: further views of the same scene, learned from ordinary drives.

A setup map shows one season and one light. This module keeps an overlay beside it, in
``<data-dir>/learned/``: more pictures of mapped spots, of gaps in the map, of places and
of the home view. ``map.json``, ``places.json`` and the setup pictures are never written.
While learning is switched off the overlay is not even read by the search.

How a picture gets in (docs/decisions.md, "Automatic map improvement"):

1. A look is only considered when the *setup map* confirms its position: one strong match,
   two of its views that agree, or a short measured step from such a look. Never through a
   learned view: errors would add up from one to the next. The position must also be within
   reach of where the drive should have ended; the picture sharp, bright enough and still.
2. It is kept only as *waiting* when nothing in the map matches it well.
3. It is learned when a later look (at least ten minutes, another drive), located without
   it and from a slightly different direction, shows the same thing at the same position.
   Only points that moved along with the scene are kept: an animal or a car that has gone,
   drops on the lens and burnt-in text are not among them.
4. A learned view answers only where the setup map does not, and one that contradicts a
   strong match of the setup map is taken out.

So a single wrong picture can never change the map, and everything can be undone.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import queue
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz import limits
from image_guided_ptz.mapping import KeyframeMap, PoseMatch, match_pose
from image_guided_ptz.vision.align import FeatureAligner, Features

logger = logging.getLogger(__name__)

LEARNED_DIR = "learned"
LEARNED_FILE = "learned.json"
LOCK_FILE = "learned.lock"
PICTURE_FILE = re.compile(r"v(\d+)(_wide)?\.(jpg|npz)")  # the pictures and points of the entries

# ---- which pictures may be learned
MIN_BRIGHTNESS = 45.0  # as PATROL_MIN_BRIGHTNESS: below it even visits are not trusted
MAX_BRIGHTNESS = 225.0  # a washed-out picture
# share of the picture's fine detail that a 9 px blur does not remove (0 sharp, 1 blurred).
# 113 real pictures (autumn, snow, thaw, fog): 0.16-0.47, median 0.19-0.26; the same ones
# with a 1.5 px Gaussian or 7 px of motion blur: never below 0.42
MAX_BLUR = 0.42
MIN_FEATURES = 60  # as MIN_KEYFRAME_FEATURES of the setup
STILL_MAX_PX = 2.0  # two pictures of one look may differ by this much

# ---- when is a position confirmed
STRONG_INLIERS = 100  # as NEAR_STRONG_INLIERS: false matches of the real camera had 15-80
SUPPORT_MIN_INLIERS = 15  # as localize's minimum
SUPPORT_AGREE_DEG = 1.5
SUPPORT_MIN_SUM = 40
# further aside the match covers a strip only, and the position is stretched beyond it
SUPPORT_REACH = 0.4  # image sizes
# A turning camera at one zoom changes the scale in the middle of the picture by a known
# amount (cos^-1.5 of the turn). 90 % of the right matches on real pictures were within
# 0.02 of it (ln), and above that wrong ones went from 1 in 100 to more than 1 in 4.
STRETCH_MAX_LN = 0.02
# a drive may end up to 5 degrees plus a quarter of its length off; to learn from it, less
EXPECTED_SLACK_DEG = 6.0
# from one located picture to the next one, 70 % the same view: the calculated movement
# has to agree as well, so this may be less than for a match with an old view
CHAIN_MIN_INLIERS = 60
CHAIN_WITHIN_S = 1800.0  # the same light
CHAIN_REACH = 0.6  # image sizes
# Steps in a row without the setup map. Real pictures: of 433 views measured with at most
# one, 1 was more than 4 degrees off; of 71 measured with two or three, 34.
CHAIN_MAX_HOPS = 1
CHAIN_KEPT = 6
FIXED_PX = 2.0  # points that stay this close to their pixel while the view turns are on the lens
# ---- when is a picture worth learning
WEAK_LIMITS = (100, 200)  # inliers: below the first always weak, above the second never
WEAK_SHARE = 0.25  # of the usual number at that spot, between the two
MIN_GAIN = 1.5  # it must match the next look this much better than everything known
GAP_DISTANCE = 0.5  # image sizes to the nearest setup view: further away it closes a gap

# ---- the second look
# The matching points of the setup views that confirm a position must lie over this share of
# the picture's width. A shed, a trailer or a parked car that was moved and is free of snow
# matches strongly, from several views, and all of them are wrong together.
SPREAD_MIN = 0.5
SPREAD_TRIM = 2  # per cent on either side that do not count: a stray point is no spread
# How well the setup map located a look: not at all (it was measured by one step from a
# picture beside it), by weak views that agree, or by a strong one. The two looks together
# need 2. Two steps from the same region, or a step and weak views of it, share what is askew
# there: they agree and are wrong together. Real pictures: all views more than 4 degrees off
# were such.
BY_STEP, BY_WEAK, BY_STRONG = 0, 1, 2
PROOF = 2
CONFIRM_AFTER_S = 600.0
CONFIRM_WITHIN_S = 14 * 86400.0
CONFIRM_MIN_INLIERS = 40
# half of the right pictures differed by more than 1.5 from one look to the next, because
# the views of a setup map do (real maps: 90 % of the comparisons below 3.3)
CONFIRM_AGREE_DEG = 3.0
CONFIRM_REACH = 0.6  # image sizes between the two looks
CONFIRM_MISSES = 3  # looks at the same spot that do not show it again
CONFIRM_SHIFT = 0.1  # image sizes the view has to have turned: what is on the lens stays behind
SAME_SHARE = 0.5  # of the textured cells must be there again
CELLS = (8, 5)
CELL_MIN_POINTS = 5
CONTRADICTION_DEG = 3.0
# A learned view against a strong match of the setup map. The setup's own views disagree
# with each other by up to 7 degrees in places, so a smaller difference proves nothing and
# one of this size must be seen twice.
REJECT_DEG = 5.0
REJECT_AT_ONCE_DEG = 8.0
REJECT_DISTANCE = 0.4  # image sizes: further aside the perspective adds an error of its own

# ---- limits
MAX_ENTRIES = 96
MAX_PER_SPOT = 4
SPOT_DISTANCE = 0.35  # image sizes: closer views are of the same spot
MAX_BYTES = 64 * 1024 * 1024
MAX_WAITING = 40
MAX_HISTORY = 200
MAX_AREAS = 200
MAX_BLOCKED = 100
# An entry somebody took back is not simply learned again from the next two looks. As long as
# a picture may wait, so that whatever was wrong there has had time to go.
BLOCK_S = CONFIRM_WITHIN_S
STRAY_AFTER_S = 86400.0  # a picture no entry knows of, this old, is not being written just now
# a search near a pose tries this many learned views besides the setup's
NEAR_LEARNED = 4
LEARNED_MIN_INLIERS = 40
# image sizes between the picture and the learned view. With 0.4 the few wrong answers left on
# real pictures came from 0.32 to 0.39, with 40 to 70 points; with 0.3 there was none more
# than without learning
LEARNED_REACH = 0.3
LEARNED_AGREE_DEG = 3.0  # with a weak match of the setup map
LEARNED_SLACK_DEG = 10.0  # from the calculated position, when the caller names no limit

# ---- reference pictures of places and of the home view
REF_USUAL_HITS = 10
REF_MIN_HITS = 3
REF_WEAK_SHARE = 0.3
REF_WEAK_MIN = 40
REF_AGREE_SHARE = 0.02  # of the width
# A place is always seen from the same direction, so what is on the lens is found with a
# picture of another direction: points at the same pixel in both are painted over.
LENS_WITHIN_S = 7200.0  # a patrol comes by every hour; checked again before it is learned
LENS_APART = 0.15  # image sizes between the two directions
LENS_KEPT = 4
LENS_RADIUS_SHARE = 0.03  # of the width, painted over around such a point
LENS_MAX_SHARE = 0.4  # of the picture painted over: too little is left
LENS_MAX_LEFT = 5  # such points may still match afterwards


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def blur(image: np.ndarray) -> float:
    """0 = sharp, 1 = blurred, independent of contrast (how much detail an extra blur removes)."""
    g = (image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    out = 0.0
    for size, axis in (((9, 1), 1), ((1, 9), 0)):
        have = np.abs(np.diff(g, axis=axis))
        left = np.abs(np.diff(cv2.blur(g, size), axis=axis))
        out = max(out, 1.0 - float(np.maximum(0.0, have - left).sum()) / max(float(have.sum()), 1e-6))
    return out


@dataclass
class Look:
    """One still picture and what the drive knew about it."""

    image: np.ndarray
    utc: str
    # where the drive should have ended (map degrees), and how far off it may be
    expected: tuple[float, float] | None = None
    slack_deg: float = EXPECTED_SLACK_DEG
    # another picture of the same still view
    second: np.ndarray | None = None
    # what the drive itself found: pose, inliers, id of the learned view that matched
    found: tuple[float, float] | None = None
    inliers: int = 0
    view: str | None = None
    source: str = "drive"
    # position measured picture to picture from one the setup map located (filling gaps)
    chained: tuple[float, float] | None = None
    chain_inliers: int = 0
    chain_hops: int = 0
    # the setup view the search matched, and a clock that nobody sets (seconds)
    keyframe: int | None = None
    mono: float | None = None


@dataclass
class Recent:
    """A look the setup map located, or measured from one, for measuring the next against it."""

    image: np.ndarray
    pose: tuple[float, float]
    utc: str
    hops: int = 0  # pictures since the last one the map located strongly
    weakest: int = 0  # the fewest points on the way from there
    feats: Features | None = None
    mono: float | None = None
    sound: bool | None = True  # confirmed; None: only located, judged when it is first needed


@dataclass
class Learned:
    id: str
    kind: str  # "view", "gap", "place", "home"
    pan: float
    tilt: float
    zoom: float
    image: str  # relative to the data dir, as all files here
    taken_utc: str
    brightness: float
    reason: str
    matched: int
    usual: int | None
    place: str | None = None
    keyframe: int | None = None
    learned_utc: str = ""
    uses: int = 0
    last_used_utc: str | None = None
    features: str | None = None
    misses: int = 0
    proof: int = BY_WEAK  # how well the setup map located this very picture
    strikes: int = 0  # looks in which a strong match of the setup map said otherwise
    # reference pictures: the pair, and where the original centre lies in them
    wide_image: str | None = None
    anchor: list[float] = field(default_factory=lambda: [0.5, 0.5])
    wide_anchor: list[float] = field(default_factory=lambda: [0.5, 0.5])
    ln_scale: float = 0.0
    stamp: str = ""  # of the place or home view it belongs to; saved anew, it is void

    PUBLIC = ("id", "kind", "place", "pan", "tilt", "zoom", "keyframe", "taken_utc", "learned_utc", "brightness",
              "reason", "matched", "usual", "uses", "last_used_utc")

    def public(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.PUBLIC}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Learned:
        """TypeError or ValueError when a field is not what it should be."""
        e = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        numbers = [e.pan, e.tilt, e.zoom, e.brightness, e.ln_scale, *e.anchor, *e.wide_anchor]
        counts = [e.matched, e.uses, e.misses, e.strikes, e.proof, *(x for x in (e.usual, e.keyframe) if x is not None)]
        texts = [e.id, e.kind, e.image, e.reason, e.learned_utc, e.stamp,
                 *(x for x in (e.place, e.last_used_utc, e.features, e.wide_image) if x is not None)]
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in numbers) or \
                not all(isinstance(x, int) for x in counts) or not all(isinstance(x, str) for x in texts) or \
                len(e.anchor) != 2 or len(e.wide_anchor) != 2:
            raise TypeError(f"entry {e.id!r} has a field of the wrong type")
        for t in (e.taken_utc, e.learned_utc, e.last_used_utc):
            if t:
                _epoch(t)
        return e

    def files(self) -> list[str]:
        return [f for f in (self.image, self.features, self.wide_image) if f]


@dataclass
class Reference:
    """A picture to align on, and where the original reference's centre lies in it."""

    image: np.ndarray
    wide: np.ndarray
    anchor: tuple[float, float] = (0.5, 0.5)
    wide_anchor: tuple[float, float] = (0.5, 0.5)
    ln_scale: float = 0.0  # its zoom relative to the original
    entry: Learned | None = None  # None: the original


@dataclass(frozen=True)
class Support:
    """One view that says where a picture looks."""

    pose: tuple[float, float]
    inliers: int
    key: str
    view: Learned | None = None  # None: of the setup, or a measured step
    enough: int = STRONG_INLIERS  # points that let it stand alone
    across: np.ndarray | None = None  # of a setup view: where its points lie across the picture, 0 to 1


def confirm_position(supports: list[Support], expected: tuple[float, float] | None,
                     slack_deg: float) -> tuple[tuple[float, float], list[Support]] | None:
    """The position the views agree on, or None: one strong match, or two different views
    that agree; in reach of ``expected``, and nothing equally good that says otherwise."""
    good = sorted((s for s in supports if s.inliers >= SUPPORT_MIN_INLIERS), key=lambda s: -s.inliers)
    if not good:
        return None
    best: list[Support] = []
    for s in good:
        group = [o for o in good if geo.angular_distance(s.pose, o.pose) <= SUPPORT_AGREE_DEG]
        if sum(o.inliers for o in group) > sum(o.inliers for o in best):
            best = group
    total = sum(s.inliers for s in best)
    strong = any(limits.count("learn.strong", s.inliers, s.enough) for s in best)
    if not strong and (len(best) < 2 or not limits.count("learn.support_sum", total, SUPPORT_MIN_SUM)):
        return None
    weight = np.array([s.inliers for s in best], float)
    pan = best[0].pose[0] + float(np.average([geo.wrap_deg(s.pose[0] - best[0].pose[0]) for s in best], weights=weight))
    pose = (pan, float(np.average([s.pose[1] for s in best], weights=weight)))
    if any(s.inliers * 2 > total and limits.over("learn.contradiction", geo.angular_distance(s.pose, pose), CONTRADICTION_DEG,
                                                 strict=True) for s in good if s not in best):
        return None
    if expected is not None and limits.over("learn.expected", geo.angular_distance(expected, pose), slack_deg, strict=True):
        return None
    across = [s.across for s in best if s.across is not None]
    if across and not any(s.key == "chain" for s in best) and \
            limits.under("learn.spread", np.subtract(*np.percentile(np.concatenate(across), [100 - SPREAD_TRIM, SPREAD_TRIM])),
                         SPREAD_MIN, strict=True):
        return None
    return pose, best


class MapLearning:
    """The overlay of one setup data directory. Safe to use from several threads."""

    def __init__(self, data_dir: str | Path, m: KeyframeMap | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.dir = self.data_dir / LEARNED_DIR
        self.path = self.dir / LEARNED_FILE
        self._m = m
        self._lock = threading.RLock()  # of the state below; never held while matching
        self._file_depth = 0
        self._seen: tuple[int, int, int] | None = None  # the file as loaded: inode, mtime, size
        self._features: dict[str, Features] = {}
        self._aligner: FeatureAligner | None = None
        self._queue: queue.Queue[Callable[[], None]] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._recent: list[Recent] = []  # newest last
        self._lens: list[tuple[np.ndarray, tuple[float, float], float]] = []  # picture, direction, clock
        self._met: dict[str, float] = {}  # clock when a waiting picture was taken or first seen here
        self.listener: Callable[[dict[str, Any]], None] | None = None
        self._reset()
        self._refresh(force=True)

    # ------------------------------------------------------------- storage
    def _reset(self) -> None:
        self.enabled = False
        self._next = 1
        self._entries: list[Learned] = []
        self._waiting: list[Learned] = []
        self._areas: dict[str, dict[str, Any]] = {}
        self._usual: dict[str, list[int]] = {}
        self._history: list[dict[str, Any]] = []
        self._map_print: str | None = None
        self._blocked: list[dict[str, Any]] = []  # spots of entries that were taken back

    @property
    def m(self) -> KeyframeMap:
        if self._m is None:
            self._m = KeyframeMap.load(self.data_dir / "map")
        return self._m

    @staticmethod
    def clock() -> float:
        """Seconds that only ever run forward. A small computer without a battery clock
        may set its time by years while it runs; ten minutes must still be ten minutes."""
        return time.monotonic()

    @contextmanager
    def _change(self) -> Iterator[None]:
        """Read again, change, save: nobody else can do so in between, also not another process
        (the command line beside a running application). Objects read before are out of date."""
        with self._lock:
            if self._file_depth:
                yield
                return
            with _file_lock(self.dir / LOCK_FILE):
                self._file_depth += 1
                try:
                    self._refresh()
                    yield
                finally:
                    self._file_depth -= 1

    def _find(self, entry_id: str, among: list[Learned] | None = None) -> Learned | None:
        return next((e for e in (self._entries if among is None else among) if e.id == entry_id), None)

    def _fingerprint(self) -> str:
        poses = [(k.id, round(k.pan, 3), round(k.tilt, 3)) for k in self.m.keyframes]
        return hashlib.sha256(json.dumps([poses, self.m.width, self.m.height]).encode()).hexdigest()[:16]

    def _refresh(self, force: bool = False) -> None:
        """Read the file if somebody else changed it (another process, a second object)."""
        with self._lock:
            try:
                st = self.path.stat()
            except OSError:
                return
            if not force and self._seen == (st.st_ino, st.st_mtime_ns, st.st_size):
                return
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                entries = [Learned.from_dict(d) for d in data["learned"]]
                waiting = [Learned.from_dict(d) for d in data["waiting"]]
                enabled, following = bool(data["enabled"]), int(data["next"])
                areas, usual, history = dict(data["areas"]), dict(data["usual"]), list(data["history"])
                print_ = data.get("map")
                blocked = list(data.get("blocked", []))
                for b in blocked:
                    _epoch(b["utc"])
                    if not isinstance(b["kind"], str) or not all(isinstance(b[k], (int, float)) for k in ("pan", "tilt")):
                        raise TypeError("blocked")
                for a in areas.values():
                    if not all(isinstance(a[k], (int, float)) for k in ("pan", "tilt", "tries")) or \
                            not all(isinstance(v, (int, float)) for k in ("pan_range", "tilt_range") for v in a[k]) or \
                            not all(isinstance(a[k], str) for k in ("kind", "first_utc", "last_utc")):
                        raise TypeError("area")
                if not all(isinstance(n, int) for hits in usual.values() for n in hits) or \
                        not all(isinstance(h, dict) for h in history):
                    raise TypeError("usual or history")
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                # an unreadable file must not stop the camera: go on without it, keep it for a look
                logger.warning("map learning: %s is not readable (%s); learning is off", self.path.name, type(exc).__name__)
                self._reset()
                self._seen = None
                try:
                    self.path.replace(self.path.with_suffix(".unreadable"))
                except OSError:
                    self._seen = (st.st_ino, st.st_mtime_ns, st.st_size)  # it stays: say so once
                # the pictures are still there: their names are not used a second time
                self._next = 1 + max((int(PICTURE_FILE.fullmatch(p.name)[1]) for p in self._pictures()), default=0)  # type: ignore[index]
                return
            self._seen = (st.st_ino, st.st_mtime_ns, st.st_size)
            self.enabled, self._next = enabled, following
            self._areas, self._usual, self._history, self._map_print = areas, usual, history, print_
            self._blocked = blocked
            self._entries = [e for e in entries if all((self.data_dir / f).is_file() for f in e.files())]
            self._waiting = [e for e in waiting if all((self.data_dir / f).is_file() for f in e.files())]
            for e in self._waiting:
                self._met.setdefault(e.id, self.clock())
            if print_ is not None and (self._entries or self._waiting or self._areas) and print_ != self._fingerprint():
                # the setup was run again: positions of the old map mean nothing on the new one
                gone = [*self._entries, *self._waiting]
                self._entries, self._waiting, self._areas, self._usual, self._blocked = [], [], {}, {}, []
                for e in gone:
                    self._note("dropped", e)
                    self._features.pop(e.id, None)
                try:
                    with self._change():
                        self._save()
                    self._delete_files(gone)
                except OSError as exc:  # not writable: this runs inside a search, which goes on without them
                    logger.warning("map learning: views of an earlier setup are not used; they could not be removed (%s)",
                                   type(exc).__name__)

    def _save(self) -> None:
        with self._lock:
            self._map_print = self._fingerprint()
            data = {"format": 1, "enabled": self.enabled, "next": self._next, "map": self._map_print,
                    "learned": [asdict(e) for e in self._entries], "waiting": [asdict(e) for e in self._waiting],
                    "areas": self._areas, "usual": self._usual, "history": self._history[:MAX_HISTORY],
                    "blocked": self._blocked}
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(data, indent=1))
                fh.flush()
                os.fsync(fh.fileno())  # else the new name may point at an empty file after a power cut
            os.replace(tmp, self.path)  # whole or not at all
            st = self.path.stat()
            self._seen = (st.st_ino, st.st_mtime_ns, st.st_size)

    def _delete_files(self, entries: Iterable[Learned]) -> None:
        for e in entries:
            self._features.pop(e.id, None)
            for f in e.files():
                p = self.data_dir / f
                if p.parent == self.dir and PICTURE_FILE.fullmatch(p.name):  # only ever our own files
                    p.unlink(missing_ok=True)

    def _pictures(self) -> list[Path]:
        """Every picture and point file of ours, also those no entry knows of any more."""
        try:
            return [p for p in self.dir.iterdir() if PICTURE_FILE.fullmatch(p.name) and p.is_file()]
        except OSError:
            return []

    def _strays(self) -> list[Path]:
        """Left over after a power cut or a damaged file."""
        known = {self.data_dir / f for e in [*self._entries, *self._waiting] for f in e.files()}
        out = []
        for p in self._pictures():
            try:
                if p not in known and time.time() - p.stat().st_mtime > STRAY_AFTER_S:
                    out.append(p)
            except OSError:
                pass
        return out

    def _note(self, action: str, e: Learned | None = None) -> None:
        self._history.insert(0, {"utc": _now(), "action": action, "id": e.id if e else None, "kind": e.kind if e else None,
                                 "place": e.place if e else None, "pan": e.pan if e else None,
                                 "tilt": e.tilt if e else None, "reason": e.reason if e else None})
        del self._history[MAX_HISTORY:]

    def _bytes(self, files: Iterable[Path]) -> int:
        n = 0
        for p in files:
            try:
                n += p.stat().st_size
            except OSError:
                pass
        return n

    # ---------------------------------------------------- for applications
    def state(self) -> dict[str, Any]:
        self._refresh()
        with self._lock:
            entries = sorted(self._entries, key=lambda e: e.learned_utc, reverse=True)
            return {"enabled": self.enabled, "learned": [e.public() for e in entries], "waiting": len(self._waiting),
                    "bytes": self._bytes(self._pictures()),
                    "limits": {"entries": MAX_ENTRIES, "per_spot": MAX_PER_SPOT, "bytes": MAX_BYTES},
                    "history": [dict(h) for h in self._history]}

    @property
    def active(self) -> bool:
        """Switched on, also when another process did it just now."""
        self._refresh()
        return self.enabled

    def set_enabled(self, on: bool) -> dict[str, Any]:
        with self._change():
            if self.enabled != bool(on):
                self.enabled = bool(on)
                self._note("switched_on" if on else "switched_off")
                self._save()
        return self.state()

    def undo(self, entry_id: str) -> list[dict[str, Any]]:
        """Take one entry back. No other one rests on it: positions come from the setup map.
        Its spot is left alone for a while, or the next two looks would bring it back."""
        with self._change():
            e = self._find(entry_id)
            if e is None:
                raise KeyError(f"nothing learned with the id {entry_id!r}")
            self._blocked = [*self._blocked, {"utc": _now(), "kind": e.kind, "place": e.place, "pan": e.pan,
                                              "tilt": e.tilt}][-MAX_BLOCKED:]
            waiting = [w for w in self._waiting if self._is_blocked(w.kind, w.place, (w.pan, w.tilt))]
            self._waiting = [w for w in self._waiting if w not in waiting]
            gone = self._take_out({entry_id}, "undone")
            self._delete_files(waiting)
            return gone

    def _is_blocked(self, kind: str, place: str | None, pose: tuple[float, float]) -> bool:
        """Was something taken back here a short while ago?"""
        now = _epoch(_now())
        for b in self._blocked:
            if abs(now - _epoch(b["utc"])) > BLOCK_S:
                continue
            if kind in ("place", "home"):
                if (b["kind"], b.get("place")) == (kind, place):
                    return True
            elif b["kind"] in ("view", "gap") and self.distance(pose, (b["pan"], b["tilt"])) <= SPOT_DISTANCE:
                return True
        return False

    def undo_all(self) -> list[dict[str, Any]]:
        """As after the setup. Also removes our pictures that no entry knows of any more."""
        self._refresh()
        if not self.path.exists() and not self._pictures():
            return []
        with self._change():
            gone = self._take_out({e.id for e in self._entries}, "undone")
            self._waiting, self._usual, self._areas, self._blocked = [], {}, {}, []
            self._save()
            for p in self._pictures():
                p.unlink(missing_ok=True)
            self.path.with_suffix(".unreadable").unlink(missing_ok=True)
            return gone

    def _take_out(self, ids: set[str], action: str) -> list[dict[str, Any]]:
        gone = [e for e in self._entries if e.id in ids]
        self._entries = [e for e in self._entries if e.id not in ids]
        for e in gone:
            self._note(action, e)
        if gone:
            self._save()
            self._delete_files(gone)
        return [e.public() for e in gone]

    def image(self, entry_id: str) -> Path:
        self._refresh()
        with self._lock:
            for e in self._entries:
                if e.id == entry_id:
                    return self.data_dir / e.image
        raise KeyError(f"nothing learned with the id {entry_id!r}")

    # --------------------------------------------------------- for the search
    def _maps(self) -> list[Learned]:
        return [e for e in self._entries if e.kind in ("view", "gap")]

    def distance(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        """Between two poses in image sizes: the larger of the two axes."""
        cos = max(0.2, math.cos(math.radians((a[1] + b[1]) / 2)))
        return max(abs(geo.wrap_deg(a[0] - b[0])) * cos / self.m.hfov(), abs(a[1] - b[1]) / self.m.vfov())

    def candidates(self, prior: tuple[float, float] | None, radius_deg: float | None = None) -> list[Learned]:
        """Learned views to try, the most promising first; nothing while learning is off."""
        self._refresh()
        with self._lock:
            if not self.enabled:
                return []
            views = self._maps()
        if prior is None:
            return sorted(views, key=lambda e: e.last_used_utc or e.learned_utc, reverse=True)
        near = [(geo.angular_distance(prior, (e.pan, e.tilt)), e) for e in views]
        near = sorted((x for x in near if x[0] <= (radius_deg or self.m.hfov())), key=lambda x: x[0])
        return [e for _, e in near[:NEAR_LEARNED]]

    def in_reach(self, e: Learned, pose: tuple[float, float]) -> bool:
        return self.distance(pose, (e.pan, e.tilt)) <= LEARNED_REACH

    def agree(self, setup: tuple[float, float], inliers: int, p: PoseMatch) -> bool:
        """May the learned view's more exact answer replace the setup's weak one? Only if it
        says the same; where the two contradict, the setup's stands."""
        return p.inliers > inliers and limits.under("learned.agrees", geo.angular_distance(setup, (p.pan, p.tilt)), LEARNED_AGREE_DEG)

    def best_match(self, aligner: FeatureAligner, feats: Features, prior: tuple[float, float] | None,
                   radius_deg: float | None, slack_deg: float | None, min_inliers: int) -> tuple[Learned, PoseMatch] | None:
        """The learned view that says best where a picture looks; None when there is none
        or two of them say different things."""
        good: list[tuple[Learned, PoseMatch]] = []
        for e in self.candidates(prior, radius_deg):
            view = self.features(e)
            r = None if view is None else match_pose(self.m, aligner, view, (e.pan, e.tilt), e.zoom, feats,
                                                     max(min_inliers, LEARNED_MIN_INLIERS))
            if r is None or stretched((e.pan, e.tilt), r) or not self.in_reach(e, (r.pan, r.tilt)):
                continue
            if prior is not None and geo.angular_distance((r.pan, r.tilt), prior) > (slack_deg or LEARNED_SLACK_DEG):
                continue  # the calculated movement says otherwise
            good.append((e, r))
            if prior is None and r.inliers >= STRONG_INLIERS:
                break
        if not good:
            return None
        best = max(good, key=lambda x: (x[1].inliers, x[1].quality))
        if any(2 * r.inliers > best[1].inliers
               and limits.over("learned.contradiction", geo.angular_distance((r.pan, r.tilt), (best[1].pan, best[1].tilt)),
                               LEARNED_AGREE_DEG, strict=True) for _, r in good if r is not best[1]):
            return None
        return best

    def features(self, e: Learned) -> Features | None:
        """None when the file is gone or broken: the entry may be taken back at any moment,
        also by another process, and that must not break the search of a drive."""
        f = self._features.get(e.id)
        if f is None:
            try:
                f = Features.from_npz(self.data_dir / str(e.features))
                n = len(f.points)
                if f.points.shape != (n, 2) or f.sizes.shape != (n,) or (
                        f.descriptors is not None and f.descriptors.shape[0] != n) or not np.isfinite(f.points).all():
                    return None
            except Exception:  # noqa: BLE001 - whatever a damaged archive makes numpy and zlib raise
                return None
            self._features[e.id] = f
        return f

    def references(self, place: str | None, stamp: str) -> list[Learned]:
        """Further reference pictures of a place (its slug) or of the home view (None)."""
        self._refresh()
        with self._lock:
            if not self.enabled:
                return []
            kind = "home" if place is None else "place"
            return [e for e in self._entries if (e.kind, e.place, e.stamp) == (kind, place, stamp)]

    def wants(self, found: tuple[float, float] | None, inliers: int, view: str | None = None) -> bool:
        """Is a look worth a second picture and some work? No for the ordinary strong match."""
        self._refresh()
        with self._lock:
            if not self.enabled:
                return False
            if found is None or view is not None or inliers < self.weak_below(found):
                return True
            return any(e.kind in ("view", "gap") and self.distance(found, (e.pan, e.tilt)) <= CONFIRM_REACH
                       for e in [*self._waiting, *self._entries])

    # ------------------------------------------------------------ background
    def submit(self, job: Callable[[], None]) -> None:
        """Run ``job`` after the drive, one at a time; a failure is logged, never raised."""
        with self._lock:
            self._queue.put(job)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._work, name="ptz-map-learning", daemon=True)
                self._worker.start()

    def _work(self) -> None:
        while True:
            with self._lock:
                try:
                    job = self._queue.get_nowait()
                except queue.Empty:
                    self._worker = None
                    return
            try:
                job()
            except Exception:  # noqa: BLE001 - learning must never disturb the camera
                logger.warning("map learning: a picture was skipped", exc_info=True)
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 60.0) -> bool:
        """Wait until every submitted picture is worked through."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            w = self._worker
            if w is None:
                return True
            w.join(0.05)
        return False

    @property
    def aligner(self) -> FeatureAligner:
        if self._aligner is None:
            self._aligner = FeatureAligner()
        return self._aligner

    # --------------------------------------------------------------- looking
    def _unfit(self, image: np.ndarray, second: np.ndarray | None) -> str | None:
        """Why a picture must not be learned, or None."""
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean = float(grey.mean())
        if limits.under("learn.dark", mean, MIN_BRIGHTNESS, strict=True):
            return "dark"
        if limits.over("learn.washed_out", mean, MAX_BRIGHTNESS, strict=True):
            return "washed out"
        if limits.over("learn.blur", blur(grey), MAX_BLUR, strict=True):
            return "blurred"
        if second is not None:
            r = self.aligner.align(image, second)
            if not r.success or limits.over("learn.still", math.hypot(r.pixel_dx or 0.0, r.pixel_dy or 0.0), STILL_MAX_PX,
                                            strict=True) \
                    or limits.over("learn.still_zoom", abs(math.log(max(r.scale or 1.0, 1e-6))), 0.01, strict=True):
                return "moving"
        return None

    def _supports(self, feats: Features, near: tuple[float, float], reach_deg: float) -> list[Support]:
        """What the setup's views say about a picture, and nobody else."""
        out = []
        for kf in self.m.nearest(near[0], near[1], n=6, max_deg=reach_deg):
            r = match_pose(self.m, self.aligner, self.m.features(kf), (kf.pan, kf.tilt), kf.zoom, feats,
                           SUPPORT_MIN_INLIERS)
            if r is not None and not stretched((kf.pan, kf.tilt), r) and \
                    self.distance((r.pan, r.tilt), (kf.pan, kf.tilt)) <= SUPPORT_REACH:
                out.append(Support((r.pan, r.tilt), r.inliers, f"kf{kf.id}",
                                   across=self._across(self.m.features(kf), feats, r)))
        return out

    def sound(self, feats: Features, pose: tuple[float, float]) -> bool:
        """Do the setup's views confirm a position the search found? A step measured from a
        picture that was located by a moved object would carry that error on."""
        return confirm_position(self._supports(feats, pose, self.m.hfov()), pose, CONTRADICTION_DEG) is not None

    def _across(self, view: Features, now: Features, r: PoseMatch) -> np.ndarray:
        """Where the matching points of ``now`` lie across the picture, 0 (left) to 1."""
        ref, cur = self._agreeing(view, now, np.asarray(r.alignment.homography, float))
        return now.points[cur, 0].astype(float) / now.width

    def _agreeing(self, first: Features, second: Features, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Indices of the points of both that match and lie where ``H`` puts them."""
        there = cv2.perspectiveTransform(first.points.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
        matches = self.aligner._match(first, second)
        ref = np.array([m.queryIdx for m in matches], int)
        cur = np.array([m.trainIdx for m in matches], int)
        good = np.hypot(*(there[ref] - second.points[cur]).T) <= 0.008 * first.width
        return ref[good], cur[good]

    def usual(self, pose: tuple[float, float]) -> int | None:
        """Matching points two overlapping setup pictures had around ``pose``."""
        near = [k.id for k in self.m.nearest(pose[0], pose[1], n=2, max_deg=self.m.hfov() * GAP_DISTANCE)]
        got = [int(e.get("inliers") or 0) for e in self.m.edges if e.get("success") and (e["i"] in near or e["j"] in near)]
        return max(got) if got else None

    def weak_below(self, pose: tuple[float, float]) -> float:
        low, high = WEAK_LIMITS
        return min(high, max(low, WEAK_SHARE * (self.usual(pose) or 0)))

    def observe(self, look: Look) -> dict[str, Any]:
        """Judge one look; returns what became of it (``result``), for logs and tests."""
        self._refresh()
        if not self.enabled:
            return {"result": "off"}
        near = look.found or look.chained or look.expected
        if near is None:
            return {"result": "unconfirmed"}
        self._seen_through_lens(look.image, near, look.mono)
        by_map = look.found is not None and look.view is None
        if look.found is not None:
            self._used(look)
            self._reached(look.found)
        with self._lock:
            waits = [w for w in self._waiting if w.kind in ("view", "gap")
                     and self.distance(near, (w.pan, w.tilt)) <= CONFIRM_REACH]
            checks = [e for e in self._maps() if self.distance(near, (e.pan, e.tilt)) <= CONFIRM_REACH]
        enough = by_map and look.found is not None and look.inliers >= self.weak_below(look.found)
        if enough and look.found is not None:
            self.located(look.image, look.found, look.utc, look.keyframe, look.mono)
        if enough and not waits and not checks:
            return {"result": "known"}  # the ordinary case: nothing to do, no matching
        why = self._unfit(look.image, look.second)
        # a picture without any detail (plain ground) also counts as blurred or moving:
        # where nothing was located that is a finding about the area, not a bad picture
        plain = look.found is None and look.chained is None and why in ("blurred", "moving")
        if why and not plain:
            return {"result": why}
        feats = self.aligner.extract(look.image)
        if plain and len(feats) >= MIN_FEATURES:
            return {"result": why}
        slack = min(look.slack_deg, EXPECTED_SLACK_DEG)
        if look.chained is None and look.expected is not None:
            self._chain(look, feats, slack)
        if look.found is None and look.chained is None:
            return self._not_located(look, feats)
        near = look.found or look.chained or near
        supports = self._supports(feats, near, max(self.m.hfov(), look.slack_deg))
        self._contradicted(supports, checks, feats)
        sure = confirm_position(supports, look.expected, slack)
        proof = BY_STEP if sure is None else BY_STRONG if any(s.inliers >= STRONG_INLIERS for s in sure[1]) else BY_WEAK
        if look.chained is not None:
            supports.append(Support(look.chained, look.chain_inliers, "chain",
                                    enough=CHAIN_MIN_INLIERS if look.expected is not None else STRONG_INLIERS))
        pos = confirm_position(supports, look.expected, slack)
        if pos is None:
            return {"result": "known" if look.view is not None else "unconfirmed"}
        pose, by = pos
        out: dict[str, Any] = {"pose": list(pose), "matched": max((s.inliers for s in supports if s.key != "chain"), default=0)}
        if not enough and look.source != "gap":
            self._remember(Recent(look.image, pose, look.utc, 0 if proof else look.chain_hops + 1,
                                  0 if proof else look.chain_inliers, feats, look.mono))
        learned = self._second_look(look, feats, pose, waits, out["matched"], proof)
        if learned:
            return {"result": "learned", "ids": learned, **out}
        if out["matched"] >= self.weak_below(pose):
            return {"result": "known", **out}
        return {**out, "result": self._wait(look, feats, pose, out["matched"], proof)}

    def located(self, image: np.ndarray, pose: tuple[float, float], utc: str, keyframe: int | None = None,
                mono: float | None = None) -> None:
        """The ordinary end of a drive, a strong match of the setup map: no work, but the
        starting point for measuring the next view if the map does not know that one."""
        self._seen_through_lens(image, pose, mono)
        kf = next((k for k in self.m.keyframes if k.id == keyframe), None)
        if kf is None or self.distance(pose, (kf.pan, kf.tilt)) <= SUPPORT_REACH:
            self._remember(Recent(image, pose, utc, mono=mono, sound=None))

    def _remember(self, r: Recent) -> None:
        with self._lock:
            self._recent = [*self._recent, r][-CHAIN_KEPT:]

    def _chain(self, look: Look, feats: Features, slack_deg: float) -> None:
        """Measure the look against one taken shortly before: in snow that matches well when
        the autumn map does not. The calculated movement has to agree (``expected``)."""
        assert look.expected is not None
        now = _epoch(look.utc)
        near = [r for r in self._recent if 0 <= now - _epoch(r.utc) <= CHAIN_WITHIN_S and r.hops < CHAIN_MAX_HOPS
                and (r.mono is None or look.mono is None or look.mono - r.mono <= CHAIN_WITHIN_S)
                and self.distance(r.pose, look.expected) <= CHAIN_REACH]
        for r in sorted(near, key=lambda r: (r.hops, self.distance(r.pose, look.expected)))[:2]:
            if r.feats is None:
                r.feats = self.aligner.extract(r.image)
            if r.sound is None:
                r.sound = self.sound(r.feats, r.pose)
            if not r.sound:
                continue
            got = self.measure(r.feats, r.pose, feats)
            if got is None or geo.angular_distance((got.pan, got.tilt), look.expected) > slack_deg:
                continue
            look.chained = (got.pan, got.tilt)
            look.chain_inliers = min(got.inliers, r.weakest) if r.weakest else got.inliers
            look.chain_hops = r.hops
            return

    def measure(self, before: Features, pose: tuple[float, float], now: Features) -> PoseMatch | None:
        """Where ``now`` looks, from the picture taken just before at ``pose``. Points that
        stayed at their pixel do not count: they are on the lens, or the view has not turned
        at all and there is nothing to measure."""
        here, there = self._fixed(before, now)
        a, b = _without(before, here), _without(now, there)
        got = match_pose(self.m, self.aligner, a, pose, 1.0, b, CHAIN_MIN_INLIERS)
        return None if got is None or stretched(pose, got) else got

    def _fixed(self, a: Features, b: Features) -> tuple[np.ndarray, np.ndarray]:
        """Indices of the points of ``a`` and ``b`` that match at the same pixel."""
        if a.descriptors is None or b.descriptors is None or len(a) < 2 or len(b) < 2:
            return np.zeros(0, int), np.zeros(0, int)
        m = self.aligner._match(a, b)
        i, j = np.array([x.queryIdx for x in m], int), np.array([x.trainIdx for x in m], int)
        still = np.hypot(*(a.points[i] - b.points[j]).T) <= FIXED_PX
        return i[still], j[still]

    def _used(self, look: Look) -> None:
        if look.view is None:
            return
        with self._change():
            e = self._find(look.view)
            if e is not None:
                e.uses += 1
                e.last_used_utc = look.utc
                self._save()

    def _contradicted(self, supports: list[Support], checks: list[Learned], feats: Features) -> None:
        """A learned view that disagrees with a strong match of the setup map is wrong."""
        sure = max(supports, key=lambda s: s.inliers, default=None)
        if sure is None or not limits.count("learn.reject_strong", sure.inliers, STRONG_INLIERS):
            return
        bad = set()
        for e in checks:
            view = self.features(e)
            r = None if view is None else match_pose(self.m, self.aligner, view, (e.pan, e.tilt), e.zoom, feats,
                                                     LEARNED_MIN_INLIERS)
            if r is None or self.distance((r.pan, r.tilt), (e.pan, e.tilt)) > REJECT_DISTANCE:
                continue
            off = geo.angular_distance((r.pan, r.tilt), sure.pose)
            if limits.under("learn.reject", off, REJECT_DEG):
                continue
            with self._change():
                now = self._find(e.id)
                if now is None:
                    continue
                now.strikes += 1
                self._save()
                if limits.over("learn.reject_at_once", off, REJECT_AT_ONCE_DEG, strict=True) or now.strikes >= 2:
                    bad.add(e.id)
        if bad:
            with self._change():
                self._take_out(bad, "rejected")

    def _new(self, kind: str, look: Look, pose: tuple[float, float], matched: int, **more: Any) -> Learned:
        with self._change():
            name = f"v{self._next}"
            self._next += 1
            self._save()  # taken, also for another process
        near = self.m.nearest(pose[0], pose[1], n=1)
        kf = near[0].id if near and self.distance(pose, (near[0].pan, near[0].tilt)) <= 1.0 else None
        self._met[name] = self.clock() if look.mono is None else look.mono
        return Learned(id=name, kind=kind, pan=float(pose[0]), tilt=float(pose[1]), zoom=1.0,
                       image=f"{LEARNED_DIR}/{name}.jpg", taken_utc=look.utc,
                       brightness=float(cv2.cvtColor(look.image, cv2.COLOR_BGR2GRAY).mean()),
                       matched=int(matched), keyframe=kf, **more)

    def _wait(self, look: Look, feats: Features, pose: tuple[float, float], matched: int, proof: int) -> str:
        if len(feats) < MIN_FEATURES:
            self._mark(pose, "not_locatable", look.utc)
            return "plain"
        with self._lock:
            if self._is_blocked("view", None, pose):
                return "taken back here"
            if any(w.kind in ("view", "gap") and self.distance(pose, (w.pan, w.tilt)) <= SPOT_DISTANCE / 2
                   for w in self._waiting):
                return "waiting already"
            if len([e for e in self._maps() if self.distance(pose, (e.pan, e.tilt)) <= SPOT_DISTANCE / 2
                    and self._matches(e, feats) >= STRONG_INLIERS]):
                return "learned already"
        near = self.m.nearest(pose[0], pose[1], n=1)
        gap = not near or self.distance(pose, (near[0].pan, near[0].tilt)) > GAP_DISTANCE or self._marked(pose)
        e = self._new("gap" if gap else "view", look, pose, matched, reason="gap" if gap else "weak match",
                      usual=self.usual(pose), proof=proof)
        e.features = f"{LEARNED_DIR}/{e.id}.npz"
        cv2.imwrite(str(self.data_dir / e.image), look.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        feats.to_npz(self.data_dir / e.features)
        return "waiting" if self._keep_waiting(e) else "off"

    def _matches(self, e: Learned, feats: Features) -> int:
        view = self.features(e)
        r = None if view is None else self.aligner.align_features(view, feats)
        return int(r.inliers or 0) if r is not None and r.success else 0

    def _keep_waiting(self, e: Learned) -> bool:
        with self._change():
            # switched off, or the entry here taken back, while the picture was judged
            if not self.enabled or self._is_blocked(e.kind, e.place, (e.pan, e.tilt)):
                self._delete_files([e])
                return False
            old = [w for w in self._waiting if _epoch(e.taken_utc) - _epoch(w.taken_utc) > CONFIRM_WITHIN_S]
            rest = [w for w in self._waiting if w not in old]
            old += rest[:max(0, len(rest) + 1 - MAX_WAITING)]
            self._waiting = [w for w in self._waiting if w not in old] + [e]
            self._save()
            self._delete_files(old)
            return True

    def _late_enough(self, look: Look, w: Learned) -> bool:
        """Ten minutes by the wall clock and by the one that nobody sets."""
        if _epoch(look.utc) - _epoch(w.taken_utc) < CONFIRM_AFTER_S:
            return False
        return look.mono is None or look.mono - self._met.get(w.id, look.mono) >= CONFIRM_AFTER_S

    def _second_look(self, look: Look, feats: Features, pose: tuple[float, float], waits: list[Learned],
                     best: int, proof: int) -> list[str]:
        """Does this look show again what is waiting here? ``pose`` was found without it."""
        learned = []
        for w in waits:
            apart = self.distance(pose, (w.pan, w.tilt))
            if not self._late_enough(look, w) or apart < CONFIRM_SHIFT:
                continue
            first = self.features(w)
            if first is None:  # taken out meanwhile, or its file is broken
                self._discard(w)
                continue
            # only a look at the same spot tells that the picture is of no use; from
            # further aside the map may well do better, and little of it is in view
            same_spot = apart <= SPOT_DISTANCE / 2
            r = match_pose(self.m, self.aligner, first, (w.pan, w.tilt), w.zoom, feats, CONFIRM_MIN_INLIERS)
            if r is None or stretched((w.pan, w.tilt), r):
                if same_spot:
                    self._missed(w)
                continue
            off = geo.angular_distance((r.pan, r.tilt), pose)
            if limits.over("learn.confirm_agrees", off, CONFIRM_AGREE_DEG, strict=True):
                self._missed(w)  # one of the two is measured wrongly; a third look may tell
                continue
            again = self._same_points(first, feats, np.asarray(r.alignment.homography, float))
            if again is None:
                self._discard(w)
                continue
            if not limits.count("learn.confirm_points", len(again), MIN_FEATURES):
                continue  # too few to answer with; a look from another side may show more
            if proof + w.proof < PROOF:
                continue
            if limits.under("learn.gain", r.inliers, MIN_GAIN * best, strict=True) and (same_spot or w.proof > BY_STEP):
                if same_spot:
                    self._discard(w)  # the map does as well without it
                continue  # but well located beside a view it could not locate: that one is needed
            # two measurements of one position: their mean is nearer the truth than either
            w.pan += geo.wrap_deg(pose[0] - r.pan) / 2
            w.tilt += (pose[1] - r.tilt) / 2
            if self._add(w, again):
                learned.append(w.id)
        return learned

    def _same_points(self, first: Features, second: Features, H: np.ndarray, *, moved: bool = True) -> Features | None:
        """The points of the first picture that the second one shows again, or None when too
        much of it is gone: something large stood before the scene in one of the two.
        ``moved``: and only where the scene has moved in the picture."""
        w, h = first.width, first.height
        pts = first.points
        there = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
        common = (there[:, 0] >= 0) & (there[:, 0] < second.width) & (there[:, 1] >= 0) & (there[:, 1] < second.height)
        ref, cur = self._agreeing(first, second, H)
        if moved:
            ref = ref[np.hypot(*(pts[ref] - second.points[cur]).T) > 0.02 * w]
        cols, rows = CELLS

        def cells(p: np.ndarray) -> np.ndarray:
            grid = np.zeros((rows, cols), int)
            np.add.at(grid, (np.clip((p[:, 1] * rows / h).astype(int), 0, rows - 1),
                             np.clip((p[:, 0] * cols / w).astype(int), 0, cols - 1)), 1)
            return grid

        textured = cells(pts[common]) >= CELL_MIN_POINTS
        seen = (cells(pts[ref]) > 0) & textured
        if not textured.any() or limits.under("learn.same_view", seen.sum(), SAME_SHARE * textured.sum(), strict=True):
            return None
        return _only(first, np.unique(ref))

    def _missed(self, w: Learned) -> None:
        with self._change():
            now = self._find(w.id, self._waiting)
            if now is None:
                return
            now.misses += 1
            if now.misses < CONFIRM_MISSES:
                self._save()
                return
            self._discard(now)
        if w.kind == "gap":
            self._mark((w.pan, w.tilt), "not_locatable", _now())

    def _discard(self, w: Learned) -> None:
        with self._change():
            if self._find(w.id, self._waiting) is not None:
                self._waiting = [x for x in self._waiting if x.id != w.id]
                self._save()
            self._delete_files([w])

    def _add(self, w: Learned, points: Features | None = None) -> bool:
        with self._change():
            if self._find(w.id, self._waiting) is None or not self.enabled:
                return False  # undone or switched off meanwhile
            if points is not None:
                points.to_npz(self.data_dir / str(w.features))
                self._features.pop(w.id, None)
            self._waiting = [x for x in self._waiting if x.id != w.id]
            w.learned_utc = _now()
            self._entries.append(w)
            self._note("learned", w)
            self._make_room(w)
            if w.kind in ("view", "gap"):
                self._reached((w.pan, w.tilt), save=False)
            self._save()
        if self.listener is not None:
            try:
                self.listener({"event": "map_learned", "learned": w.public()})
            except Exception:  # noqa: BLE001 - a listener must not stop the learning
                pass
        return True

    def _make_room(self, new: Learned) -> None:
        """Over a limit: the least used goes first, then the oldest; never a setup view."""
        def drop(among: list[Learned]) -> None:
            victim = min((e for e in among if e.id != new.id), key=lambda e: (e.uses, e.last_used_utc or e.learned_utc),
                         default=None)
            if victim is None:
                return
            self._entries = [e for e in self._entries if e.id != victim.id]
            self._note("dropped", victim)
            self._delete_files([victim])

        def spot() -> list[Learned]:
            if new.kind in ("place", "home"):
                return [e for e in self._entries if e.kind == new.kind and e.place == new.place]
            return [e for e in self._maps() if self.distance((e.pan, e.tilt), (new.pan, new.tilt)) <= SPOT_DISTANCE]

        while len(spot()) > MAX_PER_SPOT:
            drop(spot())
        if self._bytes(self._pictures()) > MAX_BYTES:
            for p in self._strays():
                p.unlink(missing_ok=True)
        while len(self._entries) > MAX_ENTRIES or (len(self._entries) > 1 and self._bytes(
                self.data_dir / f for e in self._entries for f in e.files()) > MAX_BYTES):
            drop(self._entries)

    # ------------------------------------------------------------ on the lens
    def _seen_through_lens(self, image: np.ndarray, direction: tuple[float, float], mono: float | None) -> None:
        with self._lock:
            self._lens = [*self._lens, (image, direction, self.clock() if mono is None else mono)][-LENS_KEPT:]

    def _others(self, image: np.ndarray, direction: tuple[float, float], mono: float | None) -> list[Features]:
        """Recent pictures of clearly another direction."""
        now = self.clock() if mono is None else mono
        with self._lock:
            other = [i for i, d, t in self._lens if now - t <= LENS_WITHIN_S and i.shape == image.shape
                     and self.distance(d, direction) >= LENS_APART]
        return [self.aligner.extract(i) for i in other]

    def _clean(self, image: np.ndarray, direction: tuple[float, float], mono: float | None) -> np.ndarray | None:
        """``image`` with everything painted over that a picture of another direction shows at
        the same pixels: drops, dirt, burnt-in text. None when no such picture is there to
        compare with, or too little would be left."""
        others = self._others(image, direction, mono)
        if not others:
            return None
        h, w = image.shape[:2]
        feats = self.aligner.extract(image)
        mask = np.zeros((h, w), np.uint8)
        for o in others:
            for x, y in feats.points[self._fixed(feats, o)[0]]:
                cv2.circle(mask, (int(x), int(y)), max(2, int(LENS_RADIUS_SHARE * w)), 255, -1)
        if not mask.any():
            return image
        if float((mask > 0).mean()) > LENS_MAX_SHARE:
            return None
        out = image.copy()
        out[mask > 0] = cv2.blur(image, (w // 4 | 1, w // 4 | 1))[mask > 0]
        left = self.aligner.extract(out)
        return None if any(len(self._fixed(left, o)[0]) > LENS_MAX_LEFT for o in others) else out

    # ------------------------------------------ reference pictures of places and home
    def choose_reference(self, place: str | None, stamp: str, original: Reference, wide_view: np.ndarray,
                         aligner: FeatureAligner) -> Reference:
        """The reference that matches the current wide view best. The original decides
        alone while nothing is learned for it or it matches strongly."""
        entries = self.references(place, stamp)
        if not entries:
            return original

        def score(ref: Reference) -> int:
            r = aligner.align(ref.wide, wide_view, reference_anchor=ref.wide_anchor)
            return int(r.inliers) if r.success else 0

        best, points = original, score(original)
        for e in entries:
            if points >= STRONG_INLIERS:
                break
            image = cv2.imread(str(self.data_dir / e.image))
            wide = cv2.imread(str(self.data_dir / e.wide_image)) if e.wide_image else image
            if image is None or wide is None:
                continue
            ref = Reference(image, wide, (e.anchor[0], e.anchor[1]), (e.wide_anchor[0], e.wide_anchor[1]), e.ln_scale, e)
            n = score(ref)
            if n > points:
                best, points = ref, n
        return best

    def observe_reference(self, place: str | None, stamp: str, used: Reference, look: Look, wide_view: np.ndarray | None,
                          pose: tuple[float, float], zoom: float, original: Reference | None = None) -> dict[str, Any]:
        """A confirmed arrival at a place or at home. ``used`` led there; what is learned is
        measured on the ``original`` alone, so that errors cannot add up."""
        self._refresh()
        if not self.enabled:
            return {"result": "off"}
        try:
            return self._judge_reference(place, stamp, used, look, wide_view, pose, zoom, original or used)
        finally:
            self._seen_through_lens(look.image, pose, look.mono)

    def _judge_reference(self, place: str | None, stamp: str, used: Reference, look: Look, wide_view: np.ndarray | None,
                         pose: tuple[float, float], zoom: float, original: Reference) -> dict[str, Any]:
        if used.entry is not None:
            with self._change():
                e = self._find(used.entry.id)
                if e is not None:
                    e.uses, e.last_used_utc = e.uses + 1, look.utc
                    self._save()
        if original.entry is not None:
            return {"result": "known"}
        h, w = look.image.shape[:2]
        r = self.aligner.align(original.image, look.image, reference_anchor=original.anchor)
        if not r.success or r.pixel_dx is None or r.pixel_dy is None:
            return {"result": "unconfirmed"}
        n = int(r.inliers)
        kind, key = "home" if place is None else "place", f"{place or ''}|{stamp}"
        with self._change():
            hits = self._usual.setdefault(key, [])
            usual = int(np.median(hits)) if len(hits) >= REF_MIN_HITS else None
            limit = REF_WEAK_MIN if usual is None else max(REF_WEAK_MIN, REF_WEAK_SHARE * usual)
            if n >= limit:
                hits.append(n)
                del hits[:-REF_USUAL_HITS]
                self._save()
            waits = [x for x in self._waiting if (x.kind, x.place, x.stamp) == (kind, place, stamp)]
        if n >= limit and not waits:
            return {"result": "known", "matched": n}
        if not limits.count("learn.reference", n, SUPPORT_MIN_INLIERS):
            return {"result": "unconfirmed", "matched": n}
        why = self._unfit(look.image, look.second)
        if why:
            return {"result": why, "matched": n}
        if not limits.count("learn.reference_strong", n, STRONG_INLIERS):  # too few to stand alone: the map must say the same
            whole = look.image if wide_view is None else wide_view
            supports = self._supports(self.aligner.extract(whole), pose, self.m.hfov())
            if not supports or confirm_position([*supports, Support(pose, n, "reference")], pose, CONTRADICTION_DEG) is None:
                return {"result": "unconfirmed", "matched": n}
        # where the original's centre lies in this picture
        here = ((w / 2 + r.pixel_dx) / w, (h / 2 + r.pixel_dy) / h)
        now = self.aligner.extract(look.image)
        for x in waits:
            if not self._late_enough(look, x):
                continue
            image = cv2.imread(str(self.data_dir / x.image))
            if image is None:
                self._discard(x)
                continue
            first = self.aligner.extract(image)
            others = self._others(look.image, pose, look.mono)
            if not others or any(len(self._fixed(first, o)[0]) > LENS_MAX_LEFT for o in others):
                if others:
                    self._discard(x)  # what it shows is on the lens
                continue
            again = self.aligner.align_features(first, now, reference_anchor=(x.anchor[0], x.anchor[1]))
            if not again.success or not limits.count("learn.reference_again", again.inliers, CONFIRM_MIN_INLIERS):
                self._missed(x)
                continue
            there = ((w / 2 + again.pixel_dx) / w, (h / 2 + again.pixel_dy) / h)
            off = math.hypot(there[0] - here[0], (there[1] - here[1]) * h / w)
            if limits.over("learn.reference_agrees", off, REF_AGREE_SHARE, strict=True) or \
                    limits.under("learn.reference_gain", again.inliers, MIN_GAIN * n, strict=True) or \
                    self._same_points(first, now, np.asarray(again.homography, float), moved=False) is None:
                self._discard(x)
                continue
            if self._add(x):
                return {"result": "learned", "ids": [x.id], "matched": n}
        if n >= limit:
            return {"result": "known", "matched": n}
        with self._lock:
            if self._is_blocked(kind, place, pose):
                return {"result": "taken back here", "matched": n}
            if any(self._find(x.id, self._waiting) for x in waits):
                return {"result": "waiting already", "matched": n}
            have = [e for e in self._entries if (e.kind, e.place, e.stamp) == (kind, place, stamp)]
        if used.entry is not None and self._ref_points(have, now) >= STRONG_INLIERS:
            return {"result": "learned already", "matched": n}
        if not all(0.0 <= v <= 1.0 for v in here):
            return {"result": "too far from the original", "matched": n}
        image = self._clean(look.image, pose, look.mono)
        wide = None if wide_view is None else self._clean(wide_view, pose, look.mono)
        if image is None or (wide_view is not None and wide is None):
            return {"result": "lens not checked", "matched": n}
        wide_anchor = here
        if wide_view is not None:
            rw = self.aligner.align(original.wide, wide_view, reference_anchor=original.wide_anchor)
            if not rw.success or rw.pixel_dx is None or rw.pixel_dy is None:
                return {"result": "unconfirmed", "matched": n}
            wh, ww = wide_view.shape[:2]
            wide_anchor = (min(1.0, max(0.0, (ww / 2 + rw.pixel_dx) / ww)), min(1.0, max(0.0, (wh / 2 + rw.pixel_dy) / wh)))
        e = self._new(kind, look, pose, n, reason="weak match", usual=usual, stamp=stamp, place=place)
        e.zoom, e.anchor = float(zoom), [float(here[0]), float(here[1])]
        e.ln_scale = math.log(max(r.scale or 1.0, 1e-6))
        e.wide_anchor = [float(wide_anchor[0]), float(wide_anchor[1])]
        cv2.imwrite(str(self.data_dir / e.image), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if wide is not None:
            e.wide_image = f"{LEARNED_DIR}/{e.id}_wide.jpg"
            cv2.imwrite(str(self.data_dir / e.wide_image), wide, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return {"result": "waiting" if self._keep_waiting(e) else "off", "matched": n}

    def _ref_points(self, entries: list[Learned], now: Features) -> int:
        best = 0
        for e in entries:
            image = cv2.imread(str(self.data_dir / e.image))
            r = None if image is None else self.aligner.align_features(self.aligner.extract(image), now)
            best = max(best, int(r.inliers or 0) if r is not None and r.success else 0)
        return best

    # ----------------------------------------------------------------- areas
    def _cell(self, pose: tuple[float, float]) -> tuple[str, dict[str, Any]]:
        """The half-image cell a pose lies in."""
        dt = self.m.vfov() / 2
        row = math.floor(pose[1] / dt)
        tilt = (row + 0.5) * dt
        dp = self.m.hfov() / 2 / max(0.2, math.cos(math.radians(tilt)))
        col = math.floor(pose[0] / dp)
        return f"{col},{row}", {"pan": (col + 0.5) * dp, "tilt": tilt, "pan_range": [col * dp, (col + 1) * dp],
                                "tilt_range": [row * dt, (row + 1) * dt]}

    def _marked(self, pose: tuple[float, float]) -> bool:
        return any(a["pan_range"][0] <= pose[0] <= a["pan_range"][1] and a["tilt_range"][0] <= pose[1] <= a["tilt_range"][1]
                   for a in self.areas())

    def _mark(self, pose: tuple[float, float], kind: str, utc: str) -> None:
        key, cell = self._cell(pose)
        with self._change():
            a = self._areas.get(key)
            if a is None:
                a = self._areas[key] = {**cell, "kind": kind, "tries": 0, "first_utc": utc, "last_utc": utc}
                for old in list(self._areas)[:max(0, len(self._areas) - MAX_AREAS)]:
                    del self._areas[old]
            a.update(kind=kind, tries=a["tries"] + 1, last_utc=utc)
            self._save()

    def _reached(self, pose: tuple[float, float], save: bool = True) -> None:
        key = self._cell(pose)[0]
        if key not in self._areas:
            return
        with self._change():
            if self._areas.pop(key, None) is not None and save:
                self._save()

    def _not_located(self, look: Look, feats: Features) -> dict[str, Any]:
        """The camera is about at ``expected`` and nothing matches: remember the area."""
        assert look.expected is not None
        repeats = 0
        if look.second is not None and len(feats) >= MIN_FEATURES:
            r = self.aligner.align_features(feats, self.aligner.extract(look.second))
            repeats = int(r.inliers or 0) if r.success else 0
        plain = len(feats) < MIN_FEATURES or (look.second is not None and repeats < STRONG_INLIERS)
        self._mark(look.expected, "not_locatable" if plain else "gap", look.utc)
        return {"result": "not_locatable" if plain else "gap"}

    def areas(self) -> list[dict[str, Any]]:
        self._refresh()
        with self._lock:
            out = [{"kind": a["kind"], "pan": a["pan"], "tilt": a["tilt"], "pan_range": list(a["pan_range"]),
                    "tilt_range": list(a["tilt_range"]), "tries": a["tries"], "first_utc": a["first_utc"],
                    "last_utc": a["last_utc"], "source": "drive"} for a in self._areas.values()]
            views = self._maps() if self.enabled else []
        return out + [a for a in self._setup_areas(views)
                      if not any(o["pan_range"][0] <= a["pan"] <= o["pan_range"][1]
                                 and o["tilt_range"][0] <= a["tilt"] <= o["tilt_range"][1] for o in out)]

    def _setup_areas(self, views: list[Learned]) -> list[dict[str, Any]]:
        """Cells the setup drove to and could not add to its map."""
        try:
            cells = json.loads((self.m.root / "extend_attempts.json").read_text(encoding="utf-8"))["cells"]
        except (OSError, ValueError, KeyError, TypeError):
            return []
        known = [(k.pan, k.tilt) for k in self.m.keyframes] + [(e.pan, e.tilt) for e in views]
        out = []
        for key, result in cells.items():
            kind = {"textureless": "not_locatable", "not localized": "gap", "weak localization": "gap"}.get(str(result))
            if kind is None:
                continue
            pan, tilt = (float(v) for v in key.split(","))
            if any(self.distance((pan, tilt), k) < GAP_DISTANCE / 2 for k in known):
                continue
            dp, dt = self.m.hfov() / 4 / max(0.2, math.cos(math.radians(tilt))), self.m.vfov() / 4
            out.append({"kind": kind, "pan": pan, "tilt": tilt, "pan_range": [pan - dp, pan + dp],
                        "tilt_range": [tilt - dt, tilt + dt], "tries": 1, "first_utc": None, "last_utc": None,
                        "source": "setup"})
        return out


def stretched(view: tuple[float, float], r: PoseMatch) -> bool:
    """Is a match with a view of the widest zoom something other than a turn of the camera?"""
    turn = math.radians(min(80.0, geo.angular_distance(view, (r.pan, r.tilt))))
    return abs(math.log(r.zoom) + 1.5 * math.log(math.cos(turn))) > STRETCH_MAX_LN


def _only(f: Features, keep: np.ndarray) -> Features:
    return Features(f.points[keep], f.sizes[keep], None if f.descriptors is None else f.descriptors[keep],
                    f.width, f.height, f.method)


def _without(f: Features, drop: np.ndarray) -> Features:
    return f if not len(drop) else _only(f, np.setdiff1d(np.arange(len(f)), drop))


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """One process at a time. A folder that cannot lock (some network shares) goes without."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as fh:
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)  # type: ignore[attr-defined]
            else:
                import fcntl

                fcntl.flock(fh, fcntl.LOCK_EX)
        except OSError:
            logger.debug("map learning: no file lock here")
        yield  # closing the file gives the lock back


__all__ = ["Learned", "Look", "MapLearning", "Reference", "Support", "blur", "confirm_position"]
