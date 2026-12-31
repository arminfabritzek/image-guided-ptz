"""Python API for named places and the patrol (for applications that embed the camera control).

Example::

    from image_guided_ptz.api import PlaceController

    cam = PlaceController("data/my_setup")
    cam.add_listener(lambda ev: print(ev["place"], ev["hit"], ev["frame"]))  # frame_image: numpy BGR
    print([p["name"] for p in cam.list_places()])
    cam.go_to("Tor")                    # blocks until the visit is done
    cam.start_patrol()                  # background thread
    ...
    cam.stop_patrol()                   # after the current visit, then home
    cam.close()

Target following (the caller's detector decides what to follow; the package only
sees boxes)::

    cam.add_listener(print, events=("target_lost",))
    cam.follow((x0, y0, x1, y1), frame.shape, target_size=0.18)  # per analysed frame, never blocks
    cam.no_target()                                               # a frame without a target
    cam.hold_visit(); cam.release_visit(); cam.hold_visit(30)     # stay at the current place

Following starts at once when the camera is free and takes a patrol over at once:
while it waits or dwells, and on the way to a place (then the target must show in
two frames, at most two approaches to a place in a row); after "target lost" the camera goes
home and the patrol goes on. A visit started with ``go_to`` is taken over the same way
(target in two frames, at the next pulse); ``go_to`` returns when following has ended and
the camera is home. Any other running action refuses following ("busy").

One camera owner: every camera action holds a lock; a second action while one
runs raises :class:`Busy`. Thread note: sessions started off the main thread
have no signal handlers (Python allows them only in the main thread);
``stop_patrol(immediate=True)`` and ``close()`` are the stop path there - the
next pulse raises and the camera is stopped and driven home.
"""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2

from image_guided_ptz.focus import FocusError, PlaceFocus, peaking, valid_rect
from image_guided_ptz.follow import FollowConfig, Follower, FollowState, Observation, TargetSlot
from image_guided_ptz.safety import describe_exception
from image_guided_ptz.session import SafetyAbort
from image_guided_ptz.places import (
    PlaceStore,
    load_or_render_overview,
    load_patrol_state,
    parse_window,
    rect_on_image,
    rect_on_overview,
    target_from_pose,
)
from image_guided_ptz.stages.fast import FastConfig
from image_guided_ptz.stages.places import (
    PATROL_TAKEOVER_MIN_BOXES,
    Patrol,
    PatrolConfig,
    PlaceRunner,
    WIDE_STOP_NOISE_SCALE,
    VisitHold,
    log_localization,
    zoom_rounding_note,
)

VISIT_EVENTS = ("visit",)
FOCUS_EVENTS = ("autofocus_unconfirmed",)
FOLLOW_ANY_ZOOM = 100.0  # beyond every camera: asks whether the zoom table sets a limit at all
FOLLOW_EVENTS = ("follow_started", "target_given_up", "target_lost", "follow_ended")
LEARN_EVENTS = ("map_learned",)
# a localized view up to this zoom is trusted as the start zoom of following (as current_pose)
FOLLOW_TRUSTED_LOC_ZOOM = 1.3


class Busy(RuntimeError):
    """Another camera action is running."""


def _schedule(interval_min: float | None = 60.0, window: str | list[str] | None = None,
              dwell_s: float = 10.0) -> dict[str, Any]:
    win = window if isinstance(window, list) or window is None else parse_window(window)
    return {"interval_s": None if interval_min is None else float(interval_min) * 60.0, "window": win,
            "dwell_s": float(dwell_s)}


class PlaceController:
    def __init__(self, data_dir: str | Path, *, sim: bool = False, rig: Any = None, source: str = "snapshot",
                 follow_config: FollowConfig | None = None) -> None:
        self.data_dir = Path(data_dir).expanduser()
        if not (self.data_dir / "map" / "map.json").exists():
            raise FileNotFoundError(f"{self.data_dir} holds no setup map (run image-guided-ptz setup first)")
        self.runner = PlaceRunner(self.data_dir)
        self.runner.on_event = self._emit
        self.runner.learning.listener = self._emit
        self.store = PlaceStore(self.data_dir)
        self._rig = rig
        self._sim = sim
        self._source = source
        self._lock = threading.Lock()
        self._listeners: list[tuple[Callable[[dict[str, Any]], None], tuple[str, ...]]] = []
        self.follow_config = follow_config or FollowConfig()
        # how far this camera turns at a zoom, as following saw it: the next target need not teach it anew
        self._turn_gain: dict[str, list[tuple[float, float]]] = {}
        self._follower: Follower | None = None  # while one runs
        self._target = TargetSlot()  # latest box from follow() / no_target()
        self._hold = VisitHold()
        self._follow_stop = threading.Event()
        self._follow_start = threading.Lock()
        self._follow_thread: threading.Thread | None = None
        self._visit_takeover = False  # a go_to visit runs and hands over to following
        self._follow_end_sent = False  # "follow_ended"/"target_lost" already sent for this run
        self.last_follow: dict[str, Any] | None = None
        self._patrol_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._cancel = threading.Event()
        self.status: dict[str, Any] = {"state": "idle"}
        self.last_visit: dict[str, Any] | None = None
        self.last_patrol: dict[str, Any] | None = None

    # -------------------------------------------- automatic map improvement
    # docs/map-learning.md describes the results
    def map_learning(self) -> dict[str, Any]:
        """What the map learned by itself, when and why. Never waits for a drive."""
        state = self.runner.learning.state()
        there = {e["id"] for e in state["learned"]}
        state["places"] = [{"slug": p.slug, "name": p.name, "view": p.learned_view, "taken_back": p.learned_view not in there}
                           for p in self.store.load() if p.learned_view]
        return state

    def set_map_learning(self, on: bool) -> dict[str, Any]:
        """Switch learning, and the use of what was learned, on or off (kept on disk)."""
        self.runner.learning.set_enabled(bool(on))
        return self.map_learning()

    def undo_learned(self, entry_id: str) -> list[dict[str, Any]]:
        """Take one entry back; KeyError if unknown. No other entry rests on it."""
        return self.runner.learning.undo(entry_id)

    def undo_all_learned(self) -> list[dict[str, Any]]:
        """Back to the map as the setup made it."""
        return self.runner.learning.undo_all()

    def learned_image(self, entry_id: str) -> Path:
        return self.runner.learning.image(entry_id)

    def map_areas(self) -> list[dict[str, Any]]:
        """Areas the map cannot locate: "gap" (may be filled) or "not_locatable" (plain)."""
        return self.runner.learning.areas()

    def fill_gaps(self, max_seconds: float = 300.0) -> dict[str, Any]:
        """Drive to the marked gaps, take overlapping pictures on the way, go home. Blocks."""
        from image_guided_ptz.stages.gaps import fill_gaps

        if not self.runner.learning.state()["enabled"]:
            raise RuntimeError("map learning is switched off")
        with self._exclusive("fill map gaps"):
            return fill_gaps(self.runner, self.rig, max_seconds=float(max_seconds), cancel_event=self._cancel)

    # ------------------------------------------------------------ plumbing
    @property
    def rig(self) -> Any:
        if self._rig is None:
            from image_guided_ptz.stages.common import open_onvif_rig, open_sim_rig

            self._rig = open_sim_rig(max_pulse_ms=2000) if self._sim else open_onvif_rig(max_pulse_ms=2000,
                                                                                          source=self._source)
        return self._rig

    @contextlib.contextmanager
    def _exclusive(self, what: str) -> Iterator[None]:
        if not self._lock.acquire(blocking=False):
            raise Busy(f"camera busy ({self.status.get('state')}); cannot {what}")
        self._cancel.clear()
        self.status = {"state": what}
        try:
            yield
        finally:
            if self.status.get("state") == what:
                self.status = {"state": "idle"}
            self._lock.release()

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def add_listener(self, fn: Callable[[dict[str, Any]], None], *, events: tuple[str, ...] = VISIT_EVENTS) -> None:
        """``fn(event)`` after every visit: place, hit, in_frame, aligned, residual,
        seconds, frame (path relative to the data dir) and frame_image (numpy BGR).
        With ``events`` also (or only) following: "follow_started", "target_lost"
        (the target was gone for the timeout; the camera went home: ``home``) and
        "follow_ended" (stopped or another end, with ``reason``: "safety" with ``error``
        when a safety stop left the camera stopped where it was, "interrupted",
        "error", ...); every following run ends with exactly one of the two; each has
        ``event`` set. "target_given_up" (with ``reason``) comes when following is over
        and the drive home begins; boxes sent from then on are not used.
        "autofocus_unconfirmed" (with ``commands``, their number) comes once when a camera
        accepted "autofocus on" several times after a place with a focus of its own and never
        reported that it is on: from then on the command counts, and
        :attr:`focus_held_or_owed` no longer waits for the camera."""
        self._listeners.append((fn, tuple(events)))

    def remove_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._listeners = [(f, ev) for f, ev in self._listeners if f is not fn]

    def _emit(self, event: dict[str, Any]) -> None:
        kind = event.get("event", "visit")
        if kind == "visit":
            self.last_visit = {k: v for k, v in event.items() if k != "frame_image"}
        for fn, kinds in list(self._listeners):
            if kind not in kinds:
                continue
            try:
                fn(event)
            except Exception:  # noqa: BLE001 - a listener must not break the camera
                pass

    @staticmethod
    def _event(res: dict[str, Any]) -> dict[str, Any]:
        ev = {k: v for k, v in res.items() if k != "_frame_image"}
        ev["frame_image"] = res.get("_frame_image")
        return ev

    # -------------------------------------------------------------- places
    def list_places(self) -> list[dict[str, Any]]:
        st = load_patrol_state(self.data_dir)
        out = []
        for p in self.store.load():
            d = p.to_dict()
            d["zoomed"] = p.zoomed
            d["last_attempt"] = st["last_attempt"].get(p.slug)
            d["last_ok"] = st["last_ok"].get(p.slug)
            d["counts"] = st["counts"].get(p.slug)
            d["zoom_blocked"] = self.runner.zoom_blocked(p)
            d["focus_note"] = self.runner.focus_history.stopped(p.slug) if p.focus else None
            d["zoom_note"] = zoom_rounding_note((p.requested or {}).get("zoom"), p.zoom)
            out.append(d)
        return out

    def zoom_table(self) -> dict[str, Any]:
        """State of the zoom tables the places use (complete, or valid up to a zoom)."""
        return self.runner.model.zoom_table_status()

    def get_place(self, name: str) -> dict[str, Any]:
        return self.store.get(name).to_dict()

    def overview(self) -> tuple[Path, Any, Any]:
        """(image path, per-pixel keyframe index, geometry) of the overview mosaic."""
        return load_or_render_overview(self.data_dir, self.runner.m)

    def add_place_from_overview(self, name: str, rect_px: tuple[float, float, float, float], *,
                                zoom: float | None = None, overwrite: bool = False, **schedule: Any) -> dict[str, Any]:
        _, index, g = self.overview()
        target = rect_on_overview(rect_px, g, index, self.runner.m, self.runner.zoom_max, zoom=zoom)
        return self._create(name, target, overwrite, schedule)

    def add_place_from_image(self, name: str, image: str | Path, rect: tuple[float, float, float, float], *,
                             zoom: float | None = None, overwrite: bool = False, **schedule: Any) -> dict[str, Any]:
        """Rectangle (fractions of width/height) on an image of the camera, e.g. a
        saved view: the image is localized in the map first."""
        from image_guided_ptz.mapping import localize
        from image_guided_ptz.vision.align import FeatureAligner

        m = self.runner.m
        img = cv2.imread(str(image))
        if img is None:
            raise FileNotFoundError(image)
        if img.shape[1] != m.width:
            img = cv2.resize(img, (m.width, round(img.shape[0] * m.width / img.shape[1])), interpolation=cv2.INTER_AREA)
        loc = localize(m, FeatureAligner(), img)
        if not loc.success:
            raise ValueError(f"{image} does not localize on the map")
        target = rect_on_image(rect, (float(loc.pan), float(loc.tilt)), float(loc.zoom or 1.0), m, self.runner.zoom_max,
                               image_path=str(Path(image).resolve()), zoom=zoom)
        target.source = f"rectangle on {Path(image).name}"
        return self._create(name, target, overwrite, schedule)

    def add_place_at_pose(self, name: str, pan: float, tilt: float, zoom: float = 1.0, *, overwrite: bool = False,
                          **schedule: Any) -> dict[str, Any]:
        return self._create(name, target_from_pose(self.runner.m, pan, tilt, zoom), overwrite, schedule)

    def add_place_here(self, name: str, *, overwrite: bool = False, **schedule: Any) -> dict[str, Any]:
        """Save the camera's current view (at its current zoom) as a place."""
        with self._exclusive("saving the current view"):
            return self.runner.create_here(self.rig, name, overwrite=overwrite, cancel_event=self._cancel,
                                           **_schedule(**schedule))

    def _create(self, name: str, target: Any, overwrite: bool, schedule: dict[str, Any]) -> dict[str, Any]:
        with self._exclusive("creating a place"):
            rep = self.runner.create(self.rig, name, target, overwrite=overwrite, cancel_event=self._cancel,
                                     **_schedule(**schedule))
        rep["warnings"] = list(target.warnings) + ([rep["zoom_note"]] if rep.get("zoom_note") else [])
        return rep

    def update_place(self, name: str, *, interval_min: float | None | str = "keep", window: str | None | list[str] = "keep",
                     dwell_s: float | None = None) -> dict[str, Any]:
        p = self.store.get(name)
        changes: dict[str, Any] = {}
        if interval_min != "keep":
            changes["interval_s"] = None if interval_min is None else float(interval_min) * 60.0
        if window != "keep":
            changes["window"] = window if isinstance(window, list) or window is None else parse_window(window)
        if dwell_s is not None:
            changes["dwell_s"] = float(dwell_s)
        return self.store.update(p.slug, **changes).to_dict()

    def remove_place(self, name: str) -> dict[str, Any]:
        return self.store.remove(self.store.get(name).slug).to_dict()

    # --------------------------------------------------------------- camera
    def go_to(self, name: str, *, start: tuple[float, float] | None = None) -> dict[str, Any]:
        """Visit a place now (blocking). Returns the visit result with ``frame_image``.
        A target from :meth:`follow` (seen in two frames) takes the visit over at the next
        pulse: the visit ends without a result (``preempted``, no "visit" event, as in a
        patrol), following runs to its end and the camera goes home; the result then
        holds ``follow`` (how following ended, with ``home``).

        ``start``: where the still camera looks now, at the widest zoom, if known. A place
        at the widest zoom is then visited with the fast drive (``fast`` in the result)."""
        place = self.store.get(name)
        what = f"visiting {place.slug}"
        follow = _PatrolFollow(self)
        with self._exclusive(what):
            self._visit_takeover = True
            try:
                res = self.runner.visit(self.rig, place, cancel_event=self._cancel,
                                        preempt=lambda: follow.wanted(min_boxes=PATROL_TAKEOVER_MIN_BOXES),
                                        start=start)
            finally:
                self._visit_takeover = False
            if res.get("preempted"):
                self.status = {"state": "following", "interrupted": what, "place": place.slug}
                try:
                    res["follow"] = {k: v for k, v in follow.run().items() if k != "_frame_image"}
                finally:
                    self.status = {"state": what}
                return self._event(res)
        ev = self._event(res)
        self._emit(ev)
        return ev

    # ---------------------------------------------------------------- focus
    def find_focus(self, name: str, rect: tuple[float, float, float, float]) -> dict[str, Any]:
        """Give a place a focus of its own (blocking, about two minutes). ``rect``: what has
        to be sharp there, in fractions of the place's picture. The camera drives to the
        place, moves the focus once through its range, stores where ``rect`` is sharpest
        and stays, for :meth:`nudge_focus`. Every visit then sets this focus; before the
        camera drives on, the autofocus is switched back on. Raises
        :class:`~image_guided_ptz.focus.FocusError` for a camera without focus control."""
        place, rect = self.store.get(name), valid_rect(rect)
        with self._exclusive(f"focusing {place.slug}"):
            self.runner._lens(self.rig, None)  # no drive for a camera that cannot do it
            res = self.runner.visit(self.rig, replace(place, focus=None), cancel_event=self._cancel, save_frame=False)
            if not res.get("hit"):
                raise FocusError(f"the camera did not reach {place.name!r}: {res.get('error') or 'view not found'}")
            return self.runner.find_focus(self.rig, place, rect, self._cancel)

    def nudge_focus(self, name: str, direction: int) -> dict[str, Any]:
        """F+ (1) or F- (-1) at the place whose focus is held; the result is stored."""
        place = self.store.get(name)
        with self._exclusive(f"focusing {place.slug}"):
            if self.runner.focus_at != place.slug or not place.focus:
                raise ValueError(f"the camera does not hold the focus of {place.name!r}; visit the place first")
            focus = self.runner._lens(self.rig, self._cancel).nudge(PlaceFocus.from_dict(place.focus), direction)
            self.runner.save_focus(place, focus)
            return focus.to_dict()

    def clear_focus(self, name: str) -> None:
        """The place uses the autofocus again."""
        place = self.store.get(name)
        with self._exclusive(f"focusing {place.slug}"):
            self.runner.save_focus(place, None)
            if self.runner.focus_at in (place.slug, None):  # None: maybe owed since an earlier program
                self.runner.release_focus(self.rig)

    @property
    def focus_held_or_owed(self) -> bool:
        """The autofocus is off now, or not confirmed to be back; see
        :attr:`image_guided_ptz.stages.places.PlaceRunner.focus_held_or_owed`."""
        return self.runner.focus_held_or_owed

    def live_picture(self, *, focus_peaking: bool = False) -> Any:
        """What the camera shows now (numpy BGR), while it does not drive; with
        ``focus_peaking`` in grey with the sharp edges coloured."""
        if self.busy and self.status.get("state") not in ("dwelling", "waiting_at_home"):
            raise Busy(f"camera busy ({self.status.get('state')})")
        image = self.rig.frames.read().image
        return peaking(image) if focus_peaking else image

    def go_to_pose(self, pan: float, tilt: float, *, start: tuple[float, float],
                   tolerance_deg: float = 2.0) -> dict[str, Any]:
        """Fast drive to a direction of the map at the widest zoom, without saving a place.
        ``start`` is where the still camera looks now, known to the caller. The way is
        driven without stopping to look; the end is located in the picture and corrected
        twice at most, and only if it is more than 2 degrees off. Returns ``ok`` (within
        ``tolerance_deg``), ``pose``, ``error_deg``,
        ``corrections`` and ``seconds``; when not ok, ``reason`` - then use a careful
        drive (for example :meth:`add_place_at_pose`).

        The drive never leaves the area the map was made from. ``clamped``: the target
        lies outside, ``ok`` then means the nearest border. ``beyond_stop``: it lies
        above the known upper end stop, so no drive can get closer."""
        with self._exclusive("driving to a pose"):
            return self.runner.go_to_pose(self.rig, (float(pan), float(tilt)), (float(start[0]), float(start[1])),
                                          cancel_event=self._cancel, cfg=FastConfig(tolerance_deg=float(tolerance_deg)))

    def go_home(self, *, start: tuple[float, float] | None = None) -> dict[str, Any]:
        """Back to the home view; much faster from a known ``start`` at the widest zoom."""
        with self._exclusive("going home"):
            return self.runner.go_home(self.rig, cancel_event=self._cancel, start=start)

    def expect_pose(self, pan: float, tilt: float, zoom: float = 1.0) -> None:
        """Tell the controller where the camera was last seen (for example by another
        controller on the same setup). Drives look there first and let the picture decide,
        so for them a wrong direction only costs time. Following does not check: it takes
        ``zoom`` and ``tilt`` as they are and sizes its pulses by them, so a wrong zoom makes
        it overshoot or crawl. Give only a zoom you are sure of, else call
        :meth:`forget_pose`."""
        self.runner._remember_pose(float(pan), float(tilt), float(zoom), "caller")

    def forget_pose(self) -> None:
        """The camera may have been moved by somebody else: forget where it looked. The
        next action finds out from the picture."""
        self.runner.forget_pose()

    def drive_progress(self) -> dict[str, Any] | None:
        """During a drive, once its start is located: where the camera should be by
        calculation (``pan``, ``tilt``), its ``target`` and ``running`` true. After one that was stopped or not
        confirmed the same with ``running`` false, until a pose is known again; else
        None. Never waits for the drive."""
        progress = self.runner.progress
        if progress is None:
            return None
        pan, tilt = progress.pose()
        return {"pan": pan, "tilt": tilt, "target": list(progress.target), "running": progress.running}

    def current_pose(self, *, measure: bool = False, near: tuple[float, float] | None = None,
                     near_only: bool = False) -> dict[str, Any]:
        """Where the camera looks, without any motion. The result holds

        - ``last_known``: the pose after the last action that knew it (``pan``, ``tilt``,
          ``zoom``, ``utc``, ``source``), or None;
        - ``measured``, only with ``measure`` and an idle camera: one frame localized now
          (``success``, ``pan``, ``tilt``, ``zoom``, ``inliers``, ``utc`` and more).
          ``trusted`` is true up to 1.3x zoom; a closer view against the wide map is not
          trusted.

        ``near`` (pan, tilt): look around there first, on the whole map only if nothing
        matches well - about 15 times faster when the hint is right. ``near_only``: never
        on the whole map. Such a match can be weak (see ``inliers``): trust it only when a
        second frame agrees or another measurement led there. ``measure`` ends a held
        focus of a place: the scenery needs the autofocus."""
        if measure and not self.busy:
            with self._exclusive("measuring the pose"):
                return self.runner.current_pose(self.rig, near, near_only)
        return self.runner.current_pose(None)

    # --------------------------------------------------------------- patrol
    def _patrol(self, cfg: PatrolConfig) -> dict[str, Any]:
        self._stop.clear()
        with self._exclusive("patrol"):
            patrol = Patrol(self.runner, self.rig, cfg, stop_event=self._stop, cancel_event=self._cancel,
                            on_visit=self._emit, on_status=self._on_status, follow=_PatrolFollow(self),
                            hold=self._hold)
            run = patrol.run()
        self.last_patrol = {k: v for k, v in run.items() if k != "config"}
        return run

    def _on_status(self, st: dict[str, Any]) -> None:
        self.status = {**st, "patrol": True}

    def run_patrol(self, **cfg: Any) -> dict[str, Any]:
        """Patrol in the calling thread (blocking) until stopped, budget or failures."""
        return self._patrol(PatrolConfig(**cfg))

    def start_patrol(self, **cfg: Any) -> threading.Thread:
        if self.busy or (self._patrol_thread and self._patrol_thread.is_alive()):
            raise Busy("camera busy")
        c = PatrolConfig(**cfg)
        self._patrol_thread = threading.Thread(target=self._patrol, args=(c,), name="ptz-patrol", daemon=True)
        self._patrol_thread.start()
        return self._patrol_thread

    def stop_patrol(self, *, immediate: bool = False, wait: bool = True, timeout: float | None = None) -> None:
        """Graceful: end after the current visit, then home. ``immediate``: stop the
        camera at the next pulse (like Ctrl-C), then home."""
        self._stop.set()
        if immediate:
            self._cancel.set()
        t = self._patrol_thread
        if wait and t is not None and t is not threading.current_thread():
            t.join(timeout)

    @property
    def patrol_running(self) -> bool:
        return bool(self._patrol_thread and self._patrol_thread.is_alive()) or self.status.get("patrol", False) \
            and self.busy

    # ------------------------------------------------------------ following
    def follow(self, box: tuple[float, float, float, float], frame_shape: tuple[int, ...],
               target_size: float, *, age_s: float | None = None,
               start: tuple[float, float, float] | None = None) -> dict[str, Any]:
        """One box per analysed frame: ``box`` = (x0, y0, x1, y1) in pixels of a frame of
        ``frame_shape`` (height, width[, channels]); ``target_size`` = wanted box area as
        a fraction of the frame area. Never blocks. Returns ``accepted`` and ``state``:
        "following" (started or running), "patrol" (the patrol hands the camera over
        within about a second), "visit" (a ``go_to`` visit hands it over at its next
        pulse) or, not accepted, the reason: "busy" (another action owns the camera) or
        "old" (the picture is older than ``follow_config.start_within_s``).

        ``age_s``: how old the picture is now (stream delay and analysis). Pictures taken
        before the camera stood still are then left out exactly; without it the box counts
        as seen when it arrives.

        ``start`` (pan, tilt, zoom): where the still camera looks now, known to the caller.
        If this box starts following, the camera is not watched for two seconds first and
        the map is not searched. The zoom must be right, see :meth:`expect_pose`. Ignored
        while following, or when a patrol or visit hands the camera over."""
        now = self.rig.clock.now()
        if age_s is not None and not (math.isfinite(float(age_s)) and float(age_s) >= 0.0):
            raise ValueError(f"age_s must be a number of seconds, 0 or more, not {age_s!r}")
        if start is not None:
            start = (float(start[0]), float(start[1]), float(start[2]))
            if not all(math.isfinite(v) for v in start) or start[2] < WIDE_STOP_NOISE_SCALE:
                raise ValueError(f"start is (pan, tilt, zoom) with zoom 1 at the widest view, not {start!r}")
        obs = Observation.from_box(box, frame_shape, target_size, now - float(age_s or 0.0))
        if now - obs.t > self.follow_config.start_within_s:
            return {"accepted": False, "state": "old", "reason": f"the picture is {now - obs.t:.1f} s old"}
        with self._follow_start:
            t = self._follow_thread
            if (t is not None and t.is_alive()) or (self.busy and self.status.get("state") == "following"
                                                     and not self.status.get("patrol")):
                self._target.put(obs)  # following runs (alone, or after taking a go_to visit over)
                return {"accepted": True, "state": "following"}
            if self.patrol_running:
                self._target.put(obs)
                return {"accepted": True, "state": "patrol"}
            if self._visit_takeover:
                self._target.put(obs)
                return {"accepted": True, "state": "visit"}
            if self.busy:
                return {"accepted": False, "state": "busy", "reason": f"camera busy ({self.status.get('state')})"}
            self._target.put(obs)
            self._follow_thread = threading.Thread(target=self._follow_alone, args=(start,), name="ptz-follow", daemon=True)
            self._follow_thread.start()
        return {"accepted": True, "state": "following"}

    def nearest_box(self, boxes: list[tuple[float, float, float, float]], frame_shape: tuple[int, ...]) -> int | None:
        """For a caller whose detector shows several boxes in one frame: the index of the one
        nearest to the target followed so far. The camera's own movement is taken into account,
        as measured in the picture, so the frame must be from a camera at rest. None: nothing is
        followed yet (or no box was given). It does not tell one target from another."""
        follower, last = self._follower, self._target.last_box()
        if last is None or not boxes:
            return None
        height, width = float(frame_shape[0]), float(frame_shape[1])
        centres = [((x0 + x1) / 2 / width - 0.5, (y0 + y1) / 2 / height - 0.5) for x0, y0, x1, y1 in boxes]
        if follower is not None:
            return follower.nearest(centres, last)
        # it is only starting: the camera did not turn yet
        return min(range(len(centres)), key=lambda i: math.dist(centres[i], last.offset))

    def no_target(self) -> None:
        """The caller analysed a frame and saw no target (the lost timeout keeps running)."""
        self._target.nothing(self.rig.clock.now())

    @property
    def following(self) -> bool:
        t = self._follow_thread
        return bool(t is not None and t.is_alive()) or self.status.get("state") == "following"

    def stop_following(self, *, wait: bool = True, timeout: float | None = None) -> None:
        """End following now; the camera goes home (a patrol then goes on)."""
        self._follow_stop.set()
        t = self._follow_thread
        if wait and t is not None and t is not threading.current_thread():
            t.join(timeout)

    def hold_visit(self, seconds: float | None = None) -> bool:
        """Stay at the place of the patrol's current visit: ``seconds`` more from now, or
        (None) until :meth:`release_visit`. Capped by the patrol's ``max_hold_s``. False
        if the patrol is not visiting or dwelling at a place."""
        if seconds is None:
            return self._hold.hold()
        return self._hold.extend(seconds, self.rig.clock.now())

    def release_visit(self) -> None:
        self._hold.release()

    def _end_follow(self, res: dict[str, Any], event: str = "follow_ended") -> None:
        """Record how following ended and tell the listeners, once per run."""
        self.last_follow = res
        self._follow_end_sent = True
        self._emit({"event": event, **res})

    def _follow_alone(self, start: tuple[float, float, float] | None = None) -> None:
        self._follow_end_sent = False
        try:
            with self._exclusive("following"):
                self._run_follow(start)
        except KeyboardInterrupt:  # close() / immediate stop: the camera was stopped where it was
            if not self._follow_end_sent:
                self._end_follow({"reason": "interrupted"})
        except Exception as exc:  # noqa: BLE001 - a thread has nobody to raise to
            if not self._follow_end_sent:
                self._end_follow({"reason": "error", "error": f"{type(exc).__name__}: {exc}"})

    def _run_follow(self, begin: tuple[float, float, float] | None = None) -> dict[str, Any]:
        """Follow until the target is lost or following is stopped, then go home.
        The caller holds the camera (``_exclusive`` or the patrol). ``begin``: where the
        still camera looks (pan, tilt, zoom), if known."""
        from image_guided_ptz.control import zoom_to_stop
        from image_guided_ptz.mapping import localize

        runner, rig, cfg = self.runner, self.rig, self.follow_config
        self._follow_stop.clear()
        self._follow_end_sent = False
        # with an incomplete zoom table following zooms in only as far as was measured
        limit = runner.model.zoom_blocked_reason(FOLLOW_ANY_ZOOM)
        self._emit({"event": "follow_started", **({"zoom_max": runner.zoom_max, "zoom_limited": limit} if limit else {})})
        home_from: tuple[float, float, float] | None = None
        try:
            with runner._session(rig, "follow", home_fn=None, cancel_event=self._cancel,
                                 known_start=begin is not None) as s:
                state = FollowState(tilt=runner.model.tilt_offset_deg, zoom_max=runner.zoom_max,
                                    turn_gain=self._turn_gain)
                lp, ho = runner.last_pose, runner.handover
                runner.handover = None
                still_since = None
                if begin is not None:
                    state.pan, state.tilt, state.zoom = begin[0], begin[1], max(1.0, begin[2])
                    state.pose_known = True
                    still_since = rig.clock.now() - cfg.start_within_s  # the box that started it counts
                elif lp and lp.get("zoom") and lp.get("tilt") is not None:
                    state.zoom, state.tilt = float(lp["zoom"]), float(lp["tilt"])
                    if lp.get("pan") is not None:
                        state.pan, state.pose_known = float(lp["pan"]), True
                elif ho and ho.get("zoom"):  # a visit taken over on its way: the zoom it measured last
                    state.zoom, state.tilt = max(1.0, float(ho["zoom"])), float(ho.get("tilt") or state.tilt)
                else:
                    loc = localize(runner.m, s.aligner, s.settled_or_new().image)
                    log_localization(s, "follow:start", loc)
                    if loc.success and (loc.zoom or 1.0) <= FOLLOW_TRUSTED_LOC_ZOOM:
                        state.zoom, state.tilt = max(1.0, float(loc.zoom or 1.0)), float(loc.tilt)
                        state.pan, state.pose_known = float(loc.pan), True
                if state.zoom is None or (limit and runner.model.zoom_blocked_reason(state.zoom)):
                    # zoom unknown: pulses sized for the wide view would overshoot by the zoom
                    # factor. Zoom out first (the target stays in view, the zoom is known).
                    # The same beyond what an incomplete zoom table covers
                    zoom_to_stop(s, -1)
                    state.zoom = 1.0
                self._follower = Follower(s, runner.model, self._target, cfg, state=state,
                                          stop_event=self._follow_stop, still_since=still_since)
                try:
                    res = self._follower.run()
                finally:
                    self._follower = None
                if state.pose_known and state.zoom is not None:
                    home_from = (state.pan, state.tilt, state.zoom)
        except SafetyAbort as exc:
            # the camera stays stopped where it is (no drive home); the listeners still
            # learn that following ended and why, whoever runs it (alone, go_to, patrol)
            runner.last_pose = None
            self._target.clear()
            self._end_follow({"reason": "safety", "error": describe_exception(exc), "home": None})
            raise
        except KeyboardInterrupt:  # a stop request: the camera was stopped where it was
            runner.last_pose = None
            self._target.clear()
            self._end_follow({"reason": "interrupted", "home": None})
            raise
        except Exception as exc:  # noqa: BLE001 - the camera is stopped; go home as after a loss
            res = {"reason": "error", "error": describe_exception(exc)}
        runner.last_pose = None  # the camera moved; the return home measures it again
        self._target.clear()
        event = "target_lost" if res["reason"] == "target lost" else "follow_ended"
        self._emit({"event": "target_given_up", **res})
        try:
            res["home"] = runner.go_home_from(rig, home_from if cfg.fast_home else None, cancel_event=self._cancel)
        except BaseException as exc:  # the way home stopped (safety, stop request): still tell the listeners
            self._end_follow({**res, "home": None, "home_error": describe_exception(exc)}, event)
            raise
        self._end_follow(res, event)
        return res

    def close(self) -> None:
        self.stop_following(wait=False)
        self.stop_patrol(immediate=True, wait=True, timeout=180)
        t = self._follow_thread
        if t is not None and t is not threading.current_thread():
            self._cancel.set()
            t.join(180)
        self.runner.learning.flush(10.0)
        if self._rig is not None:
            try:
                self.runner.release_focus(self._rig)
                self._rig.driver.stop()
            finally:
                self._rig.close()
                self._rig = None


class _PatrolFollow:
    """The patrol's view of following: is a target wanted, and run it."""

    def __init__(self, ctl: PlaceController) -> None:
        self.ctl = ctl

    def wanted(self, min_boxes: int = 1) -> bool:
        c = self.ctl
        return c._target.wanted(c.rig.clock.now(), c.follow_config.start_within_s, min_boxes)

    def run(self) -> dict[str, Any]:
        return self.ctl._run_follow()


__all__ = ["Busy", "PlaceController"]
