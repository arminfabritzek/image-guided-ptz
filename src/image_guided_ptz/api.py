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
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2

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
from image_guided_ptz.stages.places import (
    PATROL_TAKEOVER_MIN_BOXES,
    Patrol,
    PatrolConfig,
    PlaceRunner,
    VisitHold,
    log_localization,
    zoom_rounding_note,
)

VISIT_EVENTS = ("visit",)
FOLLOW_EVENTS = ("follow_started", "target_lost", "follow_ended")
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
        self.data_dir = Path(data_dir)
        if not (self.data_dir / "map" / "map.json").exists():
            raise FileNotFoundError(f"{self.data_dir} holds no setup map (run image-guided-ptz setup first)")
        self.runner = PlaceRunner(self.data_dir)
        self.store = PlaceStore(self.data_dir)
        self._rig = rig
        self._sim = sim
        self._source = source
        self._lock = threading.Lock()
        self._listeners: list[tuple[Callable[[dict[str, Any]], None], tuple[str, ...]]] = []
        self.follow_config = follow_config or FollowConfig()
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
        ``event`` set."""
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
    def go_to(self, name: str) -> dict[str, Any]:
        """Visit a place now (blocking). Returns the visit result with ``frame_image``.
        A target from :meth:`follow` (seen in two frames) takes the visit over at the next
        pulse: the visit ends without a result (``preempted``, no "visit" event, as in a
        patrol), following runs to its end and the camera goes home; the result then
        holds ``follow`` (how following ended, with ``home``)."""
        place = self.store.get(name)
        what = f"visiting {place.slug}"
        follow = _PatrolFollow(self)
        with self._exclusive(what):
            self._visit_takeover = True
            try:
                res = self.runner.visit(self.rig, place, cancel_event=self._cancel,
                                        preempt=lambda: follow.wanted(min_boxes=PATROL_TAKEOVER_MIN_BOXES))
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

    def go_home(self) -> dict[str, Any]:
        with self._exclusive("going home"):
            return self.runner.go_home(self.rig, cancel_event=self._cancel)

    def current_pose(self, *, measure: bool = False) -> dict[str, Any]:
        """Last known pose (pan, tilt, zoom, utc, source) without any motion; with
        ``measure`` and an idle camera also a fresh localization of one frame."""
        if measure and not self.busy:
            with self._exclusive("measuring the pose"):
                return self.runner.current_pose(self.rig)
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
               target_size: float) -> dict[str, Any]:
        """One box per analysed frame: ``box`` = (x0, y0, x1, y1) in pixels of a frame of
        ``frame_shape`` (height, width[, channels]); ``target_size`` = wanted box area as
        a fraction of the frame area. Never blocks. Returns ``accepted`` and ``state``:
        "following" (started or running), "patrol" (the patrol hands the camera over
        within about a second), "visit" (a ``go_to`` visit hands it over at its next
        pulse) or, not accepted, the reason (another action owns the camera)."""
        obs = Observation.from_box(box, frame_shape, target_size, self.rig.clock.now())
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
            self._follow_thread = threading.Thread(target=self._follow_alone, name="ptz-follow", daemon=True)
            self._follow_thread.start()
        return {"accepted": True, "state": "following"}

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

    def _follow_alone(self) -> None:
        self._follow_end_sent = False
        try:
            with self._exclusive("following"):
                self._run_follow()
        except KeyboardInterrupt:  # close() / immediate stop: the camera was stopped where it was
            if not self._follow_end_sent:
                self._end_follow({"reason": "interrupted"})
        except Exception as exc:  # noqa: BLE001 - a thread has nobody to raise to
            if not self._follow_end_sent:
                self._end_follow({"reason": "error", "error": f"{type(exc).__name__}: {exc}"})

    def _run_follow(self) -> dict[str, Any]:
        """Follow until the target is lost or following is stopped, then go home.
        The caller holds the camera (``_exclusive`` or the patrol)."""
        from image_guided_ptz.control import zoom_to_stop
        from image_guided_ptz.mapping import localize

        runner, rig, cfg = self.runner, self.rig, self.follow_config
        self._follow_stop.clear()
        self._follow_end_sent = False
        self._emit({"event": "follow_started"})
        try:
            with runner._session(rig, "follow", home_fn=None, cancel_event=self._cancel) as s:
                state = FollowState(tilt=runner.model.tilt_offset_deg, zoom_max=runner.zoom_max)
                lp, ho = runner.last_pose, runner.handover
                runner.handover = None
                if lp and lp.get("zoom") and lp.get("tilt") is not None:
                    state.zoom, state.tilt = float(lp["zoom"]), float(lp["tilt"])
                elif ho and ho.get("zoom"):  # a visit taken over on its way: the zoom it measured last
                    state.zoom, state.tilt = max(1.0, float(ho["zoom"])), float(ho.get("tilt") or state.tilt)
                else:
                    loc = localize(runner.m, s.aligner, s.settled_or_new().image)
                    log_localization(s, "follow:start", loc)
                    if loc.success and (loc.zoom or 1.0) <= FOLLOW_TRUSTED_LOC_ZOOM:
                        state.zoom, state.tilt = max(1.0, float(loc.zoom or 1.0)), float(loc.tilt)
                if state.zoom is None:
                    # zoom unknown: pulses sized for the wide view would overshoot by the zoom
                    # factor. Zoom out first (the target stays in view, the zoom is known)
                    zoom_to_stop(s, -1)
                    state.zoom = 1.0
                res = Follower(s, runner.model, self._target, cfg, state=state, stop_event=self._follow_stop).run()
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
        try:
            res["home"] = runner.go_home(rig, cancel_event=self._cancel)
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
        if self._rig is not None:
            try:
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
