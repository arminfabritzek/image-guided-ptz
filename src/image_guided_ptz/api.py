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

from image_guided_ptz.places import (
    PlaceStore,
    load_or_render_overview,
    load_patrol_state,
    parse_window,
    rect_on_image,
    rect_on_overview,
    target_from_pose,
)
from image_guided_ptz.stages.places import Patrol, PatrolConfig, PlaceRunner, zoom_rounding_note


class Busy(RuntimeError):
    """Another camera action is running."""


def _schedule(interval_min: float | None = 60.0, window: str | list[str] | None = None,
              dwell_s: float = 10.0) -> dict[str, Any]:
    win = window if isinstance(window, list) or window is None else parse_window(window)
    return {"interval_s": None if interval_min is None else float(interval_min) * 60.0, "window": win,
            "dwell_s": float(dwell_s)}


class PlaceController:
    def __init__(self, data_dir: str | Path, *, sim: bool = False, rig: Any = None, source: str = "snapshot") -> None:
        self.data_dir = Path(data_dir)
        if not (self.data_dir / "map" / "map.json").exists():
            raise FileNotFoundError(f"{self.data_dir} holds no setup map (run image-guided-ptz setup first)")
        self.runner = PlaceRunner(self.data_dir)
        self.store = PlaceStore(self.data_dir)
        self._rig = rig
        self._sim = sim
        self._source = source
        self._lock = threading.Lock()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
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

    def add_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        """``fn(event)`` after every visit: place, hit, in_frame, aligned, residual,
        seconds, frame (path relative to the data dir) and frame_image (numpy BGR)."""
        self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.remove(fn)

    def _emit(self, event: dict[str, Any]) -> None:
        self.last_visit = {k: v for k, v in event.items() if k != "frame_image"}
        for fn in list(self._listeners):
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
        """Visit a place now (blocking). Returns the visit result with ``frame_image``."""
        place = self.store.get(name)
        with self._exclusive(f"visiting {place.slug}"):
            res = self.runner.visit(self.rig, place, cancel_event=self._cancel)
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
                            on_visit=self._emit, on_status=self._on_status)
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

    def close(self) -> None:
        self.stop_patrol(immediate=True, wait=True, timeout=180)
        if self._rig is not None:
            try:
                self._rig.driver.stop()
            finally:
                self._rig.close()
                self._rig = None


__all__ = ["Busy", "PlaceController"]
