"""Many complete simulated runs with real picture matching, as a table of rates.

    python tools/campaign.py run --out DIR [--jobs 6] [--case NAME ...] [--model camera ...] [--seeds 0-99]
    python tools/campaign.py table DIR [--save docs/campaign/0.3.0.json]
    python tools/campaign.py compare DIR docs/campaign/reference.json
    python tools/campaign.py check
    python tools/campaign.py one CASE --model motor --seed 12 [--variant threads4] [--keep DIR]

``run`` adds one line per run to DIR/runs.jsonl. Stopped with Ctrl-C and started again it goes
on where it was. ``check`` runs nothing: it looks whether docs/campaign holds a table made from
exactly this src/, with all planned runs and nothing that blocks. See docs/campaign/README.md."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs" / "campaign"
MODELS = ("camera", "motor")
REPEAT_FROM = 1000  # seeds from here on are the repetition of a doubtful case
BLOCK_P, DOUBT_P = 0.005, 0.05
TIMEOUT_S = 1800.0
FEWER = 0.8  # a statement made in less than this share of the expected runs has lost some of them
MAP_ERROR_MAX_DEG = 6.0  # a map further beside the truth is a wrong answer: three times the 2 deg a fast drive promises
PROMISE_FACTOR = 3.0  # "arrived" further off than this many times the promised error is a wrong answer

# ------------------------------------------------------------------- the runs


class Watch:
    """What must always hold, seen from the simulator: every start gets its stop, and the
    camera stays where the map has pictures."""

    def __init__(self, rig: Any) -> None:
        self.camera = rig.sim_camera
        self.violations: list[str] = []
        self.pulses = 0
        self.bounds: tuple[float, float, float, float] | None = None
        self.outside = 0.0
        self._open: Any = None
        start, stop = self.camera.start_motion, self.camera.stop_motion

        def start_motion(*args: Any, **kwargs: Any) -> Any:
            if self._open is not None:
                self.violations.append("a pulse started before the last one was stopped")
            self.pulses += 1
            self._open = start(*args, **kwargs)
            return self._open

        def stop_motion(segment: Any, t_receive: float) -> None:
            stop(segment, t_receive)
            self._look()
            if segment is None or segment is self._open:
                self._open = None

        self.camera.start_motion, self.camera.stop_motion = start_motion, stop_motion

    def stay_in(self, m: Any) -> None:
        """From now on the camera must look at a direction inside one of the map's pictures."""
        pan, tilt, _ = self.camera.true_pose()
        pans, tilts = [k.pan for k in m.keyframes], [k.tilt for k in m.keyframes]
        self.bounds = (min([*pans, pan]) - m.hfov() / 2, max([*pans, pan]) + m.hfov() / 2,
                       min([*tilts, tilt]) - m.vfov() / 2, max([*tilts, tilt]) + m.vfov() / 2)

    def _look(self) -> None:
        if self.bounds is None:
            return
        pan, tilt, _ = self.camera.true_pose()
        left, right, low, high = self.bounds
        self.outside = max(self.outside, left - pan, pan - right, low - tilt, tilt - high)

    def close(self) -> list[str]:
        self._look()
        if self._open is not None:
            self.violations.append("the last pulse was never stopped")
        if self.outside > 0:
            self.violations.append(f"the camera left the map by {self.outside:.1f} deg")
        return self.violations


class Run:
    """One run: its folder, its seed, and what it says at the end."""

    def __init__(self, folder: Path, seed: int) -> None:
        self.folder, self.seed = folder, seed
        self.says: dict[str, bool] = {}  # statements that become rates; True is good
        self.numbers: dict[str, float] = {}
        self.reasons: list[str] = []
        self.violations: list[str] = []
        self.scene: dict[str, Any] = {}
        self.looked: list[tuple[float, float]] = []  # true direction of every view of the map
        self._watches: list[Watch] = []
        self._crashes: list[BaseException] = []

    def rig(self, *, all_round: bool = False, **params: Any) -> tuple[Any, Watch]:
        """``all_round``: the scene goes on behind the camera, also where its end stops keep it from looking."""
        from dataclasses import replace

        from image_guided_ptz.clock import VirtualClock
        from image_guided_ptz.drivers.simulated import SimCamera, SimulatedDriver, SimulatedFrameSource, SimWorld, real_like_params
        from image_guided_ptz.stages.common import Rig

        p = real_like_params(**{"tilt_limits": (-45.0, 0.0), "start_tilt": -8.0, **params})
        cam = SimCamera(p, VirtualClock(), SimWorld(replace(p, pan_endless=True)) if all_round else None)
        rig = Rig(SimulatedDriver(cam, max_pulse_ms=2000), SimulatedFrameSource(cam), cam.clock, "sim", cam)
        self._watches.append(Watch(rig))
        return rig, self._watches[-1]

    def chosen(self) -> dict[str, Any]:
        """The scene of this seed: another world, sometimes late or noisy pictures."""
        self.scene = {"seed": self.seed + 1, "latency_s": (0.25, 0.25, 0.6, 0.9)[self.seed % 4],
                      "pixel_noise": (2.0, 2.0, 4.0)[self.seed % 3]}
        return dict(self.scene)

    def arrived(self, what: str, rig: Any, where: tuple[float, float], promised_deg: float) -> float:
        """The package says the camera is at ``where``: is it, for the simulator?"""
        from image_guided_ptz.geometry import angular_distance

        off = float(angular_distance(rig.sim_camera.true_pose()[:2], where))
        self.numbers[f"{what}_error_deg"] = max(off, self.numbers.get(f"{what}_error_deg", 0.0))
        if off > PROMISE_FACTOR * promised_deg:
            self.violations.append(f"{what}: said to be there, but {off:.1f} deg off ({promised_deg:.2f} promised)")
        return off

    def refused(self, what: str, reason: Any) -> None:
        if isinstance(reason, Exception):
            self.crashed(reason)
        self.reasons.append(f"{what}: {reason or 'no reason given'}"[:300])
        if not reason:
            self.violations.append(f"{what}: refused without a reason")

    def crashed(self, exc: BaseException) -> None:
        """Note ``exc`` unless it is the package's own way to say no."""
        if is_refusal(exc) or any(exc is e for e in self._crashes):
            return
        self._crashes.append(exc)
        self.violations.append(f"crash: {type(exc).__name__}: {exc} ({_raised_at(exc)})"[:300])

    def finish(self) -> None:
        for watch in self._watches:
            self.violations += watch.close()
        self.numbers["pulses"] = sum(w.pulses for w in self._watches)


def _raised_at(exc: BaseException) -> str:
    at = traceback.extract_tb(exc.__traceback__)[-1:]
    return f"{Path(at[0].filename).name}:{at[0].lineno}" if at else "nowhere"


def is_refusal(exc: BaseException) -> bool:
    """Did the package itself say no (its own kind of error, or a ``raise`` in its code), or did something
    break in it? Either ends a visit with "missed" and a text, so the text cannot tell. A check of the
    arguments in drivers/ or vision/ is the last net under a wrong calculation, so it is no refusal."""
    if isinstance(exc, AssertionError) or not str(exc).strip():
        return False
    if type(exc).__module__.startswith("image_guided_ptz"):
        return True
    at = traceback.extract_tb(exc.__traceback__)[-1:]
    parts = Path(at[0].filename).parts if at else ()
    return ("image_guided_ptz" in parts and not {"drivers", "vision"} & set(parts)
            and (at[0].line or "").startswith("raise "))


@contextlib.contextmanager
def crashes_seen(run: Run) -> Iterator[None]:
    """The package turns every error inside a visit or a setup stage into a text. Look at the errors
    themselves while that happens."""
    import importlib

    changed = []
    for name in ("api", "session", "stages.places", "stages.setup"):
        module = importlib.import_module(f"image_guided_ptz.{name}")
        text_of = getattr(module, "describe_exception", None)
        if text_of is None:
            continue

        def seen(exc: BaseException, text_of: Any = text_of) -> str:
            if isinstance(exc, Exception):  # not Ctrl-C, and not "following takes over"
                run.crashed(exc)
            return text_of(exc)

        changed.append((module, text_of))
        module.describe_exception = seen
    try:
        yield
    finally:
        for module, text_of in changed:
            module.describe_exception = text_of


@contextlib.contextmanager
def views_noted(run: Run, rig: Callable[[], Any]) -> Iterator[None]:
    """Note where the camera of ``rig()`` really stood for every view that is added to a map."""
    from image_guided_ptz.mapping import KeyframeMap

    add = KeyframeMap.add

    def noted(self: Any, *args: Any, **kwargs: Any) -> Any:
        run.looked.append(rig().sim_camera.true_pose()[:2])
        return add(self, *args, **kwargs)

    KeyframeMap.add = noted
    try:
        yield
    finally:
        KeyframeMap.add = add


def _setup_folder(run: Run, params: dict[str, Any], **mapping: Any) -> Any:
    """A finished setup (map, true motor model, home view) without the hour of measuring it."""
    import cv2
    import numpy as np

    from image_guided_ptz import demo
    from image_guided_ptz.mapping import KeyframeMap
    from image_guided_ptz.stages.mapping import run_mapping

    data = run.folder / "data"
    data.mkdir(parents=True)
    rig, _ = run.rig(**params)
    model = demo.true_model(rig.sim_camera.params)
    with views_noted(run, lambda: rig):
        run_mapping(rig, model=model, out=data / "map_report", map_dir=data / "map",
                    **{"pan_half_span_deg": 40, "tilt_span_deg": 20, **mapping})
    model.save(data / "calibration.yaml")
    m = KeyframeMap.load(data / "map")
    start = rig.sim_camera.params.start_tilt
    home = min(m.keyframes, key=lambda k: float(np.hypot(k.pan, k.tilt - start)))
    (data / "views").mkdir()
    cv2.imwrite(str(data / "views" / "home.jpg"), m.image(home))
    (data / "home.json").write_text(json.dumps({"default": "home", "views": {"home": {
        "reference": "views/home.jpg", "wide_pose": [home.pan, home.tilt], "start_zoom": 1.0, "map_dir": "map"}}}))
    return m


def _controller(run: Run, params: dict[str, Any]) -> tuple[Any, Any, Watch]:
    from image_guided_ptz.api import PlaceController

    rig, watch = run.rig(**params)
    ctl = PlaceController(run.folder / "data", rig=rig)
    watch.stay_in(ctl.runner.m)
    return ctl, rig, watch


def _home(run: Run, ctl: Any, rig: Any, what: str = "home", **kw: Any) -> bool:
    res = ctl.go_home(**kw)
    if not res["ok"]:
        run.refused(what, res.get("error") or f"ended outside the tolerance: {res.get('final_check')}")
        return False
    px = max((res.get("tolerance_px") or {"pan": 25.0}).values())
    run.arrived(what, rig, _as_mapped(run, ctl.runner.m, ctl.runner.home_view().wide_pose),
                math.degrees(math.atan(px / ctl.runner.m.focal_wide_px)))
    return True


def _visit(run: Run, rig: Any, m: Any, res: dict[str, Any], place: dict[str, Any]) -> bool:
    if not res.get("hit"):
        run.refused(f"visit {place['name']}", res.get("error") or f"missed: {res.get('final')}")
        return False
    promised = (0.03 if res.get("aligned") else 0.25) * m.hfov() / place["zoom"]
    run.arrived("visit", rig, _as_mapped(run, m, (place["pan"], place["tilt"])), promised)
    return True


def _create(run: Run, ctl: Any, rig: Any, name: str, pan: float, tilt: float, zoom: float) -> float | None:
    """Save a place; how far from the wish the camera then looks, or None when it was refused."""
    try:
        ctl.add_place_at_pose(name, pan, tilt, zoom)
    except (RuntimeError, ValueError) as exc:
        run.refused(f"place at {zoom:.1f}x", exc)
        return None
    return run.arrived("place", rig, (pan, tilt), max(0.5, 0.03 * ctl.runner.m.hfov() / zoom))


def _draw(run: Run, ctl: Any, rig: Any, name: str, pan: float, tilt: float, zoom: float) -> tuple[float | None, float]:
    """Draw a place on the overview and save it: how far from the wish it looks (None: refused), and how
    far the drawn spot is from the middle of the picture, as a share of the width."""
    x, y = ctl.overview()[2].pixel(pan, tilt)
    try:
        target = ctl.add_place_from_overview(name, (x - 9, y - 5, x + 9, y + 5), zoom=zoom)["target"]
    except (RuntimeError, ValueError) as exc:
        run.refused(f"place at {zoom:.1f}x", exc)
        return None, math.inf
    m = ctl.runner.m
    return _shows_the_spot(run, rig, m, target, (pan, tilt), max(0.5, 0.03 * m.hfov() / zoom))


def _shows_the_spot(run: Run, rig: Any, m: Any, target: dict[str, Any], wish: tuple[float, float],
                    promised_deg: float) -> tuple[float, float]:
    """A place is what was drawn: the promise is judged by the true direction of the drawn spot. An error
    of the map moves the spot away from the wished direction; ``_map_error`` counts that. The spot comes
    from the package itself, so it must also be the one that was clicked."""
    from image_guided_ptz import geometry as geo

    # what was drawn is a pixel of one view of the map; the simulator knows where that view looked
    size, focal = (m.width, m.height), rig.sim_camera.params.focal_wide
    u, v = target["anchor"][0] * m.width, target["anchor"][1] * m.height
    spot = geo.pixel_to_pose(u, v, run.looked[target["ref_keyframe"]], focal, *size)
    beside = float(geo.angular_distance(spot, _as_mapped(run, m, wish)))
    if beside > PROMISE_FACTOR * promised_deg:
        run.violations.append(f"place: the saved spot is {beside:.1f} deg beside the drawn one ({promised_deg:.2f} promised)")
    run.arrived("place", rig, spot, promised_deg)
    camera = rig.sim_camera.true_pose()
    off = float(geo.angular_distance(camera[:2], wish))
    run.numbers["place_off_wish_deg"] = max(off, run.numbers.get("place_off_wish_deg", 0.0))
    at = geo.direction_to_pixel(geo.direction(*spot), camera[:2], focal * camera[2], *size)
    return off, math.inf if at is None else math.hypot(at[0] - m.width / 2, at[1] - m.height / 2) / m.width


def _as_mapped(run: Run, m: Any, pose: tuple[float, float]) -> tuple[float, float]:
    """Where the camera really looks when it shows what the map shows at ``pose``: a drive goes to a
    place on the map, and is judged by that. An error of the map is counted by ``_map_error``."""
    from image_guided_ptz import geometry as geo

    def from_the_middle(k: Any) -> float:
        at = geo.direction_to_pixel(geo.direction(*pose), (k.pan, k.tilt), m.focal_wide_px, m.width, m.height)
        return math.inf if at is None else math.hypot(at[0] / m.width - 0.5, at[1] / m.height - 0.5)

    k = min(m.keyframes, key=from_the_middle)  # the view a drive aims with
    pan, tilt = run.looked[k.id]
    return pose[0] + pan - k.pan, pose[1] + tilt - k.tilt


def _map_error(run: Run, m: Any) -> None:
    """How far the map notes its views from where the camera really looked, as a rate and a bound."""
    run.says["map within 1 deg at every view"] = _map_bound(run, m) <= 1.0


def _map_bound(run: Run, m: Any) -> float:
    from image_guided_ptz.geometry import angular_distance

    off = [float(angular_distance((k.pan, k.tilt), run.looked[k.id])) for k in m.keyframes]
    run.numbers["map_error_median_deg"] = statistics.median(off)
    run.numbers["map_error_max_deg"] = max(off)
    if max(off) > MAP_ERROR_MAX_DEG:
        run.violations.append(f"map: a view is noted {max(off):.1f} deg beside where the camera looked")
    return max(off)


def case_demo(run: Run) -> None:
    """The demo: draw a place, save it, visit it."""
    from image_guided_ptz import demo

    data = run.folder / "data"
    rigs: list[Any] = []
    make = demo.sim_rig
    demo.sim_rig = lambda: rigs.append(make()) or rigs[-1]
    try:
        with views_noted(run, lambda: rigs[-1]):
            demo.build(data)
    finally:
        demo.sim_rig = make
    ctl, rig, _ = _controller(run, {"seed": 5})
    _map_bound(run, ctl.runner.m)
    try:
        ctl.add_place_from_overview("Gate", (400, 120, 520, 187), interval_min=60)
    except RuntimeError as exc:
        run.refused("place", exc)
        run.says["hit"] = False
        return
    place = ctl.get_place("Gate")
    run.says["hit"] = _visit(run, rig, ctl.runner.m, ctl.go_to("Gate"), place)


def case_places(run: Run) -> None:
    """Six places drawn all over the map, three wide and three zoomed."""
    import numpy as np

    params = run.chosen()
    _setup_folder(run, params)
    ctl, rig, _ = _controller(run, params)
    _map_error(run, ctl.runner.m)
    rng = np.random.default_rng([run.seed, 1])
    made: dict[bool, list[tuple[float | None, float]]] = {True: [], False: []}
    for n in range(6):
        zoomed = n % 2 == 1
        pan, tilt = float(rng.uniform(-38, 38)), float(rng.uniform(-27, -8))
        made[zoomed].append(_draw(run, ctl, rig, f"p{n}", pan, tilt, float(np.exp(rng.uniform(0.6, 1.6))) if zoomed else 1.0))
    for zoomed, name in ((False, "wide"), (True, "zoomed")):
        saved = [(off, spot) for off, spot in made[zoomed] if off is not None]
        run.says[f"all three {name} places saved"] = len(saved) == 3
        run.says[f"no {name} place over 1 deg off"] = all(off <= 1.0 for off, _ in saved)
        run.says[f"drawn spots in the middle, {name} (3 % of the width)"] = all(spot <= 0.03 for _, spot in saved)
        run.numbers[f"{name}_spot_off_share"] = max((spot for _, spot in saved), default=0.0)


def case_home(run: Run) -> None:
    """Home from somewhere: with no idea where it is, and with a wrong idea."""
    import numpy as np

    params = run.chosen()
    _setup_folder(run, params)
    rng = np.random.default_rng([run.seed, 2])
    start = {"start_pan": float(rng.uniform(-38, 38)), "start_tilt": float(rng.uniform(-27, -8)),
             "start_zoom": float(rng.choice([1.0, 1.0, 2.0, 4.0]))}
    ctl, rig, _ = _controller(run, {**params, **start})
    _map_error(run, ctl.runner.m)
    t0 = rig.clock.now()
    run.says["home from an unknown direction"] = _home(run, ctl, rig)
    run.numbers["home_seconds"] = rig.clock.now() - t0
    ctl, rig, _ = _controller(run, {**params, **start, "start_zoom": 1.0})
    wrong = (float(rng.uniform(-38, 38)), float(rng.uniform(-27, -8)))
    run.says["home from a wrong direction"] = _home(run, ctl, rig, start=wrong)


def _careful(run: Run, ctl: Any, rig: Any, target: tuple[float, float]) -> bool:
    from image_guided_ptz.control import zoom_to_stop
    from image_guided_ptz.stages.goto import goto_pose

    with ctl.runner._session(rig, "goto", home_fn=None) as s:
        zoom_to_stop(s, -1)
        res = goto_pose(s, ctl.runner.m, ctl.runner.model, target)
    if not res.get("ok"):
        run.refused("careful drive", res.get("error") or f"ended {res.get('final_error_fov')} of the width off")
        return False
    run.arrived("careful", rig, _as_mapped(run, ctl.runner.m, target), 0.02 * ctl.runner.m.hfov())
    return True


def _fast_drives(run: Run, ctl: Any, rig: Any, targets: Iterable[tuple[float, float]], what: str) -> bool:
    here, all_there = (0.0, -8.0), True
    for target in targets:
        res = ctl.go_to_pose(*target, start=here)
        if res["ok"]:
            run.arrived(what, rig, _as_mapped(run, ctl.runner.m, target), 2.0)
        else:
            run.refused(f"{what} drive", res.get("reason"))
            all_there = False
        here = tuple(res["pose"]) if res.get("pose") else tuple(rig.sim_camera.true_pose()[:2])
    return all_there


def case_drives(run: Run) -> None:
    """There and back: with the fast drive, with the careful one, and fast with a camera that has
    become 30 % slower than its calibration says."""
    import numpy as np

    params = run.chosen()
    _setup_folder(run, params)
    ctl, rig, _ = _controller(run, params)
    _map_error(run, ctl.runner.m)
    rng = np.random.default_rng([run.seed, 3])
    targets = [(float(rng.uniform(*pans)), float(rng.uniform(-27, -9))) for pans in ((-38, -15), (15, 38))]
    run.says["fast drives arrive"] = _fast_drives(run, ctl, rig, targets, "fast")
    run.says["careful drives arrive"] = all([_careful(run, ctl, rig, target) for target in targets])
    p = rig.sim_camera.params
    ctl, rig, _ = _controller(run, {**params, "pan_speed_dps": 0.7 * p.pan_speed_dps, "tilt_speed_dps": 0.7 * p.tilt_speed_dps})
    run.says["fast drives arrive, camera 30 % slow"] = _fast_drives(run, ctl, rig, targets, "slow")


class _Target:
    """A round thing that moves; its box in the picture, as a detector would give it."""

    def __init__(self, rig: Any, where: Callable[[float], tuple[float, float]], until: float) -> None:
        self.rig, self.where, self.until = rig, where, until
        self.asked = self.seen = 0

    def latest(self) -> Any:
        from image_guided_ptz import geometry as geo
        from image_guided_ptz.follow import Observation

        t, p = self.rig.clock.now(), self.rig.sim_camera.params
        if t > self.until:
            return None
        self.asked += 1
        pan, tilt, zoom = self.rig.sim_camera.true_pose()
        f = p.focal_wide * zoom
        c = geo.direction_to_pixel(geo.direction(*self.where(t)), (pan, tilt), f, p.width, p.height)
        r = math.tan(math.radians(2.5)) * f
        if c is None or not (-r < c[0] < p.width + r and -r < c[1] < p.height + r):
            return None
        self.seen += 1
        return Observation.from_box((c[0] - r, c[1] - r, c[0] + r, c[1] + r), (p.height, p.width), 0.18, t)


def _follow(run: Run, params: dict[str, Any], speed: float, seconds: float) -> None:
    from types import SimpleNamespace

    from image_guided_ptz import demo
    from image_guided_ptz.follow import FollowConfig, Follower, FollowState
    from image_guided_ptz.session import Session

    rig, watch = run.rig(**params)
    model = demo.true_model(rig.sim_camera.params)
    # no map here: the area the target moves in, and one picture around it
    p = rig.sim_camera.params
    views = [SimpleNamespace(pan=a, tilt=b) for a, b in ((-25.0, -22.0), (25.0, 0.0))]
    watch.stay_in(SimpleNamespace(keyframes=views, hfov=lambda: p.hfov_wide_deg, vfov=lambda: p.hfov_wide_deg * p.height / p.width))
    t0 = rig.clock.now()
    phase = run.seed * 0.7
    # back and forth over 20 deg at most, at about ``speed`` deg/s
    target = _Target(rig, lambda t: (10.0 * math.sin(phase + speed / 10.0 * (t - t0)),
                                     -14.0 + 3.0 * math.sin(speed / 10.0 * (t - t0))), t0 + seconds)
    with Session(rig.driver, rig.frames, name="follow", clock=rig.clock, return_home=False) as s:
        res = Follower(s, model, target, FollowConfig(max_seconds=2 * seconds),
                       state=FollowState(zoom=1.0, tilt=p.start_tilt, zoom_max=4.0)).run()
    share = target.seen / max(1, target.asked)
    run.numbers["in_view_share"] = share
    run.says["target in view (95 % of the time)"] = share >= 0.95
    run.says["ends when the target is gone"] = res["reason"] == "target lost"


def case_follow(run: Run) -> None:
    """Follow a moving target for 60 s."""
    params = run.chosen()
    _follow(run, params, (0.5, 1.0, 2.0)[run.seed % 3], 60.0)


NOT_ENDLESS = "a camera with end stops was taken for an endless one"


def case_range(run: Run) -> None:
    """End stops of a camera that turns 300 to 355 deg and sees its first view from both ends;
    every fourth one has no stops."""
    import numpy as np

    from image_guided_ptz import demo
    from image_guided_ptz.stages.range import run_range

    rng = np.random.default_rng([run.seed, 4])
    params, endless = run.chosen(), run.seed % 4 == 3
    half = float(rng.uniform(150.0, 177.5))
    if endless:
        params["pan_endless"] = True
    else:
        params.update(pan_limits=(-half, half), start_pan=float(rng.uniform(-half + 5, half - 5)))
    run.scene.update(params)
    rig, _ = run.rig(all_round=True, **params)
    res = run_range(rig, demo.true_model(rig.sim_camera.params), sim=True, out=run.folder / "rep")
    said = res["summary"].get("pan_endless")
    if endless:
        run.says["endless camera recognized"] = said is True
    else:
        run.says["both pan stops found"] = said is False
        if said is True:
            run.violations.append(NOT_ENDLESS)


SETUP_WORLD = {"start_tilt": 0.0, "pan_limits": (-150.0, 150.0)}
SETUP_PAN_LIMITS = ((-150.0, 150.0), (-90.0, 90.0), (-172.0, 172.0))


def _setup_result(run: Run, folder: Path) -> dict[str, Any]:
    state = json.loads((folder / "data" / "setup_state.json").read_text())
    for name, stage in state["stages"].items():
        if stage.get("error"):
            run.reasons.append(f"{name}: {stage['error']}"[:300])
    if ((state["stages"].get("range") or {}).get("summary") or {}).get("pan_endless") is True:
        run.violations.append(NOT_ENDLESS)
    return state


def _setup(run: Run, params: dict[str, Any]) -> dict[str, Any]:
    from image_guided_ptz.stages.setup import SetupConfig, run_setup

    rig, _ = run.rig(**{**SETUP_WORLD, **params})
    res = run_setup(rig, SetupConfig(data_dir=run.folder / "data", report_dir=run.folder / "rep", sim=True))
    verdict = res.get("verdict") or {}
    if verdict.get("result") != "PASS":
        for reason in [*verdict.get("reasons", []), *verdict.get("warnings", [])] or [None]:
            run.refused("setup", reason)
    run.numbers["camera_minutes"] = rig.clock.now() / 60.0
    return verdict


def case_setup(run: Run) -> None:
    """The whole setup of a new camera."""
    limits = SETUP_PAN_LIMITS[run.seed % 3]
    params = run.chosen()
    run.scene["pan_limits"] = limits
    verdict = _setup(run, {**params, "pan_limits": limits, "all_round": limits[1] > 150.0})
    stages = _setup_result(run, run.folder)["stages"]

    def done(name: str) -> bool:
        return (stages.get(name) or {}).get("status") == "done"

    run.says["PASS"] = verdict.get("result") == "PASS"
    run.says["map finished"] = done("map") and done("home")
    run.says["zoom table full"] = done("zoom") and (stages["zoom"].get("summary") or {}).get("complete") is not False


def case_spots(run: Run) -> None:
    """The zoom table where the first spot shimmers, or cannot be matched zoomed in."""
    from image_guided_ptz.mapping import KeyframeMap
    from image_guided_ptz.stages import setup as st

    params = {**SETUP_WORLD, **run.chosen()}
    cfg = st.SetupConfig(data_dir=run.folder / "data", report_dir=run.folder / "rep", sim=True)
    stages = st.STAGES
    try:
        st.STAGES = stages[:stages.index("home") + 1]
        st.run_setup(run.rig(**params)[0], cfg)
        state = _setup_result(run, run.folder)
        if (state["stages"].get("home") or {}).get("status") != "done":
            return  # not about zoom spots; the case "setup" counts it
        m = KeyframeMap.load(cfg.data_dir / "map")
        bounds = state["stages"]["map"].get("bounds") or {}
        home = tuple(state["stages"]["home"]["summary"]["home_pose"])
        limits = None if bounds.get("pan_endless") else tuple(bounds.get("pan") or ()) or None
        spots = st.zoom_spots(m, home_pose=home, pan_limits=limits)
        run.says["a map has two zoom spots"] = len(spots) >= 2
        if len(spots) < 2:
            return
        pan, tilt = st.zoom_measure_pose(spots[0], st.tilt_top(m, bounds, home))
        shimmers = run.seed % 2 == 0
        fault = {"shimmer_region": (pan, tilt, 5.0, 50.0)} if shimmers else {"zoom_blind_region": (pan, tilt, 9.0, 3.0)}
        run.scene["fault"] = "shimmer" if shimmers else "blind"
        st.STAGES = stages[:stages.index("zoom") + 1]
        st.run_setup(run.rig(**params, **fault)[0], cfg)
    finally:
        st.STAGES = stages
    zoom = _setup_result(run, run.folder)["stages"].get("zoom") or {}
    levels = [lv for lv in ((zoom.get("progress") or {}).get("levels") or []) if lv.get("spot") == spots[0]["id"]]
    used = levels if shimmers else [lv for lv in levels if (lv.get("level") or lv.get("zoom") or 0.0) >= 3.0]
    run.says["the bad spot is not used"] = not used
    run.says["the next spot completes the table"] = (zoom.get("status") == "done"
                                                     and (zoom.get("summary") or {}).get("complete") is not False)


# The runs of tests/runs. One easy scene each; the seed changes only the chance in it. An exact
# motor: with the loose gears of the other cases some pulses come close to looking like an end stop.
EXACT = {"backlash_pan_deg": 0.25, "backlash_tilt_deg": 0.15, "speed_noise": 0.01, "coast_s": 0.04}
EASY = {"seed": 3, "pan_limits": (-90.0, 90.0), **EXACT}


def easy_map(run: Run) -> None:
    """R1: a map of 3 x 3 views, one picture width away, home."""
    m = _setup_folder(run, EASY, pan_half_span_deg=29, tilt_span_deg=30, overlap=0.5)
    run.says["nine views"] = len(m.keyframes) == 9
    ctl, rig, _ = _controller(run, EASY)
    run.says["arrives"] = _careful(run, ctl, rig, (-27.0, -14.0)) and _careful(run, ctl, rig, (27.0, -14.0))
    run.says["home"] = _home(run, ctl, rig)


def easy_patrol(run: Run) -> None:
    """R2: two wide places and one round of the patrol."""
    _setup_folder(run, EASY)
    ctl, rig, _ = _controller(run, EASY)
    off = [_create(run, ctl, rig, name, pan, -14.0, 1.0) for name, pan in (("left", -18.0), ("right", 18.0))]
    res = ctl.run_patrol(max_visits=2)
    run.says["both saved"] = None not in off
    run.says["both reached"] = [v["hit"] for v in res["visits"]] == [True, True]


def easy_zoom(run: Run) -> None:
    """R3: a place at 2x, saved and visited, or refused with a reason."""
    m = _setup_folder(run, EASY)
    ctl, rig, _ = _controller(run, EASY)
    saved = _create(run, ctl, rig, "near", 12.0, -14.0, 2.0) is not None
    run.says["saved"] = saved
    if saved:
        run.says["home"] = _home(run, ctl, rig)
        run.says["reached"] = _visit(run, rig, m, ctl.go_to("near"), ctl.get_place("near"))


def easy_setup(run: Run) -> None:
    """R4: a full setup; it ends with PASS or says what is missing."""
    run.says["PASS"] = _setup(run, {"seed": 3, **EXACT}).get("result") == "PASS"
    _setup_result(run, run.folder)


def easy_follow(run: Run) -> None:
    """R5: follow a slow target."""
    _follow(run, {"seed": 3, **EXACT}, 0.5, 40.0)


# name -> (what, seeds per model, part of a release campaign)
CASES: dict[str, tuple[Callable[[Run], None], int, bool]] = {
    "setup": (case_setup, 50, True),
    "demo": (case_demo, 200, True),
    "places": (case_places, 40, True),
    "home": (case_home, 100, True),
    "drives": (case_drives, 100, True),
    "follow": (case_follow, 50, True),
    "range": (case_range, 100, True),
    "spots": (case_spots, 50, True),
    "easy_map": (easy_map, 100, False),
    "easy_patrol": (easy_patrol, 100, False),
    "easy_zoom": (easy_zoom, 100, False),
    "easy_setup": (easy_setup, 100, False),
    "easy_follow": (easy_follow, 100, False),
}

# what each case says in every run, and the share of its runs that get as far as saying it
STATEMENTS: dict[str, dict[str, float]] = {
    "setup": {"PASS": 1, "map finished": 1, "zoom table full": 1},
    "demo": {"hit": 1},
    "places": {"map within 1 deg at every view": 1} | {f"{what}{name}{more}": 1 for name in ("wide", "zoomed") for what, more in (
        ("all three ", " places saved"), ("no ", " place over 1 deg off"),
        ("drawn spots in the middle, ", " (3 % of the width)"))},
    "home": {"map within 1 deg at every view": 1, "home from an unknown direction": 1, "home from a wrong direction": 1},
    "drives": {"map within 1 deg at every view": 1, "fast drives arrive": 1, "careful drives arrive": 1, "fast drives arrive, camera 30 % slow": 1},
    "follow": {"target in view (95 % of the time)": 1, "ends when the target is gone": 1},
    "range": {"both pan stops found": 0.75, "endless camera recognized": 0.25},
    # some worlds have only one zoom spot
    "spots": {"a map has two zoom spots": 1, "the bad spot is not used": 0.8, "the next spot completes the table": 0.8},
}


def cases_hash(source: Path = Path(__file__)) -> str:
    """One number for the cases above: a table made with other cases is not comparable. Comments and
    the runs of tests/runs do not count."""
    text = source.read_text(encoding="utf-8")
    text = text[text.index("\nclass Watch"):text.index("\ndef limit_summary")]
    easy = text.index("\n# The runs of tests/runs"), text.index("\n# name -> (what")
    lines = [line for line in (text[:easy[0]] + text[easy[1]:]).splitlines()
             if line.strip() and not line.strip().startswith(("#", '"easy_'))]
    return hashlib.sha256("\n".join([str(PROMISE_FACTOR), str(MAP_ERROR_MAX_DEG), *lines]).encode()).hexdigest()


def limit_summary(folder: Path) -> dict[str, dict[str, Any]]:
    """The least distances to a limit in all journals below ``folder``: event "limits"."""
    out: dict[str, dict[str, Any]] = {}
    for journal in folder.rglob("journal.jsonl"):
        for line in journal.read_text(encoding="utf-8").splitlines():
            if '"limits"' not in line:
                continue
            with contextlib.suppress(ValueError):
                event = json.loads(line)
                if event.get("event") == "limits":
                    _add_limits(out, event["names"])
    return out


def _add_limits(out: dict[str, dict[str, Any]], more: dict[str, dict[str, Any]]) -> None:
    for name, new in more.items():
        old = out.setdefault(name, {**new, "n": 0, "near": 0})
        old["n"] += new["n"]
        old["near"] += new.get("near", 0)
        known = [x["least"] for x in (old, new) if x.get("least") is not None]  # None: no finite value
        old["least"] = min(known) if known else None


def run_case(name: str, seed: int, folder: Path) -> dict[str, Any]:
    """One run in this process. ``PTZ_TEST_SEED`` and ``PTZ_SIM_END_STOP`` are the caller's."""
    run = Run(folder, seed)
    t0 = time.monotonic()
    try:
        with crashes_seen(run):
            CASES[name][0](run)
    except Exception as exc:  # noqa: BLE001 - a crash is a result here
        note = f"crash: {type(exc).__name__}: {exc} ({_raised_at(exc)})"[:300]
        run.violations += [note] if note not in run.violations else []
    run.finish()
    return {"says": run.says, "violations": run.violations, "reasons": run.reasons, "scene": run.scene,
            "numbers": {k: round(float(v), 4) for k, v in run.numbers.items()}, "limits": {},
            "seconds": round(time.monotonic() - t0, 1)}


# ------------------------------------------------------------ other processors
_NO_AVX = {"OPENBLAS_CORETYPE": "Prescott", "OPENCV_CPU_DISABLE": "AVX2,FMA3,AVX", "OPENCV_IPP": "disabled",
           "NPY_DISABLE_CPU_FEATURES": "X86_V3"}
VARIANTS: dict[str, dict[str, str]] = {
    "normal": {},
    "threads4": {"OPENBLAS_NUM_THREADS": "4", "OPENCV_FOR_THREADS_NUM": "4"},
    "prescott": {"OPENBLAS_CORETYPE": "Prescott"},
    "haswell": {"OPENBLAS_CORETYPE": "Haswell"},
    "no_avx": {"OPENCV_CPU_DISABLE": _NO_AVX["OPENCV_CPU_DISABLE"]},
    "no_ipp": {"OPENCV_IPP": "disabled"},
    "numpy_base": {"NPY_DISABLE_CPU_FEATURES": "X86_V3"},
    "old_cpu": _NO_AVX,
}


def variants_here(machine: str | None = None) -> list[str]:
    """The settings only change something on x86; elsewhere they are ignored without a word."""
    x86 = (machine or platform.machine()).lower() in ("x86_64", "amd64")
    return [v for v in VARIANTS if v != "normal" and (x86 or v == "threads4")]


def processor() -> dict[str, Any]:
    """What the libraries really use, to see whether a variant had an effect."""
    import ctypes

    import cv2
    import numpy as np

    out: dict[str, Any] = {"machine": platform.machine(), "system": platform.system(), "opencv": cv2.__version__,
                           "numpy": np.__version__,
                           # as asked for: a Mac always answers with the number of its cores
                           "opencv_threads": int(os.environ.get("OPENCV_FOR_THREADS_NUM") or cv2.getNumThreads()),
                           "opencv_features": cv2.getCPUFeaturesLine(), "opencv_ipp": bool(cv2.ipp.useIPP())}
    with contextlib.suppress(Exception):
        from numpy._core._multiarray_umath import __cpu_features__

        out["numpy_features"] = " ".join(sorted(k for k, on in __cpu_features__.items() if on))
    for lib in Path(np.__file__).parents[1].glob("numpy.libs/*openblas*"):
        with contextlib.suppress(Exception):
            name = ctypes.CDLL(str(lib)).scipy_openblas_get_corename64_
            name.restype = ctypes.c_char_p
            out["openblas"] = name().decode()
    return out


# ---------------------------------------------------------------- run, stop, go on
def src_hash(src: Path) -> str:
    """One number for the content of src/: names and bytes, without what Python leaves there."""
    h = hashlib.sha256()
    for p in sorted(src.rglob("*"), key=lambda p: p.relative_to(src).as_posix()):
        rel = p.relative_to(src)
        if p.is_file() and not any(part == "__pycache__" or part.endswith(".egg-info") or part.startswith(".")
                                   for part in rel.parts):
            data = p.read_bytes()
            h.update(f"{rel.as_posix()}\0{len(data)}\0".encode() + data)
    return h.hexdigest()


def plan(cases: Iterable[str], models: Iterable[str], seeds: list[int] | None, variants: list[str]) -> list[tuple[str, str, str, int]]:
    """All runs (case, model, variant, seed), seed after seed: a campaign that was stopped
    early has some of everything. Every third seed runs once more on another processor."""
    out = []
    models = list(models)
    for case in cases:
        for seed in seeds if seeds is not None else range(CASES[case][1]):
            for model in models:
                out.append((case, model, "normal", seed))
                if variants and seed % 3 == 0 and seed < REPEAT_FROM:
                    out.append((case, model, variants[seed // 3 % len(variants)], seed))
    return sorted(out, key=lambda r: r[3])


def read_runs(folder: Path) -> list[dict[str, Any]]:
    path = folder / "runs.jsonl"
    out = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        with contextlib.suppress(ValueError):  # a line cut off by a crash: that run is done again
            out.append(json.loads(line))
    return out


def child_env(src: Path, home: Path, model: str, variant: str, seed: int) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PTZ_", "OPENBLAS_", "OPENCV_", "NPY_"))}
    return {**env, "OPENBLAS_NUM_THREADS": "1", "OPENCV_FOR_THREADS_NUM": "1", **VARIANTS[variant],
            "PYTHONPATH": str(src), "IMAGE_GUIDED_PTZ_HOME": str(home), "PTZ_SIM_END_STOP": model,
            "PTZ_TEST_SEED": str(seed), "PYTHONDONTWRITEBYTECODE": "1"}


def one(args: argparse.Namespace) -> int:
    """One run in a process of its own: the settings of a variant are read when Python starts."""
    with contextlib.ExitStack() as stack:
        folder = args.keep or Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="igp-campaign-")))
        folder = folder.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, __file__, "_here", args.case, "--seed", str(args.seed), "--folder", str(folder)]
        done = subprocess.run(cmd, env=child_env(args.src, folder, args.model, args.variant, args.seed),
                              stdout=subprocess.PIPE, text=True, check=False)
    print(json.dumps(_result(done.stdout, done.returncode), indent=1))
    return done.returncode


def here(args: argparse.Namespace) -> int:
    with contextlib.suppress(OSError):
        os.nice(max(0, 15 - os.nice(0)))
    import cv2

    cv2.setNumThreads(int(os.environ.get("OPENCV_FOR_THREADS_NUM") or 1))  # the variable does nothing on a Mac
    with contextlib.redirect_stdout(sys.stderr):  # the package reports progress there
        out = {**run_case(args.case, args.seed, args.folder / "run"), "processor": processor(),
               "limits": limit_summary(args.folder)}  # the journals lie beside the run's folder
    print(json.dumps(out))
    return 0


def _result(stdout: str, code: int | None) -> dict[str, Any]:
    with contextlib.suppress(ValueError, IndexError):
        return json.loads(stdout.strip().splitlines()[-1])
    why = "still running after 30 minutes" if code is None else f"crash: the process ended with {code}"
    return {"says": {}, "violations": [why], "reasons": [], "scene": {}, "numbers": {}, "limits": {}, "seconds": 0.0}


def run_campaign(args: argparse.Namespace) -> int:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    head = {"src": src_hash(args.src), "cases": cases_hash()}
    head_file = out / "campaign.json"
    if head_file.exists() and json.loads(head_file.read_text()) != head:
        print(f"{out} belongs to other code or other cases: use a new folder", file=sys.stderr)
        return 2
    head_file.write_text(json.dumps(head))
    cases = args.case or [c for c, (_, _, release) in CASES.items() if release]
    todo = plan(cases, args.model or MODELS, parse_seeds(args.seeds) if args.seeds else None,
                [] if args.no_variants else variants_here())
    before = {(r["case"], r["model"], r["variant"], r["seed"]) for r in read_runs(out)}
    left = [r for r in todo if r not in before]
    print(f"{len(todo)} runs, {len(todo) - len(left)} of them there already", flush=True)
    stop = {"now": False}
    old = {sig: signal.signal(sig, lambda *_: stop.update(now=True)) for sig in (signal.SIGINT, signal.SIGTERM)}
    running: dict[Any, tuple[tuple[str, str, str, int], Any, Any, float]] = {}
    t0, finished, bad = time.monotonic(), 0, 0
    path = out / "runs.jsonl"
    if path.exists() and not path.read_bytes().endswith(b"\n"):  # cut off in the middle of a line
        with path.open("a", encoding="utf-8") as f:
            f.write("\n")
    try:
        with path.open("a", encoding="utf-8") as lines:
            while (left and not stop["now"]) or running:
                while left and len(running) < args.jobs and not stop["now"]:
                    case, model, variant, seed = key = left.pop(0)
                    tmp = tempfile.TemporaryDirectory(prefix="igp-campaign-", ignore_cleanup_errors=True)
                    stdout = open(Path(tmp.name) / "out.txt", "w+", encoding="utf-8")  # noqa: SIM115 - closed below
                    proc = subprocess.Popen(
                        [sys.executable, __file__, "_here", case, "--seed", str(seed), "--folder", tmp.name],
                        env=child_env(args.src, Path(tmp.name), model, variant, seed), stdout=stdout,
                        stderr=subprocess.DEVNULL, start_new_session=True)
                    running[proc] = (key, tmp, stdout, time.monotonic())
                time.sleep(0.1)
                for proc, (key, tmp, stdout, since) in list(running.items()):
                    code = proc.poll()
                    late = code is None and time.monotonic() - since > TIMEOUT_S
                    if code is None and not late and not stop["now"]:
                        continue
                    if code is None:
                        proc.kill()
                        proc.wait()
                    del running[proc]
                    stdout.seek(0)
                    text = stdout.read()
                    stdout.close()
                    tmp.cleanup()
                    if stop["now"] and code != 0:
                        continue  # stopped in the middle: not a result
                    case, model, variant, seed = key
                    res = _result(text, code)
                    lines.write(json.dumps({"case": case, "model": model, "variant": variant, "seed": seed, **res}) + "\n")
                    lines.flush()
                    finished += 1
                    if res["violations"]:
                        bad += 1
                        print(f"{case} {model} {variant} seed {seed}: {'; '.join(res['violations'])}", flush=True)
                    if finished % 25 == 0:
                        each = (time.monotonic() - t0) / finished
                        print(f"{finished} done, {len(left)} left, about {each * len(left) / 60:.0f} min", flush=True)
    finally:
        for proc in running:
            proc.kill()
        for sig, handler in old.items():
            signal.signal(sig, handler)
    state = "stopped; the same command goes on" if stop["now"] else "finished"
    print(f"{state}: {finished} runs in {(time.monotonic() - t0) / 60:.1f} min, {bad} with a violation")
    return 130 if stop["now"] else int(bad > 0)


# -------------------------------------------------------------------- the table
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % interval of a rate; stays honest at 0 and at n of n."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def fisher_worse(k: int, n: int, ref_k: int, ref_n: int) -> float:
    """Chance of ``k`` or fewer good runs of ``n`` if nothing changed since the reference (exact, one-sided)."""
    good, total = k + ref_k, n + ref_n
    low = max(0, good - ref_n)
    ways = [math.comb(n, i) * math.comb(ref_n, good - i) for i in range(low, k + 1)]
    return sum(ways) / math.comb(total, good)


def group_of(run: dict[str, Any]) -> str:
    if run["variant"] != "normal":
        return "other processors"
    return "repeat" if run["seed"] >= REPEAT_FROM else "normal"


def make_table(runs: list[dict[str, Any]], head: dict[str, Any]) -> dict[str, Any]:
    """Everything the comparison needs, small enough for the repository."""
    rows: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    numbers: dict[tuple[str, str], list[float]] = {}
    violations, reasons = [], {}
    limits: dict[str, dict[str, dict[str, Any]]] = {}
    count: dict[str, int] = {}
    prints: dict[str, Any] = {}
    unique = {(r["case"], r["model"], r["variant"], r["seed"]): r for r in runs}
    for (case, model, variant, seed), r in sorted(unique.items()):
        group = group_of(r)
        count[f"{case}/{model}/{group}"] = count.get(f"{case}/{model}/{group}", 0) + 1
        for what in r["violations"]:
            violations.append({"case": case, "model": model, "variant": variant, "seed": seed, "what": what})
        for statement, good in r["says"].items():
            row = rows.setdefault((case, model, group, statement), {"seeds": [], "failed": []})
            row["seeds"].append(seed)
            if not good:
                row["failed"].append(seed)
        for name, value in r["numbers"].items():
            numbers.setdefault((case, name), []).append(value)
        for reason in r["reasons"]:
            # the numbers in a message differ from run to run
            short = "".join("#" if c.isdigit() else c for c in reason)[:120]
            reasons.setdefault(case, {}).setdefault(short, []).append(seed)
        _add_limits(limits.setdefault(case, {}), r["limits"])
        if r.get("processor"):
            prints.setdefault(variant, r["processor"])
    return {
        **head, "runs": count, "violations": violations,
        "rows": [{"case": c, "model": m, "group": g, "statement": s, "k": len(v["seeds"]) - len(v["failed"]),
                  "n": len(v["seeds"]), "seeds": _ranges(v["seeds"]), "failed": v["failed"]}
                 for (c, m, g, s), v in sorted(rows.items())],
        "numbers": [{"case": c, "name": n, "median": round(statistics.median(v), 3), "worst": round(max(v), 3),
                     "least": round(min(v), 3)} for (c, n), v in sorted(numbers.items())],
        "reasons": {c: {k: len(v) for k, v in sorted(rs.items(), key=lambda kv: -len(kv[1]))[:8]}
                    for c, rs in sorted(reasons.items())},
        "limits": {c: v for c, v in sorted(limits.items()) if v},
        "processors": prints,
        "without_effect": sorted(v for v, p in prints.items() if v != "normal" and p == prints.get("normal")),
    }


def _ranges(seeds: list[int]) -> str:
    out: list[list[int]] = []
    for s in sorted(set(seeds)):
        if out and s == out[-1][1] + 1:
            out[-1][1] = s
        else:
            out.append([s, s])
    return ",".join(f"{a}-{b}" if b > a else str(a) for a, b in out)


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def load_table(path: Path, also: Iterable[Path] = ()) -> dict[str, Any]:
    """A saved table, or the folder of a campaign. ``also``: folders of the same code from other
    machines; all their runs count as "other processors"."""
    if path.is_dir():
        head, runs = json.loads((path / "campaign.json").read_text()), read_runs(path)
        for other in also:
            if json.loads((other / "campaign.json").read_text()) != head:
                raise SystemExit(f"{other} was made with other code or other cases")
            for r in read_runs(other):
                cpu = r.get("processor") or {}
                name = " ".join(filter(None, [cpu.get("system"), cpu.get("machine")])) or other.name
                runs.append({**r, "variant": name if r["variant"] == "normal" else f"{name}, {r['variant']}"})
        return make_table(runs, head)
    return json.loads(path.read_text(encoding="utf-8"))


def judge(table: dict[str, Any], ref: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Every row with its verdict: "ok", "new" (nothing to compare with), "doubt" (repeat the case) or "BLOCK"."""
    if ref is not None and ref.get("cases") != table.get("cases"):
        return [{"verdict": "BLOCK", "why": "the reference was made with other cases: run its code again (--src)"}]
    old = {(r["case"], r["model"], r["group"], r["statement"]): r for r in (ref or {}).get("rows", [])}
    new = {(r["case"], r["model"], r["group"], r["statement"]): r for r in table["rows"]}
    out = [{"verdict": "BLOCK", "why": f"{v['case']} {v['model']} {v['variant']} seed {v['seed']}: {v['what']}"}
           for v in table["violations"]]
    for key, row in new.items():
        if key[2] == "repeat":
            continue  # decides about its normal row, below
        was = old.get(key)
        entry = {**row, "verdict": "new", "why": ""}
        if was is not None:
            p = fisher_worse(row["k"], row["n"], was["k"], was["n"])
            common = set(parse_seeds(row["seeds"])) & set(parse_seeds(was["seeds"]))
            entry.update(ref_k=was["k"], ref_n=was["n"], p=p, verdict="ok",
                         worse=sorted(common & (set(row["failed"]) - set(was["failed"]))),
                         better=sorted(common & (set(was["failed"]) - set(row["failed"]))))
            if row["n"] < FEWER * was["n"]:
                entry.update(verdict="BLOCK", why=f"said in {row['n']} runs only, in the reference in {was['n']}")
            elif p < BLOCK_P:
                entry.update(verdict="BLOCK", why=f"clear drop, p = {p:.4f}")
            elif p < DOUBT_P:
                again = new.get((*key[:2], "repeat", key[3]))
                if again is None or again["n"] < 4 * row["n"]:
                    entry.update(verdict="doubt", why=f"p = {p:.3f}: repeat {key[0]} {key[1]} with seeds "
                                                      f"{REPEAT_FROM}-{REPEAT_FROM + 4 * row['n'] - 1}")
                else:
                    p2 = fisher_worse(again["k"], again["n"], was["k"], was["n"])
                    entry.update(verdict="BLOCK" if p2 < DOUBT_P else "ok",
                                 why=f"p = {p:.3f}; repeated: {again['k']} of {again['n']}, p = {p2:.3f}")
        out.append(entry)
    for key, was in old.items():
        if key not in new and key[2] != "repeat":
            out.append({**was, "k": 0, "n": 0, "verdict": "BLOCK", "why": "in the reference, but not measured now"})
    return out


def not_compared(table: dict[str, Any], ref: dict[str, Any] | None) -> tuple[list[str], list[str]]:
    """Cases whose rates nobody compared: (without a word about it, with the reason the reference gives)."""
    if ref is None:
        return ["no reference.json: no rate was compared with anything"], []
    left_out = ref.get("left_out") or {}
    silent, said = [], []
    for case in sorted({r["case"] for r in table["rows"]}):
        rows = [e for e in judge(table, ref) if e.get("case") == case and e["verdict"] == "new"]
        rates = "; ".join(f"{e['statement']}, {e['model']}, {e['group']}: {rate(e['k'], e['n'])}" for e in rows)
        if rows and case in left_out:
            said.append(f"{case} was NOT compared ({left_out[case]}). Read its rates: {rates}")
        elif rows:
            silent.append(f"{case}: the reference has nothing to compare with: {rates}")
    return silent, said


def rate(k: int, n: int) -> str:
    low, high = wilson(k, n)
    if n and k == n:
        return f"{k}/{n} (above {100 * low:.1f} %)"
    if n and k == 0:
        return f"0/{n} (below {100 * high:.1f} %)"
    return f"{k}/{n} = {100 * k / max(1, n):.1f} % ({100 * low:.1f} to {100 * high:.1f})"


def render(table: dict[str, Any], ref: dict[str, Any] | None) -> str:
    lines = [f"src {table['src'][:12]}, {sum(table['runs'].values())} runs", "", "**Must always hold**", ""]
    lines += [f"- VIOLATED: {v['case']} {v['model']} {v['variant']} seed {v['seed']}: {v['what']}" for v in table["violations"]]
    if not table["violations"]:
        lines.append(f"- No violation in {sum(table['runs'].values())} runs.")
    entries = [e for e in judge(table, ref) if "statement" in e]
    lines += ["", "**Rates** (95 % interval)", "", "| Case | End stop | Group | Statement | Now | Reference | Verdict | Seeds that changed |",
              "|---|---|---|---|---|---|---|---|"]
    for e in entries:
        was = rate(e["ref_k"], e["ref_n"]) if "ref_k" in e else "-"
        changed = "; ".join(f"{word} {_ranges(e[key])}" for key, word in (("worse", "worse"), ("better", "better")) if e.get(key))
        lines.append(f"| {e['case']} | {e['model']} | {e['group']} | {e['statement']} | {rate(e['k'], e['n'])} | {was} | "
                     f"{e['verdict']}{': ' + e['why'] if e['why'] else ''} | {changed or '-'} |")
    lines += ["", "**Numbers**", "", "| Case | Number | Least | Median | Most |", "|---|---|---|---|---|"]
    lines += [f"| {n['case']} | {n['name']} | {n['least']} | {n['median']} | {n['worst']} |" for n in table["numbers"]]
    lines += ["", "**Least distance to a limit**", ""]
    if table["limits"]:
        lines += ["| Case | Limit | Asked | Near | Least |", "|---|---|---|---|---|"]
        lines += [f"| {c} | {name} | {v['n']} | {v['near']} | {'-' if v['least'] is None else format(v['least'], '.3g')} |" for c, names in table["limits"].items()
                  for name, v in sorted(names.items(), key=lambda kv: (kv[1]["least"] is None, kv[1]["least"]))]
    else:
        lines.append('The journals hold no "limits" event.')
    lines += ["", "**Reasons given**", ""]
    lines += [f"- {c}, {n} times: {text}" for c, rs in table["reasons"].items() for text, n in rs.items()] or ["- none"]
    if table["without_effect"]:
        lines += ["", f"Variants that changed nothing on this machine: {', '.join(table['without_effect'])}."]
    return "\n".join(lines) + "\n"


def missing_runs(table: dict[str, Any]) -> list[str]:
    """Runs that were planned and are not there, and statements that lost their runs."""
    out = []
    n = {(r["case"], r["model"], r["group"], r["statement"]): r["n"] for r in table["rows"]}
    for case, (_, seeds, release) in CASES.items():
        for model in MODELS if release else ():
            for group, planned in (("normal", seeds), ("other processors", math.ceil(seeds / 3))):
                runs = table["runs"].get(f"{case}/{model}/{group}", 0)
                if runs < planned:
                    out.append(f"{case} {model}, {group}: {runs} of {planned} runs")
                    continue
                for statement, share in STATEMENTS[case].items():
                    said, least = n.get((case, model, group, statement), 0), math.floor(FEWER * share * planned)
                    if said < least:
                        out.append(f"{case} {model}, {group}: only {said} runs say \"{statement}\", at least {least} should")
    return out


def check(tables: Path, src: Path) -> tuple[list[str], list[str], str]:
    """What stands against a release (nothing: fine), what a person has to read, and the name of the table."""
    now = src_hash(src)
    reference = tables / "reference.json"
    found = [p for p in sorted(tables.glob("*.json")) if p != reference and load_table(p).get("src") == now]
    if not found:
        return [f"no table in {tables.name}/ was made from this src/ ({now[:12]}): run the campaign"], [], ""
    table = load_table(found[-1])
    ref = load_table(reference) if reference.exists() else None
    problems = missing_runs(table)
    if table.get("cases") != cases_hash():
        problems.append("the table was made with other cases than tools/campaign.py has now: run the campaign")
    problems += [f"{e['verdict']}: {e.get('case', '')} {e.get('model', '')} {e.get('statement', '')} {e['why']}".replace("  ", " ")
                 for e in judge(table, ref) if e["verdict"] in ("BLOCK", "doubt")]
    silent, said = not_compared(table, ref)
    return problems + silent, said, found[-1].name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="run the campaign, or go on with it")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--case", action="append", choices=list(CASES))
    p.add_argument("--model", action="append", choices=MODELS)
    p.add_argument("--seeds", help="0-99 or 3,7,12; default: the planned number of each case")
    p.add_argument("--no-variants", action="store_true", help="only this processor as it is")
    p.add_argument("--src", type=Path, default=ROOT / "src", help="another src/, for example of the last release")
    p = sub.add_parser("table", help="the table of a campaign folder")
    p.add_argument("dir", type=Path)
    p.add_argument("--also", type=Path, action="append", default=[], metavar="DIR", help="folder of another machine")
    p.add_argument("--save", type=Path, help="also write it as JSON, and as text beside it")
    p.add_argument("--leave-out", action="append", default=[], metavar="CASE=REASON", help="only for a reference: a "
                   "case that its code cannot be measured with")
    p = sub.add_parser("compare", help="against the table of the last release; ends with 1 when something blocks")
    p.add_argument("dir", type=Path, help="campaign folder or saved table")
    p.add_argument("reference", type=Path)
    p = sub.add_parser("check", help="for a release: is there a good table for exactly this code?")
    p.add_argument("--tables", type=Path, default=TABLES)
    p.add_argument("--src", type=Path, default=ROOT / "src")
    p = sub.add_parser("one", help="a single run again")
    p.add_argument("case", choices=list(CASES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", choices=MODELS, default="camera")
    p.add_argument("--variant", choices=list(VARIANTS), default="normal")
    p.add_argument("--keep", type=Path, help="new folder for its files and journals")
    p.add_argument("--src", type=Path, default=ROOT / "src")
    p = sub.add_parser("_here")
    p.add_argument("case")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--folder", type=Path, required=True)
    args = ap.parse_args(argv)
    if getattr(args, "src", None):
        args.src = args.src.resolve()
    if args.command in ("run", "one", "_here"):
        return {"run": run_campaign, "one": one, "_here": here}[args.command](args)
    if args.command == "table":
        table = load_table(args.dir, args.also)
        for text in args.leave_out:
            case, _, reason = text.partition("=")
            if case not in CASES or not reason or any(r["case"] == case for r in table["rows"]):
                raise SystemExit(f"--leave-out {text}: a case that was not run, and the reason (CASE=REASON)")
            table.setdefault("left_out", {})[case] = reason
        ref = load_table(TABLES / "reference.json") if (TABLES / "reference.json").exists() else None
        text = render(table, ref)
        if args.save:
            args.save.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
            args.save.with_suffix(".md").write_text(f"# Campaign {args.save.stem}\n\n{text}", encoding="utf-8")
        print(text)
        return 0
    if args.command == "compare":
        table, ref = load_table(args.dir), load_table(args.reference)
        print(render(table, ref))
        entries = [e for e in judge(table, ref) if e["verdict"] in ("BLOCK", "doubt")]
        for e in entries:
            print(f"{e['verdict']}: {e.get('case', '')} {e.get('model', '')} {e.get('statement', '')} {e['why']}")
        silent, said = not_compared(table, ref)
        for text in silent + said:
            print(text)
        return int(bool(silent) or any(e["verdict"] == "BLOCK" for e in entries))
    problems, said, name = check(args.tables, args.src)
    for text in problems + said:
        print(text)
    if not problems:
        print(f"{name}: made from this code, complete, nothing blocks" + (
            f". Not compared: {len(said)} case(s), see above" if said else ""))
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
