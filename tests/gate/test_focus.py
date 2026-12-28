"""A focus of its own for a place: lens control, the visit, the guard and the giving up."""

from __future__ import annotations

import dataclasses
import json
import math
import shutil

import pytest

from image_guided_ptz.api import Busy, PlaceController
from image_guided_ptz.focus import (GUARD_PAUSE_S, FocusError, FocusHistory, Lens, PlaceFocus,
                                    valid_rect)
from image_guided_ptz.places import PlaceStore, target_from_pose

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture
from test_mapping import _sim_rig
from test_places_sim import make_place_dir

NEAR = 0.25  # lens position of the near object; the scenery behind it is sharp at 0.8
RECT = (0.4, 0.4, 0.6, 0.6)


def _rig(pan=0.0, tilt=-8.0, **kw):
    params = {"seed": 5, "tilt_limits": (-45.0, 0.0), "start_tilt": -8.0, "focus": "steps",
              "focus_near_object": (pan, tilt, 3.5, NEAR), **kw}
    return _sim_rig(**params)


def _lens_at(rig):
    return rig.sim_camera.lens_now()


# ------------------------------------------------------------------------- the lens
@pytest.mark.parametrize("kind", ["steps", "absolute"])
def test_the_sweep_finds_the_near_object_and_finds_it_again(kind):
    rig = _rig(focus=kind, start_zoom=3.0)
    lens = Lens(rig)
    assert abs(_lens_at(rig) - 0.8) < 0.01  # the autofocus went for the scenery
    lens.driver.set_autofocus(False)
    focus, curve = lens.sweep(RECT)
    assert _lens_at(rig) == pytest.approx(NEAR, abs=0.03)
    assert len(curve["values"]) <= 42
    lens.driver.set_autofocus(True)
    rig.clock.sleep(10.0)
    lens.driver.set_autofocus(False)
    lens.go(PlaceFocus.from_dict(json.loads(json.dumps(focus.to_dict()))))
    assert _lens_at(rig) == pytest.approx(NEAR, abs=0.04)


def test_a_lens_that_does_not_come_back_is_an_error():
    rig = _rig(focus="absolute", start_zoom=3.0)
    lens = Lens(rig)
    lens.driver.set_autofocus(False)
    real, n = rig.driver.focus_to, []

    def loose(position):
        n.append(position)
        return real(position if len(n) <= 25 else 1.0)

    rig.driver.focus_to = loose
    with pytest.raises(FocusError, match="not found again"):
        lens.sweep(RECT)


def test_a_slow_lens_that_says_nothing_gets_its_time():
    """An ONVIF focus move returns at once, and the lens travels for seconds."""
    rig = _rig(focus="absolute", start_zoom=3.0)
    cam, clock, travel = rig.sim_camera, rig.clock, 12.0
    way = {}
    known = cam.lens_now

    def lens_now():
        if way:
            done = min(1.0, (clock.now() - way["t"]) * (1 / travel) / max(abs(way["to"] - way["from"]), 1e-9))
            cam.lens = way["from"] + done * (way["to"] - way["from"])
            cam._lens_t = clock.now()
        return known()

    def focus_to(position):
        way.update({"from": cam.lens_now(), "to": position, "t": clock.now()})
        return False

    cam.lens_now, rig.driver.focus_to = lens_now, focus_to
    lens = Lens(rig)
    lens.driver.set_autofocus(False)
    focus, _ = lens.sweep(RECT)
    assert focus.position == pytest.approx(NEAR, abs=0.03)
    before = clock.now()
    lens.nudge(focus, 1)
    assert clock.now() - before < 3.0  # a small way is no reason to wait for the longest one


def test_nothing_to_focus_on_is_an_error_not_a_position():
    rig = _rig(start_zoom=3.0, blind_pan_sector=(-30.0, 30.0))
    lens = Lens(rig)
    lens.driver.set_autofocus(False)
    with pytest.raises(FocusError, match="sharper"):
        lens.sweep(RECT)


def test_a_camera_without_focus_control_says_so():
    with pytest.raises(FocusError, match="no focus control"):
        Lens(_rig(focus=None))

    class Plain:
        pass

    rig = _rig()
    rig.driver = Plain()
    with pytest.raises(FocusError, match="no focus control"):
        Lens(rig)


def test_fine_steps_go_both_ways():
    rig = _rig(start_zoom=3.0)
    lens = Lens(rig)
    lens.driver.set_autofocus(False)
    focus, _ = lens.sweep(RECT)
    at = _lens_at(rig)
    for _ in range(4):
        focus = lens.nudge(focus, 1)
    assert _lens_at(rig) == pytest.approx(at + 0.2 / 6.0, abs=0.012)
    for _ in range(8):
        focus = lens.nudge(focus, -1)
    assert _lens_at(rig) == pytest.approx(at - 0.2 / 6.0, abs=0.02)


@pytest.mark.parametrize("bad", [(0.1, 0.1, 0.105, 0.5), (-0.1, 0, 1, 1), (0, 0, 1, float("nan"))])
def test_a_rectangle_outside_the_picture_or_too_narrow_is_refused(bad):
    with pytest.raises(ValueError):
        valid_rect(bad)


# ------------------------------------------------------------------- with the places
def _controller(sim_map, tmp_path, zoom=2.5, **kw):  # noqa: F811
    data = make_place_dir(sim_map, tmp_path)
    m = PlaceController(data, rig=None, sim=True).runner.m
    kf = m.keyframes[len(m.keyframes) // 2]
    rig = _rig(kf.pan, kf.tilt, **kw)
    ctl = PlaceController(data, rig=rig)
    ctl.runner.create(rig, "nest", target_from_pose(m, kf.pan, kf.tilt, zoom), dwell_s=10.0, interval_s=3600.0)
    ctl.runner.go_home(rig)
    return ctl, rig


def test_a_place_gets_its_focus_every_visit_sets_it_and_drives_use_the_autofocus(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    found = ctl.find_focus("nest", RECT)
    assert ctl.runner.focus_at == "nest" and not rig.sim_camera.autofocus
    assert _lens_at(rig) == pytest.approx(NEAR, abs=0.04)
    assert found["autofocus_off"] and ctl.get_place("nest")["focus"]["rect"] == list(RECT)
    ctl.go_home()
    assert rig.sim_camera.autofocus and ctl.runner.focus_at is None
    assert _lens_at(rig) == pytest.approx(0.8, abs=0.01)

    on = []
    real = rig.driver.pulse
    rig.driver.pulse = lambda *a, **k: (on.append(rig.sim_camera.autofocus), real(*a, **k))[1]
    visit = ctl.go_to("nest")
    assert visit["hit"] and visit["focus"]["set"] and all(on)
    assert visit["focus"]["after"] > 1.5 * visit["focus"]["before"]
    assert _lens_at(rig) == pytest.approx(NEAR, abs=0.04)
    ctl.go_home()
    assert all(on)
    ctl.go_to("nest")
    ctl.close()
    assert rig.sim_camera.autofocus


def test_places_without_a_focus_and_cameras_without_focus_control_are_left_alone(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    touched = []
    rig.driver.set_autofocus = lambda on: touched.append(on)
    assert "focus" not in ctl.go_to("nest")
    ctl.go_home()
    assert not touched and rig.sim_camera.focus_commands == 0

    plain = tmp_path / "plain"
    shutil.copytree(ctl.data_dir, plain)
    PlaceStore(plain).update("nest", focus=PlaceFocus(RECT, 5.0, 1.0, "steps", 30.0).to_dict())
    rig2 = _sim_rig(seed=5, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    ctl2 = PlaceController(plain, rig=rig2)
    pulses = len(rig2.sim_camera.pulse_log)
    with pytest.raises(FocusError):
        ctl2.find_focus("nest", RECT)
    assert len(rig2.sim_camera.pulse_log) == pulses  # no drive for nothing
    visit = ctl2.go_to("nest")
    assert visit["hit"] and not visit["focus"]["set"] and "no focus control" in visit["focus"]["error"]


def test_a_crash_at_a_place_does_not_leave_the_focus_there(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    ctl.find_focus("nest", RECT)
    again = PlaceController(ctl.data_dir, rig=rig)  # the program started again
    assert not rig.sim_camera.autofocus
    again.go_home()
    assert rig.sim_camera.autofocus


def _asks(rig, *answers):
    """``set_autofocus`` first gives these answers (an exception is raised), then works."""
    real, left = rig.driver.set_autofocus, list(answers)

    def ask(on):
        if left:
            answer = left.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        return real(on)

    rig.driver.set_autofocus = ask


@pytest.mark.parametrize("answer", [ConnectionError("one lost request"), False])
def test_the_autofocus_stays_owed_until_the_camera_confirms_it(sim_map, tmp_path, answer):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    ctl.find_focus("nest", RECT)
    assert ctl.focus_held_or_owed
    _asks(rig, answer)
    ctl.runner.release_focus(rig)
    assert ctl.focus_held_or_owed and not rig.sim_camera.autofocus
    ctl.go_home()  # the next session asks again
    assert rig.sim_camera.autofocus and not ctl.focus_held_or_owed
    ctl.go_to("nest")
    _asks(rig, answer)
    ctl.runner.release_focus(rig)
    ctl.close()
    assert rig.sim_camera.autofocus and not ctl.focus_held_or_owed


def _never_confirms(rig):
    """Switches the autofocus on, but never reports it."""
    real, asked = rig.driver.set_autofocus, []

    def ask(on):
        asked.append(on)
        done = real(on)
        return done and not on

    rig.driver.set_autofocus = ask
    return real, asked


def test_a_camera_that_never_confirms_the_autofocus_is_believed_after_three_times(sim_map, tmp_path):  # noqa: F811
    """It cost 1.5 s in every session, and nothing could be learned from the pictures any more."""
    ctl, rig = _controller(sim_map, tmp_path)
    events, visits = [], []
    ctl.add_listener(events.append, events=("autofocus_unconfirmed",))
    ctl.add_listener(visits.append)
    ctl.find_focus("nest", RECT)
    real, asked = _never_confirms(rig)
    for _ in range(2):
        ctl.go_home()
        assert ctl.focus_held_or_owed and not events
    # the number is kept by the next program
    again = PlaceController(ctl.data_dir, rig=rig)
    again.add_listener(events.append, events=("autofocus_unconfirmed",))
    again.go_home()
    assert not again.focus_held_or_owed and events == [{"event": "autofocus_unconfirmed", "commands": 3}]
    n = len(asked)
    again.go_home()
    assert len(asked) == n and not visits
    # the next visit is not another three times, nor another event
    again.go_to("nest")
    assert again.focus_held_or_owed
    again.go_home()
    assert asked[-1] and not again.focus_held_or_owed and len(events) == 1
    # confirmed once: a later silence is asked about again
    again.go_to("nest")
    rig.driver.set_autofocus = real
    again.go_home()
    again.go_to("nest")
    _never_confirms(rig)
    again.go_home()
    assert again.focus_held_or_owed


def test_lost_requests_are_not_counted_as_silence(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    ctl.find_focus("nest", RECT)
    _asks(rig, *[ConnectionError("no answer")] * 5)
    for _ in range(5):
        ctl.go_home()
        assert ctl.focus_held_or_owed and not rig.sim_camera.autofocus
    ctl.go_home()
    assert rig.sim_camera.autofocus and not ctl.focus_held_or_owed


def test_nothing_is_owed_to_a_camera_without_focus_commands(tmp_path):
    from types import SimpleNamespace as NS

    from image_guided_ptz.clock import VirtualClock
    from image_guided_ptz.focus import FocusHold

    def refuses(exc):
        def set_autofocus(on):
            raise exc
        return set_autofocus

    lost, none = ConnectionError("no answer"), RuntimeError("Device doesn`t support service: imaging")
    dead = _Client()
    cases = [(object(), False)]  # a driver without focus methods
    for client, fails, owed in ((_Client(), lost, False), (_Client(), none, False), (dead, lost, True),
                                (_Client(continuous=(-1.0, 1.0)), lost, True)):
        client.set_autofocus = refuses(fails)
        if client is dead:
            client.get_focus_options = lambda: refuses(lost)(None)
        cases.append((_onvif(client), owed))
    for driver, owed in cases:
        hold = FocusHold(tmp_path)
        hold.begin("nest")
        assert hold.give_back(NS(driver=driver, clock=VirtualClock())) is not owed
        assert hold.active is owed


class _Killed(BaseException):
    pass


def test_a_program_killed_in_its_first_sweep_gives_the_autofocus_back_later(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    real, n = rig.driver.focus_step, []

    def step(steps):
        n.append(steps)
        if len(n) == 30:
            raise _Killed
        real(steps)

    rig.driver.focus_step = step
    ctl.runner.release_focus = lambda *_: None  # killed: nothing of the cleanup runs
    with pytest.raises(_Killed):
        ctl.find_focus("nest", RECT)
    rig.driver.focus_step = real
    assert not rig.sim_camera.autofocus and not any(p["focus"] for p in ctl.list_places())
    again = PlaceController(ctl.data_dir, rig=rig)
    assert again.focus_held_or_owed
    again.go_home()
    assert rig.sim_camera.autofocus and not again.focus_held_or_owed


@pytest.mark.parametrize("action", ["clear_focus", "remove_place"])
def test_a_program_killed_at_a_place_that_then_loses_its_focus(sim_map, tmp_path, action):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    ctl.find_focus("nest", RECT)
    again = PlaceController(ctl.data_dir, rig=rig)
    getattr(again, action)("nest")
    again.go_home()
    assert rig.sim_camera.autofocus


def test_a_setup_after_a_killed_program_gets_the_autofocus_back(tmp_path):
    from image_guided_ptz.focus import FocusHold
    from image_guided_ptz.stages.setup import SetupConfig, SetupRunner

    rig = _rig()
    hold = FocusHold(tmp_path / "data")
    hold.begin("nest")
    rig.driver.set_autofocus(False)
    runner = SetupRunner(rig, SetupConfig(data_dir=tmp_path / "data", sim=True, new_home=True))
    runner.stage_bringup = lambda: (_ for _ in ()).throw(NotImplementedError("far enough"))
    assert runner.run()["status"] == "failed"
    assert rig.sim_camera.autofocus and not hold.active


def test_the_autofocus_is_back_before_a_fast_drive_and_after_a_patrol(sim_map, tmp_path):  # noqa: F811
    from image_guided_ptz.stages.places import Patrol

    ctl, rig = _controller(sim_map, tmp_path)
    runner, place = ctl.runner, ctl.store.load()[0]
    runner._hold_focus(runner._lens(rig, None), place)
    at = rig.sim_camera.true_pose()
    on = []
    real = rig.driver.pulse
    rig.driver.pulse = lambda *a, **k: (on.append(rig.sim_camera.autofocus), real(*a, **k))[1]
    runner.go_to_pose(rig, (at[0] + 8.0, at[1]), at[:2])
    assert on and all(on)
    runner._hold_focus(runner._lens(rig, None), place)
    patrol = Patrol(runner, rig)
    patrol._end({"runs": []}, {"id": "x", "started_utc": "", "visits": [], "homes": []}, "safety: test", go_home=False)
    assert rig.sim_camera.autofocus


def test_a_wide_place_with_a_focus_is_not_visited_the_fast_way(sim_map, tmp_path):  # noqa: F811
    """The fast visit ends without setting a focus."""
    ctl, rig = _controller(sim_map, tmp_path, zoom=1.0)
    ctl.store.update("nest", focus=PlaceFocus(RECT, 5.0, 1.0, "steps", 30.0).to_dict())
    visit = ctl.go_to("nest", start=ctl.runner.home_view().wide_pose)
    assert visit["hit"] and not visit.get("fast") and visit["focus"]["set"]


def test_a_failing_focus_move_does_not_fail_the_visit(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    ctl.find_focus("nest", RECT)

    def broken(steps):
        raise OSError("imaging service gone")

    rig.driver.focus_step = broken
    visit = ctl.go_to("nest")
    assert visit["hit"] and not visit.get("error")
    assert "imaging service gone" in visit["focus"]["error"] and rig.sim_camera.autofocus


def test_a_stop_during_the_sweep_ends_it_and_gives_the_autofocus_back(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    real, n = rig.driver.focus_step, []

    def step(steps):
        n.append(steps)
        if len(n) == 30:
            ctl._cancel.set()
        real(steps)

    rig.driver.focus_step = step
    with pytest.raises(KeyboardInterrupt):
        ctl.find_focus("nest", RECT)
    assert len(n) == 30 and rig.sim_camera.autofocus and ctl.get_place("nest")["focus"] is None


def test_the_focus_is_adjusted_only_where_it_is_held(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    with pytest.raises(ValueError, match="visit the place first"):
        ctl.nudge_focus("nest", 1)
    before = ctl.find_focus("nest", RECT)["focus"]["position"]
    assert ctl.nudge_focus("nest", 1)["position"] == pytest.approx(before + 0.25)
    assert ctl.get_place("nest")["focus"]["position"] == pytest.approx(before + 0.25)
    assert ctl.live_picture(focus_peaking=True).shape == ctl.live_picture().shape
    with ctl._exclusive("visiting nest"), pytest.raises(Busy):
        ctl.live_picture()
    ctl.clear_focus("nest")
    assert rig.sim_camera.autofocus and ctl.get_place("nest")["focus"] is None


# --------------------------------------------------------------- the guard while it stays
def _stay(ctl, rig, seconds, visits=1):
    ctl.store.update("nest", dwell_s=seconds, interval_s=1.0)
    commands = rig.sim_camera.focus_commands
    run = ctl.run_patrol(max_visits=visits)
    return run, rig.sim_camera.focus_commands - commands


def test_an_autofocus_that_takes_over_is_corrected_once_in_a_while(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path, focus_autofocus_returns_s=60.0)
    assert ctl.find_focus("nest", RECT)["autofocus_off"] is False
    ctl.go_home()
    run, _ = _stay(ctl, rig, 600.0)
    (watched,) = run["focus"]
    assert watched["refocused"] and watched["needed"]
    moves = [v for v in json.loads((ctl.data_dir / "focus_state.json").read_text())["visits"]["nest"]]
    assert len(moves) == 1 and GUARD_PAUSE_S > 600.0  # once, though it was lost again after a minute


def test_a_bird_in_the_rectangle_moves_nothing(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    ctl.find_focus("nest", RECT)
    ctl.go_home()
    real = rig.frames.read
    seen = []

    def read():
        frame = real()
        if ctl.runner.focus_at and not rig.sim_camera.autofocus and int(rig.clock.now()) % 40 < 12:
            seen.append(1)
            h, w = frame.image.shape[:2]
            frame.image[int(0.35 * h):int(0.65 * h), int(0.35 * w):int(0.65 * w)] = 90
        return frame

    _, before = _stay(ctl, rig, 1.0)  # one visit without the disturbance: the moves of the arrival
    rig.frames.read = read
    run, moves = _stay(ctl, rig, 300.0)
    assert seen and not run["focus"][0]["refocused"] and moves == before


def test_focus_control_ends_where_it_is_needed_again_and_again(tmp_path):
    h = FocusHistory(tmp_path)
    for i in range(5):
        assert h.add("nest", 1000.0 + 3600 * i, needed=True, moved=True) is None
    assert "5 of 6" in h.add("nest", 1000.0 + 3600 * 5, needed=False, moved=False)
    assert h.stopped("nest") and h.stopped("gate") is None
    h.forget("nest")
    assert h.stopped("nest") is None
    for i in range(20):  # now and then is fine, and yesterday does not count
        assert h.add("nest", 1e6 + 7200 * i, needed=i % 3 == 0, moved=True) is None


def test_a_stopped_place_is_visited_without_focus_moves_and_says_why(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    ctl.find_focus("nest", RECT)
    ctl.go_home()
    for i in range(6):
        ctl.runner.focus_history.add("nest", 1000.0 + i, needed=True, moved=True)
    commands = rig.sim_camera.focus_commands
    visit = ctl.go_to("nest")
    assert visit["hit"] and not visit["focus"]["set"] and rig.sim_camera.focus_commands == commands
    assert "no longer used" in ctl.list_places()[0]["focus_note"]
    ctl.find_focus("nest", RECT)  # asked for again: a new chance
    assert ctl.list_places()[0]["focus_note"] is None


def test_a_place_saved_by_an_older_version_loads(tmp_path):
    from image_guided_ptz.places import Place

    old = {k: v for k, v in dataclasses.asdict(Place("a", "a", 0.0, 0.0, 1.0, "r", "w")).items() if k != "focus"}
    assert Place.from_dict(old).focus is None


# ---------------------------------------------------------------------------- ONVIF
class _Client:
    """Records what the driver asks an ONVIF camera to do with its focus."""

    def __init__(self, **options):
        self.options = {"absolute": None, "relative": None, "continuous": None, **options}
        self.sent = []

    def get_focus_options(self):
        return self.options

    def focus_status(self):
        raise RuntimeError("Optional Action Not Implemented")

    def __getattr__(self, name):
        return lambda *a: self.sent.append((name, *a))


def _onvif(client):
    from image_guided_ptz.clock import VirtualClock
    from image_guided_ptz.config import CameraSettings
    from image_guided_ptz.drivers.onvif_driver import OnvifDriver

    settings = CameraSettings(host="192.0.2.1", onvif_port=80, user="u", password="p", rtsp_url=None)
    return OnvifDriver(settings, clock=VirtualClock(), client=object(), focus_client=client)


def test_onvif_uses_the_focus_moves_the_camera_declares():
    client = _Client(continuous=(-1.0, 1.0), relative=(-1.0, 1.0))
    d = _onvif(client)
    assert d.focus_info().kind == "steps"
    d.focus_step(-2.0)
    assert client.sent == [("start_focus", -0.5), ("stop_focus",)] and d.clock.now() == pytest.approx(0.4)
    client = _Client(relative=(-1.0, 1.0))
    _onvif(client).focus_step(1.0)
    assert client.sent == [("relative_focus", pytest.approx(0.05))]
    client = _Client(absolute=(0.0, 100.0))
    d = _onvif(client)
    assert (d.focus_info().kind, d.focus_info().high) == ("absolute", 100.0)
    d.focus_to(500.0)
    assert client.sent == [("absolute_focus", 100.0)]
    assert _onvif(_Client()).focus_info() is None


def test_onvif_stops_the_focus_whatever_happens():
    client = _Client(continuous=(-1.0, 1.0))
    d = _onvif(client)

    def interrupted(_seconds):
        raise KeyboardInterrupt

    d.clock.sleep = interrupted
    with pytest.raises(KeyboardInterrupt):
        d.focus_step(1.0)
    assert client.sent[-1] == ("stop_focus",)


def test_onvif_focus_steps_are_bounded_and_a_lost_stop_is_sent_again():
    client = _Client(continuous=(-1.0, 1.0))
    d = _onvif(client)
    d.focus_step(100.0)
    assert d.clock.now() == pytest.approx(0.5)
    lost = [ConnectionError("lost")]

    def stop():
        client.sent.append(("stop_focus",))
        if lost:
            raise lost.pop()

    client.stop_focus = stop
    client.sent.clear()
    d.focus_step(1.0)
    assert client.sent == [("start_focus", 0.5), ("stop_focus",), ("stop_focus",)]


class _SlowLens(_Client):
    """Answers a move at once and travels ``speed`` units per second."""

    def __init__(self, speed, says, **options):
        super().__init__(absolute=(0.0, 100.0), **options)
        self.speed, self.says, self.way = speed, says, None

    def absolute_focus(self, position):
        self.way = (self.at(), position, self.clock.now())

    def at(self):
        if self.way is None:
            return 0.0
        start, end, since = self.way
        left = abs(end - start) - self.speed * (self.clock.now() - since)
        return end if left <= 0 else end - math.copysign(left, end - start)

    def focus_status(self):
        moving = self.way is not None and self.at() != self.way[1]
        return self.says(moving, self.at())


@pytest.mark.parametrize(("says", "told"), [
    (lambda moving, at: (moving, at), True),
    (lambda moving, at: (moving, None), True),
    (lambda moving, at: (None, at), True),  # MoveStatus UNKNOWN: the position tells
    (lambda moving, at: (False, 0.0), False),  # always the same answer
    (lambda moving, at: (False, 100.0), False),  # says where it was sent, not where it is
])
def test_onvif_waits_until_a_slow_lens_has_arrived(says, told):
    client = _SlowLens(8.0, says)
    d = client.driver = _onvif(client)
    client.clock = d.clock
    assert d.focus_to(100.0) is told
    if told:
        assert client.at() == 100.0 and d.clock.now() < 14.0
    else:
        assert d.clock.now() < 1.5  # the caller waits by the distance


def test_onvif_gives_up_on_a_lens_that_never_arrives():
    client = _SlowLens(0.0, lambda moving, at: (True, None))
    d = _onvif(client)
    client.clock = d.clock
    with pytest.raises(RuntimeError, match="still moves"):
        d.focus_to(100.0)


def test_onvif_without_an_imaging_service_has_no_focus_control():
    client = _Client()
    client.get_focus_options = lambda: (_ for _ in ()).throw(RuntimeError("no such service"))
    assert _onvif(client).focus_info() is None


def test_the_onvif_focus_requests(monkeypatch):
    """What goes over the wire, and that the camera's own answer decides."""
    from types import SimpleNamespace as NS

    from image_guided_ptz.drivers.onvif_focus import FocusClient

    sent, mode, status = [], {"now": "AUTO"}, {}

    class Imaging:
        def create_type(self, name):
            return NS(kind=name)

        def GetMoveOptions(self, r):  # noqa: N802
            return {"Continuous": {"Speed": {"Min": -1.0, "Max": 1.0}}, "Absolute": None}

        def Move(self, r):  # noqa: N802
            sent.append((r.VideoSourceToken, r.Focus))

        def Stop(self, r):  # noqa: N802
            raise RuntimeError("Optional Action Not Implemented")

        def GetStatus(self, r):  # noqa: N802
            return status

        def SetImagingSettings(self, r):  # noqa: N802
            assert r.ImagingSettings.keys() == {"Focus"} and r.ForcePersistence is False
            if mode["now"] != "stuck":
                mode["now"] = r.ImagingSettings["Focus"]["AutoFocusMode"]

        def GetImagingSettings(self, r):  # noqa: N802
            return {"Focus": {"AutoFocusMode": mode["now"]}}

    profile = {"token": "main", "VideoSourceConfiguration": {"SourceToken": "lens2"}}
    ptz = NS(_ensure_services=lambda: (None, "main"), _camera=NS(create_imaging_service=Imaging),
             _profiles=[{"token": "other"}, profile], _media=None)
    f = FocusClient(ptz)
    assert f.get_focus_options() == {"absolute": None, "relative": None, "continuous": (-1.0, 1.0)}
    f.start_focus(0.5)
    f.stop_focus()
    assert sent == [("lens2", {"Continuous": {"Speed": 0.5}}), ("lens2", {"Continuous": {"Speed": 0.0}})]
    assert f.focus_status() == (None, None)
    status["FocusStatus20"] = {"Position": 0.25, "MoveStatus": "MOVING"}
    assert f.focus_status() == (True, 0.25)
    status["FocusStatus20"] = {"MoveStatus": "IDLE"}
    assert f.focus_status() == (False, None)
    assert f.set_autofocus(False) is True and f.set_autofocus(True) is True
    mode["now"] = "stuck"
    assert f.set_autofocus(False) is False


def test_the_web_page_finds_adjusts_and_clears_a_focus(sim_map, tmp_path):  # noqa: F811
    import urllib.error
    import urllib.request

    from image_guided_ptz.web import WebApp, start_server

    ctl, rig = _controller(sim_map, tmp_path)
    app = WebApp(ctl)
    server = start_server(app, port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            return r.read()

    try:
        with pytest.raises(urllib.error.HTTPError) as bad:
            call("/api/places/nest/focus", {"rect": [0.1, 0.1, 0.1, 0.1]})
        assert bad.value.code == 400 and app.current is None
        call("/api/places/nest/focus", {"rect": list(RECT)})
        app.run_job(app.jobs.get())
        assert json.loads(call("/api/status"))["focus_at"] == "nest"
        before = ctl.get_place("nest")["focus"]["position"]
        call("/api/places/nest/nudge-focus", {"direction": -1})
        app.run_job(app.jobs.get())
        assert ctl.get_place("nest")["focus"]["position"] == pytest.approx(before - 0.25)
        assert call("/api/live.jpg?peaking=1")[:2] == b"\xff\xd8"
        call("/api/places/nest/clear-focus", {})
        assert rig.sim_camera.autofocus and json.loads(call("/api/places"))[0]["focus"] is None
    finally:
        server.shutdown()
        ctl.close()
