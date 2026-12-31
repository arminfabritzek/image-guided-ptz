"""Target following on the simulator.

The caller's detector is played by :class:`SimTarget`: an object at a direction in the
simulated world (it can move) whose box is computed from the simulated camera's true
pose and zoom at the time of each call, like a detector that analyses every frame.
Nothing in the simulator was changed for these tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz.control import QUICK_ZOOM_EXTRA_LN
from image_guided_ptz.drivers.base import MIN_PULSE_MS
from image_guided_ptz.follow import FollowConfig, Follower, FollowState, Observation, TargetSlot, plan_step
from image_guided_ptz.session import Session

from test_mapping import _sim_rig
from test_session_bringup import _true_model


class SimTarget:
    """A round object of ``radius_deg`` at ``where(t) -> (pan, tilt)`` (simulator frame);
    ``visible(t)`` switches it on and off. ``latest()`` is the box of the current view."""

    def __init__(self, rig, where, radius_deg, target_size=0.18, visible=lambda t: True):
        self.rig, self.where, self.radius, self.size, self.visible = rig, where, radius_deg, target_size, visible
        p = rig.sim_camera.params
        self.w, self.h, self.f_wide = p.width, p.height, p.focal_wide
        self.seen: list[Observation] = []

    def box(self):
        t = self.rig.clock.now()
        if not self.visible(t):
            return None
        pan, tilt, zoom = self.rig.sim_camera.true_pose()
        f = self.f_wide * zoom
        c = geo.direction_to_pixel(geo.direction(*self.where(t)), (pan, tilt), f, self.w, self.h)
        if c is None:
            return None
        r = math.tan(math.radians(self.radius)) * f
        x0, y0, x1, y1 = c[0] - r, c[1] - r, c[0] + r, c[1] + r
        if x1 <= 0 or y1 <= 0 or x0 >= self.w or y0 >= self.h:
            return None  # out of view
        return x0, y0, x1, y1

    def latest(self):
        b = self.box()
        if b is None:
            return None
        obs = Observation.from_box(b, (self.h, self.w, 3), self.size, self.rig.clock.now())
        self.seen.append(obs)
        return obs


def _setup(**rig_kw):
    rig = _sim_rig(seed=5, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, **rig_kw)
    model = _true_model(rig.sim_camera.params)
    model.tilt_offset_deg = rig.sim_camera.params.start_tilt
    return rig, model


def _session(rig, tmp_path, name="follow"):
    return Session(rig.driver, rig.frames, name=name, clock=rig.clock, out_dir=tmp_path / name, install_signals=False)


def _follow(rig, model, source, tmp_path, cfg=None, zoom=1.0, **state_kw):
    with _session(rig, tmp_path) as s:
        st = FollowState(zoom=zoom, tilt=rig.sim_camera.true_pose()[1], zoom_max=4.0, **state_kw)
        f = Follower(s, model, source, cfg or FollowConfig(), state=st)
        res = f.run()
        intents = [e for e in s.events if e["event"] == "pulse_intent"]
    return res, f, intents


def test_follow_centres_a_moving_box(tmp_path):
    rig, model = _setup()
    # starts a quarter image right and below, then moves left at 1 deg/s for 25 s, then is gone
    tgt = SimTarget(rig, lambda t: (14.0 - 1.0 * min(t, 25.0), -14.0), 2.5, visible=lambda t: t < 40.0)
    res, f, intents = _follow(rig, model, tgt, tmp_path, cfg=FollowConfig(zoom_dead_zone_ln=9.0, calm_zone=0.04))
    assert res["reason"] == "target lost"
    assert intents and all(e["duration_ms"] <= 1000 for e in intents)
    late = [o for o in tgt.seen if 30.0 <= o.t < 40.0]  # target still again after 25 s
    assert late, len(tgt.seen)
    off = np.array([max(abs(o.cx - 0.5), abs(o.cy - 0.5)) for o in late])
    assert np.median(off) <= 0.06, off
    # while it moved, it never left the view and stayed near the centre
    moving = [o for o in tgt.seen if 8.0 <= o.t < 25.0]
    assert moving and max(max(abs(o.cx - 0.5), abs(o.cy - 0.5)) for o in moving) < 0.25


def test_follow_zooms_towards_the_target_size(tmp_path):
    rig, model = _setup()
    # a 4 deg object needs about 2.5x to fill 18 % of the frame
    tgt = SimTarget(rig, lambda t: (6.0, -10.0), 4.0, target_size=0.18, visible=lambda t: t < 60.0)
    res, f, intents = _follow(rig, model, tgt, tmp_path, cfg=FollowConfig(calm_zone=0.04, widen_after=9.0))
    zoom_in = [e for e in intents if e["zoom"] > 0]
    assert zoom_in, intents
    last = [o for o in tgt.seen if 45.0 <= o.t < 60.0]
    assert last
    ln_err = [abs(math.log(o.area / 0.18)) for o in last]
    assert max(ln_err) <= 0.4, ln_err
    # It zooms before it is centred, so what is left may be more than the dead zone at the end, but only if
    # the shortest pulse would turn more than twice as far.
    for axis, size, off in (("pan", model.width, [o.cx - 0.5 for o in last]),
                            ("tilt", model.height, [o.cy - 0.5 for o in last])):
        shortest = max(f_.angle(max(MIN_PULSE_MS, f_.min_effective_ms))
                       for f_ in (model.fit_for(axis, way, zoom=res["zoom"]) for way in (1, -1)))
        assert max(map(abs, off)) <= max(0.04, 0.5 * shortest * model.px_per_deg(res["zoom"]) / size) + 0.002
    true_zoom = rig.sim_camera.true_pose()[2]
    assert 1.8 < true_zoom < 3.5, true_zoom
    assert res["zoom"] == pytest.approx(true_zoom, rel=0.15)  # the follower's own estimate, measured in the image


def test_a_zoom_pulse_that_more_than_doubles_the_picture_is_measured(tmp_path):
    """One pulse of 1 s on a zoom motor 1.4 times as fast as its model: 2.24x, clearly to be seen,
    and the object then has the wanted size, so it is the only one."""
    rig, model = _setup(zoom_rate=1.4 * math.log(10.0) / 5.0, speed_noise=0.0, duration_jitter_s=0.0)
    tgt = SimTarget(rig, lambda t: (0.0, -8.0), 4.5, visible=lambda t: t < 30.0)
    res, f, intents = _follow(rig, model, tgt, tmp_path, cfg=FollowConfig(widen_after=9.0))
    assert [e["duration_ms"] for e in intents if e["zoom"]] == [1000] and rig.sim_camera.true_pose()[2] > 2.05
    assert res["zoom"] == pytest.approx(rig.sim_camera.true_pose()[2], rel=0.02)


def test_following_does_not_swing_around_the_largest_zoom(tmp_path):
    """A small object, and a camera that zooms in 1.4 times as far as its model says and far beyond the
    limit (4x here): one pulse passes the limit. Being a little above it is no reason to zoom out again."""
    rig, model = _setup(zoom_rate=1.4 * math.log(10.0) / 5.0)
    model.zoom.rate_out *= 1.4  # only the way in is off, as measured on a real camera
    tgt = SimTarget(rig, lambda t: (0.0, -8.0), 0.8, visible=lambda t: t < 60.0)
    res, f, intents = _follow(rig, model, tgt, tmp_path, cfg=FollowConfig(widen_after=9.0), zoom=1.0)
    directions = [e["zoom"] > 0 for e in intents if e["zoom"]]
    assert directions and all(directions), directions
    assert 3.0 < rig.sim_camera.true_pose()[2] < 5.5


def test_above_the_largest_zoom_only_a_large_object_moves_the_zoom():
    _, model = _setup()
    st = FollowState(zoom=4.4, tilt=-10.0, zoom_max=4.0)
    small, large = (Observation(0.5, 0.5, area, 0.18, 0.0) for area in (0.02, 0.6))
    assert plan_step(small, st, model, FollowConfig()) == []
    (out,) = plan_step(large, st, model, FollowConfig())
    assert out.axis == "zoom" and out.direction < 0


def test_dead_zone_no_jitter(tmp_path):
    """A box inside the dead zone at about the wanted size, with detector jitter of 2 %
    of the frame, never moves the camera."""
    rig, model = _setup()
    rng = np.random.default_rng(3)
    pan0, tilt0, _ = rig.sim_camera.true_pose()
    p = rig.sim_camera.params
    radius = math.degrees(math.atan(math.sqrt(0.18 * p.width * p.height) / 2 / p.focal_wide))  # box area 0.18
    jitter = {}

    def where(t):
        k = round(t, 1)
        if k not in jitter:
            jitter[k] = rng.uniform(-0.7, 0.7, size=2)  # deg, about 2 % of the frame
        return pan0 + jitter[k][0], tilt0 + jitter[k][1]

    tgt = SimTarget(rig, where, radius, visible=lambda t: t < 30.0)
    res, f, intents = _follow(rig, model, tgt, tmp_path)
    assert len(tgt.seen) > 100
    assert res["pulses"] == 0 and not intents, intents


def test_plan_step_dead_zone_and_overshoot_guard():
    _rig, model = _setup()
    cfg = FollowConfig()
    st = FollowState(zoom=1.0, tilt=-8.0)
    inside = Observation(0.53, 0.47, 0.18, 0.18, 0.0)
    assert plan_step(inside, st, model, cfg) == []
    right = Observation(0.75, 0.5, 0.18, 0.18, 0.0)
    (mv,) = plan_step(right, st, model, cfg)
    assert mv.axis == "pan" and mv.direction == 1 and 0 < mv.duration_ms <= cfg.max_pulse_ms
    # centred but too small: zoom in; unknown zoom: never zoom in blind
    small = Observation(0.5, 0.5, 0.02, 0.18, 0.0)
    (z,) = plan_step(small, st, model, cfg)
    assert z.axis == "zoom" and z.direction == 1
    assert plan_step(small, FollowState(zoom=None), model, cfg) == []
    # too big: zoom out, but never past the wide stop
    big = Observation(0.5, 0.5, 0.6, 0.18, 0.0)
    assert plan_step(big, FollowState(zoom=1.0), model, cfg) == []
    (z,) = plan_step(big, FollowState(zoom=3.0), model, cfg)
    assert z.direction == -1


def test_target_lost_stops_after_the_timeout(tmp_path):
    rig, model = _setup()
    tgt = SimTarget(rig, lambda t: (10.0, -8.0), 2.5, visible=lambda t: t < 12.0)
    cfg = FollowConfig(lost_timeout_s=10.0, zoom_dead_zone_ln=9.0)
    res, f, intents = _follow(rig, model, tgt, tmp_path, cfg=cfg)
    assert res["reason"] == "target lost"
    last_seen = max(o.t for o in tgt.seen)
    assert last_seen < 12.5
    # no pulse after the target was gone, and the run ended one timeout after the last box
    assert all(e["t"] <= last_seen + 1.0 for e in intents)
    assert rig.clock.now() - last_seen == pytest.approx(10.0, abs=1.0)


def test_end_stop_is_found_and_not_pushed_into(tmp_path):
    """A target below the lowest tilt the camera reaches: the follower finds the stop in
    the image (the background stops moving) and does not keep driving into it, while
    pan still centres the target. Runs under both end-stop models of the suites."""
    rig, model = _setup()
    # starts in view, sinks at 2 deg/s to 10 deg below the stop and stays there
    tgt = SimTarget(rig, lambda t: (8.0, max(-55.0, -15.0 - 2.0 * t)), 2.0, visible=lambda t: t < 120.0)
    res, f, intents = _follow(rig, model, tgt, tmp_path, cfg=FollowConfig(zoom_dead_zone_ln=9.0, calm_zone=0.04))
    assert res["end_stops"].get("tilt") == -1, res
    found_at = next(s["t"] for s in f.steps if (s.get("response") or {}).get("tilt", {}).get("end_stop"))
    later_down = [e["t"] for e in intents if e["tilt"] < 0 and e["t"] > found_at]
    assert not later_down, (found_at, later_down)
    assert abs(rig.sim_camera.true_pose()[1] - rig.sim_camera.params.tilt_limits[0]) < 2.0
    late = [o for o in tgt.seen if o.t > 90.0]
    assert late and max(abs(o.cx - 0.5) for o in late) <= 0.06


def test_stop_is_sent_when_following_fails(tmp_path):
    """Any error while following (here the caller's box source) leaves the camera
    stopped: the follower sends a stop in ``finally``."""
    rig, model = _setup()
    tgt = SimTarget(rig, lambda t: (20.0, -8.0), 2.5)
    calls = {"n": 0}
    stops: list[int] = []
    real_stop = rig.driver.stop

    def counting_stop():
        stops.append(len(rig.sim_camera.pulse_log))
        real_stop()

    rig.driver.stop = counting_stop

    class Failing:
        def latest(self):
            calls["n"] += 1
            if calls["n"] > 3:
                raise RuntimeError("detector crashed")
            return tgt.latest()

    with pytest.raises(RuntimeError, match="detector crashed"):
        _follow(rig, model, Failing(), tmp_path)
    assert rig.sim_camera.pulse_log, "the follower moved before the error"
    assert stops and stops[0] == len(rig.sim_camera.pulse_log)  # first stop after the last pulse


def test_target_slot_and_box_validation():
    slot = TargetSlot()
    assert slot.latest() is None and not slot.wanted(0.0, 2.0)
    slot.put(Observation.from_box((10, 20, 30, 60), (100, 200, 3), 0.18, 5.0))
    obs = slot.latest()
    assert obs.cx == pytest.approx(0.1) and obs.cy == pytest.approx(0.4) and obs.area == pytest.approx(0.04)
    assert slot.wanted(6.0, 2.0) and not slot.wanted(8.0, 2.0)
    slot.nothing(6.5)
    assert slot.latest() is None
    with pytest.raises(ValueError):
        Observation.from_box((30, 20, 10, 60), (100, 200), 0.18, 0.0)
    with pytest.raises(ValueError):
        Observation.from_box((10, 20, 30, 60), (100, 200), 1.5, 0.0)
    with pytest.raises(ValueError):
        Observation.from_box((10, 20, 30, 60), (100,), 0.18, 0.0)


# ------------------------------------------------------------ with places and the patrol
from test_goto_benchmark import sim_map  # noqa: E402,F401 - module-scoped sim map fixture
from test_places_sim import make_place_dir  # noqa: E402


class SimTargetSlot(SimTarget):
    """SimTarget in the place of the controller's TargetSlot."""

    def wanted(self, now, within_s, min_boxes=1):
        return self.box() is not None  # a steady target: seen in every frame

    def nothing(self, t):
        pass

    def clear(self):
        pass


def _controller(sim_map, tmp_path, zoom=1.6, **rig_kw):  # noqa: F811
    from image_guided_ptz.api import PlaceController
    from image_guided_ptz.places import target_from_pose

    data = make_place_dir(sim_map, tmp_path)
    rig = _sim_rig(seed=5, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, **rig_kw)
    ctl = PlaceController(data, rig=rig)
    m = ctl.runner.m
    for name, kf in (("links", m.keyframes[0]), ("rechts", m.keyframes[-1])):
        ctl.runner.create(rig, name, target_from_pose(m, kf.pan, kf.tilt, zoom), dwell_s=20.0, interval_s=3600.0)
    ctl.runner.go_home(rig)
    return ctl, rig


def test_following_interrupts_the_patrol_and_the_patrol_resumes(sim_map, tmp_path):  # noqa: F811
    """A target shows up while the patrol dwells at its first place: following takes the
    camera (the dwell ends), the target leaves, the camera goes home after the timeout,
    and the patrol goes on with the next place. One job owns the camera at any time."""
    ctl, rig = _controller(sim_map, tmp_path)
    on = {}
    events = []

    def after_visit(ev):
        events.append(ev)
        if "t" not in on:  # the target appears right after the first visit, next to the place
            p = ctl.store.get(ev["slug"])
            on.update(t=rig.clock.now(), where=(p.pan + 2.0, p.tilt - 1.0))

    ctl.add_listener(after_visit)
    ctl.add_listener(events.append, events=("follow_started", "target_lost", "follow_ended"))
    ctl._target = SimTargetSlot(rig, lambda t: on["where"], 2.0,
                                visible=lambda t: "t" in on and on["t"] <= t < on["t"] + 15.0)
    run = ctl.run_patrol(max_visits=2)
    kinds = [e.get("event", "visit") for e in events]
    assert kinds == ["visit", "follow_started", "target_lost", "visit"], kinds
    assert [e["slug"] for e in events if e.get("event", "visit") == "visit"] == ["links", "rechts"]
    lost = events[2]
    assert lost["reason"] == "target lost" and lost["pulses"] >= 1 and lost["home"]["ok"], lost
    assert len(run["follows"]) == 1 and run["follows"][0]["home_ok"], run.get("follows")
    assert all(v["hit"] for v in run["visits"]), run["visits"]
    assert run["position"] == "home" and run["reason"] == "max visits"
    # the follower moved towards the target, and nothing was sent after it was gone
    assert len(ctl._target.seen) > 10


def test_hold_and_extend_a_visit(sim_map, tmp_path):  # noqa: F811
    """A caller can extend the dwell at the current place or hold it; a forgotten hold
    ends at the patrol's ``max_hold_s``."""
    ctl, rig = _controller(sim_map, tmp_path)
    marks = {}
    real_home = ctl.runner.go_home

    def go_home(*a, **kw):
        marks.setdefault("home", rig.clock.now())
        return real_home(*a, **kw)

    ctl.runner.go_home = go_home

    def after_visit(ev):
        marks["visit"] = rig.clock.now()
        assert ctl.hold_visit(45.0)
    ctl.add_listener(after_visit)
    ctl.run_patrol(max_visits=1, only=["links"])
    assert 45.0 - 1e-6 <= marks["home"] - marks["visit"] <= 47.0, marks  # float sums of the virtual clock
    assert not ctl.hold_visit(10.0)  # no visit running: refused

    marks.clear()
    ctl.remove_listener(after_visit)

    def hold_forever(ev):
        marks["visit"] = rig.clock.now()
        assert ctl.hold_visit()
    ctl.add_listener(hold_forever)
    from image_guided_ptz.places import load_patrol_state, save_patrol_state

    st = load_patrol_state(ctl.data_dir)
    st["last_attempt"] = {}
    save_patrol_state(ctl.data_dir, st)
    ctl.run_patrol(max_visits=1, only=["links"], max_hold_s=60.0)
    assert 60.0 - 1e-6 <= marks["home"] - marks["visit"] <= 62.0, marks


def test_follow_api_starts_when_free_refuses_when_busy_and_goes_home_when_lost(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    events = []
    ctl.add_listener(events.append, events=("follow_started", "target_lost", "follow_ended"))
    ctl._lock.acquire()  # another action owns the camera
    try:
        r = ctl.follow((180, 100, 220, 130), (224, 400, 3), 0.18)
        assert r["accepted"] is False and r["state"] == "busy"
    finally:
        ctl._lock.release()
    r = ctl.follow((180, 100, 220, 130), (224, 400, 3), 0.18)
    assert r == {"accepted": True, "state": "following"}
    ctl._follow_thread.join(120)
    assert not ctl._follow_thread.is_alive()
    assert [e["event"] for e in events] == ["follow_started", "target_lost"], events
    assert events[-1]["home"]["ok"] and not ctl.busy
    with pytest.raises(ValueError):
        ctl.follow((220, 100, 180, 130), (224, 400, 3), 0.18)
    ctl.close()


def test_an_error_while_following_stops_the_camera_and_goes_home(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    events = []
    ctl.add_listener(events.append, events=("follow_started", "target_lost", "follow_ended"))

    class Broken(TargetSlot):
        def latest(self):
            raise RuntimeError("detector went away")

    ctl._target = Broken()
    ctl._target.put(Observation.from_box((180, 100, 220, 130), (224, 400, 3), 0.18, rig.clock.now()))
    ctl._follow_thread = None
    with ctl._exclusive("following"):
        res = ctl._run_follow()
    assert res["reason"] == "error" and "detector went away" in res["error"]
    assert res["home"]["ok"], res["home"]
    assert [e["event"] for e in events] == ["follow_started", "follow_ended"]
    ctl.close()


# ------------------------------------------------------------ taking a visit over on its way
FOLLOW_EVENTS = ("follow_started", "target_lost", "follow_ended")


def _on_pulse(rig, fn):
    """Call ``fn(kwargs)`` after every pulse the driver sends."""
    real = rig.driver.pulse

    def pulse(*a, **kw):
        rec = real(*a, **kw)
        fn(kw)
        return rec

    rig.driver.pulse = pulse


def _visiting(ctl, slug):
    """True while the patrol is on its way to ``slug`` (visit started, not finished)."""
    st = ctl.status
    return st.get("state") == "visiting" and st.get("place") == slug


@pytest.mark.parametrize("zoom, pulses, zoom_known", [(1.6, 1, True), (2.3, 1, True), (1.6, 3, False)])
def test_following_takes_a_visit_over_on_its_way_and_the_place_is_visited_afterwards(sim_map, tmp_path, zoom, pulses, zoom_known):  # noqa: F811
    """A target shows up while the patrol drives to its second place: following takes
    the camera at the next pulse (no zoom-out first, the visit is not counted), the
    target leaves, the camera goes home, and the place is visited afterwards. After the
    third pulse the zoom is 1.0x by calculation only: following looks for the stop itself.
    From 2.3x the first pulse ends at 1.2x: still known, so following may zoom in. That case has a motor
    without noise: with it, one pulse ends anywhere from 1.05x to 1.44x."""
    steady = {"speed_noise": 0.0, "duration_jitter_s": 0.0} if zoom > 2.0 else {}
    ctl, rig = _controller(sim_map, tmp_path, zoom=zoom, **steady)
    on = {"pulses": 0}
    events = []

    def hook(kw):
        if "t" in on or not _visiting(ctl, "rechts"):
            return
        on["pulses"] += 1
        if on["pulses"] == pulses:  # on the way
            pan, tilt, zoom = rig.sim_camera.true_pose()
            on.update(t=rig.clock.now(), where=(pan + 1.5, tilt - 1.0), zoom=zoom)

    _on_pulse(rig, hook)
    ctl.add_listener(events.append, events=("visit",) + FOLLOW_EVENTS)
    ctl._target = SimTargetSlot(rig, lambda t: on["where"], 2.0,
                                visible=lambda t: "t" in on and on["t"] <= t < on["t"] + 15.0)
    run = ctl.run_patrol(max_visits=2)
    kinds = [e.get("event", "visit") for e in events]
    assert kinds == ["visit", "follow_started", "target_lost", "visit"], kinds
    assert [e["slug"] for e in events if e.get("event", "visit") == "visit"] == ["links", "rechts"]
    (taken,) = run["taken_over"]
    assert taken["slug"] == "rechts" and (zoom_known or on["zoom"] == 1.0), (taken, on)
    if zoom > 2.0:
        assert 1.15 < on["zoom"] < 1.35 and taken["zoom"] is not None, (taken, on)
    if taken["zoom"] is None:  # the first pulse may already reach the stop by calculation
        # The way out, ln(zoom) + QUICK_ZOOM_EXTRA_LN, goes in two equal pulses here, so the first one
        # reaches 1.0x by calculation only from ln(zoom) <= QUICK_ZOOM_EXTRA_LN. The true zoom is read
        # when the pulse returns, while the camera still coasts: a motor slower than calculated by the
        # share s is then up to s * QUICK_ZOOM_EXTRA_LN short of it. Four sigma of the simulator's speed
        # noise (1 run in 30000); four sigma of its start jitter (16 ms) are made up for by the 15 ms
        # the command itself takes longer than the pulse.
        slow = 4 * rig.sim_camera.params.speed_noise
        assert on["zoom"] < math.exp(slow * QUICK_ZOOM_EXTRA_LN), (taken, on)
    else:
        assert zoom_known and taken["zoom"] == pytest.approx(on["zoom"], rel=0.15), (taken, on)
    assert all(v["hit"] for v in run["visits"]) and len(run["visits"]) == 2, run["visits"]
    assert events[2]["home"]["ok"] and events[2]["pulses"] >= 1
    # the taken-over visit is logged but not judged
    from image_guided_ptz.stages.places import summarize_visits
    s = summarize_visits(ctl.data_dir, run_ids=[run["id"]])
    assert s["all"]["visits"] == 2 and s["all"]["hits"] == 2, s["all"]


def test_a_visit_taken_over_while_zooming_hands_over_the_measured_zoom(sim_map, tmp_path):  # noqa: F811
    # a zoom motor at 0.6 of its usual speed: the first pulse gets to 1.6 ** 0.6 = 1.33x, so a second
    # one must follow, and the visit is taken over before that one
    ctl, rig = _controller(sim_map, tmp_path, zoom_rate=0.6 * math.log(10.0) / 5.0, speed_noise=0.0,
                           duration_jitter_s=0.0)
    on = {"zooms": 0}
    started = []

    def hook(kw):
        if "t" in on or not _visiting(ctl, "rechts") or not kw.get("zoom"):
            return
        on["zooms"] += 1
        if on["zooms"] == 1:  # after the first zoom pulse on the way in (the visit measures it)
            pan, tilt, zoom = rig.sim_camera.true_pose()
            on.update(t=rig.clock.now(), where=(pan - 1.0, tilt + 0.5), zoom=zoom)

    _on_pulse(rig, hook)

    def at_start(ev):
        started.append(rig.sim_camera.true_pose()[2])

    ctl.add_listener(at_start, events=("follow_started",))
    ctl._target = SimTargetSlot(rig, lambda t: on["where"], 1.0,
                                visible=lambda t: "t" in on and on["t"] <= t < on["t"] + 12.0)
    run = ctl.run_patrol(max_visits=1, only=["rechts"])
    (taken,) = run["taken_over"]
    assert on["zoom"] > 1.15 and started, on  # really taken over while zoomed in
    assert taken["zoom"] == pytest.approx(started[0], rel=0.15), (taken, started)
    assert run["visits"][0]["hit"] and run["follows"][0]["home_ok"]


def test_one_spurious_box_does_not_take_a_visit_over(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    on = {"pulses": 0}
    events = []

    def hook(kw):
        if not _visiting(ctl, "rechts"):
            return
        on["pulses"] += 1
        if on["pulses"] == 1:  # one frame with a box, then the detector sees nothing
            assert ctl.follow((180, 100, 220, 130), (224, 400, 3), 0.18)["state"] == "patrol"
            ctl.no_target()

    _on_pulse(rig, hook)
    ctl.add_listener(events.append, events=("visit",) + FOLLOW_EVENTS)
    run = ctl.run_patrol(max_visits=2)
    assert [e.get("event", "visit") for e in events] == ["visit", "visit"], events
    assert not run.get("taken_over") and not run.get("follows")


def test_a_detector_that_fires_on_every_approach_cannot_block_a_place(sim_map, tmp_path):  # noqa: F811
    """A detector that reports a target on every approach to a place (and never a box
    the follower can use): the first two approaches are taken over, the third is not
    (max_takeovers), and the place is visited."""
    ctl, rig = _controller(sim_map, tmp_path)

    class OnEveryApproach(TargetSlot):
        def wanted(self, now, within_s, min_boxes=1):
            return _visiting(ctl, "rechts")

    ctl._target = OnEveryApproach()
    run = ctl.run_patrol(max_visits=1, only=["rechts"])
    assert [x["slug"] for x in run["taken_over"]] == ["rechts", "rechts"], run.get("taken_over")
    assert len(run["follows"]) == 2 and all(f["reason"] == "target lost" for f in run["follows"])
    assert len(run["visits"]) == 1 and run["visits"][0]["hit"], run["visits"]


def test_a_full_visit_lets_approaches_be_taken_over_again(sim_map, tmp_path):  # noqa: F811
    """The limit counts approaches in a row: after a full visit of the place, the next
    approach can be taken over again (a patrol runs all day)."""
    from image_guided_ptz.stages.places import Patrol, PatrolConfig

    ctl, rig = _controller(sim_map, tmp_path)

    class OnEveryApproach(TargetSlot):
        def wanted(self, now, within_s, min_boxes=1):
            return _visiting(ctl, "rechts")

    ctl._target = OnEveryApproach()
    patrol = Patrol(ctl.runner, rig, PatrolConfig(max_visits=1, only=["rechts"]), follow=_api_follow(ctl),
                    on_status=ctl._on_status)
    first = patrol.run()
    assert len(first["taken_over"]) == 2 and len(first["visits"]) == 1
    from image_guided_ptz.places import load_patrol_state, save_patrol_state

    st = load_patrol_state(ctl.data_dir)
    st["last_attempt"] = {}  # due again at once
    save_patrol_state(ctl.data_dir, st)
    patrol.cfg = PatrolConfig(max_visits=1, only=["rechts"])
    second = patrol.run()  # the same patrol object: its count was reset by the full visit
    assert len(second.get("taken_over", [])) == 2, second.get("taken_over")


def _api_follow(ctl):
    from image_guided_ptz.api import _PatrolFollow

    return _PatrolFollow(ctl)


def test_a_visit_is_taken_over_only_for_a_target_seen_in_two_frames():
    slot = TargetSlot()
    obs = Observation.from_box((180, 100, 220, 130), (224, 400, 3), 0.18, 10.0)
    slot.put(obs)
    assert slot.wanted(10.5, 2.0) and not slot.wanted(10.5, 2.0, min_boxes=2)
    slot.put(Observation.from_box((182, 100, 222, 130), (224, 400, 3), 0.18, 10.8))
    assert slot.wanted(11.0, 2.0, min_boxes=2)
    assert not slot.wanted(13.0, 2.0, min_boxes=2)  # the first box is too old by now
    slot.nothing(11.2)
    assert not slot.wanted(11.3, 2.0)  # a frame without the target ends it


def test_a_stop_while_following_a_taken_over_visit_wins(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    on = {"pulses": 0}

    def hook(kw):
        if "t" in on or not _visiting(ctl, "rechts"):
            return
        on["pulses"] += 1
        if on["pulses"] == 3:
            pan, tilt, _ = rig.sim_camera.true_pose()
            on.update(t=rig.clock.now(), where=(pan + 1.5, tilt - 1.0))

    _on_pulse(rig, hook)
    stops = []

    def stop_soon(ev):  # a person presses "stop" right after following began
        stops.append(rig.clock.now())
        ctl.stop_patrol(immediate=True, wait=False)

    ctl.add_listener(stop_soon, events=("follow_started",))
    ctl._target = SimTargetSlot(rig, lambda t: on["where"], 2.0, visible=lambda t: "t" in on)
    run = ctl.run_patrol(max_visits=2)
    assert stops and run["reason"].startswith("interrupted"), run["reason"]
    assert run["taken_over"] and not run.get("follows")
    assert run["position"] == "home" and run["homes"][-1]["ok"], run["homes"]



def test_following_takes_a_go_to_visit_over_at_once_and_goes_home(sim_map, tmp_path):  # noqa: F811
    """A target shows up while ``go_to`` drives to a place. Following used to answer
    "busy" until the visit had ended; now the visit hands the camera over at its next
    pulse, following runs, and after "target lost" the camera goes home and go_to
    returns."""
    ctl, rig = _controller(sim_map, tmp_path)
    on = {"pulses": 0}
    answers, events, put = [], [], []

    def hook(kw):
        if "t" in on or ctl.status.get("state") != "visiting rechts":
            return
        on["pulses"] += 1
        if on["pulses"] == 3:  # on the way, after the third pulse of the visit
            pan, tilt, _ = rig.sim_camera.true_pose()
            on.update(t=rig.clock.now(), where=(pan + 1.5, tilt - 1.0))
            answers.append(ctl.follow((180, 100, 220, 130), (224, 400, 3), 0.18))

    _on_pulse(rig, hook)
    ctl.add_listener(lambda e: events.append((e.get("event", "visit"), rig.clock.now())),
                     events=("visit",) + FOLLOW_EVENTS)
    slot = SimTargetSlot(rig, lambda t: on["where"], 2.0,
                         visible=lambda t: "t" in on and on["t"] <= t < on["t"] + 15.0)
    slot.put = put.append  # the API's own box: the simulated target gives the boxes
    ctl._target = slot
    res = ctl.go_to("rechts")
    assert answers == [{"accepted": True, "state": "visit"}], answers
    assert len(put) == 1
    assert res["preempted"] and res["error"] == "following took over", res
    assert [k for k, _ in events] == ["follow_started", "target_lost"], events  # no visit event
    assert events[0][1] - on["t"] < 3.0, (events, on)  # taken over at once, not after the visit
    assert res["follow"]["reason"] == "target lost" and res["follow"]["home"]["ok"], res["follow"]
    assert not ctl.busy and ctl.status == {"state": "idle"} and not ctl.following
    ctl.close()


def test_a_safety_stop_while_following_a_go_to_visit_still_ends_following(sim_map, tmp_path, monkeypatch):  # noqa: F811
    """A safety stop while following a taken-over go_to visit: the camera stays stopped
    (no drive home), go_to raises it like any visit, and the listeners still get
    "follow_ended" with the reason - before, they got "follow_started" and nothing more."""
    import image_guided_ptz.api as api_mod
    from image_guided_ptz.session import SafetyAbort

    class Unsafe:
        def __init__(self, *a, **kw):
            pass

        def run(self):
            raise SafetyAbort("unexplained motion while following")

    monkeypatch.setattr(api_mod, "Follower", Unsafe)
    ctl, rig = _controller(sim_map, tmp_path)
    on = {"pulses": 0}
    events = []

    def hook(kw):
        if "t" in on or ctl.status.get("state") != "visiting rechts":
            return
        on["pulses"] += 1
        if on["pulses"] == 3:
            pan, tilt, _ = rig.sim_camera.true_pose()
            on.update(t=rig.clock.now(), where=(pan + 1.5, tilt - 1.0))

    _on_pulse(rig, hook)
    ctl.add_listener(events.append, events=("visit",) + FOLLOW_EVENTS)
    ctl._target = SimTargetSlot(rig, lambda t: on["where"], 2.0, visible=lambda t: "t" in on)
    homes = []
    real_home = ctl.runner.go_home
    monkeypatch.setattr(ctl.runner, "go_home", lambda *a, **kw: homes.append(1) or real_home(*a, **kw))
    with pytest.raises(SafetyAbort):
        ctl.go_to("rechts")
    assert [e["event"] for e in events] == ["follow_started", "follow_ended"], events
    end = events[-1]
    assert end["reason"] == "safety" and "unexplained motion" in end["error"] and end["home"] is None, end
    assert ctl.last_follow["reason"] == "safety" and not homes  # stopped where it was, not driven home
    assert not ctl.busy and ctl.status == {"state": "idle"}
    ctl.close()
