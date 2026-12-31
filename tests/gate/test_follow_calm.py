"""Following calmly: a target near the middle is left alone, no move swings past it, and the zoom
does not wait for the centre.

The camera is the one of a real morning: zoomed in at the start, with a narrow lens, and up to 2x it turns
twice as fast as its calibration says, because there the speed falls in a step. The boxes scatter
and jump as they did on that morning."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz.drivers.simulated import SimulatedDriver, stream
from image_guided_ptz.follow import (BLIND_SHARE, TURN_GAIN_REACH_LN, FollowConfig, Follower, FollowState, Move,
                                     Observation, TargetTrack, observe_response, plan_step)
from image_guided_ptz.session import Session

from test_follow import SimTarget, _follow, _setup
from test_follow import _controller as controller_with_places
from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture

TRUE_SPEED = ((1.0, 1.0), (1.5, 0.45), (1.77, 0.33), (1.97, 0.32), (2.05, 0.163), (4.0, 0.16))
CALIBRATED = [[1.0, 1.0], [1.835, 0.153], [2.05, 0.166], [3.72, 0.13]]
START = 1.88


def _stepped(zoom=START, **rig_kw):
    """The camera of that morning and the calibration it had."""
    rig, model = _setup(**{"hfov_wide_deg": 36.3, "start_zoom": zoom, "zoom_max": 4.6,
                           "pan_zoom_speed_table": TRUE_SPEED, "tilt_zoom_speed_table": TRUE_SPEED,
                           "zoom_pulse_intercept_deg": 0.33,
                           "backlash_pan_deg": 0.35, "backlash_tilt_deg": 0.75, **rig_kw})
    model.speed_scale_axis = {"pan": CALIBRATED, "tilt": CALIBRATED}
    model.intercept_axis = {"pan": [[1.835, 0.33], [3.7, 0.33]], "tilt": [[1.835, 0.33], [3.7, 0.33]]}
    model.zoom.rate_in = model.zoom.rate_out = rig.sim_camera.params.zoom_rate
    return rig, model


class SlowDetector(SimTarget):
    """A picture every ``every`` s, 0.7 s to analyse it, and boxes that scatter by 1.3 % of the frame.
    ``boxes(t)``: (pan, tilt, half width, half height) in degrees."""

    def __init__(self, rig, boxes, until=90.0, visible=None, every=1.0):
        super().__init__(rig, None, None, visible=visible or (lambda t: t < until))
        self.every = every
        self.boxes, self.rng = boxes, stream("motor", 91)
        self.next, self.shown = 0.0, None

    def latest(self):
        now = self.rig.clock.now()
        while self.next + 0.7 <= now:
            self.shown, self.next = self._look(self.next), self.next + self.every
        return self.shown

    def _look(self, t):
        if not self.visible(t):
            return None
        pan, tilt, zoom = self.rig.sim_camera.pose_at(t)
        b, f = self.boxes(t), self.f_wide * zoom
        c = geo.direction_to_pixel(geo.direction(b[0], b[1]), (pan, tilt), f, self.w, self.h)
        if c is None:
            return None
        x, y = c[0] + self.rng.normal(0, 0.013) * self.w, c[1] + self.rng.normal(0, 0.013) * self.h
        w, h = (math.tan(math.radians(v)) * f * math.exp(self.rng.normal(0, 0.055)) for v in b[2:])
        if x + w <= 0 or y + h <= 0 or x - w >= self.w or y - h >= self.h:
            return None
        obs = Observation.from_box((x - w, y - h, x + w, y + h), (self.h, self.w), self.size, t)
        self.seen.append(obs)
        return obs


def _pulses(f):
    return [(s["t"], *m) for s in f.steps for m in s.get("moves", [])]


def _turns(pulses, axis):
    ways = [p[2] for p in pulses if p[1] == axis]
    return sum(a != b for a, b in pairwise(ways))


def _run(rig, model, target, tmp_path, zoom=START, cfg=None):
    pan, tilt, _ = rig.sim_camera.true_pose()
    return _follow(rig, model, target, tmp_path, cfg=cfg, zoom=zoom, pan=pan, pose_known=True)


# ------------------------------------------------------------------ the whole, with that camera
@pytest.mark.parametrize("off", [(1.0, -0.5), (-6.5, 2.4), (7.0, 2.4)], ids=["near", "far left", "far right"])
def test_a_still_target_is_zoomed_in_on_and_then_left_alone(tmp_path, off):
    rig, model = _stepped()
    pan, tilt, _ = rig.sim_camera.true_pose()
    tgt = SlowDetector(rig, lambda t: (pan + off[0], tilt + off[1], 1.6, 1.3))
    _, f, _ = _run(rig, model, tgt, tmp_path)
    pulses = [p for p in _pulses(f) if p[0] < 90.0]
    first_zoom = next(p[0] for p in pulses if p[1] == "zoom")
    looks_with_a_turn = {p[0] for p in pulses if p[1] != "zoom" and p[0] < first_zoom}
    assert len(looks_with_a_turn) <= (1 if off[0] == 1.0 else 3), pulses
    assert max(_turns(pulses, "pan"), _turns(pulses, "tilt")) <= 1, pulses
    assert not [p for p in pulses if p[0] > 45.0], pulses


def test_two_targets_near_the_middle_never_move_the_camera(tmp_path):
    """The detector shows the left one, the right one or one box around both, as on that morning."""
    rig, model = _stepped(zoom=4.0)
    pan, tilt, _ = rig.sim_camera.true_pose()
    boxes = ((pan - 0.75, tilt - 0.2, 0.75, 1.3), (pan + 0.8, tilt + 0.1, 1.2, 1.0), (pan + 0.5, tilt, 1.65, 0.95))
    which = stream("motor", 17).integers(0, 3, 200)
    tgt = SlowDetector(rig, lambda t: boxes[which[int(t) // 2]])
    _, f, _ = _run(rig, model, tgt, tmp_path, zoom=4.0)
    assert len(tgt.seen) > 60
    assert not [p for p in _pulses(f) if p[0] < 90.0]


def test_a_walking_target_stays_in_the_picture_also_with_the_early_zoom(tmp_path):
    """It walks 6 s at 0.7 deg/s and rests 3 s; zoomed in the camera turns 1.3 deg per pulse."""
    rig, model = _stepped()
    pan, tilt, _ = rig.sim_camera.true_pose()

    def walk(t):
        rounds, rest = divmod(t, 9.0)
        way = 0.7 * (6.0 * rounds + min(rest, 6.0)) % 40.0
        return pan - 2.0 + (way if way < 20.0 else 40.0 - way), tilt, 1.6, 1.8

    tgt = SlowDetector(rig, walk)
    res, _, _ = _run(rig, model, tgt, tmp_path)
    assert res["reason"] == "target lost" and res["seconds"] > 90.0
    assert len(tgt.seen) >= 85


# ------------------------------------------------------------------------- each cause by itself
def test_the_turn_per_pulse_is_learned_from_the_picture(tmp_path):
    """Cause 1 and 2: the second pulse at a zoom goes as far as it should, also back the other way."""
    rig, model = _stepped(speed_noise=0.0, duration_jitter_s=0.0)
    pan, tilt, _ = rig.sim_camera.true_pose()
    where = {"now": (pan + 6.0, tilt)}
    tgt = SimTarget(rig, lambda t: where["now"], 1.6, visible=lambda t: t < 40.0)
    turned = []

    def note(step):
        for mv in step["moves"]:
            turned.append(mv)
        if len(turned) == 2:
            where["now"] = (rig.sim_camera.true_pose()[0] - 5.0, tilt)

    with Session(rig.driver, rig.frames, name="f", clock=rig.clock, out_dir=tmp_path / "f", install_signals=False) as s:
        st = FollowState(zoom=START, tilt=tilt, zoom_max=START, pan=pan, pose_known=True)
        Follower(s, model, tgt, FollowConfig(zoom_dead_zone_ln=9.0), state=st, on_step=note).run()
    assert st.gain("pan", START) == pytest.approx(2.0, abs=0.35)
    assert st.gain("pan", START * math.exp(2 * TURN_GAIN_REACH_LN)) == 1.0, "another zoom, another speed"
    assert abs(where["now"][0] - rig.sim_camera.true_pose()[0]) < 0.2 * 19.8


def test_a_turn_that_went_too_far_makes_the_next_ones_shorter():
    _, model = _stepped()
    st = FollowState(zoom=START, tilt=-8.0, last_dir={"pan": 1, "tilt": 1})
    left = Observation(0.25, 0.5, 0.18, 0.18, 0.0)
    cfg = FollowConfig(max_pulse_ms=20_000)
    (before,) = plan_step(left, st, model, cfg)
    st.learn("pan", START, 2.0)
    (after,) = plan_step(left, st, model, cfg)
    assert after.duration_ms < 0.65 * before.duration_ms and after.direction == before.direction == -1


def test_unseen_turns_back_and_forth_get_shorter_too(tmp_path):
    """No picture matches (a plain wall): then only the box says that it went too far."""
    rig, model = _stepped()
    with Session(rig.driver, rig.frames, name="f", clock=rig.clock, out_dir=tmp_path / "f", install_signals=False) as s:
        f = Follower(s, model, None, state=FollowState(zoom=START, tilt=-8.0))
        f.pose_before = (0.0, -8.0, START)
        for direction, share in ((1, 1.0), (1, 1.0), (-1, BLIND_SHARE), (1, BLIND_SHARE**2), (-1, BLIND_SHARE**2),
                                 (-1, BLIND_SHARE), (-1, 1.0), (-1, 1.0)):
            move = Move("pan", direction, 500, 0.1)
            f._book(move)
            f._learn_turn(move, None)
            assert f.state.blind["pan"] == share
        f._learn_turn(Move("pan", 1, 500, 0.1), 1.0)
        assert "pan" not in f.state.blind


def test_two_zones():
    """Cause 3: outside the wide one a correction begins, inside the narrow one it ends."""
    _, model = _setup()
    cfg, st = FollowConfig(), FollowState(zoom=1.0, tilt=-8.0)

    def ways(cx):
        return [(m.axis, m.direction) for m in plan_step(Observation(cx, 0.5, 0.18, 0.18, 0.0), st, model, cfg)]

    assert ways(0.65) == ways(0.35) == [] and ways(0.75) == [("pan", 1)]
    assert ways(0.72) == [("pan", 1)]
    st.sized = True
    assert ways(0.72) == [] and ways(0.76) == [("pan", 1)], "a settled target just outside is looked at twice"
    st.outside = {"pan": 1}
    assert ways(0.72) == [("pan", 1)]
    st.correcting = {"pan": 1}
    assert ways(0.65) == [("pan", 1)] and ways(0.52) == [], "it goes on until the narrow zone"
    assert ways(0.35) == [] and ways(0.2) == [("pan", -1)], "but not back from inside the wide one"


def test_the_zoom_does_not_wait_for_the_centre():
    """Cause 4: only whether the whole box stays inside counts."""
    _, model = _setup()
    cfg = FollowConfig()

    def first(cx, w, h, **kw):
        obs = Observation(cx, 0.5, w * h, 0.18, 0.0, w, h)
        return [m.axis for m in plan_step(obs, FollowState(zoom=1.5, tilt=-8.0, zoom_max=4.0), model, cfg, **kw)]

    assert first(0.60, 0.15, 0.3) == ["zoom"]
    assert first(0.75, 0.15, 0.3) == ["pan"], "it would leave the picture: centre it first"
    small = Observation(0.75, 0.5, 0.0054, 0.01, 0.0, 0.06, 0.09)
    st = FollowState(zoom=1.5, tilt=-8.0, zoom_max=4.0)
    assert [m.axis for m in plan_step(small, st, model, cfg)] == ["zoom"], "also from outside the calm zone"
    assert first(0.60, 0.15, 0.3, drift=(4.0, 0.0)) != ["zoom"], "it is on its way out"
    assert first(0.60, 0.15, 0.3, drift=None) == [], "seen once: nobody knows whether it moves"


def test_a_box_that_may_be_cut_off_is_centred():
    _, model = _setup()
    cut = Observation.from_box((600.0, 100.0, 800.0, 400.0), (448, 800), 0.18, 0.0)
    near = Observation.from_box((455.0, 100.0, 655.0, 400.0), (448, 800), 0.18, 0.0)
    st = FollowState(zoom=1.0, tilt=-8.0, sized=True)
    assert plan_step(cut, st, model, FollowConfig(calm_zone=0.45)) == [], "seen once"
    st.at_edge = {"pan": 1}
    assert [m.axis for m in plan_step(cut, st, model, FollowConfig(calm_zone=0.45))] == ["pan"]
    assert plan_step(near, st, model, FollowConfig(calm_zone=0.45)) == []


def test_once_it_has_its_size_a_box_that_changes_moves_no_zoom():
    _, model = _setup()
    st = FollowState(zoom=2.0, tilt=-8.0, zoom_max=4.0)
    half = Observation(0.5, 0.5, 0.09, 0.18, 0.0)
    assert [m.axis for m in plan_step(half, st, model, FollowConfig())] == ["zoom"]
    st.sized = True
    assert plan_step(half, st, model, FollowConfig()) == []
    tiny = Observation(0.5, 0.5, 0.04, 0.18, 0.0)
    assert [m.axis for m in plan_step(tiny, st, model, FollowConfig())] == ["zoom"]


@pytest.mark.parametrize(("smaller", "most"), [(0.8, 0), (0.7, 2)])
def test_a_still_target_whose_box_shrinks_and_grows_does_not_swing_the_zoom(tmp_path, smaller, most):
    """As with a target that turns, or one the detector sees only half of. The larger change may just reach the
    limit: then once in and once back, not for ever."""
    rig, model = _stepped()
    pan, tilt, _ = rig.sim_camera.true_pose()

    def boxes(t):
        share = smaller if t > 40.0 and int(t) // 3 % 2 else 1.0
        return pan + 0.5, tilt, 2.1 * share, 1.7 * share  # its size at 3x, so there is room to zoom in

    _, f, _ = _run(rig, model, SlowDetector(rig, boxes), tmp_path)
    pulses = _pulses(f)
    assert any(p[1] == "zoom" for p in pulses if p[0] < 40.0)
    assert len([p for p in pulses if 40.0 < p[0] < 90.0]) <= most, pulses


def test_a_target_that_outruns_the_camera_is_zoomed_out_on():
    _, model = _stepped()
    st = FollowState(zoom=3.7, tilt=-8.0, zoom_max=4.0, sized=True)
    obs = Observation(0.75, 0.5, 0.18, 0.18, 0.0)
    (out,) = plan_step(obs, st, model, FollowConfig(), drift=(1.5, 0.0), steady=(1.5, 0.0))
    assert (out.axis, out.direction) == ("zoom", -1)
    assert all(m.axis != "zoom" for m in plan_step(obs, st, model, FollowConfig(), drift=(0.1, 0.0), steady=(0.1, 0.0)))
    near = Observation(0.6, 0.5, 0.18, 0.18, 0.0)  # boxes that jump between two targets can look like a walk
    assert plan_step(near, st, model, FollowConfig(), drift=(1.5, 0.0), steady=(1.5, 0.0)) == []


def test_one_long_pulse_only_where_the_zoom_makes_the_camera_slow():
    _, model = _stepped()
    cfg, far = FollowConfig(), Observation(0.85, 0.5, 0.05, 0.18, 0.0)
    st = FollowState(zoom=3.7, tilt=-8.0, zoom_max=3.7)
    assert [m.duration_ms for m in plan_step(far, st, model, cfg)] == [1000], "nobody saw yet how far a pulse goes"
    st.learn("pan", 3.7, 1.0)
    assert [m.duration_ms for m in plan_step(far, st, model, cfg)] == [2000]
    both = Observation(0.85, 0.85, 0.05, 0.18, 0.0)
    assert [m.duration_ms for m in plan_step(both, st, model, cfg)] == [1000, 1000]
    wide = FollowState(zoom=1.0, tilt=-8.0, zoom_max=1.0)
    wide.learn("pan", 1.0, 1.0)
    assert [m.duration_ms for m in plan_step(far, wide, model, cfg)] == [1000]


def test_a_target_that_left_the_narrow_picture_is_looked_for_once_wider(tmp_path):
    rig, model = _stepped(zoom=1.88)
    pan, tilt, _ = rig.sim_camera.true_pose()
    tgt = SlowDetector(rig, lambda t: (pan, tilt, 1.6, 1.8), until=25.0)
    res, _, intents = _run(rig, model, tgt, tmp_path)
    after = [e for e in intents if e["t"] > 26.0]
    assert [e["zoom"] for e in after] == [-1] and res["reason"] == "target lost"
    assert after[0]["t"] - tgt.seen[-1].t == pytest.approx(4.0, abs=1.5)
    zooming = after[0]["duration_ms"] / 1000.0 + FollowConfig().frame_delay_s
    assert rig.clock.now() - tgt.seen[-1].t > FollowConfig().lost_timeout_s + 0.8 * zooming, "nothing to see meanwhile"


def test_a_slow_detector_that_misses_a_still_target_does_not_swing_the_zoom(tmp_path):
    """A picture every 2 s and two of them in a row without the target, again and again: at most once out and in."""
    rig, model = _stepped()
    pan, tilt, _ = rig.sim_camera.true_pose()
    tgt = SlowDetector(rig, lambda t: (pan + 0.5, tilt, 1.6, 1.3), every=2.0,
                       visible=lambda t: t < 90.0 and not (t > 20.0 and t % 12.0 < 4.0))
    res, f, intents = _run(rig, model, tgt, tmp_path, cfg=FollowConfig())
    assert res["reason"] == "target lost" and tgt.seen[-1].t > 80.0
    out = [e["t"] for e in intents if e["note"] == "follow:widen" and e["t"] < 90.0]
    assert len(out) == 1, out


def test_a_turn_learned_from_a_false_match_does_not_stay(tmp_path):
    """The camera turns half as fast as calibrated, and one false match said twice as fast: no pulse may
    count as a stall for that, else the axis is given up as at its end."""
    _, model = _stepped()
    cfg, st = FollowConfig(calm_zone=0.04), FollowState(zoom=START, tilt=-8.0, last_dir={"pan": 1, "tilt": 1})
    st.learn("pan", START, 2.3)
    right = Observation(0.8, 0.5, 0.18, 0.18, 0.0)
    for _ in range(3):
        (mv,) = plan_step(right, st, model, cfg)
        assert mv.calibrated == pytest.approx(mv.predicted / 2.3)
        observe_response(st, cfg, [mv], (0.5 * mv.calibrated, 0.0))
    assert not st.at_stop and not st.stalls["pan"]
    for _ in range(2):  # a real end stop
        observe_response(st, cfg, [mv], (0.02 * mv.calibrated, 0.0))
    assert st.at_stop == {"pan": 1}


def test_the_turn_is_measured_before_the_next_box_comes(tmp_path):
    """nearest() is asked with that box, and then has to know where the camera looks."""
    rig, model = _stepped()
    pan, tilt, _ = rig.sim_camera.true_pose()
    tgt = SimTarget(rig, lambda t: (pan + 6.0, tilt), 1.6, visible=lambda t: rig.sim_camera.pulse_log == [])
    _, f, intents = _run(rig, model, tgt, tmp_path, cfg=FollowConfig(zoom_dead_zone_ln=9.0))
    assert len(intents) == 1 and f.state.pan == pytest.approx(rig.sim_camera.true_pose()[0], abs=0.15)


def test_nothing_is_learned_from_a_picture_that_still_shows_the_move(tmp_path, monkeypatch):
    """The pictures are 1 s old: the one taken for :meth:`Follower.nearest`, as soon as the camera
    should rest, shows it still turning. What is learned is how far it really turned."""
    rig, model = _stepped(latency_s=1.0, coast_s=0.25)
    cam = rig.sim_camera
    pan, tilt, _ = cam.true_pose()
    was = {"pan": pan, "tilt": tilt}
    shares = []
    learn = Follower._learn_turn

    def compare(self, mv, turned):
        now = dict(zip(("pan", "tilt"), cam.true_pose()))
        if turned is not None:
            shares.append(turned / abs(now[mv.axis] - was[mv.axis]))
        was[mv.axis] = now[mv.axis]
        learn(self, mv, turned)

    monkeypatch.setattr(Follower, "_learn_turn", compare)
    tgt = SlowDetector(rig, lambda t: (pan - 6.5, tilt + 2.4, 1.6, 1.3), until=30.0)
    _run(rig, model, tgt, tmp_path)
    assert len(shares) >= 2
    assert min(shares) > 0.92, shares


def test_a_box_too_long_for_the_wanted_size_is_left_alone_in_the_calm_zone():
    """Centring it would give the zoom no more room: its height is what fills the picture."""
    _, model = _setup()
    st = FollowState(zoom=2.0, tilt=-8.0, zoom_max=4.0)
    thin = Observation(0.6, 0.5, 0.05 * 0.79, 0.18, 0.0, 0.05, 0.79)
    assert plan_step(thin, st, model, FollowConfig()) == []


def test_no_pulse_is_longer_than_the_driver_allows(tmp_path):
    rig, model = _stepped()
    driver = SimulatedDriver(rig.sim_camera, max_pulse_ms=1500)
    with Session(driver, rig.frames, name="f", clock=rig.clock, out_dir=tmp_path / "f", install_signals=False) as s:
        assert Follower(s, model, None).cfg.max_slow_pulse_ms == 1500


def test_scatter_is_no_walk_and_a_walk_is_no_scatter():
    model = _setup()[1]
    rng, st = np.random.default_rng(stream("motor", 3).integers(1 << 30)), FollowState(zoom=1.88, tilt=-8.0)

    def drift(speed):
        track = TargetTrack()
        assert track.drift() is None
        for t in range(6):
            jump = float(np.clip(rng.normal(0, 0.013), -0.03, 0.03))
            x = 0.5 + speed * t * model.px_per_deg(1.88) / model.width + jump
            track.add(Observation(x, 0.5, 0.05, 0.18, float(t)), st, model)
        return track.drift()[0]

    # single boxes jump by chance, so 25 tracks each; the walk is 1.8 deg/s
    still, walking = (float(np.median([drift(speed) for _ in range(25)])) for speed in (0.0, 1.8))
    assert still < 0.4 and walking > 1.2


# ------------------------------------------------------------------------------ with the controller
def test_the_next_target_finds_what_the_last_one_taught(sim_map, tmp_path):  # noqa: F811
    ctl, rig = controller_with_places(sim_map, tmp_path)
    pan, tilt, zoom = rig.sim_camera.true_pose()
    ctl._target = target = SimTarget(rig, lambda t: (pan + 12.0, tilt), 2.0, visible=lambda t: t < rig.clock.now() + 1)
    target.put = lambda obs: None
    target.clear = lambda: setattr(target, "visible", lambda t: False)
    began = rig.clock.now()
    target.visible = lambda t: t < began + 12.0
    ctl.follow((500, 200, 560, 260), (448, 800), 0.18, start=(pan, tilt, zoom))
    ctl._follow_thread.join(120)
    learned = {axis: list(rows) for axis, rows in ctl._turn_gain.items()}
    ctl.close()
    assert learned.get("pan"), "what a pulse does here is kept for the next target"


def test_the_nearest_box_is_found_although_the_camera_turned(sim_map, tmp_path):  # noqa: F811
    ctl, rig = controller_with_places(sim_map, tmp_path)
    assert ctl.nearest_box([(0, 0, 10, 10)], (448, 800)) is None, "nothing is followed"
    model, pan = ctl.runner.model, 20.0
    f = ctl._follower = Follower(None, model, None, state=FollowState(zoom=2.0, pan=pan, tilt=-8.0))
    px = model.px_per_deg(2.0)

    def box(degrees):
        return 400 + degrees * px - 20, 204, 400 + degrees * px + 20, 244

    assert ctl.nearest_box([box(0.0)], (448, 800)) is None, "and nothing was seen"
    ctl._target.put(Observation.from_box(box(5.0), (448, 800), 0.18, 0.0))
    ctl._target.nothing(1.0)
    ctl._follower = None
    assert ctl.nearest_box([box(-4.0), box(4.0)], (448, 800)) == 1, "also while following only starts"
    ctl._follower = f
    assert ctl.nearest_box([box(-4.0), box(4.0)], (448, 800)) == 1, "no box was used yet: the one that came"
    f.track.add(Observation.from_box(box(5.0), (448, 800), 0.18, 0.0), f.state, model)
    f.state.pan = pan + 6.0  # the target is now left of the middle
    assert ctl.nearest_box([box(5.0), box(-2.5)], (448, 800)) == 1
    assert ctl.nearest_box([], (448, 800)) is None
    ctl._follower = None
    ctl.close()
