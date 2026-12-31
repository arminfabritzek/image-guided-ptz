"""Following: moving targets, the known start and the way home."""

from __future__ import annotations

import math

import pytest

from image_guided_ptz.follow import (FollowConfig, FollowState, Move, Observation, TargetSlot, TargetTrack,
                                     plan_step)

from test_follow import SimTarget, _controller, _follow, _setup
from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture

BOX, SHAPE = (180, 100, 220, 130), (224, 400, 3)


def _track(points, model=None):
    track = TargetTrack()
    track.points = [(float(t), float(p), float(q)) for t, p, q in points]
    return track


def test_only_a_steady_motion_counts_as_moving():
    walk = _track((t, 1.5 * t, 0.1 * (-1) ** t) for t in range(6))
    assert walk.velocity() == pytest.approx((1.5, 0.0), abs=0.1)
    assert _track((t, 0.1 * (-1) ** t, 0.05 * t % 0.1) for t in range(6)).velocity() is None  # jitter
    assert _track((t, 0.0 if t < 3 else 5.0, 0.0) for t in range(6)).velocity() is None  # one hop
    assert _track((t, 1.5 * t, 0.0) for t in range(2)).velocity() is None  # too few looks
    assert _track((0.1 * t, 0.15 * t, 0.0) for t in range(6)).velocity() is None  # too short


def test_the_aim_leads_a_moving_target_but_never_out_of_the_picture():
    _, model = _setup()
    cfg = FollowConfig(zoom_dead_zone_ln=9.0)
    obs = Observation(0.5, 0.5, 0.05, 0.18, 0.0)
    assert plan_step(obs, FollowState(zoom=1.0), model, cfg) == []
    right = plan_step(obs, FollowState(zoom=1.0), model, cfg, velocity=(4.0, 0.0), interval=0.5)
    assert [(m.axis, m.direction) for m in right] == [("pan", 1)]
    fast = plan_step(obs, FollowState(zoom=1.0), model, cfg, velocity=(200.0, 0.0), interval=0.5)
    fov = 2 * math.degrees(math.atan(model.width / 2 / model.focal_wide_px))
    assert model.fit_for("pan", 1).angle(fast[0].duration_ms) < 0.35 * fov


def test_the_lead_is_off_by_default_bounded_and_the_right_way_up():
    _, model = _setup()
    assert not FollowConfig().lead
    cfg = FollowConfig(zoom_dead_zone_ln=9.0, max_pulse_ms=60_000)
    obs = Observation(0.5, 0.5, 0.05, 0.18, 0.0)
    up, = plan_step(obs, FollowState(zoom=1.0, tilt=-20.0), model, cfg, velocity=(0.0, 1.0), interval=0.5, late_s=5.0)
    assert (up.axis, up.direction) == ("tilt", 1)
    far, = plan_step(obs, FollowState(zoom=1.0), model, cfg, velocity=(200.0, 0.0), interval=0.5)
    fov = 2 * math.degrees(math.atan(model.width / 2 / model.focal_wide_px))
    assert model.fit_for("pan", 1).angle(far.duration_ms) < 0.35 * fov  # not only because pulses are short


def test_the_direction_comes_from_the_background_not_from_a_false_match(tmp_path):
    """A model 30 % too slow: the calculated direction runs away from the true one. The motor
    does not scatter: with a fast pulse on top the shift may be more than the pulse can do."""
    rig, model = _setup(speed_noise=0.0, duration_jitter_s=0.0)
    for fit in model.axes.values():
        fit.speed_dps /= 1.3
    tgt = SimTarget(rig, lambda t: (-20.0 + 2.0 * t, -14.0), 2.5, visible=lambda t: t < 25.0)
    cfg = FollowConfig(zoom_dead_zone_ln=9.0)
    _, f, _ = _follow(rig, model, tgt, tmp_path, cfg=cfg, pan=rig.sim_camera.true_pose()[0], pose_known=True)
    assert f.state.pan == pytest.approx(rig.sim_camera.true_pose()[0], abs=1.5)

    f.pose_before = (0.0, -10.0, 1.0)
    f.state.pan, f.state.tilt = 3.0, -10.0  # as calculated
    move = Move("pan", 1, 300, 3.0 * model.px_per_deg(1.0) / model.width)
    f._correct_pose(-2.0 * model.px_per_deg(1.0), 0.0, [move])
    assert f.state.pan == pytest.approx(2.0, abs=0.3)
    for degrees in (-30.0, 5.0):  # far beyond the pulse, and the wrong way
        f.state.pan = 3.0
        f._correct_pose(degrees * model.px_per_deg(1.0), 0.0, [move])
        assert f.state.pan == 3.0


def test_a_pulse_into_the_end_of_the_zoom_teaches_nothing(tmp_path):
    """The setup measured the longest zoom 8 % too long: the last pulse hardly zooms."""
    rig, model = _setup(zoom_max=3.7, start_zoom=3.55)
    model.zoom.rate_out = model.zoom.rate_in = rig.sim_camera.params.zoom_rate
    tgt = SimTarget(rig, lambda t: rig.sim_camera.true_pose()[:2], 0.6, visible=lambda t: t < 15.0)
    cfg = FollowConfig(widen_after=9.0)  # the zoom out after the last box is another pulse, and does teach
    _, f, intents = _follow(rig, model, tgt, tmp_path, cfg=cfg, zoom=3.55)
    assert any(e["zoom"] for e in intents)
    assert f.state.zoom_gain == 1.0


def test_a_pulse_into_the_wide_end_of_the_zoom_teaches_nothing(tmp_path):
    """The target fills the picture, and the camera is nearly at its widest already."""
    rig, model = _setup(start_zoom=1.15)
    model.zoom.rate_out = model.zoom.rate_in = rig.sim_camera.params.zoom_rate
    tgt = SimTarget(rig, lambda t: rig.sim_camera.true_pose()[:2], 14.0, visible=lambda t: t < 15.0)
    _, f, intents = _follow(rig, model, tgt, tmp_path, zoom=1.15)
    assert any(e["zoom"] == -1 for e in intents) and rig.sim_camera.true_pose()[2] == pytest.approx(1.0, abs=0.01)
    assert f.state.zoom_gain == 1.0


def test_leading_keeps_a_walking_target_nearer_to_the_centre(tmp_path):
    def off(lead):
        rig, model = _setup()
        tgt = SimTarget(rig, lambda t: (-45.0 + 3.0 * t, -14.0), 2.5, visible=lambda t: t < 30.0)
        _follow(rig, model, tgt, tmp_path / str(lead), cfg=FollowConfig(zoom_dead_zone_ln=9.0, lead=lead))
        x = sorted(abs(o.cx - 0.5) for o in tgt.seen if 8.0 <= o.t < 30.0)
        return x[len(x) // 2]

    assert off(True) < 0.6 * off(False)


def test_the_zoom_settles_on_a_camera_that_zooms_on_after_a_stop(tmp_path):
    """The setup did not measure the zoom: each pulse goes further than calculated."""
    rig, model = _setup()
    model.zoom.rate_out = model.zoom.rate_in = rig.sim_camera.params.zoom_rate / 2.5
    tgt = SimTarget(rig, lambda t: (2.0, -9.0), 4.0, visible=lambda t: t < 60.0)
    res, f, intents = _follow(rig, model, tgt, tmp_path)
    turns = [e["zoom"] for e in intents if e["zoom"]]
    assert sum(1 for a, b in zip(turns, turns[1:]) if a * b < 0) <= 1, turns
    assert f.state.zoom_gain > 1.3
    late = [abs(math.log(o.area / 0.18)) for o in tgt.seen if o.t > 40.0]
    assert max(late) <= 0.45


def test_an_older_picture_does_not_replace_a_newer_one():
    slot = TargetSlot()
    slot.put(Observation(0.6, 0.5, 0.05, 0.18, 5.0))
    slot.put(Observation(0.2, 0.5, 0.05, 0.18, 4.0))
    assert slot.latest().cx == 0.6


# ------------------------------------------------------------------ with the controller
def test_picture_age_and_start_are_checked(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    old = ctl.follow(BOX, SHAPE, 0.18, age_s=ctl.follow_config.start_within_s + 1.0)
    assert old["accepted"] is False and old["state"] == "old"
    assert ctl._target.latest() is None and not ctl.busy
    for bad in (-1.0, math.nan):
        with pytest.raises(ValueError):
            ctl.follow(BOX, SHAPE, 0.18, age_s=bad)
    for bad in ((0.0, 0.0, 0.5), (math.nan, 0.0, 1.0)):
        with pytest.raises(ValueError):
            ctl.follow(BOX, SHAPE, 0.18, start=bad)
    ctl.close()


def test_a_known_start_moves_at_once_and_a_forgotten_pose_is_searched(sim_map, tmp_path):  # noqa: F811
    """With ``start`` the first pulse needs neither two seconds of watching nor the map."""
    ctl, rig = _controller(sim_map, tmp_path)
    pan, tilt, zoom = rig.sim_camera.true_pose()
    lookups = []
    current = ctl.runner.current_pose
    ctl.runner.current_pose = lambda *a, **k: (lookups.append(1), current(*a, **k))[1]

    def first_pulse(**kw):
        n, t = len(rig.sim_camera.pulse_log), rig.clock.now()
        # the target stays until the camera moves, also while the map is searched
        ctl._target.latest = lambda: (Observation.from_box((320, 100, 360, 130), SHAPE, 0.18, rig.clock.now())
                                      if len(rig.sim_camera.pulse_log) == n else None)
        assert ctl.follow((320, 100, 360, 130), SHAPE, 0.18, **kw)["accepted"]
        ctl._follow_thread.join(120)
        return rig.sim_camera.pulse_log[n]["t_move_sent"] - t

    known = first_pulse(start=(pan, tilt, zoom), age_s=0.5)
    ctl.forget_pose()
    assert ctl.runner.last_pose is None
    unknown = first_pulse()
    assert known < 1.0 < unknown, (known, unknown)
    ctl.close()


def test_giving_up_is_told_before_the_drive_home(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    seen = []
    ctl.add_listener(lambda e: seen.append((e["event"], len(rig.sim_camera.pulse_log), e.get("reason"))),
                     events=("follow_started", "target_given_up", "target_lost"))
    ctl.follow((320, 100, 360, 130), SHAPE, 0.18, start=rig.sim_camera.true_pose())
    ctl._follow_thread.join(120)
    assert [e[0] for e in seen] == ["follow_started", "target_given_up", "target_lost"]
    assert seen[1][2] == "target lost" and seen[1][1] < seen[2][1]  # the pulses home come after it
    ctl.close()


def test_a_known_start_is_only_for_the_run_it_was_given_to(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    real, seen = ctl._follow_alone, []

    def late(*a):
        with ctl._exclusive("something else"):  # took the camera before the thread began
            real(*a)

    ctl._follow_alone = late
    ctl.follow(BOX, SHAPE, 0.18, start=(5.0, -9.0, 4.0))
    ctl._follow_thread.join(120)
    assert ctl.last_follow["reason"] == "error"
    ctl._follow_alone = real
    run = ctl._run_follow
    ctl._run_follow = lambda begin=None: (seen.append(begin), run(begin))[1]
    ctl.follow(BOX, SHAPE, 0.18)
    ctl._follow_thread.join(120)
    assert seen == [None]
    ctl.close()


@pytest.mark.parametrize("known", [True, False])
def test_an_interrupted_way_home_leaves_no_wrong_zoom(sim_map, tmp_path, known):  # noqa: F811
    """The connection breaks right after the first zoom-out began."""
    ctl, rig = _controller(sim_map, tmp_path)
    rig.driver.pulse(zoom=1, duration_ms=1500)
    rig.clock.sleep(3.0)
    at = rig.sim_camera.true_pose()
    ctl.expect_pose(*at)
    real = rig.driver.pulse

    def broken(*a, **k):
        real(*a, **{**k, "duration_ms": 200})
        raise ConnectionError("camera gone")

    rig.driver.pulse = broken
    with pytest.raises(ConnectionError):
        ctl.runner.go_home_from(rig, at if known else None)
    assert ctl.runner.last_pose is None
    if known:
        assert ctl.runner._near() == pytest.approx(at[:2]), "still the hint for a search"
    rig.driver.pulse = real
    ctl.close()


def _home_from_a_close_up(ctl, rig, at):
    rig.driver.pulse(pan=1, duration_ms=1500)
    rig.driver.pulse(zoom=1, duration_ms=1500)
    rig.clock.sleep(1.0)
    t = rig.clock.now()
    res = ctl.runner.go_home_from(rig, at(rig.sim_camera.true_pose()))
    return res, rig.clock.now() - t


def test_the_way_home_from_a_known_close_up_is_faster(sim_map, tmp_path):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    home = rig.sim_camera.true_pose()
    careful, slow_s = _home_from_a_close_up(ctl, rig, lambda p: None)
    fast, fast_s = _home_from_a_close_up(ctl, rig, lambda p: p)
    assert careful["ok"] and fast["ok"]
    assert fast_s < 0.6 * slow_s, (fast_s, slow_s)
    assert rig.sim_camera.true_pose()[:2] == pytest.approx(home[:2], abs=1.0)
    ctl.close()


@pytest.mark.parametrize("wrong", [(60.0, 0.0, 1.0), (0.0, -20.0, 1.0), (0.0, 0.0, 0.4)])
def test_the_way_home_survives_a_wrong_calculation(sim_map, tmp_path, wrong):  # noqa: F811
    ctl, rig = _controller(sim_map, tmp_path)
    home = rig.sim_camera.true_pose()
    res, _ = _home_from_a_close_up(ctl, rig, lambda p: (p[0] + wrong[0], p[1] + wrong[1], max(1.0, p[2] * wrong[2])))
    assert res["ok"]
    pan, tilt, zoom = rig.sim_camera.true_pose()
    assert (pan, tilt) == pytest.approx(home[:2], abs=1.0) and zoom == pytest.approx(1.0, abs=0.05)
    ctl.close()
