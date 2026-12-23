"""Fast drive on the simulator: from a known pose, one chain of short pulses, one look at the end."""

from __future__ import annotations

import dataclasses
import json
import math

import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz.api import PlaceController
from image_guided_ptz.control import last_directions
from image_guided_ptz.drivers.base import HARD_MAX_PULSE_MS
from image_guided_ptz.mapping import KeyframeMap, LocalizationResult
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.places import target_from_pose
from image_guided_ptz.stages import fast as fast_mod
from image_guided_ptz.stages import goto as goto_mod
from image_guided_ptz.stages import places as places_mod
from image_guided_ptz.stages.fast import DriveGain, FastConfig, map_range, plan_axis
from image_guided_ptz.stages.places import PlaceRunner
from image_guided_ptz.vision.align import FeatureAligner

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_places_sim import _rig, place_dir  # noqa: F401


def _true(rig):
    return rig.sim_camera.true_pose()[:2]


def _far(m, start):
    """A pose of the map as far away as possible, a little inside its border."""
    kf = max(m.keyframes, key=lambda k: geo.angular_distance((k.pan, k.tilt), start))
    return 0.9 * kf.pan + 0.1 * start[0], 0.9 * kf.tilt + 0.1 * start[1]


@pytest.fixture
def ctl(place_dir):  # noqa: F811
    rig = _rig()
    c = PlaceController(place_dir, rig=rig)
    return c, rig


def _watch_pulses(rig, monkeypatch):
    sent = []
    inner = rig.driver.pulse

    def pulse(**kw):
        rec = inner(**kw)
        sent.append((kw, rec))
        return rec

    monkeypatch.setattr(rig.driver, "pulse", pulse)
    return sent


def test_drives_there_and_back_without_stopping_to_look(ctl, monkeypatch):
    c, rig = ctl
    m = c.runner.m
    searched = []
    real = fast_mod.near_localization
    monkeypatch.setattr(fast_mod, "near_localization", lambda *a, **k: searched.append(1) or real(*a, **k))
    sent = _watch_pulses(rig, monkeypatch)
    start = _true(rig)
    target = _far(m, start)
    for goal in (target, start):
        n, before, at = len(sent), _true(rig), rig.clock.now()
        res = c.go_to_pose(*goal, start=before)
        assert res["ok"], res
        assert geo.angular_distance(_true(rig), goal) <= 2.0
        assert geo.angular_distance(_true(rig), res["pose"]) <= 0.5
        motor = sum(r.effective_window_s for _, r in sent[n:])
        assert rig.clock.now() - at <= motor + 3.0, "nothing but a short look at the end"
        assert c.current_pose()["last_known"]["source"] == "fast drive"
    assert len(searched) <= 4


def test_every_pulse_keeps_the_limit_and_moves_one_axis(ctl, monkeypatch):
    c, rig = ctl
    sent = _watch_pulses(rig, monkeypatch)
    c.go_to_pose(*_far(c.runner.m, _true(rig)), start=_true(rig))
    assert len(sent) >= 2
    for kw, rec in sent:
        assert kw["duration_ms"] <= HARD_MAX_PULSE_MS
        assert bool(kw.get("pan")) != bool(kw.get("tilt"))
        assert rec.ok and rec.stop_attempts == 1


def test_only_the_axis_that_is_off_is_corrected(place_dir, monkeypatch):  # noqa: F811
    rig = _rig(pan_speed_dps=5.6)  # pan ends short, tilt does not
    c = PlaceController(place_dir, rig=rig)
    start = _true(rig)
    goal = (_far(c.runner.m, start)[0], start[1] - 6.0)
    real = fast_mod.near_localization

    def tilt_almost_right(*args, **kwargs):
        loc = real(*args, **kwargs)
        loc.tilt = goal[1] - 0.9
        return loc

    monkeypatch.setattr(fast_mod, "near_localization", tilt_almost_right)
    sent = _watch_pulses(rig, monkeypatch)
    res = c.go_to_pose(*goal, start=start)
    assert res["ok"] and res["corrections"] == 1
    axes = ["pan" if kw.get("pan") else "tilt" for kw, _ in sent]
    assert axes.index("tilt") > 0 and axes[-1] == "pan", axes


def _measured_off_by(monkeypatch, goal, errors):
    """The looks at the end find the camera ``errors`` degrees of tilt off the goal."""
    real, left = fast_mod.near_localization, list(errors)

    def looked(*args, **kwargs):
        loc = real(*args, **kwargs)
        loc.pan, loc.tilt = goal[0], goal[1] - left.pop(0)
        return loc

    monkeypatch.setattr(fast_mod, "near_localization", looked)
    return left


@pytest.mark.parametrize("errors, tolerance, corrections, ok", [
    ([1.9], 2.0, 0, True),  # good enough: no correction
    ([4.0, 2.6, 1.5], 3.0, 2, True),
    ([4.0, 2.6, 2.6], 3.0, 2, True),  # not better, but within what the caller accepts
    ([4.0, 2.6, 2.6], 2.0, 2, False),
])
def test_corrections_end_when_it_is_good_enough(ctl, monkeypatch, errors, tolerance, corrections, ok):
    c, rig = ctl
    start = _true(rig)
    goal = (start[0] + 15.0, start[1] - 6.0)
    left = _measured_off_by(monkeypatch, goal, errors)
    res = c.go_to_pose(*goal, start=start, tolerance_deg=tolerance)
    assert (res["corrections"], res["ok"], left) == (corrections, ok, [])


def test_a_weak_match_nearby_can_be_asked_for_without_the_whole_map(ctl, monkeypatch):
    c, rig = ctl
    pan, tilt = _true(rig)
    real, priors = places_mod.localize, []

    def weak(*args, **kwargs):
        priors.append(kwargs.get("prior"))
        loc = real(*args, **kwargs)
        loc.inliers = 60
        return loc

    monkeypatch.setattr(places_mod, "localize", weak)
    seen = c.current_pose(measure=True, near=(pan, tilt), near_only=True)["measured"]
    assert seen["trusted"] and seen["inliers"] == 60
    assert priors == [(pan, tilt)]
    c.current_pose(measure=True, near=(pan, tilt))
    assert priors[1:] == [(pan, tilt), None], "without near_only a weak match is checked on the whole map"


def test_a_wrong_start_never_ends_in_a_wrong_answer(ctl):
    c, rig = ctl
    pan, tilt = _true(rig)
    res = c.go_to_pose(pan + 10, tilt, start=(pan - 25, tilt))
    if res["ok"]:  # it saw where it really was and corrected from there
        assert geo.angular_distance(_true(rig), res["target"]) <= 2.0
    else:
        assert res["reason"] in ("not located", "off target", "not settled")
    if res["pose"] is not None:
        assert geo.angular_distance(res["pose"], _true(rig)) <= 1.0, "what it reports is what the picture shows"


def test_target_beyond_the_map_ends_at_its_border(ctl):
    c, rig = ctl
    pans, tilts = map_range(c.runner.m)
    res = c.go_to_pose(_true(rig)[0], tilts[1] + 15, start=_true(rig))
    assert res["clamped"] and not res["beyond_stop"], "no end stop is known here"
    assert _true(rig)[1] <= tilts[1] + 0.6
    assert pans[0] - 1 <= _true(rig)[0] <= pans[1] + 1


def test_target_above_the_known_end_stop_is_named(ctl, place_dir):  # noqa: F811
    c, rig = ctl
    path = place_dir / "home.json"
    data = json.loads(path.read_text())
    data["views"]["home"]["at_upper_tilt_stop"] = True
    path.write_text(json.dumps(data))
    pan, tilt = c.runner.home_view().wide_pose
    assert c.go_to_pose(pan, tilt + 8, start=_true(rig))["beyond_stop"]
    assert not c.go_to_pose(pan + 60, tilt, start=_true(rig))["beyond_stop"]


def test_a_camera_faster_than_its_model_stays_inside_the_map(place_dir):  # noqa: F811
    rig = _rig(pan_speed_dps=7.1)  # the model was measured at 6.5
    c = PlaceController(place_dir, rig=rig)
    (_, right), _ = map_range(c.runner.m)
    furthest = []
    inner = rig.driver.pulse
    rig.driver.pulse = lambda **kw: (inner(**kw), furthest.append(_true(rig)[0]))[0]
    res = c.go_to_pose(right, _true(rig)[1], start=_true(rig))
    assert max(furthest) <= right + 0.6
    assert res["ok"], res


def test_the_gain_is_learned_and_kept(place_dir):  # noqa: F811
    rig = _rig(pan_speed_dps=5.6)
    c = PlaceController(place_dir, rig=rig)
    start = _true(rig)
    goal = (_far(c.runner.m, start)[0], start[1])
    first = c.go_to_pose(*goal, start=start)
    assert first["ok"] and first["corrections"] == 1
    learned = DriveGain.load(place_dir / fast_mod.GAIN_FILE).values
    assert all(v == pytest.approx(5.6 / 6.5, abs=0.05) for v in learned.values()) and learned
    c.go_to_pose(*start, start=_true(rig))
    again = PlaceController(place_dir, rig=rig)
    second = again.go_to_pose(*goal, start=_true(rig))
    assert second["ok"]
    assert geo.angular_distance(second["moves"][0]["found"], goal) < geo.angular_distance(first["moves"][0]["found"], goal)


def test_a_nonsense_gain_file_is_ignored(tmp_path):
    p = tmp_path / "g.json"
    for text in ("", "[]", '{"pan+": "x"}', '{"pan+": null}'):
        p.write_text(text)
        assert DriveGain.load(p).get("pan", 1) == 1.0
    g = DriveGain()
    g.learn("pan", 1, 0.2)
    assert g.get("pan", 1) == 1.0


def test_stop_request_ends_the_chain(ctl, monkeypatch):
    c, rig = ctl
    inner = rig.driver.pulse
    sent = []

    def pulse(**kw):
        sent.append(kw)
        c.stop_patrol(immediate=True, wait=False)
        return inner(**kw)

    monkeypatch.setattr(rig.driver, "pulse", pulse)
    with pytest.raises(KeyboardInterrupt):
        c.go_to_pose(*_far(c.runner.m, _true(rig)), start=_true(rig))
    assert len(sent) == 1
    assert c.current_pose()["last_known"] is None
    left = c.drive_progress()
    assert not left["running"]
    assert geo.angular_distance((left["pan"], left["tilt"]), _true(rig)) <= 5.0


def test_a_lost_connection_ends_the_chain(ctl, monkeypatch):
    c, rig = ctl
    inner = rig.driver.pulse
    sent = []

    def pulse(**kw):
        sent.append(kw)
        if len(sent) == 2:
            raise ConnectionError("camera gone")
        return inner(**kw)

    monkeypatch.setattr(rig.driver, "pulse", pulse)
    with pytest.raises(ConnectionError):
        c.go_to_pose(*_far(c.runner.m, _true(rig)), start=_true(rig))
    assert len(sent) == 2, "no further move is sent"
    assert c.current_pose()["last_known"] is None
    left = c.drive_progress()
    assert not left["running"]
    assert geo.angular_distance((left["pan"], left["tilt"]), _true(rig)) <= 5.0


def test_progress_follows_the_camera(ctl, monkeypatch):
    c, rig = ctl
    seen = []
    real = rig.clock.sleep

    def sleep(s):
        real(s)
        p = c.drive_progress()
        if p and p["running"]:
            seen.append(geo.angular_distance((p["pan"], p["tilt"]), _true(rig)))

    monkeypatch.setattr(rig.clock, "sleep", sleep)
    start = _true(rig)
    c.go_to_pose(*_far(c.runner.m, start), start=start)
    # the simulated speed differs from the model and scatters by about 8 % per pulse:
    # good enough to show where the camera roughly is, and marked as calculated
    assert len(seen) > 10 and max(seen) <= 5.0
    assert seen[-1] <= 2.0
    assert c.drive_progress() is None


def test_home_from_a_known_start_is_fast_and_exact(ctl, monkeypatch):
    c, rig = ctl
    home = c.runner.home_view().wide_pose
    c.go_to_pose(*_far(c.runner.m, _true(rig)), start=_true(rig))
    whole_map = []
    real = goto_mod.localize
    monkeypatch.setattr(goto_mod, "localize",
                        lambda *a, **k: (None if k.get("prior") else whole_map.append(1)) or real(*a, **k))
    sent = _watch_pulses(rig, monkeypatch)
    at = rig.clock.now()
    res = c.go_home(start=_true(rig))
    assert res["ok"] and res["fast"], res
    # 6 px, the alignment's dead band, are 1 degree in these 400 px pictures (0.5 at 800 px)
    assert geo.angular_distance(_true(rig), home) <= 1.5
    assert res["corrections"] <= 4 and not whole_map
    motor = sum(r.effective_window_s for _, r in sent)
    assert rig.clock.now() - at <= motor + 6.0


def test_home_from_far_away_corrects_once_instead_of_giving_up(place_dir):  # noqa: F811
    # a real camera ended 6.3 degrees short after 79 degrees, too far for the alignment
    rig = _rig(pan_speed_dps=4.7)  # the model was measured at 6.5
    c = PlaceController(place_dir, rig=rig)
    home = c.runner.home_view().wide_pose
    rig.sim_camera.state.pan.motor = rig.sim_camera.state.pan.cam = 37.0
    rig.clock.sleep(1.0)  # past the picture delay
    res = c.go_home(start=_true(rig))
    assert res["ok"] and res.get("fast"), res
    assert geo.angular_distance(_true(rig), home) <= 1.5


def test_home_accepts_the_return_tolerance_when_small_steps_swing(ctl, monkeypatch):
    # a real camera with slow commands swung around the home view, ended outside the
    # tolerance and drove the careful way although it had been close enough before
    c, rig = ctl
    c.go_to_pose(*_far(c.runner.m, _true(rig)), start=_true(rig))
    errors = [12.0, -16.0, 18.0, -12.0, 17.0, -17.0]
    real, seen = FeatureAligner.align, []

    def swinging(self, reference, image, **kwargs):
        res = real(self, reference, image, **kwargs)
        if "reference_anchor" in kwargs and errors:
            seen.append(errors.pop(0))
            res = dataclasses.replace(res, pixel_dx=seen[-1], pixel_dy=0.0)
        return res

    monkeypatch.setattr(FeatureAligner, "align", swinging)
    res = c.go_home(start=_true(rig))
    assert res["ok"] and res.get("fast"), res
    assert seen == [12.0, -16.0, 18.0, -12.0]
    assert abs(res["final_check"]["dx"]) <= res["tolerance_px"]["pan"]


def test_home_with_a_wrong_start_still_gets_home(ctl):
    c, rig = ctl
    home = c.runner.home_view().wide_pose
    pan, tilt = _far(c.runner.m, _true(rig))
    c.go_to_pose(pan, tilt, start=_true(rig))
    res = c.go_home(start=(home[0] + 3, home[1]))
    assert res["ok"], res
    assert geo.angular_distance(_true(rig), home) <= 1.5


def test_home_that_the_picture_does_not_confirm_is_driven_carefully(ctl, monkeypatch):
    c, rig = ctl
    home = c.runner.home_view().wide_pose
    c.go_to_pose(*_far(c.runner.m, _true(rig)), start=_true(rig))
    monkeypatch.setattr(fast_mod, "near_localization", lambda *a, **k: LocalizationResult(False))
    res = c.go_home(start=_true(rig))
    assert res["ok"] and not res.get("fast"), res
    assert geo.angular_distance(_true(rig), home) <= 1.0


def test_near_hint_finds_the_pose_and_a_wrong_hint_does_not_mislead(ctl):
    c, rig = ctl
    truth = _true(rig)
    near = c.current_pose(measure=True, near=(truth[0] + 4, truth[1] - 3))["measured"]
    assert near["method"] == "local" and near["trusted"]
    m = c.runner.m
    wrong = c.current_pose(measure=True, near=_far(m, truth))["measured"]
    for got in (near, wrong):
        assert geo.angular_distance((got["pan"], got["tilt"]), truth) <= 0.5


def test_careful_drives_look_near_the_last_pose_first(place_dir, monkeypatch):  # noqa: F811
    runner = PlaceRunner(place_dir)
    rig = _rig()
    asked = []
    real = goto_mod.localize
    monkeypatch.setattr(goto_mod, "localize", lambda *a, **k: asked.append(k.get("prior")) or real(*a, **k))
    runner._remember_pose(*_true(rig), 1.0, "test")
    assert runner.go_home(rig)["ok"]
    assert asked and all(p is not None for p in asked)


@pytest.mark.parametrize("delta", [0.4, 3.0, 12.7, 13.4, 25.0, 61.0, -61.0])
def test_plan_covers_the_angle(delta):
    model = MotionModel.prior()
    steps = plan_axis(model, DriveGain(), "pan", delta, last=None, max_pulse_ms=2000)
    assert all(20 <= s.duration_ms <= 2000 and s.direction == math.copysign(1, delta) for s in steps)
    assert sum(s.degrees for s in steps) == pytest.approx(abs(delta), abs=0.05 if steps[1:] else 0.3)


def test_no_directions_are_invented_before_the_first_pulse(ctl):
    c, rig = ctl
    with c.runner._fast_session(rig, "t", None) as s:
        assert last_directions(s) == {"pan": None, "tilt": None}
        assert not s.pulses and s.start_frame is None


def test_config_defaults_are_the_documented_ones():
    cfg = FastConfig()
    assert (cfg.tolerance_deg, cfg.good_enough_deg, cfg.max_corrections) == (2.0, 2.0, 2)


def test_map_range(sim_map):  # noqa: F811
    m = KeyframeMap.load(sim_map[0])
    (a, b), (c_, d) = map_range(m)
    assert a < b and c_ <= d


# ------------------------------------------------------------- visits and patrol
def _places(c, rig, **zooms):
    """Places at the first and the last keyframe of the map, visited every 150 s."""
    kfs = c.runner.m.keyframes
    for (name, zoom), kf in zip(zooms.items(), (kfs[0], kfs[-1]), strict=False):
        c.runner.create(rig, name, target_from_pose(c.runner.m, kf.pan, kf.tilt, zoom), dwell_s=2.0,
                        interval_s=150.0)
    c.go_home()


def test_a_wide_place_is_visited_fast_from_a_known_start(ctl):
    c, rig = ctl
    _places(c, rig, near=1.0, far=1.0)
    at = rig.clock.now()
    careful = c.go_to("far")
    slow = rig.clock.now() - at
    c.go_home()
    at = rig.clock.now()
    res = c.go_to("far", start=_true(rig))
    assert careful["hit"] and "fast" not in careful
    assert res["hit"] and res["fast"] and res["frame"] and res["frame_image"] is not None
    assert rig.clock.now() - at < 0.7 * slow, (rig.clock.now() - at, slow)
    place = c.get_place("far")
    assert geo.angular_distance(_true(rig), (place["pan"], place["tilt"])) <= 1.0
    assert c.current_pose()["last_known"]["source"] == "visit far"


def test_a_close_up_ignores_the_start_and_is_visited_carefully(ctl, monkeypatch):
    c, rig = ctl
    _places(c, rig, near=1.6)
    monkeypatch.setattr(c.runner, "_fast", lambda *a, **k: pytest.fail("fast drive to a close-up"))
    res = c.go_to("near", start=_true(rig))
    assert res["hit"] and res["zoomed"] and "fast" not in res


def test_a_visit_from_a_wrong_start_still_finds_the_place(ctl):
    c, rig = ctl
    _places(c, rig, near=1.0, far=1.0)
    pan, tilt = _true(rig)
    res = c.go_to("far", start=(pan + 25.0, tilt))
    assert res["hit"], res
    place = c.get_place("far")
    assert geo.angular_distance(_true(rig), (place["pan"], place["tilt"])) <= 1.0


def test_a_fast_visit_the_picture_does_not_confirm_is_repeated_carefully(ctl, monkeypatch):
    c, rig = ctl
    _places(c, rig, far=1.0)
    monkeypatch.setattr(c.runner, "_fast_visit", lambda *a, **k: None)
    res = c.go_to("far", start=_true(rig))
    assert res["hit"] and "fast" not in res


def test_a_stop_request_ends_a_fast_visit(ctl, monkeypatch):
    c, rig = ctl
    _places(c, rig, far=1.0)
    inner, sent = rig.driver.pulse, []

    def pulse(**kw):
        sent.append(kw)
        c._cancel.set()
        return inner(**kw)

    monkeypatch.setattr(rig.driver, "pulse", pulse)
    with pytest.raises(KeyboardInterrupt):
        c.go_to("far", start=_true(rig))
    assert len(sent) == 1
    assert c.current_pose()["last_known"] is None


def test_a_patrol_drives_fast_between_wide_places_and_home(ctl, monkeypatch):
    c, rig = ctl
    _places(c, rig, near=1.0, far=1.0)
    visits, starts = [], []
    c.add_listener(visits.append)
    real = c.runner.go_home
    monkeypatch.setattr(c.runner, "go_home", lambda *a, **k: starts.append(k.get("start")) or real(*a, **k))
    run = c.run_patrol(stop_when_idle=True, start=_true(rig))
    assert run["reason"] == "nothing due" and run["position"] == "home"
    assert [v["slug"] for v in visits] and all(v["hit"] and v["fast"] for v in visits), visits
    assert len(visits) == 2 and starts[-1] is not None


def test_a_patrol_drives_carefully_when_the_camera_was_moved_meanwhile(ctl):
    c, rig = ctl
    _places(c, rig, far=1.0)
    visits = []
    c.add_listener(visits.append)
    pan, tilt = _true(rig)
    run = c.run_patrol(stop_when_idle=True, start=(pan + 12.0, tilt))
    assert run["position"] == "home" and visits[0]["hit"] and "fast" not in visits[0]


def test_a_patrol_goes_carefully_after_a_close_up(ctl, monkeypatch):
    c, rig = ctl
    _places(c, rig, near=1.6)
    starts = []
    real = c.runner.go_home
    monkeypatch.setattr(c.runner, "go_home", lambda *a, **k: starts.append(k.get("start")) or real(*a, **k))
    run = c.run_patrol(stop_when_idle=True, start=_true(rig))
    assert run["position"] == "home" and starts == [None]


def test_progress_follows_a_careful_drive_too(ctl, monkeypatch):
    c, rig = ctl
    seen = []
    real = rig.clock.sleep

    def sleep(s):
        real(s)
        p = c.drive_progress()
        if p and p["running"]:
            seen.append(geo.angular_distance((p["pan"], p["tilt"]), _true(rig)))

    monkeypatch.setattr(rig.clock, "sleep", sleep)
    start, far = _true(rig), _far(c.runner.m, _true(rig))
    c.runner.create(rig, "far", target_from_pose(c.runner.m, *far, 1.0))
    assert len(seen) > 20 and max(seen) <= 6.0
    assert geo.angular_distance(start, _true(rig)) > 30.0
    assert c.drive_progress() is None, "the end is located"


def test_a_failed_careful_drive_leaves_its_calculated_end(ctl, monkeypatch):
    c, rig = ctl
    far = _far(c.runner.m, _true(rig))
    monkeypatch.setattr(places_mod, "visual_align", lambda *a, **k: {"status": "lost", "history": []})
    with pytest.raises(places_mod.PlaceError):
        c.runner.create(rig, "far", target_from_pose(c.runner.m, *far, 1.0))
    left = c.drive_progress()
    assert left and not left["running"]
    assert geo.angular_distance((left["pan"], left["tilt"]), _true(rig)) <= 5.0
    assert c.runner._near() == (left["pan"], left["tilt"]), "the next search begins there"
