"""Fast drive on the simulator: from a known pose, one chain of short pulses, one look at the end."""

from __future__ import annotations

import dataclasses
import json
import math
import statistics

import cv2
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
from image_guided_ptz.stages.fast import DriveGain, FastConfig, Step, map_range, plan_axis
from image_guided_ptz.stages.places import PlaceRunner
from image_guided_ptz.testing import read_view
from image_guided_ptz.vision.align import FeatureAligner

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_places_sim import _rig, map_offset, place_dir  # noqa: F401


# a motor without scatter: the test itself chooses how far the camera is off its model
EXACT = {"speed_noise": 0.0, "duration_jitter_s": 0.0}
_MAP_OFFSETS: list[tuple[tuple[float, float], tuple[float, float]]] = []  # direction, map minus simulator


def _true(rig):
    """Where the camera really looks, in the coordinates of the map (see ``map_offset``)."""
    at = rig.sim_camera.true_pose()[:2]
    _, off = min(_MAP_OFFSETS, key=lambda o: math.dist(o[0], at))
    return at[0] + off[0], at[1] + off[1]


@pytest.fixture(scope="module", autouse=True)
def map_offsets(sim_map):  # noqa: F811
    m = KeyframeMap.load(sim_map[0])
    world = _rig().sim_camera.world
    spread = [(0.0, -8.0), (-20.0, -8.0), (20.0, -8.0), (30.0, -24.0), (-30.0, -24.0), (0.0, -20.0)]
    found = [(at, off) for at in spread if (off := map_offset(m, world, *at)) is not None]
    assert len(found) >= 4
    middle = [statistics.median(off[i] for _, off in found) for i in (0, 1)]
    # about the same everywhere: a distorted map must not hide in it
    assert all(math.dist(off, middle) <= 0.5 for _, off in found), found
    _MAP_OFFSETS[:] = found


def _far(m, start):
    """A pose of the map as far away as possible, a little inside its border."""
    kf = max(m.keyframes, key=lambda k: geo.angular_distance((k.pan, k.tilt), start))
    return 0.9 * kf.pan + 0.1 * start[0], 0.9 * kf.tilt + 0.1 * start[1]


@pytest.fixture
def ctl(place_dir):  # noqa: F811
    rig = _rig()
    c = PlaceController(place_dir, rig=rig)
    return c, rig


@pytest.fixture
def steady(place_dir):  # noqa: F811
    """As ``ctl``, but every pulse turns the camera as far as its model says. That the fast way is good
    enough is certain only here; with the scatter of a real motor it is a rate."""
    rig = _rig(**EXACT)
    return PlaceController(place_dir, rig=rig), rig


def _is_home(c, rig, res):
    """The camera looks where the home picture was taken (the picture itself knows), as closely as
    the way home promises: its tolerance on each axis. And it is as far off as it says."""
    p, at = rig.sim_camera.params, read_view(cv2.imread(str(c.runner.home_view().reference)))
    off = geo.angular_distance(rig.sim_camera.true_pose()[:2], (at.pan, at.tilt))
    fc = res["final_check"]
    assert off <= math.degrees(math.atan(math.hypot(*res["tolerance_px"].values()) / p.focal_wide)) + 0.1, (off, res)
    assert off == pytest.approx(math.degrees(math.atan(math.hypot(fc["dx"], fc["dy"]) / p.focal_wide)), abs=0.1)
    return off


def _watch_pulses(rig, monkeypatch):
    sent = []
    inner = rig.driver.pulse

    def pulse(**kw):
        rec = inner(**kw)
        sent.append((kw, rec))
        return rec

    monkeypatch.setattr(rig.driver, "pulse", pulse)
    return sent


def test_drives_there_and_back_without_stopping_to_look(steady, monkeypatch):
    c, rig = steady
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
    rig = _rig(pan_speed_dps=5.6, **EXACT)  # pan ends short, tilt does not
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
    # the model was measured at 6.5: 9 % too fast, and the plan leaves room for 10 %
    rig = _rig(pan_speed_dps=7.1, **EXACT)
    c = PlaceController(place_dir, rig=rig)
    (_, right), _ = map_range(c.runner.m)
    furthest = []
    inner = rig.driver.pulse
    rig.driver.pulse = lambda **kw: (inner(**kw), furthest.append(_true(rig)[0]))[0]
    res = c.go_to_pose(right, _true(rig)[1], start=_true(rig))
    assert max(furthest) <= right + 0.6
    assert res["ok"], res


def test_the_gain_is_learned_and_kept(place_dir):  # noqa: F811
    rig = _rig(pan_speed_dps=5.6, **EXACT)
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


def test_the_first_move_of_an_axis_teaches_no_gain(place_dir):  # noqa: F811
    """After a start nobody knows whether the gears are engaged: a move that takes up their
    slack falls short, and a camera exactly like its model was taken for a slow one."""
    rig = _rig(**EXACT)
    c = PlaceController(place_dir, rig=rig)
    pan, tilt = _true(rig)
    c.go_to_pose(pan + 7.0, tilt, start=(pan, tilt))
    assert c.runner.gain.values == {}
    c.go_to_pose(pan + 25.0, tilt, start=_true(rig))
    assert c.runner.gain.values == {"pan+": pytest.approx(1.0, abs=0.05)}


@pytest.mark.parametrize("taken_up", [False, True])
def test_the_first_move_of_a_slow_camera_teaches_what_slack_cannot_explain(place_dir, taken_up):  # noqa: F811
    """A camera 30 % slower than its model falls 9 deg short on a move of 30. If that teaches
    nothing, the next move is planned as wrong as the first, and the drive can run out of moves."""
    rig = _rig(pan_speed_dps=0.7 * 6.5, **EXACT)  # the model was measured at 6.5
    if taken_up:
        rig.driver.pulse(pan=1, duration_ms=500)
        rig.clock.sleep(1.0)  # it coasts on
    c = PlaceController(place_dir, rig=rig)
    learned = []
    inner = c.runner.gain.learn
    c.runner.gain.learn = lambda axis, direction, ratio: (learned.append(ratio), inner(axis, direction, ratio))[0]
    pan, tilt = _true(rig)
    res = c.go_to_pose(pan + 25.0, tilt, start=(pan, tilt))
    slack = c.runner.model.backlash_deg("pan+")
    assert slack > 0.5
    # the speed itself, or too fast by no more than the slack
    assert 0.7 - 0.03 <= learned[0] <= 0.7 + slack / 25.0 + 0.03
    assert res["ok"] and res["corrections"] == 1, res  # 2 when the first move taught nothing


@pytest.mark.parametrize("axis", ["pan", "tilt"])
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("known", [None, 0.85, 1.15])
def test_a_factor_is_never_learned_past_the_true_one(steady, axis, direction, known):
    """By calculation: whatever part of the slack a move took up, the factor comes nearer to the
    speed of the camera or stays, and gears known to be engaged give it exactly."""
    model, key = steady[0].runner.model, f"{axis}{'+' if direction > 0 else '-'}"
    slack = model.backlash_deg(key)
    assert slack > 0.5
    other = f"{axis}{'-' if direction > 0 else '+'}"
    model.reversal[other] = model.axes[other]  # none the other way: only the slack of this direction counts
    used = known or 1.0
    learned = 0
    for planned in (6.0, 12.0, 30.0):
        for true in (0.75, 0.9, 1.0, 1.1, 1.25):
            for is_reversed in (False, True):
                turned = planned / used + (slack if is_reversed else 0.0)
                for engaged, taken in ((False, 0.0), (False, 0.5 * slack), (False, slack),
                                       (True, slack if is_reversed else 0.0)):
                    moved = direction * (true * turned - taken)
                    gain = DriveGain(values={} if known is None else {key: known})
                    fast_mod._learn(gain, model, [Step(axis, direction, 800, planned)], (1.0, -9.0),
                                    (1.0 + moved, -9.0) if axis == "pan" else (1.0, -9.0 + moved),
                                    reversed_={axis} if is_reversed else set(), engaged={axis} if engaged else set())
                    new = gain.get(axis, direction)
                    where = (planned, true, is_reversed, engaged, taken, new)
                    assert min(used, true) - 1e-6 <= new <= max(used, true) + 1e-6, where
                    if engaged:
                        aim = true if known is None else (known + true) / 2
                        assert new == pytest.approx(aim), where
                    learned += new != used
    assert learned > 40


def test_without_a_measured_slack_only_engaged_gears_teach():
    model = MotionModel.prior()
    for engaged in (set(), {"pan"}):
        gain = DriveGain()
        fast_mod._learn(gain, model, [Step("pan", 1, 800, 20.0)], (0.0, 0.0), (18.0, 0.0), reversed_=set(), engaged=engaged)
        assert gain.values == ({"pan+": pytest.approx(0.9)} if engaged else {})


def test_a_careful_drive_between_fast_ones_teaches_nothing_wrong(place_dir):  # noqa: F811
    """The careful way home turned the tilt round. The fast drive did not know, planned without
    the slack, fell 3 deg short and kept 0.70 for a camera exactly like its model."""
    rig = _rig(**EXACT)
    c = PlaceController(place_dir, rig=rig)
    pan, tilt = _true(rig)
    c.go_to_pose(pan + 25.0, tilt - 3.0, start=(pan, tilt))
    assert c.runner.gain.engaged
    turned = {}
    inner = rig.driver.pulse

    def pulse(**kw):
        turned.update({a: 1 if kw[a] > 0 else -1 for a in ("pan", "tilt") if kw.get(a)})
        return inner(**kw)

    rig.driver.pulse = pulse
    assert c.go_home()["ok"]
    assert set(turned) == {"pan", "tilt"}
    way_home = dict(turned)
    rig.clock.sleep(1.0)
    seen, engaged = [], []
    plan = fast_mod.plan_axis

    def spy(model, gain, axis, delta, *, last, max_pulse_ms):
        seen.append((axis, last))
        engaged.append(set(gain.engaged))
        return plan(model, gain, axis, delta, last=last, max_pulse_ms=max_pulse_ms)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fast_mod, "plan_axis", spy)
        pan, tilt = _true(rig)
        c.go_to_pose(pan + 13.0, tilt - 10.0, start=(pan, tilt))
    assert dict(seen[:2]) == way_home
    assert engaged[0] == set()  # small corrections may end inside the slack
    assert all(v == pytest.approx(1.0, abs=0.06) for v in c.runner.gain.values.values()), c.runner.gain.values


def test_a_step_into_a_gap_leaves_the_gears_open_for_the_next_drive(steady):
    from image_guided_ptz.stages import gaps

    c, rig = steady
    pan, tilt = _true(rig)
    c.go_to_pose(pan + 15.0, tilt - 6.0, start=(pan, tilt))
    gain = c.runner.gain
    assert "pan" in gain.engaged and gain.directions["pan"] == 1
    with c.runner._fast_session(rig, "gap", None) as s:
        at = _true(rig)
        gaps._step(s, c.runner, at, (at[0] - 8.0, at[1]))
    assert s.pulses and gain.directions["pan"] == -1
    assert "pan" not in gain.engaged  # the step may have ended inside the slack


@pytest.mark.parametrize("told", [False, True])
def test_after_somebody_else_moved_the_camera_the_gears_are_not_known(place_dir, told):  # noqa: F811
    rig = _rig(**EXACT)
    c = PlaceController(place_dir, rig=rig)
    pan, tilt = _true(rig)
    c.go_to_pose(pan + 15.0, tilt, start=(pan, tilt))
    assert "pan" in c.runner.gain.engaged
    rig.driver.pulse(pan=-1, duration_ms=700)
    rig.clock.sleep(1.0)
    start = _true(rig)
    if told:
        c.expect_pose(*start)
    before = dict(c.runner.gain.values)
    c.go_to_pose(start[0] + 8.0, start[1], start=start)  # takes up the slack of the move back
    assert c.runner.gain.values == before or all(v == pytest.approx(1.0, abs=0.05) for v in c.runner.gain.values.values())


def test_gears_count_as_engaged_only_after_a_move_longer_than_the_slack(steady, monkeypatch):
    c, rig = steady
    gain, slack = c.runner.gain, 3.0  # large, so that the smallest step stays well below it
    monkeypatch.setattr(c.runner.model, "backlash_deg", lambda key: slack)
    pan, tilt = _true(rig)
    c.go_to_pose(pan + 0.8 * slack, tilt, start=(pan, tilt))
    assert gain.directions["pan"] == 1 and gain.engaged == set()
    before = []
    learn = fast_mod._learn
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fast_mod, "_learn", lambda *a, **kw: (before.append(kw["engaged"]), learn(*a, **kw))[1])
        for step in (12.0, 12.0, -0.8 * slack):
            here = _true(rig)
            c.go_to_pose(here[0] + step, here[1], start=here)
    assert before[0] == set() and before[-2] == before[-1] == {"pan"}  # known from the move before
    assert gain.engaged == set()  # and no longer after a short one


def test_a_nonsense_gain_file_is_ignored(tmp_path):
    p = tmp_path / "g.json"
    for text in ("", "[]", '{"pan+": "x"}', '{"pan+": null}'):
        p.write_text(text)
        assert DriveGain.load(p).get("pan", 1) == 1.0
    g = DriveGain()
    g.learn("pan", 1, 0.2)
    assert g.get("pan", 1) == 1.0


def test_stop_request_ends_the_chain(steady, monkeypatch):
    c, rig = steady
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
    assert geo.angular_distance((left["pan"], left["tilt"]), _true(rig)) <= _may_be_off(rig, 1.0, 0.0) + 0.3  # 3.7 deg


def test_a_lost_connection_ends_the_chain(steady, monkeypatch):
    c, rig = steady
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
    assert geo.angular_distance((left["pan"], left["tilt"]), _true(rig)) <= _may_be_off(rig, 1.0, 0.0) + 0.3  # 3.7 deg


def _watch_progress(c, rig, monkeypatch):
    """How far the calculated direction is from the true one, at every wait of a running drive."""
    seen = []
    real = rig.clock.sleep

    def sleep(s):
        real(s)
        p = c.drive_progress()
        if p and p["running"]:
            seen.append(geo.angular_distance((p["pan"], p["tilt"]), _true(rig)))

    monkeypatch.setattr(rig.clock, "sleep", sleep)
    return seen


# the scatter of the simulated camera from pulse to pulse, here on every pulse of the drive
OFF_THE_MODEL = pytest.mark.parametrize("share", [0.92, 1.0, 1.08])


def _camera_off_its_model(place_dir, share):  # noqa: F811
    rig = _rig(pan_speed_dps=6.5 * share, tilt_speed_dps=6.5 * share, **EXACT)
    return PlaceController(place_dir, rig=rig), rig


def _may_be_off(rig, share, way, slack=0.5):
    """What the calculation cannot know: ``slack``, the part of the gear slack of each axis (half of it as
    long as nobody told it how the gear stands), how far the camera still coasts or has not started
    yet, and on the whole way the share the camera is off its model."""
    p = rig.sim_camera.params
    late = p.pan_speed_dps * (p.start_delay_s + p.rtt_s / 2 + p.coast_s)  # 1.9 deg
    return slack * math.hypot(p.backlash_pan_deg, p.backlash_tilt_deg) + late + abs(share - 1) * way  # slack: 1.7 deg


@OFF_THE_MODEL
def test_progress_follows_the_camera(place_dir, monkeypatch, share):  # noqa: F811
    c, rig = _camera_off_its_model(place_dir, share)
    seen, sent = _watch_progress(c, rig, monkeypatch), _watch_pulses(rig, monkeypatch)
    start = _true(rig)
    far = _far(c.runner.m, start)
    c.go_to_pose(*far, start=start)
    # good enough to show where the camera roughly is, and marked as calculated
    limit = _may_be_off(rig, share, geo.angular_distance(start, far))  # 3.7 to 6.6 deg
    assert len(seen) > len(sent) >= 3 and max(seen) <= limit + 0.3, (max(seen), limit)
    assert seen[-1] <= 2.0
    assert c.drive_progress() is None


def test_home_from_a_known_start_is_fast_and_exact(steady, monkeypatch):
    c, rig = steady
    c.go_to_pose(*_far(c.runner.m, _true(rig)), start=_true(rig))
    whole_map = []
    real = goto_mod.localize
    monkeypatch.setattr(goto_mod, "localize",
                        lambda *a, **k: (None if k.get("prior") else whole_map.append(1)) or real(*a, **k))
    sent = _watch_pulses(rig, monkeypatch)
    at = rig.clock.now()
    res = c.go_home(start=_true(rig))
    assert res["ok"] and res["fast"], res
    # 3 px, the dead band of a careful alignment, are half a degree in these 400 px pictures
    assert _is_home(c, rig, res) <= 0.75
    assert res["corrections"] <= 8 and not whole_map
    motor = sum(r.effective_window_s for _, r in sent)
    assert rig.clock.now() - at <= motor + 12.0


def test_home_from_far_away_corrects_once_instead_of_giving_up(place_dir):  # noqa: F811
    # a real camera ended 6.3 degrees short after 79 degrees, too far for the alignment
    rig = _rig(pan_speed_dps=4.7, **EXACT)  # the model was measured at 6.5
    c = PlaceController(place_dir, rig=rig)
    rig.sim_camera.state.pan.motor = rig.sim_camera.state.pan.cam = 37.0
    rig.clock.sleep(1.0)  # past the picture delay
    res = c.go_home(start=_true(rig))
    assert res["ok"] and res.get("fast"), res
    _is_home(c, rig, res)


def test_the_fast_way_home_rests_nearly_as_exactly_as_the_careful_one(ctl):
    c, rig = ctl
    home = c.runner.home_view().wide_pose
    off = []
    for pan, tilt in ((-24.0, -9.0), (18.0, -19.0), (29.0, -6.0), (-12.0, -21.0), (7.0, -15.0), (-28.0, -17.0)):
        for axis, v in ((rig.sim_camera.state.pan, pan), (rig.sim_camera.state.tilt, tilt)):
            axis.motor = axis.cam = v
        rig.clock.sleep(1.0)
        res = c.runner.go_home_from(rig, (pan + 0.4, tilt - 0.4, 1.0))
        assert res["ok"], res
        if res.get("fast"):  # else the first look was not confirmed and the careful way followed
            off.append(geo.angular_distance(_true(rig), home))
            _is_home(c, rig, res)  # each within its own tolerance
    assert len(off) >= 4 and sorted(off)[len(off) // 2] <= 0.6, off


def _home_with_errors(c, rig, monkeypatch, errors):
    """The fast way home; the first pictures at its end say ``errors`` (px right, px down)."""
    c.go_to_pose(*_far(c.runner.m, _true(rig)), start=_true(rig))
    real, left = FeatureAligner.align, list(errors)

    def seen(self, reference, image, **kwargs):
        res = real(self, reference, image, **kwargs)
        if "reference_anchor" in kwargs and left:
            dx, dy = left.pop(0)
            res = dataclasses.replace(res, pixel_dx=dx, pixel_dy=dy)
        return res

    monkeypatch.setattr(FeatureAligner, "align", seen)
    res = c.go_home(start=_true(rig))
    assert res["ok"] and res.get("fast") and not left, res
    return res


def test_a_pan_correction_coasts_to_its_end_before_the_tilt_starts(steady, monkeypatch):
    """A new command ends the coasting of the axis before. Every pan step was then 1 deg short, the next
    one had to repair it, and the camera swung around the goal: 19 s for a way home of 10 s."""
    c, rig = steady
    steps, moved, last = [], [], {}
    real = rig.driver.pulse

    def pulse(**kw):
        at = rig.sim_camera.true_pose()[0]
        if steps and kw.get("tilt") and steps[-1][0] == "pan":
            real_end = real(**kw)
            steps.append(("tilt",))
            moved.append((abs(rig.sim_camera.true_pose()[0] - steps[-2][1]), steps[-2][2]))
            return real_end
        if kw.get("pan"):
            way = 1 if kw["pan"] > 0 else -1
            fit = c.runner.model.fit_for("pan", way, reversal=last.get("pan", way) != way)
            last["pan"] = way
            steps.append(("pan", at, fit.angle(kw["duration_ms"])))
        return real(**kw)

    monkeypatch.setattr(rig.driver, "pulse", pulse)
    arrived = []
    inner = c.runner._fast
    monkeypatch.setattr(c.runner, "_fast", lambda *a, **k: (inner(*a, **k), arrived.append(len(moved)))[0])
    _home_with_errors(c, rig, monkeypatch, [(30.0, 30.0)])
    corrections = moved[arrived[-1]:]  # what followed the drive itself
    assert corrections and all(true == pytest.approx(planned, abs=0.4) for true, planned in corrections), corrections


def test_the_way_home_does_not_back_off_from_what_is_near_enough(steady, monkeypatch):
    """3 px beside home (4 are the tolerance in these small pictures), and the smallest step is longer. The
    camera drove away and came back, up to twice per axis, and stood no better than before."""
    c, rig = steady
    for fit in c.runner.model.axes.values():
        fit.min_effective_ms = 500.0
    for dx in (3.0, -3.0):  # one of the two lies ahead: only there it would back off
        res = _home_with_errors(c, rig, monkeypatch, [(dx, 0.0)])
        assert res["corrections"] == 0, (dx, res)


def test_home_accepts_the_return_tolerance_when_small_steps_swing(steady, monkeypatch):
    # a real camera with slow commands swung around the home view, ended outside the
    # tolerance and drove the careful way although it had been close enough before
    c, rig = steady
    c.go_to_pose(*_far(c.runner.m, _true(rig)), start=_true(rig))
    errors = [12.0, -16.0, 18.0, -12.0, 17.0, -17.0, 16.0, -18.0, 17.0, -16.0, 18.0, -17.0, 15.0, 17.0, -12.0]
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
    assert not errors and seen[-1] == -12.0  # as near as it had been before the finer steps
    assert abs(res["final_check"]["dx"]) <= res["tolerance_px"]["pan"]


def test_home_with_a_wrong_start_still_gets_home(ctl):
    c, rig = ctl
    home = c.runner.home_view().wide_pose
    pan, tilt = _far(c.runner.m, _true(rig))
    c.go_to_pose(pan, tilt, start=_true(rig))
    res = c.go_home(start=(home[0] + 3, home[1]))
    assert res["ok"], res
    _is_home(c, rig, res)


def test_home_that_the_picture_does_not_confirm_is_driven_carefully(ctl, monkeypatch):
    c, rig = ctl
    c.go_to_pose(*_far(c.runner.m, _true(rig)), start=_true(rig))
    monkeypatch.setattr(fast_mod, "near_localization", lambda *a, **k: LocalizationResult(False))
    res = c.go_home(start=_true(rig))
    assert res["ok"] and not res.get("fast"), res
    _is_home(c, rig, res)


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
    """Places at the first and the last keyframe of the map, visited every 150 s. Returns where
    the camera really looked when each was saved."""
    made_at = {}
    kfs = c.runner.m.keyframes
    for (name, zoom), kf in zip(zooms.items(), (kfs[0], kfs[-1]), strict=False):
        c.runner.create(rig, name, target_from_pose(c.runner.m, kf.pan, kf.tilt, zoom), dwell_s=2.0,
                        interval_s=150.0)
        made_at[name] = rig.sim_camera.true_pose()[:2]
    c.go_home()
    return made_at


def _is_at_the_place(rig, res, made_at):
    """The camera looks where it looked when the place was saved, as closely as a visit promises
    (3 % of the picture width, 1.9 deg here), and it says itself how far it is off."""
    p = rig.sim_camera.params
    off = geo.angular_distance(rig.sim_camera.true_pose()[:2], made_at)
    assert off <= math.degrees(math.atan(places_mod.ALIGNED_MAX_FOV * p.width / p.focal_wide)), (off, res["final"])
    assert off == pytest.approx(res["final"]["residual_deg"], abs=0.1)


def test_a_wide_place_is_visited_fast_from_a_known_start(steady):
    c, rig = steady
    made_at = _places(c, rig, near=1.0, far=1.0)
    at = rig.clock.now()
    careful = c.go_to("far")
    slow = rig.clock.now() - at
    c.go_home()
    at = rig.clock.now()
    res = c.go_to("far", start=_true(rig))
    assert careful["hit"] and "fast" not in careful
    assert res["hit"] and res["fast"] and res["frame"] and res["frame_image"] is not None
    assert rig.clock.now() - at < 0.7 * slow, (rig.clock.now() - at, slow)
    _is_at_the_place(rig, res, made_at["far"])
    assert c.current_pose()["last_known"]["source"] == "visit far"


def test_a_close_up_ignores_the_start_and_is_visited_carefully(ctl, monkeypatch):
    c, rig = ctl
    _places(c, rig, near=1.6)
    monkeypatch.setattr(c.runner, "_fast", lambda *a, **k: pytest.fail("fast drive to a close-up"))
    res = c.go_to("near", start=_true(rig))
    assert res["hit"] and res["zoomed"] and "fast" not in res


def test_a_visit_from_a_wrong_start_still_finds_the_place(ctl):
    c, rig = ctl
    made_at = _places(c, rig, near=1.0, far=1.0)
    pan, tilt = _true(rig)
    res = c.go_to("far", start=(pan + 25.0, tilt))
    assert res["hit"], res
    _is_at_the_place(rig, res, made_at["far"])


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


def test_a_patrol_drives_fast_between_wide_places_and_home(steady, monkeypatch):
    c, rig = steady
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


@OFF_THE_MODEL
def test_progress_follows_a_careful_drive_too(place_dir, monkeypatch, share):  # noqa: F811
    c, rig = _camera_off_its_model(place_dir, share)
    seen, sent = _watch_progress(c, rig, monkeypatch), _watch_pulses(rig, monkeypatch)
    start, far = _true(rig), _far(c.runner.m, _true(rig))
    c.runner.create(rig, "far", target_from_pose(c.runner.m, *far, 1.0))
    # as in a fast drive; the small steps after it turn back and forth, and the gear slack of each is known
    limit = _may_be_off(rig, share, geo.angular_distance(start, far))
    assert len(seen) > len(sent) >= 3 and max(seen) <= limit + 0.3, (max(seen), limit)
    assert geo.angular_distance(start, _true(rig)) > 30.0
    # Without the slack in the calculation every step back left it 1.8 (pan) or 3 deg (tilt) further off.
    assert seen[-1] <= 1.0, seen[-8:]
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


def test_the_pixel_limits_of_the_last_alignment_scale_with_the_picture():
    from types import SimpleNamespace as NS

    def limits(width):
        c = PlaceRunner._fast_align_config(NS(m=NS(width=width)))
        return [c.deadband_px, c.home_tolerance_px, c.home_tolerance_max_px, c.backoff_px, c.overshoot_px]

    at_800 = limits(800)
    assert at_800[:3] == [6.0, 8.0, 25.0]
    assert limits(400) == pytest.approx([v / 2 for v in at_800])
    assert limits(1600) == pytest.approx([v * 2 for v in at_800])
