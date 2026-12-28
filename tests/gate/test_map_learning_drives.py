"""Map learning through the controller: drives, visits, the way home and gaps, on the simulator."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from image_guided_ptz import cli
from image_guided_ptz import geometry as geo
from image_guided_ptz.api import Busy, PlaceController
from image_guided_ptz.drivers.simulated import SimWorld, snow_panorama
from image_guided_ptz.learning import MapLearning
from image_guided_ptz.places import PlaceStore, target_from_pose
from image_guided_ptz.stages import gaps as gaps_mod
from image_guided_ptz.stages import places as places_mod

from test_goto_benchmark import sim_map  # noqa: F401
from test_map_learning_attacks import dirt
from test_places_sim import _rig, place_dir  # noqa: F401

SNOW = 0.1


@pytest.fixture
def hours(monkeypatch):
    """The wall clock the looks are stamped with; the test moves it."""
    class Clock:
        now = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
        running = 1000.0  # the clock nobody sets

        def forward(self, h):
            self.now += timedelta(hours=h)
            self.running += 3600.0 * h

    clock = Clock()
    for mod in (places_mod, gaps_mod):
        monkeypatch.setattr(mod, "utc_now", lambda: clock.now.isoformat())
    monkeypatch.setattr(MapLearning, "clock", staticmethod(lambda: clock.running))
    return clock


def _snow(rig, strength=SNOW):
    cam = rig.sim_camera
    cam.world = SimWorld(cam.params, panorama=snow_panorama(cam.world.panorama, strength))
    return rig


@pytest.fixture
def ctl(place_dir):  # noqa: F811
    rig = _rig()
    c = PlaceController(place_dir, rig=rig)
    return c, rig


def _true(rig):
    return rig.sim_camera.true_pose()[:2]


def _drive_until(c, rig, hours, goals, done, other=(2.0, -9.0)):
    """Drive to ``goals`` in turn until ``done``: a look in snow may stay unconfirmed, as its
    points and where the motor stops are a matter of chance. Returns the last goal and its drive.
    The ways back teach nothing: from ``other`` only part of a waiting picture is in view, and a
    look there would confirm just that part (seed 53: 136 of 358 points, from 16 deg aside)."""
    for goal in goals:
        res = c.go_to_pose(*goal, start=_true(rig))
        assert c.runner.learning.flush() and res["pose"] is not None
        if done(c.map_learning()):
            return goal, res
        c.set_map_learning(False)
        c.go_to_pose(*other, start=_true(rig))
        c.set_map_learning(True)
        hours.forward(2)
    raise AssertionError(c.map_learning())


def _around(goal):
    return [(goal[0] + d_pan, goal[1] + d_tilt) for d_pan, d_tilt in ((0, 0), (4, 0), (0, 3), (-4, 0), (2, -3), (7, 0))]


def _beside_waiting(c):
    """Turned a little against the picture that waits (see CONFIRM_SHIFT), wherever the drive to it ended."""
    w = c.runner.learning._waiting[0]
    aside = ((7.0, 0.0), (-7.0, 0.0), (0.0, 5.0), (0.0, -5.0), (10.0, 0.0), (-10.0, 0.0), (6.0, 4.0), (-6.0, -4.0))
    return [(w.pan + d_pan, w.tilt + d_tilt) for d_pan, d_tilt in aside]


def test_drives_teach_the_map_and_tell_the_application(ctl, hours):
    c, rig = ctl
    _snow(rig)
    c.set_map_learning(True)
    events = []
    c.add_listener(events.append, events=("map_learned",))
    goal, other = (14.0, -14.0), (2.0, -9.0)
    goal, first = _drive_until(c, rig, hours, _around(goal), lambda st: st["waiting"] >= 1)
    assert events == []
    c.go_to_pose(*other, start=_true(rig))
    hours.forward(2)
    _drive_until(c, rig, hours, _beside_waiting(c), lambda st: st["learned"])
    state = c.map_learning()
    assert state["learned"], state
    assert [e["learned"]["id"] for e in events] == [e["id"] for e in reversed(state["learned"])]
    assert all(geo.angular_distance((e["pan"], e["tilt"]), goal) < 12 for e in state["learned"][-1:])
    c.go_to_pose(*other, start=_true(rig))
    hours.forward(2)
    third = c.go_to_pose(*goal, start=_true(rig))
    assert third["moves"][-1]["inliers"] > 1.5 * first["moves"][-1]["inliers"]
    assert geo.angular_distance(third["pose"], _true(rig)) < 1.0
    json.dumps(state)


def test_a_drive_is_not_slower_and_pulses_alike_with_learning_off(place_dir):  # noqa: F811
    runs = []
    for on in (False, True):
        rig = _rig()
        c = PlaceController(place_dir, rig=rig)
        c.set_map_learning(on)
        t0 = rig.clock.now()
        res = c.go_to_pose(3.0, -9.0, start=_true(rig))  # beside a setup view: the ordinary strong match
        c.runner.learning.flush()
        runs.append((round(rig.clock.now() - t0, 1), [m["inliers"] > 0 for m in res["moves"]], res["ok"]))
        assert c.map_learning()["waiting"] == 0
    assert runs[0] == runs[1]


def _results(learning):
    """What became of every arrival, for a failing test's message."""
    log, real = [], learning.observe_reference

    def watched(*a, **k):
        res = real(*a, **k)
        log.append((a[0], res))
        return res

    learning.observe_reference = watched
    return log


def _place(c, rig, name="Tree", pose=(4.0, -10.0)):
    c.runner.create(rig, name, target_from_pose(c.runner.m, *pose, 1.0), dwell_s=1.0)
    return PlaceStore(c.data_dir).get(name.lower())


def test_a_place_saved_anew_forgets_its_learned_pictures(ctl, hours):
    c, rig = ctl
    c.set_map_learning(True)
    place = _place(c, rig)
    stamp = c.runner._stamp(place.created_utc, place.reference)
    e = c.runner.learning._new("place", places_mod.Look(c.runner.m.image(c.runner.m.keyframes[0]), hours.now.isoformat()),
                               (place.pan, place.tilt), 20, reason="weak match", usual=200, place="tree", stamp=stamp)
    (c.data_dir / e.image).write_bytes((c.data_dir / place.reference).read_bytes())
    c.runner.learning._keep_waiting(e)
    assert c.runner.learning._add(e)
    assert len(c.runner.learning.references("tree", stamp)) == 1
    assert c.runner.learning.references("tree", stamp + "x") == [] and c.runner.learning.references(None, stamp) == []


def _dirty(rig, share):
    world = rig.sim_camera.world
    real = world.render
    world.render = lambda *a, **k: dirt(real(*a, **k), share)


@pytest.mark.parametrize("share", [0.12, 0.2, 0.25])
def test_a_dirty_lens_never_sends_a_drive_somewhere_else(place_dir, hours, share):  # noqa: F811
    """Visits, the way home and drives with drops on the lens: what is confirmed is true."""
    rig = _rig()
    c = PlaceController(place_dir, rig=rig)
    _place(c, rig)
    c.go_home()
    _snow(rig)
    _dirty(rig, share)
    c.set_map_learning(True)
    for _ in range(3):
        c.go_to("tree", start=_true(rig))
        c.go_home(start=_true(rig))
        c.runner.learning.flush()
        hours.forward(1)
    told = []
    for goal in ((10.0, -12.0), (16.0, -12.0), (22.0, -12.0), (-4.0, -10.0), (10.0, -12.0), (4.0, -10.0), (20.0, -14.0)):
        r = c.go_to_pose(*goal, start=_true(rig))
        c.runner.learning.flush()
        hours.forward(0.5)
        if r["pose"] is not None:
            told.append((goal, round(geo.angular_distance(r["pose"], _true(rig)), 1)))
    assert all(off <= 3.0 for _, off in told), (told, [(e["id"], e["kind"]) for e in c.map_learning()["learned"]])


def test_drives_located_by_a_learned_view_do_not_change_the_drive_factors(ctl, hours):
    c, rig = ctl
    c.set_map_learning(True)
    _snow(rig, 0.45)  # the setup map knows nothing any more
    learning = c.runner.learning
    for at, pose in enumerate(((14.0, -12.0), (0.0, -10.0))):
        image = rig.sim_camera.world.render(*pose, 1.0)
        e = learning._new("view", places_mod.Look(image, hours.now.isoformat()), pose, 10, reason="weak match", usual=200)
        e.features = f"learned/{e.id}.npz"
        (c.data_dir / e.image).write_bytes(b"x")
        learning.aligner.extract(image).to_npz(c.data_dir / e.features)
        learning._keep_waiting(e)
        assert learning._add(e)
    gears = ("directions", "engaged")  # how the gears stand: true whatever located the end
    before = dict(c.runner.gain.to_dict()) if hasattr(c.runner.gain, "to_dict") else dict(vars(c.runner.gain))
    before = json.dumps({k: str(v) for k, v in before.items() if k not in gears})
    there = c.go_to_pose(14.0, -12.0, start=_true(rig))
    back = c.go_to_pose(0.0, -10.0, start=there["pose"])
    assert learning.flush()  # uses are counted while the pictures are worked through
    assert there["pose"] is not None and back["pose"] is not None and c.map_learning()["learned"][0]["uses"] > 0
    after = dict(c.runner.gain.to_dict()) if hasattr(c.runner.gain, "to_dict") else dict(vars(c.runner.gain))
    assert json.dumps({k: str(v) for k, v in after.items() if k not in gears}) == before


# ----------------------------------------------------------------------- gaps
def _without(data, keep):
    """The setup map without the views ``keep`` refuses: an area it cannot locate."""
    p = data / "map" / "map.json"
    d = json.loads(p.read_text())
    gone = [k["id"] for k in d["keyframes"] if not keep(k)]
    d["keyframes"] = [k for k in d["keyframes"] if keep(k)]
    d["edges"] = [e for e in d["edges"] if e["i"] not in gone and e["j"] not in gone]
    p.write_text(json.dumps(d))


def _note_true_directions(learning, rig, monkeypatch):
    """Where the simulated camera really looked when each learned picture was taken."""
    true, now = {}, []
    submit, new = learning.submit, learning._new

    def noted_submit(job):
        at = _true(rig)

        def run():
            now[:] = [at]
            job()
        submit(run)

    def noted_new(*a, **k):
        entry = new(*a, **k)
        true[entry.id] = now[0]
        return entry

    monkeypatch.setattr(learning, "submit", noted_submit)
    monkeypatch.setattr(learning, "_new", noted_new)
    return true


def test_a_gap_is_marked_filled_and_then_located(place_dir, hours, monkeypatch):  # noqa: F811
    _without(place_dir, lambda k: k["pan"] < 20)
    rig = _rig()
    c = PlaceController(place_dir, rig=rig)
    learning = c.runner.learning
    true = _note_true_directions(learning, rig, monkeypatch)
    with pytest.raises(RuntimeError):
        c.fill_gaps()
    c.set_map_learning(True)
    learning._mark((44.0, -12.0), "gap", hours.now.isoformat())
    learning._mark((44.0, -12.0), "gap", hours.now.isoformat())
    gap = next(a for a in c.map_areas() if a["source"] == "drive")
    assert gap["kind"] == "gap" and gap["tries"] == 2
    # a step far longer than calculated ends a run early: it says so, and the camera is home
    ended_well = lambda r: r["home"]["ok"] and (r["ok"] or r["reason"] == "lost the position")  # noqa: E731
    for _ in range(4):
        first = c.fill_gaps(max_seconds=600)
        hours.forward(1)
        assert ended_well(first) and first["learned"] == [], first
        if first["waiting"]:
            break
    assert first["waiting"] >= 1, first
    later = []
    for _ in range(4):
        later.append(c.fill_gaps(max_seconds=600))
        hours.forward(1)
    assert all(ended_well(r) for r in later), later
    assert any(e["kind"] == e["reason"] == "gap" for e in c.map_learning()["learned"]), later
    for e in c.map_learning()["learned"]:
        assert geo.angular_distance(true[e["id"]], (e["pan"], e["tilt"])) < 1.0, (e["id"], true[e["id"]])
    end = c.go_to_pose(27.0, -11.0, start=_true(rig))
    assert c.map_learning()["learned"] and end["pose"] is not None
    assert geo.angular_distance(end["pose"], _true(rig)) < 1.5
    c.undo_all_learned()
    assert c.map_learning()["learned"] == [] and c.map_learning()["bytes"] == 0


def test_a_view_the_map_knows_on_the_way_to_a_gap_is_a_second_look(place_dir, hours, monkeypatch):  # noqa: F811
    """A picture that waits two steps from the start is out of the start's reach; the view
    between them is not, and the setup map knows it."""
    _without(place_dir, lambda k: k["pan"] < 20)
    rig = _rig(speed_noise=0.0, duration_jitter_s=0.0)
    c = PlaceController(place_dir, rig=rig)
    learning = c.runner.learning
    c.set_map_learning(True)
    on_the_way, real = [], gaps_mod._step

    def step(s, runner, pose, goal):
        on_the_way.append(pose)
        return real(s, runner, pose, goal)

    looks, observe = [], learning.observe
    monkeypatch.setattr(gaps_mod, "_step", step)
    monkeypatch.setattr(learning, "observe", lambda look: looks.append(look) or observe(look))
    for _ in range(6):  # where a run starts and how far its steps go decides whether it passes such a view
        for _ in range(2):  # a run before may have filled it
            learning._mark((44.0, -12.0), "gap", hours.now.isoformat())
        on_the_way.clear()
        looks.clear()
        c.fill_gaps(max_seconds=600)
        learning.flush()
        hours.forward(1)
        known = [p for p in on_the_way if p not in [x.chained for x in looks]]
        if len(known) >= 2:
            break
    assert len(known) >= 2, "the map knows the start and a view on the way"
    assert set(known) <= {x.found for x in looks}, "each of them is handed to the learning"


def test_an_ordinary_drive_measures_an_unknown_view_from_the_last_located_one(place_dir, hours):  # noqa: F811
    """The drive before ended on an ordinary strong match: that picture is the starting point."""
    _without(place_dir, lambda k: k["pan"] < 20)
    rig = _rig()
    c = PlaceController(place_dir, rig=rig)
    c.set_map_learning(True)
    located = c.go_to_pose(3.0, -9.0, start=_true(rig))
    assert located["ok"] and located["moves"][-1]["inliers"] >= 100
    c.runner.learning.flush()
    assert c.map_learning()["waiting"] == 0
    hours.forward(0.05)
    real = c.runner.learning.observe
    looks = []
    c.runner.learning.observe = lambda look: looks.append((look, real(look))) or looks[-1][1]
    with c.runner._fast_session(rig, "test", None) as s:  # the search finds nothing at the end of this one
        from image_guided_ptz.mapping import LocalizationResult

        start = _true(rig)
        s.pulse(duration_ms=1000, note="test", pan=1)
        s.settled_frame()
        there = _true(rig)
        assert 5 < there[0] - start[0] < 30
        c.runner._look(s, LocalizationResult(False), (there[0] + 1.0, there[1]), 6.0)
    c.runner.learning.flush()
    look, result = looks[-1]
    assert look.chained is not None and geo.angular_distance(look.chained, there) < 1.0, result
    assert result["result"] in ("waiting", "known"), result


def test_fill_gaps_is_a_camera_action(ctl):
    c, _ = ctl
    c.set_map_learning(True)
    with c._exclusive("test"), pytest.raises(Busy):
        c.fill_gaps()
    c.map_learning(), c.map_areas(), c.set_map_learning(True)  # these never wait for the camera


# --------------------------------------------------------------- command line
def test_the_command_line_shows_switches_and_takes_back(place_dir, capsys):  # noqa: F811
    d = ["--data-dir", str(place_dir)]
    assert cli.main(["map-learning", *d]) == 0
    assert json.loads(capsys.readouterr().out)["enabled"] is False
    assert cli.main(["map-learning", "on", *d]) == 0
    assert json.loads(capsys.readouterr().out)["enabled"] is True
    assert cli.main(["map-learning", "undo", "v9", *d]) == 1
    assert cli.main(["map-learning", "undo", *d]) == 2
    assert cli.main(["map-learning", "undo", "--all", *d]) == 0


def test_a_gap_too_far_from_the_setup_map_is_left_alone(place_dir, hours):  # noqa: F811
    """More than one measured step without the map would add up errors."""
    _without(place_dir, lambda k: k["pan"] < 20)
    rig = _rig()
    c = PlaceController(place_dir, rig=rig)
    c.set_map_learning(True)
    c.runner.learning._mark((80.0, -12.0), "gap", hours.now.isoformat())
    out = c.fill_gaps(max_seconds=600)
    assert out["ok"] and out["reason"] is None and out["visited"] == 0 and out["waiting"] == 0
    assert any(a["source"] == "drive" and a["kind"] == "gap" for a in c.map_areas()), "it stays marked"


def test_filling_gaps_says_when_the_time_is_up(place_dir, hours):  # noqa: F811
    _without(place_dir, lambda k: k["pan"] < 20)
    rig = _rig()
    c = PlaceController(place_dir, rig=rig)
    c.set_map_learning(True)
    c.runner.learning._mark((44.0, -12.0), "gap", hours.now.isoformat())
    out = c.fill_gaps(max_seconds=0)
    assert out["ok"] is False and out["reason"] == "out of time" and out["home"]["ok"]


def test_a_place_whose_position_came_from_a_learned_view_is_marked(ctl, hours):
    c, rig = ctl
    c.set_map_learning(True)
    plain = _place(c, rig, "Pond", (3.0, -9.0))
    assert plain.learned_view is None and c.map_learning()["places"] == []
    real = places_mod.localize

    def learned(*a, **k):
        loc = real(*a, **k)
        loc.view = "v7"
        return loc

    places_mod.localize = learned
    try:
        place = _place(c, rig, "Tree", (10.0, -12.0))
    finally:
        places_mod.localize = real
    assert place.learned_view == "v7"
    assert c.map_learning()["places"] == [{"slug": "tree", "name": "Tree", "view": "v7", "taken_back": True}]
