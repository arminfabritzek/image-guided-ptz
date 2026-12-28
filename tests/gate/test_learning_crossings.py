"""Map learning together with a place's own focus, following and the fast way home."""

from __future__ import annotations

import json
import math
import threading

import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz.api import PlaceController
from image_guided_ptz.places import PlaceStore
from image_guided_ptz.stages import places as places_mod

import test_focus
from test_follow import SimTargetSlot
from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture
from test_map_learning_drives import _around, _beside_waiting, _drive_until, _snow, _true, _without, hours  # noqa: F401
from test_places_sim import _rig, place_dir  # noqa: F401

RECT = test_focus.RECT


def _record(learning, rig):
    """(autofocus on, lens position) whenever a picture is handed to the learning."""
    seen = []
    submit, located = learning.submit, learning.located

    def note():
        cam = rig.sim_camera
        seen.append((cam.autofocus, cam.lens_now()))

    def noted_submit(job):
        note()
        submit(job)

    def noted_located(*a, **k):
        note()
        return located(*a, **k)

    learning.submit, learning.located = noted_submit, noted_located
    return seen


def _teach(learning, rig, pose, utc, *, zoom=1.0):
    """A learned map view of what the camera would see at ``pose``."""
    image = rig.sim_camera.world.render(*pose, zoom)
    e = learning._new("view", places_mod.Look(image, utc), pose, 10, reason="weak match", usual=200)
    e.features = f"learned/{e.id}.npz"
    (learning.data_dir / e.image).write_bytes(b"x")
    learning.aligner.extract(image).to_npz(learning.data_dir / e.features)
    learning._keep_waiting(e)
    assert learning._add(e)
    return e.id


def _factors(runner):
    gears = ("directions", "engaged")  # how the gears stand: true whatever located the end
    return json.dumps({k: str(v) for k, v in vars(runner.gain).items() if k not in gears})


def test_the_zoom_check_of_a_visit_measures_against_the_original_not_the_learned_picture():
    from types import SimpleNamespace as NS

    from image_guided_ptz.stages.places import PlaceRunner
    from image_guided_ptz.vision.align import FeatureAligner

    world = _rig().sim_camera.world
    learned = world.render(5.0, -12.0, 3.0)  # the place's own picture has 2.5x

    def off(zoom, **kw):
        s = NS(aligner=FeatureAligner(), settled_or_new=lambda: NS(image=world.render(5.0, -12.0, zoom)))
        return PlaceRunner._zoom_is_off(s, learned, **kw)

    ln = math.log(3.0 / 2.5)
    assert not off(2.5, ln_scale=ln) and off(3.0, ln_scale=ln)
    assert off(2.5) and not off(3.0), "what it would say without"


def test_nothing_is_learned_while_the_autofocus_is_owed(sim_map, tmp_path, hours):  # noqa: F811
    ctl, rig = test_focus._controller(sim_map, tmp_path)
    ctl.find_focus("nest", RECT)
    ctl.set_map_learning(True)
    learning = ctl.runner.learning
    seen = _record(learning, rig)
    test_focus._asks(rig, *[ConnectionError("no answer")] * 50)
    ctl.go_home()
    ctl.go_to_pose(10.0, -12.0, start=_true(rig))
    ctl.go_home(start=_true(rig))
    assert ctl.focus_held_or_owed and learning.active
    assert seen == [] and ctl.map_learning()["waiting"] == 0 and learning._recent == type(learning._recent)()
    learning._mark((44.0, -12.0), "gap", hours.now.isoformat())
    filled = ctl.fill_gaps()
    assert filled["ok"] is False and filled["reason"] == "autofocus not confirmed" and filled["visited"] == 0
    assert seen == []
    del rig.driver.set_autofocus  # the camera answers again
    ctl.go_to_pose(10.0, -12.0, start=_true(rig))
    assert not ctl.focus_held_or_owed and seen
    ctl.close()


def test_a_second_look_after_a_cancelled_fast_way_home(place_dir, hours):  # noqa: F811
    """The first look waits, the way home is stopped halfway, the next drive confirms it."""
    rig = _snow(_rig())
    ctl = PlaceController(place_dir, rig=rig)
    ctl.set_map_learning(True)
    goal = (14.0, -14.0)
    goal, _ = _drive_until(ctl, rig, hours, _around(goal), lambda st: st["waiting"] >= 1)
    cancel, real, n0 = threading.Event(), rig.driver.pulse, len(rig.sim_camera.pulse_log)

    def pulse(*a, **k):
        cancel.set()  # the stop comes during the first pulse
        return real(*a, **k)

    rig.driver.pulse = pulse
    with pytest.raises(KeyboardInterrupt):
        ctl.runner.go_home(rig, cancel_event=cancel, start=_true(rig))
    rig.driver.pulse = real
    assert len(rig.sim_camera.pulse_log) > n0 and ctl.runner.last_pose is None
    hours.forward(2)
    at = ctl.current_pose(measure=True)["measured"]
    assert at["success"]
    beside = _beside_waiting(ctl)
    ctl.go_to_pose(*beside[0], start=(at["pan"], at["tilt"]))
    assert ctl.runner.learning.flush()
    if not ctl.map_learning()["learned"]:
        _drive_until(ctl, rig, hours, beside[1:], lambda st: st["learned"])
    end = ctl.go_to_pose(*goal, start=_true(rig))
    assert end["pose"] is not None and geo.angular_distance(end["pose"], _true(rig)) < 1.0
    assert ctl.go_home(start=end["pose"])["ok"]


def test_undo_of_a_view_that_a_place_with_a_focus_used(sim_map, tmp_path, hours):  # noqa: F811
    ctl, rig = test_focus._controller(sim_map, tmp_path)
    ctl.set_map_learning(True)
    ctl.find_focus("nest", RECT)
    place = ctl.store.get("nest")
    view = _teach(ctl.runner.learning, rig, (place.pan, place.tilt), hours.now.isoformat())
    places = ctl.store.load()
    places[0].learned_view = view
    ctl.store.save(places)
    # both fields survive each other's changes and the way through the file
    kept = PlaceStore(ctl.data_dir).get("nest")
    assert kept.learned_view == view and kept.focus["rect"] == list(RECT)
    ctl.clear_focus("nest")
    assert ctl.store.get("nest").learned_view == view
    ctl.go_home()
    ctl.find_focus("nest", RECT)
    assert ctl.store.get("nest").learned_view == view
    assert ctl.map_learning()["places"] == [{"slug": "nest", "name": "nest", "view": view, "taken_back": False}]
    before = ctl.store.get("nest").focus
    assert [e["id"] for e in ctl.undo_learned(view)] == [view]
    assert ctl.map_learning()["places"][0]["taken_back"] is True
    assert ctl.focus_held_or_owed, "taking a view back does not touch the lens"
    ctl.go_home()
    visit = ctl.go_to("nest")
    assert visit["hit"] and visit["focus"]["set"] and ctl.store.get("nest").focus == before
    ctl.close()


@pytest.fixture
def known_by_learning(place_dir, hours):  # noqa: F811
    """East of 20 degrees only a learned view knows the direction."""
    _without(place_dir, lambda k: k["pan"] < 20)
    rig = _rig(start_pan=30.0, start_tilt=-12.0)
    ctl = PlaceController(place_dir, rig=rig)
    ctl.set_map_learning(True)
    ids = [_teach(ctl.runner.learning, rig, (30.0, -12.0), hours.now.isoformat())]
    return ctl, rig, ids


def test_the_way_home_begins_at_a_learned_view(known_by_learning):
    ctl, rig, _ = known_by_learning
    home, before = ctl.runner.home_view().wide_pose, _factors(ctl.runner)
    starts, real = [], ctl.runner._start_by_map
    ctl.runner._start_by_map = lambda start: starts.append(real(start)) or starts[-1]
    rig.driver.pulse(zoom=1, duration_ms=1200)
    rig.clock.sleep(3.0)
    out = ctl.runner.go_home_from(rig, rig.sim_camera.true_pose())
    assert out["ok"], out  # nearly always the fast way; the careful one if its last look is not confirmed
    assert geo.angular_distance(_true(rig), home) < 1.0
    assert ctl.runner.learning.flush() and ctl.map_learning()["learned"][0]["uses"] >= 0
    # the drive from there says nothing about the camera: the view may be taken back
    assert not any(starts) and _factors(ctl.runner) == before


def test_following_on_a_map_with_learned_views(known_by_learning):
    """Following starts and ends where only a learned view knows the direction."""
    ctl, rig, ids = known_by_learning
    home = ctl.runner.home_view().wide_pose
    end = rig.clock.now() + 25.0
    ctl._target = SimTargetSlot(rig, lambda t: (33.0, -12.0), 3.0, visible=lambda t: t < end)
    ctl._target.put = lambda obs: None  # it looks for itself
    ends = []
    ctl.add_listener(ends.append, events=("target_given_up", "target_lost"))
    box = ctl._target.box()
    assert ctl.follow(box, (rig.sim_camera.params.height, rig.sim_camera.params.width, 3), 0.18)["accepted"]
    ctl._follow_thread.join(180)
    assert [e["event"] for e in ends] == ["target_given_up", "target_lost"], ends
    assert ends[-1]["home"]["ok"] and geo.angular_distance(_true(rig), home) < 1.0
    ctl.runner.learning.flush()
    assert all(geo.angular_distance((e["pan"], e["tilt"]), (30.0, -12.0)) < 25 for e in ctl.map_learning()["learned"])
    assert ids[0] in {e["id"] for e in ctl.map_learning()["learned"]}, "not taken for a contradiction"
    ctl.close()
