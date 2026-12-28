"""What must hold whatever happens: a Stop is sent, files stay whole, a patrol ends when it gets
dark, a saved picture may have another size."""

from __future__ import annotations

import signal

import cv2
import numpy as np
import pytest

from image_guided_ptz import places as store_mod
from image_guided_ptz.control import AlignConfig, visual_align
from image_guided_ptz.follow import FollowConfig, Follower, FollowState
from image_guided_ptz.mapping import Keyframe, KeyframeMap
from image_guided_ptz.places import PlaceStore, PlaceTarget, render_overview, target_from_pose
from image_guided_ptz.session import Session
from image_guided_ptz.stages.places import Patrol, PatrolConfig, PlaceRunner, load_patrol_state

from test_follow import SimTarget, _setup
from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_places_pure import _place
from test_places_sim import _rig, is_home, place_dir  # noqa: F401


def _stops(rig, monkeypatch):
    """After how many pulses each Stop of its own was sent (not the one inside a pulse)."""
    sent, real = [], rig.driver.stop
    monkeypatch.setattr(rig.driver, "stop", lambda: (sent.append(len(rig.sim_camera.pulse_log)), real())[1])
    return sent


# ------------------------------------------------------------------ Stop
def test_following_sends_a_stop_when_the_target_is_lost(tmp_path, monkeypatch):
    rig, model = _setup()
    target = SimTarget(rig, lambda t: (10.0, -8.0), 2.5, visible=lambda t: t < 12.0)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path, install_signals=False,
                 return_home=False) as s:
        state = FollowState(zoom=1.0, tilt=rig.sim_camera.true_pose()[1], zoom_max=4.0)
        stops = _stops(rig, monkeypatch)
        res = Follower(s, model, target, FollowConfig(zoom_dead_zone_ln=9.0), state=state).run()
        assert res["reason"] == "target lost" and s.pulses
        # by the follower itself, before the session ends (which stops once more)
        assert stops and stops[-1] == len(rig.sim_camera.pulse_log)


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_stops_the_camera_at_once(tmp_path, monkeypatch, number):
    rig = _rig()
    before = signal.getsignal(number)
    stops = _stops(rig, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path, return_home=False) as s:
            s.pulse(pan=1, duration_ms=200)
            assert not stops
            try:
                signal.raise_signal(number)
            except KeyboardInterrupt:
                assert stops == [1], "the handler itself sends the Stop, before anything else runs"
                raise
    assert signal.getsignal(number) is before


def test_an_error_inside_a_session_ends_with_a_stop(tmp_path, monkeypatch):
    rig = _rig()
    stops = _stops(rig, monkeypatch)
    with pytest.raises(RuntimeError, match="anything"):
        with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path, install_signals=False,
                     return_home=False) as s:
            s.pulse(pan=1, duration_ms=200)
            raise RuntimeError("anything")
    assert stops == [1]


# ------------------------------------------------------------------ night falls during a patrol
def _patrol_when_light_goes(place_dir, share, monkeypatch):  # noqa: F811
    """A patrol of two wide places; after the first visit every picture is darker by ``share``."""
    runner = PlaceRunner(place_dir)
    rig = _rig()
    for name, kf in (("left", runner.m.keyframes[0]), ("right", runner.m.keyframes[-1])):
        runner.create(rig, name, target_from_pose(runner.m, kf.pan, kf.tilt, 1.0), dwell_s=1.0, interval_s=600.0)
    real, dark = rig.frames.read, []

    def read():
        frame = real()
        if dark:
            frame.image = (frame.image * share).astype(np.uint8)
        return frame

    monkeypatch.setattr(rig.frames, "read", read)
    pulses = []

    def after_visit(_event):
        dark.append(1)
        pulses.append(len(rig.sim_camera.pulse_log))

    run = Patrol(runner, rig, PatrolConfig(max_seconds=300.0), on_visit=after_visit).run()
    return run, runner, rig, len(rig.sim_camera.pulse_log) - pulses[0]


def test_a_patrol_goes_home_at_dusk(place_dir, monkeypatch):  # noqa: F811
    """Grey level about 40: below 45 the patrol ends, above 25 the camera can still be driven."""
    run, runner, rig, pulses = _patrol_when_light_goes(place_dir, 0.3, monkeypatch)
    assert run["reason"].startswith("too dark") and len(run["visits"]) == 1, run["reason"]
    assert run["position"] == "home" and pulses > 0
    assert is_home(run["homes"][-1], rig, runner)


def test_a_patrol_in_the_dark_ends_without_driving_blind(place_dir, monkeypatch):  # noqa: F811
    """Grey level about 7: nothing can be seen, so nothing is driven and nobody says "home"."""
    run, _, _, pulses = _patrol_when_light_goes(place_dir, 0.05, monkeypatch)
    assert run["reason"].startswith("too dark") and len(run["visits"]) == 1, run["reason"]
    assert run["position"] == "unknown" and pulses == 0
    assert "not home" in run["reason"] and not run["homes"][-1]["ok"]
    assert load_patrol_state(place_dir)["runs"][-1]["id"] == run["id"], "the run is on record"


# ------------------------------------------------------------------ files
def test_places_survive_a_write_that_breaks_off(tmp_path, monkeypatch):
    store = PlaceStore(tmp_path)
    store.upsert(_place("a"))
    before = store.path.read_bytes()

    def breaks_off(*_a):
        raise OSError("disk full")

    with monkeypatch.context() as mp:
        mp.setattr(store_mod.os, "replace", breaks_off)
        with pytest.raises(OSError, match="disk full"):
            store.upsert(_place("b"))
    assert store.path.read_bytes() == before
    assert sorted(p.name for p in store.path.parent.iterdir()) == [store.path.name], "no half file is left"
    assert [p.slug for p in store.load()] == ["a"]


def test_the_overview_shows_the_picture_the_right_way_round(tmp_path):
    """One view with one bright corner, no camera: right stays right and up stays up."""
    m = KeyframeMap(tmp_path, 360.0, 400, 224)  # focal length 360 px: 58 deg wide, 34 deg high
    img = np.full((224, 400, 3), 60, np.uint8)
    img[:56, 300:] = (10, 20, 250)  # top right
    m.keyframes.append(Keyframe(0, 0.0, 0.0, 1.0, "", "", "", 60.0, _image=img))
    seen, index, g = render_overview(m, px_per_deg=10.0)
    # the middle of the corner, by hand: 150 px right and 84 px up of the centre
    # = 22.62 deg of pan, and atan(84 / hypot(360, 150)) = 12.15 deg of tilt
    for (pan, tilt), colour in {(22.62, 12.15): (10, 20, 250), (-22.62, 12.15): (60, 60, 60),
                                (22.62, -12.15): (60, 60, 60), (-22.62, -12.15): (60, 60, 60)}.items():
        x, y = g.pixel(pan, tilt)
        assert tuple(int(v) for v in seen[int(y), int(x)]) == colour, (pan, tilt)
        assert index[int(y), int(x)] == 0


# ------------------------------------------------------------------ pictures of another size
def _larger(img, times):
    return cv2.resize(img, None, fx=times, fy=times, interpolation=cv2.INTER_NEAREST)


def test_a_place_can_be_drawn_on_a_picture_of_another_size(place_dir):  # noqa: F811
    """Drawn on a picture as wide as the map, and on the same one at twice the width."""
    runner = PlaceRunner(place_dir)
    hv = runner.home_view()
    where = []
    for size, times in (("same", 1), ("twice", 2)):
        cv2.imwrite(str(place_dir / f"{size}.png"), _larger(cv2.imread(str(hv.reference)), times))
        rig = _rig(speed_noise=0.0, duration_jitter_s=0.0)
        target = PlaceTarget(pan=hv.wide_pose[0], tilt=hv.wide_pose[1], zoom=1.0, ref_kind="image",
                             ref_image=f"{size}.png")
        runner.create(rig, size, target)
        where.append(rig.sim_camera.true_pose()[:2])
    assert where[0] == pytest.approx(where[1], abs=0.2)


@pytest.mark.parametrize("times", [
    1.5, pytest.param(3, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "fault in control.visual_align: the scale between the two picture sizes is read as a zoom; from a reference "
        "of twice the width on it is below MIN_PLAUSIBLE_ZOOM, and every match counts as lost"))),
])
def test_the_camera_aligns_to_a_home_picture_of_another_size(place_dir, tmp_path, times):  # noqa: F811
    runner = PlaceRunner(place_dir)
    hv = runner.home_view()
    ref = _larger(cv2.imread(str(hv.reference)), times)
    rig = _rig(start_pan=5.0)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 return_home=False) as s:
        res = visual_align(s, ref, runner.model, focal_px=runner.m.focal_wide_px, tilt_deg=hv.wide_pose[1],
                           cfg=AlignConfig(deadband_px=6.0, max_iterations=16, match_zoom=False))
    assert res["status"] in ("aligned", "quantized"), res["status"]
    assert is_home({"ok": True, "tolerance_px": {"pan": 8.0, "tilt": 8.0}}, rig, runner)


def test_a_rectangle_on_a_larger_picture_means_the_same_spot(place_dir):  # noqa: F811
    """A saved view at twice the width of the map: found in the map all the same."""
    from image_guided_ptz.api import PlaceController

    c = PlaceController(place_dir, rig=_rig(speed_noise=0.0, duration_jitter_s=0.0))
    view = cv2.imread(str(c.runner.home_view().reference))
    where = []
    for name, times in (("same", 1), ("twice", 2)):
        cv2.imwrite(str(place_dir / f"{name}.png"), _larger(view, times))
        c.add_place_from_image(name, place_dir / f"{name}.png", (0.4, 0.3, 0.8, 0.7), zoom=1.0)
        where.append((c.get_place(name)["pan"], c.get_place(name)["tilt"]))
    assert where[0] == pytest.approx(where[1], abs=0.2)
