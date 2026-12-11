"""Places on the simulator: create (rectangle, map pose, current view), visit, patrol, stop."""

from __future__ import annotations

import json
import math
import shutil
import threading

import pytest

from image_guided_ptz.mapping import KeyframeMap
from image_guided_ptz.places import PlaceStore, load_patrol_state, load_or_render_overview, rect_on_overview, target_from_pose
from image_guided_ptz.stages.places import Patrol, PatrolConfig, PlaceRunner, summarize_visits
from image_guided_ptz.vision.align import FeatureAligner

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_mapping import _sim_rig


def _rig(**kw):
    base = dict(seed=5, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    base.update(kw)
    return _sim_rig(**base)


def make_place_dir(sim_map, root):  # noqa: F811
    """A setup-like data dir: map, calibration, home.json (home = keyframe nearest the start)."""
    import cv2

    map_dir, model = sim_map
    data = root / "setup"
    shutil.copytree(map_dir, data / "map")
    model.save(data / "calibration.yaml")
    m = KeyframeMap.load(data / "map")
    kf = min(m.keyframes, key=lambda k: abs(k.pan) + abs(k.tilt + 8.0))
    (data / "views").mkdir()
    cv2.imwrite(str(data / "views" / "home.jpg"), m.image(kf))
    (data / "home.json").write_text(json.dumps({"views": {"home": {
        "reference": "views/home.jpg", "wide_pose": [kf.pan, kf.tilt], "start_zoom": 1.0, "map_dir": "map"}},
        "default": "home"}))
    return data


@pytest.fixture
def place_dir(sim_map, tmp_path):  # noqa: F811
    return make_place_dir(sim_map, tmp_path)


def _at(rig, pan, tilt, tol=1.0):
    p, t, _ = rig.sim_camera.true_pose()
    return abs(p - pan) <= tol and abs(t - tilt) <= tol


def test_rectangle_place_lands_on_the_drawn_spot_and_is_revisited(place_dir):
    runner = PlaceRunner(place_dir)
    m = runner.m
    _, index, g = load_or_render_overview(place_dir, m, px_per_deg=6.0)
    kf = m.keyframes[1]
    # a spot a quarter image right of keyframe 1's centre, drawn half an image wide -> zoom ~2
    px = m.pose_of_pixel(kf, 0.75 * m.width, 0.5 * m.height)
    x, y = g.pixel(*px)
    wpx = m.hfov() / 2 * g.px_per_deg / math.cos(math.radians(px[1]))
    hpx = m.vfov() / 2 * g.px_per_deg
    target = rect_on_overview((x - wpx / 2, y - hpx / 2, x + wpx / 2, y + hpx / 2), g, index, m, runner.zoom_max)
    assert 1.8 < target.zoom < 2.2
    rig = _rig()
    rep = runner.create(rig, "Brunnen", target, dwell_s=1.0, interval_s=60.0)
    place = PlaceStore(place_dir).get("brunnen")
    # never tighter than asked (3 %), at most 12 % wider
    assert target.zoom * math.exp(-0.13) <= place.zoom <= target.zoom * math.exp(0.035), rep.get("zoom")
    # the drawn spot (anchor in its source keyframe) is in the centre of the reference
    import cv2

    ref = cv2.imread(str(place_dir / place.reference))
    r = FeatureAligner().align(m.image(m.keyframes[target.ref_keyframe]), ref, reference_anchor=target.anchor)
    assert r.success and math.hypot(r.pixel_dx, r.pixel_dy) <= 0.03 * m.width, (r.pixel_dx, r.pixel_dy)
    # go away (home), then visit
    runner.go_home(rig)
    res = runner.visit(rig, place)
    assert res["hit"], res
    assert res["final"]["residual_fov"] <= 0.03 and (place_dir / res["frame"]).exists()
    assert res["_frame_image"] is not None
    line = json.loads((place_dir / "visits" / "visits.jsonl").read_text().splitlines()[-1])
    assert line["slug"] == "brunnen" and "_frame_image" not in line


def test_wide_place_and_current_view_place(place_dir):
    runner = PlaceRunner(place_dir)
    m = runner.m
    rig = _rig(start_pan=14.0, start_tilt=-14.0, start_zoom=2.5)
    rep = runner.create_here(rig, "Mast", interval_s=None)
    p = PlaceStore(place_dir).get("mast")
    assert p.zoom == pytest.approx(2.5, rel=0.12), rep
    assert p.interval_s is None
    assert _at(rig, 14.0, -14.0, tol=0.5)  # back at the view it saved
    kf = m.keyframes[-1]
    rep = runner.create(rig, "Weite", target_from_pose(m, kf.pan, kf.tilt, 1.0), dwell_s=0.0)
    wide = PlaceStore(place_dir).get("weite")
    assert wide.zoom == 1.0 and not wide.zoomed
    res = runner.visit(rig, p)
    assert res["hit"] and res["zoomed"], res
    res = runner.visit(rig, wide)
    assert res["hit"] and not res["zoomed"], res
    pose = runner.current_pose(rig)
    assert pose["last_known"]["source"] == "visit weite" and pose["measured"]["trusted"]


def test_patrol_resumes_goes_home_and_stops_on_interrupt(place_dir):
    runner = PlaceRunner(place_dir)
    m = runner.m
    rig = _rig()
    for name, kf in (("links", m.keyframes[0]), ("rechts", m.keyframes[-1])):
        runner.create(rig, name, target_from_pose(m, kf.pan, kf.tilt, 1.6), dwell_s=2.0, interval_s=150.0)
    events = []
    patrol = Patrol(runner, rig, PatrolConfig(max_seconds=520.0), on_visit=events.append)
    run = patrol.run()
    st = load_patrol_state(place_dir)
    assert run["reason"] == "time budget", run["reason"]
    assert len(run["visits"]) >= 3 and all(v["hit"] for v in run["visits"]), run["visits"]
    assert run["homes"] and all(h["ok"] for h in run["homes"]), run["homes"]  # home when nothing was due
    assert run["position"] == "home"
    assert {e["slug"] for e in events} == {"links", "rechts"} and events[0]["frame_image"] is not None
    assert sum(c["visits"] for c in st["counts"].values()) == len(run["visits"])
    # resumable: a second run right away finds nothing due and waits at home
    run2 = Patrol(runner, rig, PatrolConfig(stop_when_idle=True)).run()
    assert run2["visits"] == [] and run2["reason"] == "nothing due"
    # immediate stop (another thread / Ctrl-C) in the middle of a visit: the visit
    # zooms out, the patrol drives home, the schedule is kept
    cancel = threading.Event()
    st = load_patrol_state(place_dir)
    st["last_attempt"] = {}
    from image_guided_ptz.places import save_patrol_state

    save_patrol_state(place_dir, st)

    def on_status(s):
        if s.get("state") == "visiting":
            cancel.set()
    run3 = Patrol(runner, rig, PatrolConfig(max_visits=2), cancel_event=cancel, on_status=on_status).run()
    assert run3["reason"] == "interrupted" and run3["position"] == "home", run3
    hv = runner.home_view()
    assert run3["homes"] and run3["homes"][-1]["ok"], (run3["homes"], rig.sim_camera.true_pose(), hv)
    assert rig.sim_camera.true_pose()[2] == pytest.approx(1.0, abs=0.05)
    assert load_patrol_state(place_dir)["runs"][-1]["reason"] == "interrupted"
    s = summarize_visits(place_dir)
    assert s["zoomed"]["visits"] >= 3 and s["wide"]["visits"] == 0


def test_visit_with_a_swinging_object_in_the_zoomed_view(place_dir):
    """A place on the home view: a hanging object fills about a third of the
    zoomed width and swings in the wind; the rest of the view stays still."""
    runner = PlaceRunner(place_dir)
    m = runner.m
    kf = m.keyframes[1]
    rig = _rig()
    runner.create(rig, "Tor", target_from_pose(m, kf.pan, kf.tilt, 2.3), dwell_s=0.0)
    place = PlaceStore(place_dir).get("tor")
    # sim world longitude = map pan (the map origin is the sim start pan 0)
    swinging_object = (kf.pan + 3.0, kf.tilt, 5.5, 1.2, 2.5)  # ~40 % of the zoomed width
    rig2 = _rig(swinging_object=swinging_object)
    res = runner.visit(rig2, place)
    assert res["hit"], res
    # the swinging object really covers a large part of the zoomed frame (not a test of an empty view)
    import numpy as np

    pan, tilt, zoom = rig2.sim_camera.true_pose()
    with_obj = rig2.sim_camera.world.render(pan, tilt, zoom, noise=False)
    without = rig.sim_camera.world.render(pan, tilt, zoom, noise=False)
    covered = float((np.abs(with_obj.astype(int) - without.astype(int)).sum(axis=2) > 0).mean())
    assert 0.15 < covered < 0.6, covered


def test_an_incomplete_zoom_table_blocks_zoomed_places_only(place_dir):
    """Setup with "zoom table incomplete": measured up to 2.2x, 3.8x missing.
    A place at 2.5x must not be driven with a table never measured there; the camera does
    not move, the patrol leaves it out, wide places run as before."""
    from image_guided_ptz.motion_model import MotionModel

    cal = place_dir / "calibration.yaml"
    model = MotionModel.load(cal)
    model.notes["zoom_table"] = {"complete": False, "valid_up_to": 2.2, "missing": [3.8],
                                 "reason": "alle 3 angefahrenen Messpunkte hatten eine unruhige Bildmitte"}
    model.save(cal)
    runner = PlaceRunner(place_dir)
    m = runner.m
    rig = _rig(start_pan=14.0, start_tilt=-14.0, start_zoom=2.5)
    runner.create_here(rig, "Mast", interval_s=60.0)
    zoomed = PlaceStore(place_dir).get("mast")
    kf = m.keyframes[-1]
    runner.create(rig, "Weite", target_from_pose(m, kf.pan, kf.tilt, 1.0), dwell_s=0.0, interval_s=60.0)
    wide = PlaceStore(place_dir).get("weite")
    assert zoomed.zoomed and not wide.zoomed
    why = runner.zoom_blocked(zoomed)
    assert why and "Zoomtabelle unvollständig" in why and "2,2×" in why and "3,8×" in why and "--redo-zoom" in why, why
    assert runner.zoom_blocked(wide) is None
    before = rig.sim_camera.true_pose()
    res = runner.visit(rig, zoomed)
    assert res["blocked"] and not res["hit"] and res["error"] == why
    assert rig.sim_camera.true_pose() == before  # no motion at all
    patrol = Patrol(runner, rig, PatrolConfig(max_visits=1, dwell_override_s=0.0, stop_when_idle=True))
    run = patrol.run()
    assert [v["slug"] for v in run["visits"]] == ["weite"], run["visits"]
    assert run["visits"][0]["hit"], run["visits"][0]
    assert set(run["blocked"]) == {"mast"}
    # a place at a zoom inside the measured range is not blocked
    assert model.zoom_blocked_reason(1.93) is None and model.zoom_blocked_reason(2.25) is None
    assert model.zoom_blocked_reason(3.0)
    assert MotionModel.load(cal).zoom_table_status()["complete"] is False
    model.notes.pop("zoom_table")
    assert model.zoom_blocked_reason(6.0) is None  # hand values / older setups: complete


def test_a_small_zoom_inside_the_creation_tolerance_is_reported(place_dir):
    """A rectangle that asks for ~1.09x lands at 1.00x: the creation tolerance lets the
    reference be up to 12 % wider than asked, so the camera does not zoom at all. The
    behaviour stays; the report, the place list and the CLI/web text now say so."""
    from image_guided_ptz.api import PlaceController

    runner = PlaceRunner(place_dir)
    m = runner.m
    kf = m.keyframes[1]
    rig = _rig()
    rep = runner.create(rig, "Fast weit", target_from_pose(m, kf.pan, kf.tilt, 1.09), dwell_s=0.0)
    place = PlaceStore(place_dir).get("fast-weit")
    assert place.zoom < 1.05 and rep["zoom"]["pulses"] == 0, rep["zoom"]
    assert "1.09×" in rep["zoom_note"] and "nicht gezoomt" in rep["zoom_note"]
    rep2 = runner.create(rig, "Nah", target_from_pose(m, kf.pan, kf.tilt, 1.6), dwell_s=0.0)
    assert PlaceStore(place_dir).get("nah").zoom > 1.4 and "zoom_note" not in rep2
    ctl = PlaceController(place_dir, rig=rig)
    try:
        notes = {p["slug"]: p["zoom_note"] for p in ctl.list_places()}
    finally:
        ctl.close()
    assert notes["nah"] is None and notes["fast-weit"] == rep["zoom_note"]


def test_a_place_at_the_map_edge_is_never_saved_below_the_wide_stop(tmp_path):
    """The README demo once created a place 4 deg inside the outermost keyframe with 3x
    zoom; the final match of the zoomed reference against the wide one returned scale
    0.31 while the camera had reached 2.93x, and the place was saved at 0.31x. The scale
    must agree with the reached zoom, else the creation fails and nothing is saved."""
    import importlib.util
    from pathlib import Path

    from image_guided_ptz.api import PlaceController
    from image_guided_ptz.stages.places import PlaceError

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("sim_places_demo", root / "examples" / "sim_places_demo.py")
    demo = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(demo)
    data = tmp_path / "sim_setup"
    demo.build(data)
    ctl = PlaceController(data, rig=demo.sim_rig())
    try:
        kf = max(ctl.runner.m.keyframes, key=lambda k: k.pan - abs(k.tilt + 8.0))
        with pytest.raises(PlaceError, match="zoom check failed"):
            ctl.add_place_at_pose("Edge", kf.pan - 4.0, kf.tilt, 3.0, interval_min=None, dwell_s=0.0)
        assert all(p["zoom"] >= 1.0 for p in ctl.list_places())
        assert not any(p["slug"] == "edge" for p in ctl.list_places())
    finally:
        ctl.close()


def test_going_home_accepts_a_residual_below_one_smallest_step(place_dir, monkeypatch):
    """The places' own 'go home' used a fixed 8 px like the setup did (see the
    return-tolerance fix): a camera whose smallest tilt step is ~18 px could never
    count as home when it ended 12 px away."""
    import image_guided_ptz.stages.restore as restore_mod

    fake = {"final_check": {"success": True, "dx": 2.0, "dy": 12.0, "scale": 1.0, "quality": 0.9},
            "align": {"quantum_px": {"pan": 15.0, "tilt": 18.0}}}
    monkeypatch.setattr(restore_mod, "restore_from_home_file", lambda *a, **k: dict(fake))
    runner = PlaceRunner(place_dir)
    res = runner.go_home(_rig())
    assert res["ok"], res
    assert res["tolerance_px"]["tilt"] > 12.0
    fake["final_check"] = {"success": True, "dx": 2.0, "dy": 30.0, "scale": 1.0, "quality": 0.9}
    assert not runner.go_home(_rig())["ok"]  # the 25 px cap still holds
