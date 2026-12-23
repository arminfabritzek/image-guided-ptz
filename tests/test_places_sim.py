"""Places on the simulator: create (rectangle, map pose, current view), visit, patrol, stop."""

from __future__ import annotations

import json
import math
import shutil
import threading

import pytest

import image_guided_ptz.stages.places as places_mod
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
                                 "reason": "all 3 measuring spots visited had an unsteady image centre"}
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
    assert why and "Zoom table incomplete" in why and "2.2×" in why and "3.8×" in why and "--redo-zoom" in why, why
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
    assert "1.09×" in rep["zoom_note"] and "not zoomed" in rep["zoom_note"]
    rep2 = runner.create(rig, "Nah", target_from_pose(m, kf.pan, kf.tilt, 1.6), dwell_s=0.0)
    assert PlaceStore(place_dir).get("nah").zoom > 1.4 and "zoom_note" not in rep2
    ctl = PlaceController(place_dir, rig=rig)
    try:
        notes = {p["slug"]: p["zoom_note"] for p in ctl.list_places()}
    finally:
        ctl.close()
    assert notes["nah"] is None and notes["fast-weit"] == rep["zoom_note"]


def _demo_controller(tmp_path):
    from image_guided_ptz import demo
    from image_guided_ptz.api import PlaceController

    data = tmp_path / "sim_setup"
    demo.build(data)
    return PlaceController(data, rig=demo.sim_rig())


def test_a_place_at_the_map_edge_is_never_saved_below_the_wide_stop(tmp_path):
    """The README demo once created a place 4 deg inside the outermost keyframe with 3x
    zoom; the final match of the zoomed reference against the wide one returned scale
    0.31 while the camera had reached 2.93x, and the place was saved at 0.31x. That match
    collapsed onto two points; the aligner now rejects such matches (docs/decisions.md),
    so the place is saved at the zoom the camera really has. Never below the wide stop."""
    ctl = _demo_controller(tmp_path)
    try:
        kf = max(ctl.runner.m.keyframes, key=lambda k: k.pan - abs(k.tilt + 8.0))
        rep = ctl.add_place_at_pose("Edge", kf.pan - 4.0, kf.tilt, 3.0, interval_min=None, dwell_s=0.0)
        true_zoom = ctl.rig.sim_camera.true_pose()[2]
        assert rep["place"]["zoom"] >= 1.0
        assert abs(math.log(rep["place"]["zoom"] / true_zoom)) <= 0.10, (rep["place"]["zoom"], true_zoom)
        assert all(p["zoom"] >= 1.0 for p in ctl.list_places())
    finally:
        ctl.close()


def test_the_zoom_check_refuses_a_scale_that_disagrees_with_the_reached_zoom(tmp_path, monkeypatch):
    """The guard of the fix above: the final match of the zoomed reference against the
    wide one says 0.31x (the value of the old bug), the camera reached about 2.9x. The
    creation fails, the camera zooms out and nothing is saved."""
    import dataclasses

    import image_guided_ptz.stages.places as places_mod
    from image_guided_ptz.stages.places import PlaceError
    from image_guided_ptz.vision import align as align_mod

    armed = {"on": False}
    real_align = align_mod.FeatureAligner.align
    real_zoom = places_mod.zoom_closed_loop

    def align(self, reference, current, **kw):
        r = real_align(self, reference, current, **kw)
        # the zoom check is the first match without an anchor after the zoom loop
        if armed["on"] and "reference_anchor" not in kw:
            armed["on"] = False
            # an unrotated match, as a zoom step gives: a rotated one is not read as zoom
            # at all (ZOOM_MAX_ROTATION_DEG), and with OpenCV 5 the real match here may fail
            return dataclasses.replace(r, success=True, scale=0.31, rotation_deg=0.0)
        return r

    def zoom_then_arm(*a, **kw):
        out = real_zoom(*a, **kw)
        armed["on"] = True
        return out

    monkeypatch.setattr(align_mod.FeatureAligner, "align", align)
    monkeypatch.setattr(places_mod, "zoom_closed_loop", zoom_then_arm)
    ctl = _demo_controller(tmp_path)
    try:
        kf = max(ctl.runner.m.keyframes, key=lambda k: k.pan - abs(k.tilt + 8.0))
        with pytest.raises(PlaceError, match="zoom check failed"):
            ctl.add_place_at_pose("Edge", kf.pan - 4.0, kf.tilt, 3.0, interval_min=None, dwell_s=0.0)
        assert not any(p["slug"] == "edge" for p in ctl.list_places())
        assert ctl.rig.sim_camera.true_pose()[2] == pytest.approx(1.0, abs=0.05)  # zoomed out again
    finally:
        ctl.close()


def _zoom_loop_aligner(monkeypatch, fake):
    """Replace the matches made inside the zoom loop by ``fake(result, n)`` (n counts
    the loop's matches from 1); every other match is real."""
    import image_guided_ptz.stages.places as places_mod
    from image_guided_ptz.vision import align as align_mod

    state = {"on": False, "n": 0}
    real_align = align_mod.FeatureAligner.align
    real_zoom = places_mod.zoom_closed_loop

    def align(self, reference, current, **kw):
        r = real_align(self, reference, current, **kw)
        if state["on"]:
            state["n"] += 1
            return fake(r, state["n"])
        return r

    def zoom(*a, **kw):
        state["on"] = True
        try:
            return real_zoom(*a, **kw)
        finally:
            state["on"] = False

    monkeypatch.setattr(align_mod.FeatureAligner, "align", align)
    monkeypatch.setattr(places_mod, "zoom_closed_loop", zoom)


def test_the_zoom_loop_ignores_a_rotated_match(tmp_path, monkeypatch):
    """With OpenCV 5 the first zoom step of a place at the map edge (2.7x) matched the
    wide view at scale 1.43 rotated by 64 deg; the loop took it, zoomed on to the 10x
    stop and saved the place at 2.87x. A zoom step never rotates the image: such a
    match is no measurement, and the place is saved at the zoom the camera has."""
    import dataclasses

    def rotated(r, n):
        if n == 2:  # the first match after the first zoom pulse (n == 1 is the start)
            return dataclasses.replace(r, success=True, scale=1.43, rotation_deg=64.0, pixel_dx=8.0, pixel_dy=88.0)
        return r

    _zoom_loop_aligner(monkeypatch, rotated)
    ctl = _demo_controller(tmp_path)
    try:
        kf = max(ctl.runner.m.keyframes, key=lambda k: k.pan - abs(k.tilt + 8.0))
        rep = ctl.add_place_at_pose("Edge", kf.pan - 4.0, kf.tilt, 3.0, interval_min=None, dwell_s=0.0)
        true_zoom = ctl.rig.sim_camera.true_pose()[2]
        assert rep["zoom"]["steps"][0]["how"] != "wide", rep["zoom"]["steps"]
        assert abs(math.log(rep["place"]["zoom"] / true_zoom)) <= 0.10, (rep["place"]["zoom"], true_zoom)
        assert true_zoom < 4.0
    finally:
        ctl.close()


def test_chain_steps_after_a_guessed_zoom_step_do_not_count_as_measured(tmp_path, monkeypatch):
    """OpenCV 5 on x86: the first zoom step (to about 2.5x) matched neither the wide
    view nor the frame before, so the loop guessed it from the model; three small steps
    then matched the frame before ("chain"). A chain step measures only the change, so
    the zoom still rests on the guess: with the final check finding no match either,
    the place is not saved (it was saved at 3.03x with the camera at 3.61x)."""
    import dataclasses

    import image_guided_ptz.stages.places as places_mod
    from image_guided_ptz.stages.places import PlaceError
    from image_guided_ptz.vision import align as align_mod

    def no_big_scale(r, n):  # matches across the big first step fail, small steps match
        return dataclasses.replace(r, success=False, scale=None) if (r.scale or 1.0) > 1.5 else r

    _zoom_loop_aligner(monkeypatch, no_big_scale)
    real_align = align_mod.FeatureAligner.align
    real_zoom = places_mod.zoom_closed_loop
    seen = {"steps": None, "after": False}

    def zoom(*a, **kw):
        out = real_zoom(*a, **kw)
        seen["steps"], seen["after"] = out["steps"], True
        return out

    def align(self, reference, current, **kw):
        r = real_align(self, reference, current, **kw)
        if seen["after"] and "reference_anchor" not in kw:  # the final zoom check
            seen["after"] = False
            return dataclasses.replace(r, success=False, scale=None)
        return r

    monkeypatch.setattr(places_mod, "zoom_closed_loop", zoom)
    monkeypatch.setattr(align_mod.FeatureAligner, "align", align)
    ctl = _demo_controller(tmp_path)
    try:
        kf = max(ctl.runner.m.keyframes, key=lambda k: k.pan - abs(k.tilt + 8.0))
        with pytest.raises(PlaceError, match="could not be measured"):
            ctl.add_place_at_pose("Edge", kf.pan - 4.0, kf.tilt, 3.0, interval_min=None, dwell_s=0.0)
        hows = [st["how"] for st in seen["steps"]]
        assert hows[0] == "model" and "chain" in hows and "wide" not in hows, hows
        assert not any(p["slug"] == "edge" for p in ctl.list_places())
    finally:
        ctl.close()


def test_a_place_is_not_saved_at_a_zoom_that_was_never_measured(tmp_path, monkeypatch):
    """No match inside the zoom loop and none in the final check: the zoom is open loop
    only (15-35 % off on a real camera). The creation fails, the camera zooms out and
    nothing is saved."""
    import dataclasses

    from image_guided_ptz.stages.places import PlaceError

    _zoom_loop_aligner(monkeypatch, lambda r, n: r if n == 1 else dataclasses.replace(r, success=False, scale=None))
    import image_guided_ptz.stages.places as places_mod
    from image_guided_ptz.vision import align as align_mod

    real_align = align_mod.FeatureAligner.align
    after_loop = {"on": False}
    real_zoom = places_mod.zoom_closed_loop

    def zoom(*a, **kw):
        out = real_zoom(*a, **kw)
        after_loop["on"] = True
        return out

    def align(self, reference, current, **kw):
        r = real_align(self, reference, current, **kw)
        if after_loop["on"] and "reference_anchor" not in kw:  # the final zoom check
            after_loop["on"] = False
            return dataclasses.replace(r, success=False, scale=None)
        return r

    monkeypatch.setattr(places_mod, "zoom_closed_loop", zoom)
    monkeypatch.setattr(align_mod.FeatureAligner, "align", align)
    ctl = _demo_controller(tmp_path)
    try:
        kf = max(ctl.runner.m.keyframes, key=lambda k: k.pan - abs(k.tilt + 8.0))
        with pytest.raises(PlaceError, match="could not be measured"):
            ctl.add_place_at_pose("Edge", kf.pan - 4.0, kf.tilt, 3.0, interval_min=None, dwell_s=0.0)
        assert not any(p["slug"] == "edge" for p in ctl.list_places())
        assert ctl.rig.sim_camera.true_pose()[2] == pytest.approx(1.0, abs=0.05)  # zoomed out again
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


def test_a_visit_logs_the_inliers_of_every_localization(place_dir, monkeypatch):
    """For choosing localize's inlier minimum (15 or 25, docs/roadmap.md): every visit
    logs each localization with its inliers, also the best below the minimum, and checks
    one at the place's known pose after the wide alignment (error in degrees)."""
    from image_guided_ptz.session import Session

    logged = []
    orig = Session.log

    def spy(self, event, **data):
        if event == "localize":
            logged.append(data)
        return orig(self, event, **data)

    monkeypatch.setattr(Session, "log", spy)
    runner = PlaceRunner(place_dir)
    kf = runner.m.keyframes[-1]
    runner.create(_rig(), "Weite", target_from_pose(runner.m, kf.pan, kf.tilt, 1.0), dwell_s=0.0)
    logged.clear()
    res = runner.visit(_rig(), PlaceStore(place_dir).get("weite"))
    assert res["hit"], res
    where = [d["where"] for d in logged]
    assert where[0] == "start" and "aligned" in where, where
    for d in logged:
        assert d["max_inliers"] >= d["inliers"] and (not d["success"] or d["inliers"] >= 15), d
    chk = next(d for d in logged if d["where"] == "aligned")
    assert {k: v for k, v in chk.items() if k != "where"} == res["loc_check"] and chk["success"] and chk["error_deg"] < 1.0, chk


def test_going_home_without_a_usable_home_file_is_a_normal_error(place_dir):
    """An application that embeds the package must be able to catch this: it used to be
    SystemExit, which ends a worker thread silently and passes ``except Exception``."""
    from image_guided_ptz.api import PlaceController
    from image_guided_ptz.stages.restore import HomeViewError

    rig = _rig()
    ctl = PlaceController(place_dir, rig=rig)
    home = place_dir / "home.json"
    good = json.loads(home.read_text())
    before = rig.sim_camera.true_pose()

    home.write_text(json.dumps({**good, "default": "terrace"}))
    with pytest.raises(HomeViewError, match="no view 'terrace'"):
        ctl.go_home()
    home.unlink()
    with pytest.raises(HomeViewError, match="no home definition"):
        ctl.go_home()
    assert issubclass(HomeViewError, Exception)
    assert rig.sim_camera.true_pose() == before  # nothing moved
    assert not ctl.busy  # the camera is free again

    home.write_text(json.dumps(good))
    assert ctl.go_home()["ok"]


def test_the_command_line_keeps_its_message_and_exit_code_without_a_home(place_dir, capsys):
    from image_guided_ptz.cli import main

    (place_dir / "home.json").unlink()
    assert main(["--sim", "places", "--data-dir", str(place_dir), "home"]) == 1
    err = capsys.readouterr().err
    assert err.strip() == f"no home definition in {place_dir / 'home.json'}"


def test_current_pose_returns_the_documented_fields(place_dir):
    from image_guided_ptz.api import PlaceController

    ctl = PlaceController(place_dir, rig=_rig())
    assert ctl.current_pose() == {"last_known": None}
    assert ctl.go_home()["ok"]
    pose = ctl.current_pose(measure=True)
    assert set(pose) == {"last_known", "measured"}
    assert set(pose["last_known"]) == {"pan", "tilt", "zoom", "utc", "source"}
    measured = {"success", "pan", "tilt", "zoom", "inliers", "utc", "trusted"}
    assert measured <= set(pose["measured"])
    doc = PlaceController.current_pose.__doc__
    for name in {"last_known", "measured"} | set(pose["last_known"]) | measured:
        assert f"``{name}``" in doc, name


def test_a_visit_that_ends_at_a_wrong_zoom_tries_once_more(place_dir, monkeypatch):
    """The first zoom step can match nothing: its zoom is then a guess, and the visit ended at
    6.5x for a place at 4.8x, well centred and missed (demo, motor end stops, macOS)."""
    runner = PlaceRunner(place_dir)
    kf = min(runner.m.keyframes, key=lambda k: abs(k.pan) + abs(k.tilt + 8.0))
    runner.create(_rig(), "Gate", target_from_pose(runner.m, kf.pan, kf.tilt, 3.0))
    real = places_mod.zoom_closed_loop
    labels = []

    def first_one_guesses(s, model, ref, target, **kw):
        labels.append(kw["label"])
        if len(labels) > 1:
            return real(s, model, ref, target, **kw)
        return {**real(s, model, ref, 1.3 * target, **kw), "reached": target, "ln_error": 0.0}

    monkeypatch.setattr(places_mod, "zoom_closed_loop", first_one_guesses)
    rig = _rig()
    res = runner.visit(rig, PlaceStore(place_dir).get("gate"))
    assert res["hit"], res
    assert labels == ["visit", "visit-again"]


@pytest.mark.parametrize("exact_zoom_timing", [True, False])
def test_a_saved_place_is_where_it_was_asked_for(tmp_path, monkeypatch, exact_zoom_timing):
    """After a big zoom the match against the wide view can be wrong; centring then drove up to
    12 deg away, lost the match, and the place was saved there as a success. With and without
    the simulator's own start delay and coast in the zoom model."""
    from image_guided_ptz import demo
    from image_guided_ptz.drivers.simulated import real_like_params
    from image_guided_ptz.stages.places import PlaceError

    params = real_like_params(seed=1, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    monkeypatch.setattr(demo, "sim_params", lambda: params)
    demo.build(tmp_path / "data")
    runner = PlaceRunner(tmp_path / "data")
    if exact_zoom_timing:
        runner.model.zoom.dead_time_s = params.start_delay_s - params.coast_s
        runner.model.zoom.overhead_s = params.rtt_s
    rig = demo.sim_rig()
    saved = 0
    for i, (pan, tilt) in enumerate([(20, -12), (-20, -12), (10, -15), (30, -10), (-30, -15), (0, -10)]):
        for zoom in (3.0, 5.7):
            try:
                rep = runner.create(rig, f"p{i} {zoom}", target_from_pose(runner.m, pan, tilt, zoom))
            except PlaceError:
                continue
            saved += 1
            p, t, _ = rig.sim_camera.true_pose()
            assert math.hypot(p - pan, t - tilt) < 2.0, (pan, tilt, zoom, (p, t), rep["recentre"])
    assert saved >= 8  # the rule must not refuse the good ones


@pytest.mark.parametrize("pulses", [0, 2])
def test_losing_the_spot_while_centring_refuses_the_place_only_if_the_camera_moved(place_dir, monkeypatch, pulses):
    from image_guided_ptz.stages.places import PlaceError

    runner = PlaceRunner(place_dir)
    real = places_mod.visual_align

    def lost_at_the_end(s, *a, **kw):
        if kw.get("label") != "create:recentre":
            return real(s, *a, **kw)
        for _ in range(pulses):
            s.pulse(pan=1, duration_ms=600)
        return {"status": "lost", "pulses": pulses, "iterations": pulses, "history": []}

    monkeypatch.setattr(places_mod, "visual_align", lost_at_the_end)
    target = target_from_pose(runner.m, 0.0, -10.0, 3.0)
    if pulses:
        with pytest.raises(PlaceError, match="not saved. Try again"):
            runner.create(_rig(), "Gate", target)
        assert PlaceStore(place_dir).load() == []
    else:  # nothing moved: the spot is still where the wide view was centred on it
        assert runner.create(_rig(), "Gate", target)["place"]["zoom"] > 2.0


@pytest.mark.parametrize("zoom, shows_it", [(1.0, True), (3.0, True), (5.0, False)])
def test_a_spot_beyond_the_end_stop_is_only_saved_if_the_picture_shows_it(tmp_path, monkeypatch, zoom, shows_it):
    """The wide view shows more than the camera can centre on. 4 deg above the upper tilt stop
    a spot is still in a 3x picture but not in one at 5x; that place was saved as a success."""
    from image_guided_ptz import demo
    from image_guided_ptz.drivers.simulated import real_like_params
    from image_guided_ptz.stages.places import PlaceError

    params = real_like_params(seed=1, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    monkeypatch.setattr(demo, "sim_params", lambda: params)
    demo.build(tmp_path / "data")
    runner = PlaceRunner(tmp_path / "data")
    rig = demo.sim_rig()
    before = len(runner.store.load())
    target = target_from_pose(runner.m, -10.0, 4.0, zoom)
    if shows_it:
        runner.create(rig, "High", target)
        _, tilt, true_zoom = rig.sim_camera.true_pose()
        half_height = params.hfov_wide_deg / 2 * params.height / params.width / true_zoom
        assert abs(4.0 - tilt) < half_height  # the saved picture shows the spot
    else:
        with pytest.raises(PlaceError, match="cannot turn far enough"):
            runner.create(rig, "High", target)
    assert len(runner.store.load()) == before + shows_it
