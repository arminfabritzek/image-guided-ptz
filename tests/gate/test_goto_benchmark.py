from __future__ import annotations

import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz.mapping import KeyframeMap
from image_guided_ptz.stages.benchmark import run_benchmark
from image_guided_ptz.stages.mapping import run_mapping

from test_mapping import _sim_rig
from test_session_bringup import _true_model, assert_home


@pytest.fixture(scope="module")
def sim_map(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("map")
    # module-scoped: the function-scoped isolation in conftest is not active yet
    import image_guided_ptz.session as session_mod
    import image_guided_ptz.stages.common as common_mod

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(session_mod, "SESSIONS_DIR", tmp / "sessions")
        mp.setattr(common_mod, "REPORTS_DIR", tmp / "reports")
        return _build_sim_map(tmp)


def _build_sim_map(tmp):
    rig = _sim_rig(seed=5, start_zoom=2.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    model = _true_model(rig.sim_camera.params)
    model.tilt_offset_deg = rig.sim_camera.params.start_tilt
    run_mapping(rig, model=model, out=tmp / "rep", map_dir=tmp / "map", pan_half_span_deg=40, tilt_span_deg=20)
    return tmp / "map", model


def test_benchmark_goto_trials(sim_map, tmp_path):
    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    rig = _sim_rig(seed=5, start_zoom=2.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    start = rig.sim_camera.true_pose()
    report = run_benchmark(rig, trials=4, zoom_trials=2, zoom_level=2.5, m=m, model=model, out=tmp_path / "bench", seed=1)
    s = report["summary"]
    assert s["wide"]["trials"] == 4 and s["zoom"]["trials"] == 2
    assert s["wide"]["success_rate"] >= 0.75, report["trials"]
    assert s["wide"]["final_error_fov"]["median"] < 0.02
    # the picture and the map agree where the camera ended: both measure the same rest, which may
    # be up to 0.02 of the width (1.3 deg), so a limit on the rest itself says nothing about the map
    for t in report["trials"]:
        if t["mode"] == "wide" and t["ok"]:
            assert abs(t["final_map_error_deg"] - t["final_error_deg"]) < 0.5, t
    assert s["zoom"]["final_error_fov"]["n"] >= 1  # coarse sim panorama: zoomed matches can fail
    fc = report["return_home"]["final_check"]
    assert_home(report["return_home"], rig, start)
    assert abs(fc["scale"] - 1) < 0.15  # simulated zoom coast limits zoom matching to ~one step
    assert (tmp_path / "bench" / "summary.json").exists()
    # compact alignment histories are kept for failure analysis
    hist = [h for t in report["trials"] for h in t.get("visual_history", [])]
    assert hist and all("dx" in h and "dy" in h for h in hist)
    assert all("history" not in k or isinstance(v, list) for t in report["trials"] for k, v in t.items())


def test_map_return_home_recovers_after_abort_mid_move(sim_map, tmp_path):
    """On a real camera, an abort in the middle of a trial left no pose estimate and the
    return home failed. The map-based return relocalizes globally instead."""
    import math

    from image_guided_ptz.control import move_by, zoom_to_stop
    from image_guided_ptz.mapping import localize
    from image_guided_ptz.session import SafetyAbort, Session
    from image_guided_ptz.stages.goto import map_return_home

    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    rig = _sim_rig(seed=5, start_zoom=2.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    start = rig.sim_camera.true_pose()
    ctx: dict = {}
    with pytest.raises(SafetyAbort):
        with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                     home_fn=lambda s: map_return_home(s, m, model, ctx.get("start_pose"))) as s:
            wide = zoom_to_stop(s, -1)
            s.start_zoom_estimate = math.exp(-wide["total_ln_scale"])
            loc = localize(m, s.aligner, s.settled_or_new().image)
            assert loc.success
            ctx["start_pose"] = (loc.pan, loc.tilt)
            move_by(s, model, 18.0, -9.0, label="trial")
            assert s.pose_estimate is None  # nothing told the session where it is
            raise SafetyAbort("simulated abort in the middle of a trial")
    home = s.home_result
    assert home["map_prestep"]["localization"]["success"]
    assert home["map_prestep"]["goto"]["visual"]["ok"]
    assert_home(home, rig, start)


def test_restore_from_home_file_after_ending_elsewhere(sim_map, tmp_path):
    """The real-camera path: home.json -> idle watch -> wide stop -> global
    relocalization (guard back on) -> visual goto -> zoom -> final alignment."""
    import json
    import math

    import cv2

    from image_guided_ptz.control import _zoom_by, move_by, zoom_to_stop
    from image_guided_ptz.mapping import localize
    from image_guided_ptz.session import Session
    from image_guided_ptz.stages.restore import restore_from_home_file

    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    rig = _sim_rig(seed=5, start_zoom=2.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    with Session(rig.driver, rig.frames, name="away", clock=rig.clock, out_dir=tmp_path / "s1", install_signals=False,
                 return_home=False) as s:
        home = s.start_frame.image
        wide = zoom_to_stop(s, -1)
        home_zoom = math.exp(-wide["total_ln_scale"])
        loc = localize(m, s.aligner, s.settled_or_new().image)
        assert loc.success
        move_by(s, model, -22.0, -12.0, label="away")  # a session that ended elsewhere, zoomed in
        _zoom_by(s, model, math.log(1.6))
    rig.clock.sleep(3.0)  # the next session starts later (real case: hours), not mid-coast
    cv2.imwrite(str(tmp_path / "home.jpg"), home)
    (tmp_path / "home.json").write_text(json.dumps(
        {"reference": "home.jpg", "wide_pose": [loc.pan, loc.tilt], "start_zoom": home_zoom}))
    rep = restore_from_home_file(rig, tmp_path / "home.json", m, model, sim=True, out=tmp_path / "rep", idle_watch_s=6.0)
    assert rep["summary"]["error"] is None, rep["summary"]["error"]
    assert rep["summary"]["idle_watch"]["moved"] is False and rep["summary"]["idle_watch"]["frames_compared"] >= 2
    assert rep["guard_reenabled"] and rep["summary"]["localization"]["success"]
    fc = rep["final_check"]
    assert fc["success"] and abs(fc["dx"]) <= 8 and abs(fc["dy"]) <= 8, rep["summary"]
    assert abs(fc["scale"] - 1) < 0.15
    assert list((tmp_path / "rep").glob("restore_*.json"))


def test_goto_into_a_low_texture_view_ends_with_a_clear_failure(sim_map, tmp_path):
    """A real-camera goto ended with ``ZeroDivisionError: float division by zero`` at a
    keyframe that looked at an area of almost no texture. Here the fine alignment sees
    such a view (plain, one small object): its match collapses onto one spot (scale 0).
    The goto must end with a clear failure, without an exception and without driving
    the camera on that match."""
    import numpy as np

    from image_guided_ptz.control import zoom_to_stop
    from image_guided_ptz.session import Session
    from image_guided_ptz.stages.goto import goto_pose
    from image_guided_ptz.vision.align import FeatureAligner

    class PlainTargetView(FeatureAligner):
        """Once ``plain_view`` is set, the fine alignment sees a plain view with one
        small object (a 24 px piece of the reference); the map localization (``align_features``) still sees the simulated view."""

        plain_view = False

        def align(self, reference, current, **kw):
            if not self.plain_view:
                return super().align(reference, current, **kw)
            plain = np.full_like(current, 128)
            plain[150:174, 250:274] = reference[176:200, 152:176]
            return super().align(reference, plain, **kw)

    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    rig = _sim_rig(seed=5, start_zoom=2.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    kf = m.keyframes[3]  # one row down and to the side of the start view
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 aligner=PlainTargetView()) as s:
        zoom_to_stop(s, -1)
        s.aligner.plain_view = True
        res = goto_pose(s, m, model, (kf.pan, kf.tilt), current=(0.0, -8.0))
        visual_pulses = [e for e in s.events if e["event"] == "pulse_intent" and "visual" in e.get("note", "")]
    assert res["ok"] is False
    assert res["visual"]["status"] == "lost", res["visual"]
    assert not visual_pulses, visual_pulses


def test_visual_align_does_not_steer_on_a_match_wider_than_the_wide_stop(sim_map, tmp_path):
    """A degenerate match can also come back with a small, non-zero scale (0.001-0.25 in
    the simulator for plain views). The visual alignment then believed the camera far
    wider than its wide stop and sent maximal pulses (2 s each, seen on a real camera
    before the division by zero). Such a match counts as lost; no pulse is sent."""
    import dataclasses

    from image_guided_ptz.control import AlignConfig, visual_align, zoom_to_stop
    from image_guided_ptz.session import Session
    from image_guided_ptz.vision.align import FeatureAligner

    class TinyScale(FeatureAligner):
        def align(self, reference, current, **kw):
            r = super().align(reference, current, **kw)
            return dataclasses.replace(r, scale=0.2) if r.success else r

    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    rig = _sim_rig(seed=5, start_zoom=2.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 aligner=TinyScale()) as s:
        zoom_to_stop(s, -1)
        pulses_before = len(s.pulses)
        res = visual_align(s, m.image(m.keyframes[1]), model, focal_px=m.focal_wide_px, anchor=(0.6, 0.6),
                           cfg=AlignConfig(match_zoom=False))
        assert len(s.pulses) == pulses_before
    assert res["status"] == "lost" and "degenerate" in res["last_reason"], res
