"""`image-guided-ptz setup`: the whole chain on the simulator, resumable in chunks,
home rule, capability planning, goto legs after long moves."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from image_guided_ptz.drivers.base import Capabilities
from image_guided_ptz.mapping import KeyframeMap
from image_guided_ptz.stages import setup as st
from image_guided_ptz.stages.setup import SetupConfig, run_setup

from test_mapping import _sim_rig

# the simulated camera starts at the upper tilt stop, like the SV3C at its home view
SIM = dict(seed=3, start_zoom=1.0, tilt_limits=(-45.0, 0.0), pan_limits=(-80.0, 80.0), start_tilt=0.0)


# real camera: zoomed in at the home view, a near object swinging in the wind filled
# the frame; nothing settled, the return home aborted and the retry could not start
SWINGING_OBJECT = (0.0, -1.0, 3.0, 0.6, 1.7)  # (lon, lat, radius, swing amplitude deg, period s): in the home direction


def _cfg(tmp_path, **kw):
    return SetupConfig(data_dir=tmp_path / "data", report_dir=tmp_path / "rep", sim=True, **kw)


def test_setup_runs_the_whole_chain_and_passes(tmp_path, monkeypatch):
    import image_guided_ptz.stages.goto as goto_mod

    targets: list[tuple[float, float]] = []
    real_goto = goto_mod.goto_pose

    def recording_goto(s, m, mdl, pose, *a, **kw):
        targets.append(tuple(pose))
        return real_goto(s, m, mdl, pose, *a, **kw)

    monkeypatch.setattr(goto_mod, "goto_pose", recording_goto)  # stage_zoom imports it late
    # as on the SV3C in a real run: a zoom spot in the top row, at the upper
    # tilt stop - first in line, ahead of the spots this small world offers
    real_spots = st.zoom_spots

    def spots_with_a_top_row_one(m, **kw):
        out = real_spots(m, **kw)
        if out:
            top_kf = max(m.keyframes, key=lambda k: k.tilt)
            out.insert(0, {**out[0], "pan": out[0]["pan"], "tilt": top_kf.tilt, "id": -1})
        return out

    monkeypatch.setattr(st, "zoom_spots", spots_with_a_top_row_one)
    rig = _sim_rig(**SIM)
    res = run_setup(rig, _cfg(tmp_path))
    assert res["status"] == "done", res
    assert res["verdict"]["result"] == "PASS", res["verdict"]
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    assert [state["stages"][n]["status"] for n in st.STAGES] == ["done"] * len(st.STAGES)
    assert len(state["invocations"]) == 1 and state["invocations"][0]["commit"]
    # home: on the mechanical top row, at the upper tilt stop, recorded with its image
    home = json.loads((tmp_path / "data" / "home.json").read_text())["views"]["home"]
    assert home["at_upper_tilt_stop"] and (tmp_path / "data" / "views" / "home.jpg").exists()
    assert home["wide_pose"][1] > -3.0
    sel = json.loads((tmp_path / "rep" / "home_selection.json").read_text())
    assert sel["rule"] == "start direction" and sel["start_pose_source"] == "localized bring-up start frame", sel
    assert abs(home["wide_pose"][0] - sel["start_pose"][0]) < 3.0  # home is where the camera looked
    views = json.loads((tmp_path / "data" / "home.json").read_text())["views"]
    # anchors: >= 1 image width from home and from the end stops; the small sim world may have none
    assert len([k for k in views if k.startswith("anchor_")]) == len(sel["anchors"])
    assert all((tmp_path / "data" / v["reference"]).exists() for v in views.values())
    # the camera rests at the home view at the end
    m = KeyframeMap.load(tmp_path / "data" / "map")
    pp = rig.sim_camera.params  # camera back at the upper tilt stop (its reachable top under the end-stop model)
    top = pp.tilt_limits[1] - (pp.backlash_tilt_deg / 2 if pp.end_stop_model == "motor" else 0.0)
    assert rig.sim_camera.true_pose()[1] == pytest.approx(top, abs=0.6)
    sc = state["stages"]["selfcheck"]["summary"]
    assert sc["goto_n"] >= 4 and sc["relocalization"]["ok"]
    assert len(m.keyframes) >= 20
    # the zoom speed is measured a margin below the highest known tilt (seen in a check run):
    # the goto uses the measurement pose, not the spot's own tilt
    zm = json.loads((tmp_path / "rep" / "zoom.json").read_text())
    tried = zm["spots"]
    assert tried[0]["id"] == -1, tried
    assert tried[0]["measure_pose"][1] == pytest.approx(tried[0]["tilt_top"] - st.ZOOM_TILT_STOP_MARGIN_DEG)
    assert tried[0]["measure_pose"][1] < tried[0]["tilt"] - 1.0  # the margin lowered it
    assert all(tuple(t["measure_pose"]) in targets for t in tried), (tried, targets)
    assert any(t.get("measured") for t in tried), tried
    md = (tmp_path / "rep" / "setup_report.md").read_text()
    assert "Result: PASS" in md and "Home view" in md
    # reports hold JSON and markdown only: images stay in the data directory
    assert not list((tmp_path / "rep").rglob("*.jpg"))


def test_the_setup_names_its_code_without_git(monkeypatch):
    """A checkout in a container without git: the setup state had no code version at all."""
    def no_git(*a, **kw):
        raise FileNotFoundError("git")

    monkeypatch.setattr(st.subprocess, "run", no_git)
    assert st._git_commit()["commit"] == f"v{st.__version__}"


def test_setup_resumes_after_ctrl_c_and_in_time_chunks(tmp_path):
    rig = _sim_rig(**SIM)
    real_pulse = rig.driver.pulse
    n = {"pulses": 0}

    def interrupting_pulse(*a, **kw):
        n["pulses"] += 1
        if n["pulses"] == 40:  # inside the calibration (bring-up needs ~8 pulses)
            raise KeyboardInterrupt
        return real_pulse(*a, **kw)

    rig.driver.pulse = interrupting_pulse
    with pytest.raises(KeyboardInterrupt):
        run_setup(rig, _cfg(tmp_path))
    rig.driver.pulse = real_pulse
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    assert state["stages"]["bringup"]["status"] == "done"
    assert state["stages"]["calibrate"]["status"] == "running"  # killed mid-stage

    results = []
    for _ in range(20):  # same command again, each time with a budget of 400 simulated seconds
        res = run_setup(rig, _cfg(tmp_path, max_seconds=400))
        results.append(res)
        if res["status"] != "paused":
            break
    assert results[-1]["status"] == "done", results[-1]
    assert results[-1]["verdict"]["result"] == "PASS", results[-1]["verdict"]
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    assert len(state["invocations"]) >= 4  # interrupted + at least three budgeted runs
    assert state["stages"]["calibrate"]["attempts"] == 2
    assert state["stages"]["map"]["status"] == "done"
    assert len(state["stages"]["map"]["chunks"]) >= 2  # the map stage itself was split
    assert any(i.get("status") == "paused" for i in state["invocations"])
    md = (tmp_path / "rep" / "setup_report.md").read_text()
    assert "in parts" in md


def test_setup_refuses_the_shared_data_directory(tmp_path):
    from image_guided_ptz.config import DATA_DIR

    with pytest.raises(SystemExit):
        st.check_data_dir(DATA_DIR)
    with pytest.raises(SystemExit):
        st.check_data_dir(DATA_DIR / "map_full")
    (tmp_path / "foreign").mkdir()
    (tmp_path / "foreign" / "x.txt").write_text("x")
    with pytest.raises(SystemExit):
        st.check_data_dir(tmp_path / "foreign")
    st.check_data_dir(tmp_path / "new")  # fresh: fine


def test_plan_without_feedback_is_the_vision_plan():
    none = Capabilities(variable_speed=False, position_feedback=False, absolute_move=False, zoom=True)
    vc = st.verified_capabilities(none, {"speed_ratio_fast_over_slow": 1.0})
    plan = st.plan_stages(vc)
    assert [e["name"] for e in plan] == st.STAGES
    assert all(set(e) == {"name", "variant"} for e in plan)
    assert {e["variant"] for e in plan} == {"vision", "pulse_model"}


def test_declared_but_unverified_capabilities_are_not_trusted():
    # the SV3C declares AbsoluteMove and takes a speed value; neither works
    lying = Capabilities(variable_speed=True, position_feedback=True, absolute_move=True, zoom=True)
    vc = st.verified_capabilities(lying, {"speed_ratio_fast_over_slow": 1.02}, {"changes_with_motion": False})
    assert not vc["variable_speed"] and not vc["position_feedback"] and not vc["absolute_move"]
    assert st.plan_stages(vc) == st.plan_stages(st.verified_capabilities(
        Capabilities(variable_speed=False, position_feedback=False, absolute_move=False, zoom=True), {}))


def test_verified_feedback_switches_to_the_feedback_variants():
    good = Capabilities(variable_speed=True, position_feedback=True, absolute_move=True, zoom=True)
    vc = st.verified_capabilities(good, {"speed_ratio_fast_over_slow": 2.4}, {"changes_with_motion": True})
    plan = {e["name"]: e for e in st.plan_stages(vc)}
    assert plan["calibrate"]["variant"] == "optics_only"
    assert plan["range"]["variant"] == "position_readout"
    assert plan["selfcheck"]["moves"] == "absolute" and plan["map"]["fine_speed"] == "slow"


def test_nonrot_is_zero_for_a_rotation_and_grows_with_parallax():
    f, w, h = 600.0, 800, 448
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    ki = np.linalg.inv(k)
    a = np.radians(10)
    r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    assert st._nonrot(k @ r @ ki, k, ki) < 1e-9
    # plane at depth d seen after a sideways translation t: H = K (R + t n^T / d) K^-1
    near = k @ (r + np.outer([0.3, 0, 0], [0, 0, 1])) @ ki
    far = k @ (r + np.outer([0.01, 0, 0], [0, 0, 1])) @ ki
    assert st._nonrot(near, k, ki) > 0.2 > st._nonrot(far, k, ki)


def test_goto_drives_extra_legs_when_dead_reckoning_falls_short(tmp_path):
    """On a real camera, a 124 deg move ended 25 deg short in a distorted part of the map.
    Here the camera pans 30 % slower than the model believes. Its stops are 30 deg beyond the
    map: the first view, 60 deg from the start, is placed by dead reckoning, so the whole map
    lies up to 5 deg beside the camera's own angles, and with a stop at 60 the target at 55
    was at times out of reach (rightly "end stop", which was not what the test is about). Its pulses do not scatter:
    whether ten corrections are enough on top of 30 % is a rate (campaign)."""
    from image_guided_ptz.control import zoom_to_stop
    from image_guided_ptz.session import Session
    from image_guided_ptz.stages.goto import goto_pose
    from image_guided_ptz.stages.mapping import run_mapping

    from test_session_bringup import STEADY, _true_model

    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, pan_limits=(-90.0, 90.0))
    model = _true_model(rig.sim_camera.params)
    model.tilt_offset_deg = -8.0
    run_mapping(rig, model=model, out=tmp_path / "rep", map_dir=tmp_path / "map", pan_half_span_deg=60, tilt_span_deg=0)
    m = KeyframeMap.load(tmp_path / "map")
    slow = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, start_pan=-55.0,
                    pan_limits=(-90.0, 90.0), pan_speed_dps=6.5 * 0.7, **STEADY)
    with Session(slow.driver, slow.frames, name="t", clock=slow.clock, out_dir=tmp_path / "s", install_signals=False,
                 return_home=False) as s:
        zoom_to_stop(s, -1)
        res = goto_pose(s, m, model, (55.0, -8.0))
    assert len(res["legs"]) >= 2, res["legs"]
    assert res["legs"][0]["long_move"]
    assert res["ok"], {k: res.get(k) for k in ("final_error_fov", "visual", "legs")}


def test_a_failed_stage_gives_a_fail_verdict_with_the_reason(tmp_path, monkeypatch):
    def broken(self):
        raise RuntimeError("simulated self-check crash")

    monkeypatch.setattr(st.SetupRunner, "stage_selfcheck", broken)
    res = run_setup(_sim_rig(**SIM), _cfg(tmp_path))
    assert res["status"] == "failed"
    assert res["verdict"]["result"] == "FAIL"
    assert any("selfcheck" in r and "simulated self-check crash" in r for r in res["verdict"]["reasons"])
    assert "Result: FAIL" in (tmp_path / "rep" / "setup_report.md").read_text()


def _assert_passed(res, state, rig, tmp_path):
    """The setup passed. By chance every fine level and the four further tries can land on zooms that add
    nothing (seed 26), in a world without a second spot. Only for that reason the table may be
    incomplete: said as it is, with what helps, and that has to help."""
    if res["verdict"]["result"] == "ZOOM_INCOMPLETE":
        progress = state["stages"]["zoom"]["progress"]
        assert all(t["error"].startswith("fine levels bunched") for t in progress["tried"]), progress["tried"]
        assert sum("fill zoom landed" in (lv.get("error") or "") for lv in progress["levels"]) == 4, progress["levels"]
        (warning,) = res["verdict"]["warnings"]
        assert not res["verdict"]["reasons"] and "--redo-zoom" in warning, res["verdict"]
        res = run_setup(rig, _cfg(tmp_path, redo_zoom=True))
    assert res["verdict"]["result"] == "PASS", res["verdict"]


def test_camera_with_feedback_and_speed_falls_back_and_still_passes(tmp_path):
    rig = _sim_rig(**SIM, position_feedback=True, variable_speed=True)
    res = run_setup(rig, _cfg(tmp_path))
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    caps = state["capabilities"]
    assert caps["variable_speed"] and caps["position_feedback"], caps
    assert any("not built" in n for n in state["notes"])
    _assert_passed(res, state, rig, tmp_path)
    assert "## Notes" in (tmp_path / "rep" / "setup_report.md").read_text()


def _fake_map(monkeypatch, metrics):
    from types import SimpleNamespace

    kfs = [SimpleNamespace(id=i, pan=p, tilt=0.0) for i, p in enumerate((-90.0, -30.0, 0.0, 30.0, 70.0))]
    monkeypatch.setattr(st, "keyframe_metrics", lambda _m: {
        k: {"edges": e, "inliers_median": i, "nonrot_median": n} for k, (e, i, n) in metrics.items()})
    return SimpleNamespace(keyframes=kfs, hfov=lambda: 36.0)


def test_home_is_the_start_direction_and_never_computed(monkeypatch):
    # keyframe 0 is the visually best view (a distant, richly textured view), keyframe 1 the start view
    m = _fake_map(monkeypatch, {0: (3, 900, 0.03), 1: (3, 200, 0.07), 2: (3, 800, 0.115), 3: (3, 150, 0.06),
                                4: (3, 1000, 0.11)})
    sel = st.select_home(m, start_pose=(-28.0, -5.0))
    assert sel["rule"] == "start direction" and sel["usable"] and sel["pose"][0] == -28.0
    wall = st.select_home(m, start_pose=(2.0, 0.0))  # start view: a near wall in front of the lens
    assert not wall["usable"] and wall["pose"][0] == 2.0  # rejected, but no other view is picked
    assert any("near objects" in x for x in wall["check"]["problems"])
    # the visual score picks relocalization anchors instead, one image width apart
    anchors = st.select_anchors(m, avoid=[(-28.0, 0.0)])
    assert [a["id"] for a in anchors] == [0, 3]  # not the home view (1), not the near walls (2, 4)


def test_the_start_view_is_judged_per_full_overlap_against_its_own_map(monkeypatch):
    # raw inliers depend on how much the neighbours overlap; the check reads them per
    # full overlap and compares with the map's own median (the real camera gives ~5x
    # the simulator's counts, so no fixed number fits both)
    m = _fake_map(monkeypatch, {})
    metrics = {0: (3, 300, 0.03, 600.0), 1: (3, 40, 0.05, 140.0), 2: (3, 60, 0.05, 80.0), 3: (3, 40, 0.05, None),
               4: (3, 300, 0.05, 600.0)}
    monkeypatch.setattr(st, "keyframe_metrics", lambda _m: {
        k: {"edges": e, "inliers_median": i, "nonrot_median": n, "density_median": d}
        for k, (e, i, n, d) in metrics.items()})
    monkeypatch.setattr(st, "map_density", lambda _m: 170.0)
    few_raw = st.check_home_view(m, (-30.0, 0.0))  # 40 raw inliers, but little overlap: 140 per overlap
    assert few_raw["problems"] == [] and few_raw["density_median"] == 140.0
    half_flat = st.check_home_view(m, (0.0, 0.0))  # 80 per overlap against 170: below 0.6
    assert any("per full overlap" in x for x in half_flat["problems"]), half_flat
    no_overlap = st.check_home_view(m, (30.0, 0.0))  # no neighbour overlaps enough: the raw count decides
    assert any("40 median inliers" in x for x in no_overlap["problems"]), no_overlap


def test_weak_matches_from_far_neighbours_do_not_spoil_the_start_view(monkeypatch):
    """Real camera: 953, 613 and 531 per full overlap to the views beside it. Three distant
    views below matched as well, weakly and past a near railing, and the view was refused."""
    from types import SimpleNamespace

    #        pan, tilt, inliers per full overlap, non-rotational error against the start view
    others = [(-12.0, 0.0, 953, 0.137), (14.0, 0.0, 613, 0.034), (4.0, -6.0, 531, 0.043),
              (19.0, -5.0, 251, 0.077), (18.0, -14.0, 241, 0.109), (3.0, -15.5, 286, 0.131), (-9.0, -15.0, 276, 0.171)]
    kfs = [SimpleNamespace(id=0, pan=0.0, tilt=0.0)] + [
        SimpleNamespace(id=i, pan=p, tilt=t) for i, (p, t, _, _) in enumerate(others, 1)]
    m = SimpleNamespace(keyframes=kfs, hfov=lambda: 36.3, vfov=lambda: 20.8, focal_wide_px=1219.0, width=800, height=448)
    m.edges = [{"i": 0, "j": i, "success": True, "H": nr, "inliers": d * st._overlap(m, 0, i)}
               for i, (_, _, d, nr) in enumerate(others, 1)]
    monkeypatch.setattr(st, "_nonrot", lambda h, k, ki: h)
    monkeypatch.setattr(st, "map_density", lambda _m: 541.0)
    assert st.keyframe_metrics(m)[0]["density_median"] == pytest.approx(286.0)
    chk = st.check_home_view(m, (0.0, 0.0))
    assert chk["problems"] == [] and chk["density_median"] == pytest.approx(613.0)
    for e in m.edges[:3]:  # the views beside it match badly, too
        e["inliers"] *= 0.4
    assert any("matching details" in x for x in st.check_home_view(m, (0.0, 0.0))["problems"])


def test_something_moving_in_front_of_the_start_view_is_no_near_wall(monkeypatch):
    """Simulator, an object swinging at the start view: 3 % of the matches with one neighbour took
    in points of the object and read 0.14 to 0.18. With two such matches among the three closest
    neighbours the setup stopped at the home stage. A near wall shows in most neighbours."""
    from types import SimpleNamespace

    kfs = [SimpleNamespace(id=i, pan=p, tilt=t) for i, (p, t) in enumerate(
        [(0.0, 0.0), (8.0, 0.0), (-10.0, 0.0), (12.0, 0.0), (-14.0, 0.0), (0.0, -10.0), (16.0, -10.0)])]
    m = SimpleNamespace(keyframes=kfs, hfov=lambda: 36.3, vfov=lambda: 20.8, focal_wide_px=1219.0, width=800, height=448)
    monkeypatch.setattr(st, "_nonrot", lambda h, k, ki: h)

    def problems(nonrot):
        m.edges = [{"i": 0, "j": i, "success": True, "H": nr, "inliers": 500 * st._overlap(m, 0, i)}
                   for i, nr in enumerate(nonrot, 1)]
        return st.check_home_view(m, (0.0, 0.0))["problems"]

    assert problems([0.14, 0.18, 0.01, 0.004, 0.02, 0.005]) == []
    assert "near objects" in problems([0.14, 0.18, 0.13, 0.004, 0.02, 0.005])[0]


def test_a_start_view_half_covered_by_a_flat_grey_sector_is_rejected(tmp_path, monkeypatch):
    # a flat grey sector 32 deg wide, centred on the start direction: more than half
    # the start image (58 deg wide) has no texture. A raw count could not tell this
    # from a start view whose neighbours overlap little; the density mostly can. Not always:
    # of 12 simulated worlds it accepts 2 or 3 such views (docs/decisions.md), so this world
    # is one with a clear margin (0.30-0.35 of the map, limit 0.6)
    import image_guided_ptz.session as sm
    import image_guided_ptz.stages.common as cm

    monkeypatch.setattr(sm, "SESSIONS_DIR", tmp_path / "s")
    monkeypatch.setattr(cm, "REPORTS_DIR", tmp_path / "r")
    monkeypatch.setattr(st, "STAGES", st.STAGES[:st.STAGES.index("home") + 1])
    res = run_setup(_sim_rig(**{**SIM, "seed": 10}, blind_pan_sector=(-16.0, 16.0)), _cfg(tmp_path))
    assert res["status"] == "failed", res
    sel = json.loads((tmp_path / "rep" / "home_selection.json").read_text())
    assert not sel["usable"] and any("per full overlap" in x for x in sel["check"]["problems"]), sel["check"]
    assert sel["check"]["density_median"] < st.START_MIN_DENSITY_RATIO * sel["check"]["map_density"]


def test_unusable_start_view_stops_with_instructions_then_set_home_completes(tmp_path, monkeypatch):
    import shlex

    tmp_path = tmp_path / "my camera"  # a blank in the path, as in the usual data folder on a Mac
    tmp_path.mkdir()
    rig = _sim_rig(**SIM)
    monkeypatch.setattr(st, "START_MAX_NONROT", -1.0)  # every view counts as a near wall
    res = run_setup(rig, _cfg(tmp_path))
    assert res["status"] == "failed" and res["verdict"]["result"] == "FAIL"
    assert any("set-home" in r for r in res["verdict"]["reasons"]), res["verdict"]
    said = next(r for r in res["verdict"]["reasons"] if "set-home" in r)
    assert str(tmp_path / "data") in shlex.split(said[said.index("image-guided-ptz set-home"):]), said
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    assert state["stages"]["home"]["attempts"] == 1  # an owner's decision is not retried
    assert "home" not in json.loads((tmp_path / "data" / "home.json").read_text())["views"]
    monkeypatch.setattr(st, "START_MAX_NONROT", 0.10)
    rep = st.set_home(rig, tmp_path / "data", tilt_to_stop=True, sim=True)  # the owner chooses the current view
    assert rep["summary"]["error"] is None, rep["summary"]
    res = run_setup(rig, _cfg(tmp_path))
    assert res["verdict"]["result"] == "PASS", res["verdict"]
    sel = json.loads((tmp_path / "rep" / "home_selection.json").read_text())
    assert sel["rule"] == "set-home (user)"


def test_a_missed_return_repeats_calibrate_and_range_and_is_noted_elsewhere(tmp_path, monkeypatch):
    """Calibrate (absolute tilt) and range (limits relative to its start view)
    must share the frame of the map: a session that does not get back fails
    and is repeated from where the camera rests. After bring-up a miss is only
    a note - its start frame is localized visually for the home."""
    import image_guided_ptz.stages.bringup as bup
    import image_guided_ptz.stages.calibrate as cal
    import image_guided_ptz.stages.range as rng

    def miss_once(mod):
        real, calls = mod.return_home, {"n": 0}

        def f(s, model):
            calls["n"] += 1
            return {"ok": False, "error": "simulated miss"} if calls["n"] == 1 else real(s, model)
        return f

    monkeypatch.setattr(rng, "return_home", miss_once(rng))
    monkeypatch.setattr(cal, "return_home", miss_once(cal))
    monkeypatch.setattr(bup, "return_home", lambda s, model: {"ok": False, "error": "simulated miss"})
    res = run_setup(_sim_rig(**SIM), _cfg(tmp_path))
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    for stage in ("calibrate", "range"):
        assert state["stages"][stage]["attempts"] == 2, stage
        assert "did not return" in state["stages"][stage]["errors"][0]
    assert state["return_misses"] == ["bringup"]
    assert res["verdict"]["result"] == "PASS", res["verdict"]
    assert "did not get back to the start view" in (tmp_path / "rep" / "setup_report.md").read_text()


def test_a_missed_return_of_the_bringup_leaves_the_camera_at_the_wide_stop(tmp_path, monkeypatch):
    """The last zoom pulse of the bring-up ends just off the wide stop (here 1.06x). Without the
    return it stayed there, and calibrate failed twice: no zoom pulse is small enough to get
    back to such a start view."""
    import image_guided_ptz.stages.bringup as bup
    from image_guided_ptz.stages import setup as st

    monkeypatch.setattr(bup, "return_home", lambda s, model: {"ok": False, "error": "simulated miss"})
    monkeypatch.setattr(st, "STAGES", st.STAGES[:st.STAGES.index("calibrate") + 1])
    run_setup(_sim_rig(**{**SIM, "seed": 2}), _cfg(tmp_path))
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    assert state["return_misses"] == ["bringup"]
    assert state["stages"]["calibrate"]["status"] == "done", state["stages"]["calibrate"]
    assert state["stages"]["calibrate"]["attempts"] == 1


def _true_zoom_rates(pulses):
    """|ln zoom| per second of the first zoom-in to the tele stop and of the way back, as the camera really
    moved, each the median over its pulses: (in, out). ``pulses``: (direction, seconds, zoom before). A move
    runs on after its pulse, so it counts until the next pulse starts, as the measurement counts it."""
    moves = [(d, abs(math.log(after / before)) / t, abs(math.log(after / before)), after)
             for (d, t, before), (_, _, after) in zip(pulses, pulses[1:], strict=False)]
    end = next(i for i, m in enumerate(moves) if m[3] > 9.9)
    first, back = end, end
    while moves[first - 1][0] > 0:
        first -= 1
    while moves[back][0] > 0:
        back += 1
    last = next(i for i in range(back, len(moves)) if moves[i][0] > 0)
    return tuple(float(np.median([rate for _, rate, ln, _ in part if ln > 0.05]))
                 for part in (moves[first:back], moves[back:last]))


def _shows_the_swinging_object(p, pan, tilt, zoom):
    """Whether any part of the picture comes as near to the object as its radius and its swing. Measured from
    the whole edge of the picture: a circle around it is too wide above and below. At seed 18 the camera
    measured its tilt speed 25 deg below the object at 1.36x, where the picture ends 13 deg from its middle."""
    from image_guided_ptz import geometry as geo

    lon, lat, radius, swing, _ = SWINGING_OBJECT
    xs, ys = np.meshgrid(np.linspace(0, p.width, 41), np.linspace(0, p.height, 25))
    rays = geo.rays(np.column_stack([xs.ravel(), ys.ravel()]), p.focal_wide * zoom, (p.width, p.height))
    near = float((rays @ geo.rotation_world_to_cam(pan, tilt) @ geo.direction(lon, lat)).max())
    return math.degrees(math.acos(min(1.0, near))) < radius + swing


@pytest.mark.parametrize("pan, tilt, zoom, shown", [
    (0.98, -3.69, 1.15, True),  # at home
    (0.0, -1.0, 8.0, True),  # filling the picture
    (0.0, -16.0, 1.36, True),  # its lower part at the upper edge
    (28.0, -1.0, 1.0, True),  # at the side, in the wide view
    (10.11, -23.85, 1.36, False),  # seed 18: the picture ends well below it
    (0.0, -19.0, 1.36, False), (29.0, -1.0, 2.0, False), (180.0, -1.0, 1.0, False)])
def test_when_the_swinging_object_is_in_the_picture(pan, tilt, zoom, shown):
    p = _sim_rig(**SIM, swinging_object=SWINGING_OBJECT).sim_camera.params
    assert _shows_the_swinging_object(p, pan, tilt, zoom) is shown


def test_a_swinging_object_at_home_does_not_block_the_setup(tmp_path):
    rig = _sim_rig(**SIM, swinging_object=SWINGING_OBJECT)
    cam = rig.sim_camera
    near_object_zoom, zoom_pulses = [], []
    real_pulse = rig.driver.pulse

    def spy(*a, **kw):
        before = cam.true_pose()[2]
        rec = real_pulse(*a, **kw)
        pan, tilt, zoom = cam.true_pose()
        if kw.get("zoom"):
            zoom_pulses.append((kw["zoom"], rec.effective_window_s, before))
        if _shows_the_swinging_object(cam.params, pan, tilt, zoom):
            near_object_zoom.append(zoom)
        return rec

    rig.driver.pulse = spy
    res = run_setup(rig, _cfg(tmp_path))
    assert res["verdict"]["result"] == "PASS", res["verdict"]
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    # one attempt each (bring-up aside: in this sim its 300 ms tilt reversal is eaten by the
    # 3 deg simulated tilt slack with or without a swinging object; the SV3C has 0.67 deg)
    later = st.STAGES[1:]
    assert all(state["stages"][n]["attempts"] == 1 for n in later), {n: state["stages"][n].get("errors") for n in later}
    zs = state["stages"]["zoom"]["summary"]
    # the view as wide as the calibration measured it, as the rule does: nominally it is 58 deg, and a
    # spot 0.75 of 57.6 deg away is right
    hf = KeyframeMap.load(tmp_path / "data" / "map").hfov()
    from image_guided_ptz import geometry as geo

    home_pose = state["stages"]["home"]["summary"]["home_pose"]
    spot = (zs["spot"]["pan"], zs["spot"]["tilt"])
    assert geo.angular_distance(spot, tuple(home_pose)) >= st.ZOOM_SPOT_MIN_HOME_FOV * hf, (spot, home_pose)
    # the stage takes the rule's first spot; in this sim map the upper row lies too close to home
    # or to a pan stop (58 deg view, +-80 deg pan), so that is the fallback below the horizon
    bounds = state["stages"]["map"]["summary"].get("bounds") or state["stages"]["map"].get("bounds") or {}
    ranked = st.zoom_spots(KeyframeMap.load(tmp_path / "data" / "map"), home_pose=tuple(home_pose),
                           pan_limits=None if bounds.get("pan_endless") else tuple(bounds.get("pan") or ()) or None)
    assert zs["spot"]["id"] == ranked[0]["id"], (zs["spot"], ranked[:2])
    assert zs["spot"]["near_horizon"] == any(c["near_horizon"] for c in ranked)
    report = (tmp_path / "rep" / "setup_report.md").read_text()
    assert ("near the horizon" if zs["spot"]["near_horizon"] else "fallback spot") in report
    # zoom measured at the spot (the coarse sim world limits matching at the tele end: range >= 3x)
    assert zs["zoom_max"] >= 3.0, zs
    # the speed the camera really had: 0.54 to 0.70 per second with seeds 0 to 99, measured within 6 % of it
    assert (zs["rate_in"], zs["rate_out"]) == pytest.approx(_true_zoom_rates(zoom_pulses), rel=0.1), zs
    assert zs["return_home_ok"]
    # the camera never zoomed in while looking at the swinging object (bring-up's 1.07x probe aside)
    assert max(near_object_zoom) < 1.3, max(near_object_zoom)
    md = (tmp_path / "rep" / "setup_report.md").read_text()
    assert "Zoom calibration" in md


def test_a_retry_first_brings_the_camera_back_from_where_the_failure_left_it(tmp_path, monkeypatch):
    """Real camera: calibrate failed zoomed onto a near object swinging in the wind, its return
    aborted, and the retry could not start there. Now the runner recovers first."""
    from image_guided_ptz.stages import calibrate as cal_mod

    rig = _sim_rig(**SIM, swinging_object=SWINGING_OBJECT)
    real = cal_mod.run_calibration
    calls = {"n": 0}
    pulse, tilts = rig.driver.pulse, []

    def noted(*args, **kwargs):
        done = pulse(*args, **kwargs)
        _, tilt, zoom = rig.sim_camera.true_pose()
        if zoom > 1.5:  # the zoom speed is measured there; other stages may touch a stop, too
            tilts.append(tilt)
        return done

    rig.driver.pulse = noted

    def failing_once(rig_, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            for _ in range(3):  # left zoomed in on the swinging object, no return (a crash mid-stage)
                rig_.driver.pulse(zoom=1, duration_ms=1500)
            raise RuntimeError("simulated failure zoomed in at home")
        return real(rig_, **kw)

    monkeypatch.setattr(cal_mod, "run_calibration", failing_once)
    res = run_setup(rig, _cfg(tmp_path))
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    if res["verdict"]["result"] != "PASS":
        # seed 78, motor: the only zoom spot of this world lies 2 deg above the lower stop. The camera ran
        # into it, and the setup said so. The recovery, which this test is about, is judged all the same
        tried = state["stages"]["zoom"]["progress"]["tried"]
        assert res["verdict"]["result"] == "ZOOM_INCOMPLETE" and not res["verdict"]["reasons"], res["verdict"]
        assert [(t["status"], t["error"]) for t in tried] == [("level_failed", "tilt: end stop")], tried
        lower = min(tilts)
        assert lower < -43.0 and sum(t < lower + 0.01 for t in tilts) >= 2, sorted(tilts)[:5]  # it stood there
    assert state["stages"]["calibrate"]["attempts"] == 2
    rec = [r for r in state["recoveries"] if r["stage"] == "calibrate"]
    # back at the start view to one shortest pulse: 6.5 deg/s x 0.31 s = 12.7 px, x 1.1 = 14 px. The
    # recovery works with the model of before the calibration, believes in shorter pulses and says
    # "ok" from 8 px on only; a rest of 8 to 14 px is reported as missed (seed 10: 8.25; campaign)
    assert len(rec) == 1 and rec[0]["error"] is None, state["recoveries"]
    fc = rec[0]["final_check"]
    rest = max(abs(fc["dx"]), abs(fc["dy"])) if fc["success"] else math.inf
    assert rest <= 14.0 and (rec[0]["ok"] or rest > 8.0), rec
    md = (tmp_path / "rep" / "setup_report.md").read_text()
    assert "Recovery before a repeat" in md


class _FakeKf:
    def __init__(self, i, pan, tilt):
        self.id, self.pan, self.tilt = i, pan, tilt


class _FakeMap:
    def __init__(self, kfs):
        self.keyframes = kfs

    def hfov(self):
        return 36.0

    def image(self, kf):
        return kf


def test_zoom_spots_prefer_views_near_the_horizon_and_fall_back_below(monkeypatch):
    """A real setup: the floor below the camera (-43.6 deg, the best anchor score of that map) was
    chosen for the zoom calibration; a flat floor rotates like a distant view."""
    floor = {"id": 25, "pan": -31.6, "tilt": -43.6, "score": 513.0, "nonrot_median": 0.036}
    trees = {"id": 52, "pan": -73.8, "tilt": -2.9, "score": 249.0, "nonrot_median": 0.055}
    distant = {"id": 70, "pan": -115.0, "tilt": -6.5, "score": 92.0, "nonrot_median": 0.06}
    views = [floor, trees, distant]
    m = _FakeMap([_FakeKf(v["id"], v["pan"], v["tilt"]) for v in views])
    monkeypatch.setattr(st, "centre_features", lambda img: 400)
    monkeypatch.setattr(st, "score_views", lambda m_, pan_limits=None: [dict(v) for v in views])
    spots = st.zoom_spots(m, home_pose=(-2.7, 0.6))
    assert [c["id"] for c in spots] == [52, 70, 25]  # the floor only as the last fallback
    assert [c["near_horizon"] for c in spots] == [True, True, False]
    monkeypatch.setattr(st, "score_views", lambda m_, pan_limits=None: [dict(floor)])
    only = st.zoom_spots(m, home_pose=(-2.7, 0.6))
    assert [c["id"] for c in only] == [25] and not only[0]["near_horizon"]  # nothing else: still a spot


@pytest.mark.parametrize("pan, limits_, moved_to", [
    (24.0, None, 28.8), (-24.0, None, -28.8), (26.9, None, 28.8), (27.1, None, 27.1),  # home at 0, 36 deg wide: 0.75 is 27
    (23.5, None, 28.8), (23.3, None, None),  # more than 0.15 widths beside the view
    (24.0, (-90.0, 46.7), None), (24.0, (-90.0, 46.9), 28.8),  # half a picture from the end stop
])
def test_a_second_zoom_spot_is_looked_at_from_further_away_from_home(monkeypatch, pan, limits_, moved_to):
    """One good view, and one a little too near to home: with a single spot, wind there ends the zoom table."""
    views = [{"id": 1, "pan": -80.0, "tilt": 0.0, "score": 90.0, "nonrot_median": 0.05},
             {"id": 2, "pan": pan, "tilt": 0.0, "score": 200.0, "nonrot_median": 0.05}]
    m = _FakeMap([_FakeKf(v["id"], v["pan"], v["tilt"]) for v in views])
    monkeypatch.setattr(st, "centre_features", lambda img: 400)
    monkeypatch.setattr(st, "score_views", lambda m_, pan_limits=None: [dict(v) for v in views])
    spots = st.zoom_spots(m, home_pose=(0.0, 0.0), pan_limits=limits_)
    found = {c["id"]: c["pan"] for c in spots}
    assert found == {1: -80.0, **({} if moved_to is None else {2: pytest.approx(moved_to)})}
    assert spots[0]["id"] == (2 if pan == 27.1 else 1)  # the better score counts only within the rule
    views.append({"id": 3, "pan": 80.0, "tilt": 0.0, "score": 80.0, "nonrot_median": 0.05})
    m.keyframes.append(_FakeKf(3, 80.0, 0.0))
    if moved_to != 27.1:
        assert [c["id"] for c in st.zoom_spots(m, home_pose=(0.0, 0.0))] == [1, 3]  # two are enough


def test_zoom_is_measured_a_margin_below_the_highest_known_tilt():
    """A check run: a keyframe sat at +1.51, the range's upper stop at +1.40
    and home at +1.66 (map coordinates); tilt crept into the stop at 2.35x/3.77x."""
    m = _FakeMap([_FakeKf(0, -67.0, 1.51), _FakeKf(1, -40.0, -3.8), _FakeKf(2, -31.6, -43.6)])
    top = st.tilt_top(m, {"tilt": [1.40, -38.6]}, (0.23, 1.66))
    assert top == pytest.approx(1.66)  # the highest of range limit, keyframes and home
    pan, tilt = st.zoom_measure_pose({"pan": -67.0, "tilt": 1.51}, top)
    assert pan == -67.0 and tilt == pytest.approx(1.66 - st.ZOOM_TILT_STOP_MARGIN_DEG)
    assert tilt >= -st.ZOOM_SPOT_MAX_BELOW_HORIZON_DEG  # still in the near-horizon tier
    assert st.zoom_measure_pose({"pan": -31.6, "tilt": -43.6}, top) == (-31.6, -43.6)  # far below: unchanged
    assert st.zoom_measure_pose({"pan": 5.0, "tilt": 0.5}, None) == (5.0, 0.5)
