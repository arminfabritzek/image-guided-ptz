"""Fixes after the first real-camera benchmark runs."""

from __future__ import annotations

import math

import pytest

from image_guided_ptz.control import AlignConfig, classify_final, visual_align
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import SafetyAbort, Session
from image_guided_ptz.stages.zoomcheck import run_zoomcheck

from test_mapping import _sim_rig
from test_session_bringup import STEADY, _rig, _true_model, assert_home


_TEXTURELESS = {"identical": False, "textured": False, "mad": 40.0, "majority": None, "shift_px": None,
                "sharpness_change": 0.0}


def _plain_wall(monkeypatch):
    """The stable-majority verdict sees a plain wall too (the sim frames are textured)."""
    from image_guided_ptz import settle

    monkeypatch.setattr(settle, "compare", lambda a, b: dict(_TEXTURELESS))


def _settled_session(rig, tmp_path, **kw):
    return Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s",
                   install_signals=False, return_home=False, **kw)


def test_guard_is_blind_not_alarmed_on_textureless_view(small_world, tmp_path, monkeypatch):
    rig = _rig(small_world)
    with _settled_session(rig, tmp_path) as s:
        s.pulse(pan=1, duration_ms=200)
        s.settled_frame()
        # a plain wall at zoom: no features in either frame
        monkeypatch.setattr(s.aligner, "align", lambda *a, **k: s.aligner._failure(3, 2, "not enough image features"))
        _plain_wall(monkeypatch)
        s.pulse(pan=-1, duration_ms=200)  # must not raise
    assert not s.external_events
    assert any(e["event"] == "guard_blind" for e in s.events)


def test_guard_no_alarm_when_only_feature_matching_fails(small_world, tmp_path, monkeypatch):
    """A real-camera run: a still camera whose frames do not match by features ("only 4
    ratio-test matches") aborted 6 of 8 zoomed sessions. That alone is no motion."""
    rig = _rig(small_world)
    with _settled_session(rig, tmp_path) as s:
        s.pulse(pan=1, duration_ms=200)
        s.settled_frame()
        monkeypatch.setattr(s.aligner, "align", lambda *a, **k: s.aligner._failure(500, 480, "only 4 ratio-test matches"))
        s.pulse(pan=-1, duration_ms=200)  # must not raise
    assert not s.external_events


def test_guard_still_alarms_when_features_fail_and_the_camera_really_moved(small_world, tmp_path, monkeypatch):
    rig = _rig(small_world)
    with pytest.raises(SafetyAbort, match="without our command"):
        with _settled_session(rig, tmp_path) as s:
            s.pulse(pan=1, duration_ms=200)
            s.settled_frame()
            monkeypatch.setattr(s.aligner, "align", lambda *a, **k: s.aligner._failure(500, 480, "only 4 ratio-test matches"))
            seg = rig.sim_camera.start_motion(rig.clock.now(), 1, 0, 0, 1.0)  # someone else pans a lot
            rig.clock.sleep(3.0)
            rig.sim_camera.stop_motion(seg, rig.clock.now())
            s.pulse(pan=-1, duration_ms=200)


def test_textureless_start_is_accepted_only_when_allowed(small_world, tmp_path, monkeypatch):
    rig = _rig(small_world)
    from image_guided_ptz.vision.align import FeatureAligner

    monkeypatch.setattr(FeatureAligner, "align", lambda self, *a, **k: self._failure(0, 0, "not enough image features"))
    _plain_wall(monkeypatch)
    with pytest.raises(SafetyAbort, match="not stationary"):
        with _settled_session(rig, tmp_path):
            pass
    with _settled_session(rig, tmp_path, allow_textureless_start=True, guard_external=False) as s:
        pass
    assert any(e["event"] == "stationarity_unverifiable" for e in s.events)


@pytest.mark.parametrize(
    "status,final,expected",
    [
        ("no_progress", {"dx": 3.0, "dy": 14.0}, ("quantized", True)),  # tilt residual below its 20 px step
        ("no_progress", {"dx": 3.0, "dy": 26.0}, ("no_progress", False)),
        ("max_iterations", {"dx": -9.0, "dy": 1.0}, ("quantized", True)),
        ("lost", {"dx": None, "dy": None}, ("lost", None)),
        ("aligned", {"dx": 0.5, "dy": 0.5}, ("aligned", None)),
    ],
)
def test_residual_within_motion_quantum_is_reported_as_quantized(status, final, expected):
    assert classify_final(status, final, {"pan": 10.0, "tilt": 20.0}, deadband_px=2.0) == expected


def test_gain_is_learned_only_from_moves_well_above_the_quantum(tmp_path):
    rig = _sim_rig(seed=2)  # real-like: coast, slack, speed noise
    model = _true_model(rig.sim_camera.params)
    with _settled_session(rig, tmp_path) as s:
        ref = s.settled_frame().image
        s.pulse(pan=1, duration_ms=1200)
        s.pulse(tilt=-1, duration_ms=500)
        res = visual_align(s, ref, model, focal_px=model.focal_wide_px, cfg=AlignConfig(deadband_px=2.0, max_iterations=12))
    assert res["ok"], res["status"]
    prev_gain = {"pan": 1.0, "tilt": 1.0}
    learned_from_big = False
    for e in res["history"]:
        for axis, r in (e.get("response") or {}).items():
            if r["predicted_px"] < 3.0 * r["quantum_px"]:
                assert e["gain"][axis] == prev_gain[axis], e  # quantum-sized move: no learning
            elif e["gain"][axis] != prev_gain[axis]:
                learned_from_big = True
        if "gain" in e:
            prev_gain = dict(e["gain"])
    assert learned_from_big or all(g == 1.0 for g in prev_gain.values())


def test_speed_factor_can_differ_per_axis():
    model = MotionModel.prior()
    model.speed_scale = [[1.0, 1.0], [3.0, 0.3]]
    model.speed_scale_axis = {"tilt": [[1.0, 1.0], [3.0, 0.9]]}
    assert model.fit_for("pan", 1, zoom=3.0).speed_dps == pytest.approx(model.axes["pan+"].speed_dps * 0.3)
    assert model.fit_for("tilt", -1, zoom=3.0).speed_dps == pytest.approx(model.axes["tilt-"].speed_dps * 0.9)
    again = MotionModel.from_dict(model.to_dict())
    assert again.speed_factor(3.0, "tilt") == pytest.approx(0.9) and again.speed_factor(3.0, "pan") == pytest.approx(0.3)


def test_zoomcheck_measures_pan_and_tilt_slowdown_separately(tmp_path):
    # simulated camera: pan slows down ~1/zoom, tilt does not slow down at all. Its pulses do not
    # scatter: with 8 % the zoom reached lay anywhere from 2.2x to 3.3x, and the measured factors
    # had to be allowed 20 % (campaign: the same with scatter)
    rig = _sim_rig(seed=4, pan_zoom_speed_exp=1.0, tilt_zoom_speed_exp=0.0, start_zoom=2.0, start_tilt=-10.0, **STEADY)
    start = rig.sim_camera.true_pose()
    model = _true_model(rig.sim_camera.params)  # knows nothing about the zoom slowdown
    # 400 ms long pulses: the simulator frame is 224 px tall and its tilt does not
    # slow at zoom, so 800 ms would shift the image by more than half a frame
    report = run_zoomcheck(rig, model=model, sim=True, mid_zoom=2.5, durations=(80, 400), update_calibration=True,
                           save_to=tmp_path / "cal.yaml", out=tmp_path / "zc")
    s = report["summary"]
    z = s["mid_zoom_reached"]
    assert z == pytest.approx(2.5, rel=0.25)
    assert s["pan_factor_at_zoom"] == pytest.approx(1.0 / z, rel=0.05), report["speeds"]["pan"]
    assert s["tilt_factor_at_zoom"] == pytest.approx(1.0, rel=0.05), report["speeds"]["tilt"]
    # two durations per axis: a line fit with an intercept and the measured short step
    for axis in ("pan", "tilt"):
        sp = report["speeds"][axis]
        assert sp["intercept_deg_at_zoom"] is not None and sp["step_80ms_deg"] is not None
        assert {r["duration_ms"] for r in sp["pulses"] if r["kind"] == "clean"} == {80, 400}
    assert not list((tmp_path).glob("../reports/sim_zoomcheck/*"))  # isolated report dir
    # the stored model reproduces the measured long and short clean pulses at that zoom
    from image_guided_ptz.motion_model import MotionModel

    assert set(s["calibration_updated"]["axes"]) == {"pan", "tilt"}
    stored = MotionModel.load(tmp_path / "cal.yaml")
    for axis in ("pan", "tilt"):
        clean = [r for r in report["speeds"][axis]["pulses"] if r["kind"] == "clean" and r.get("deg") is not None]
        for r in clean:
            pred = stored.fit_for(axis, r["direction"], zoom=z).angle(r["duration_ms"])
            assert pred == pytest.approx(r["deg"], abs=0.1 + 0.15 * r["deg"]), (axis, r, pred)
    saved = MotionModel.load(tmp_path / "cal.yaml")
    assert saved.speed_factor(z, "tilt") == pytest.approx(s["tilt_factor_at_zoom"])
    assert_home(report["return_home"], rig, start)


def test_idle_watch_aborts_when_something_else_moves_the_camera(small_world, tmp_path):
    from image_guided_ptz.stages.restore import idle_watch

    rig = _rig(small_world)
    with pytest.raises(SafetyAbort, match="idle watch"):
        with _settled_session(rig, tmp_path) as s:
            seg = rig.sim_camera.start_motion(rig.clock.now(), 1, 0, 0, 1.0)  # someone else pans
            try:
                idle_watch(s, 6.0)
            finally:
                rig.sim_camera.stop_motion(seg, rig.clock.now())


def test_paramcheck_same_direction_rounds(tmp_path):
    """The simulator ignores speed and Timeout: every condition moves alike. Its pulses do not
    scatter here: with 8 % the mean of six against six differs by 0.08 x sqrt(2/6) = 0.046, and
    the 0.15 allowed for it hid any real difference below that."""
    from image_guided_ptz.stages.paramcheck import CONDITIONS, run_paramcheck

    from test_mapping import _sim_rig
    from test_session_bringup import _true_model

    rig = _sim_rig(seed=6, start_zoom=2.0, start_tilt=-10.0, **STEADY)
    model = _true_model(rig.sim_camera.params)
    start = rig.sim_camera.true_pose()
    rep = run_paramcheck(rig, model, repeats=3, sim=True, out=tmp_path)
    s = rep["summary"]
    for name, _ in CONDITIONS:
        assert s[name]["n"] == 6, (name, s[name])  # 3 rounds x 2 directions
    for name, _ in CONDITIONS[1:]:
        assert s[name]["ratio_to_baseline"] == pytest.approx(1.0, abs=0.03)
    assert not rep["return_home"]["used_dead_reckoning"] and "zoom_first" in rep["return_home"]  # wide path
    assert_home(rep["return_home"], rig, start)
    assert abs(rep["return_home"]["final_check"]["scale"] - 1) < 0.15
    assert all(r["direction"] == rep["pulses"][0]["direction"] for r in rep["pulses"][:12])  # no reversal inside a sweep


@pytest.mark.parametrize("scatter, longest", [(STEADY, 0.42), ({}, math.log(2.0))], ids=["steady", "scatter"])
def test_first_zoom_out_records_the_start_zoom(tmp_path, scatter, longest):
    """With fixed 1.5 s pulses the first step from 3x was ~2x and, with OpenCV 5.1, gave too
    few matches; pulses sized from the measured zoom rate keep every step near 1.4x (first
    pulse: 0.4605/s x (0.63 + 0.22) s = 0.39). A camera whose pulses scatter by 8 % is told
    the right length and moves another one: still never 2x."""
    from image_guided_ptz.control import zoom_to_stop
    from image_guided_ptz.session import Session

    from test_mapping import _sim_rig

    rig = _sim_rig(seed=7, start_zoom=3.0, start_tilt=-10.0, **scatter)
    with Session(rig.driver, rig.frames, name="z", clock=rig.clock, out_dir=tmp_path, install_signals=False,
                 return_home=False) as s:
        out = zoom_to_stop(s, -1)
        assert s.start_zoom_estimate == pytest.approx(3.0, rel=0.01)
        assert s.wide_start_frame is not None
    steps = [abs(math.log(c["scale"])) for c in out["chain"] if c["scale"]]
    assert len(steps) == len(out["chain"]) and max(steps) <= longest, out["chain"]
    assert out["chain"][0]["pulse_ms"] < 1500 and out["chain"][-1]["pulse_ms"] == 1500  # full pulse at the stop


def test_zoom_intercept_model_reproduces_slope_and_intercept():
    """Real-camera finding: at 3.6x a pan pulse is 0.275 deg + 0.175 x wide speed x window."""
    from image_guided_ptz.motion_model import AxisFit, MotionModel

    m = MotionModel(axes={k: AxisFit(speed_dps=6.0, dead_time_s=-0.03, overhead_s=0.03) for k in ("pan+", "pan-", "tilt+", "tilt-")},
                    focal_wide_px=1223.0, width=800, height=448)
    m.speed_scale_axis["pan"] = [[1.0, 1.0], [3.62, 0.175]]
    m.intercept_axis["pan"] = [[3.62, 0.275]]
    for ms in (80, 800):
        window = ms / 1000 + 0.03
        assert m.fit_for("pan", 1, zoom=3.62).angle(ms) == pytest.approx(0.275 + 0.175 * 6.0 * window, rel=1e-6)
        assert m.fit_for("pan", 1, zoom=7.2).angle(ms) == pytest.approx(0.275 + 0.175 * 6.0 * window, rel=1e-6)  # flat
    fit = m.fit_for("pan", 1, zoom=3.62)
    assert fit.angle(fit.duration_ms(0.6)) == pytest.approx(0.6)
    assert m.fit_for("pan", 1, zoom=1.0).angle(500) == pytest.approx(6.0 * (0.53 + 0.03))  # wide unchanged
    assert m.fit_for("tilt", 1, zoom=3.62).angle(500) == pytest.approx(m.fit_for("tilt", 1).angle(500))  # no table
    m.axes["pan+"].backlash_deg = 0.5
    rev = m.fit_for("pan", 1, reversal=True, zoom=3.62)
    fit = m.fit_for("pan", 1, zoom=3.62)
    # a reversal needs exactly the slack on top, at the zoomed slope; the intercept stays
    assert rev.duration_ms(0.6) - fit.duration_ms(0.6) == pytest.approx(0.5 / (0.175 * 6.0) * 1000, rel=1e-6)
    again = MotionModel.from_dict(m.to_dict())
    assert again.intercept_axis == m.intercept_axis


def test_zoomed_alignment_with_pulse_intercept(tmp_path):
    """Simulator with a fixed pulse intercept at zoom: a model that knows it predicts
    the response (observed/predicted near 1) and the alignment converges. Without scatter: a
    reversal takes up 3 deg of slack first, 8 % of that alone is 19 px at 3x."""
    from image_guided_ptz.control import AlignConfig, move_by, visual_align
    from image_guided_ptz.session import Session

    from test_mapping import _sim_rig
    from test_session_bringup import _true_model

    z = 3.0
    rig = _sim_rig(seed=8, start_zoom=z, start_tilt=-10.0, pan_zoom_speed_exp=1.4, tilt_zoom_speed_exp=1.4,
                   zoom_pulse_intercept_deg=0.35, **STEADY)
    model = _true_model(rig.sim_camera.params)
    for axis in ("pan", "tilt"):
        model.speed_scale_axis[axis] = [[1.0, 1.0], [z, z ** -1.4]]
        model.intercept_axis[axis] = [[z, 0.35]]
    with Session(rig.driver, rig.frames, name="zi", clock=rig.clock, out_dir=tmp_path, install_signals=False,
                 return_home=False) as s:
        ref = s.settled_frame().image
        move_by(s, model, 2.0, -1.5, zoom=z, detect_stall=False, label="away")
        res = visual_align(s, ref, model, focal_px=model.focal_wide_px * z,
                           cfg=AlignConfig(deadband_px=4.0, max_iterations=10), label="t")
    ratios = [r["observed_px"] / r["predicted_px"] for h in res["history"] for r in (h.get("response") or {}).values()
              if r.get("predicted_px", 0) >= 10]
    assert ratios and all(0.7 < q < 1.4 for q in ratios), (ratios, res["status"])
    assert res["status"] in ("aligned", "quantized"), res


@pytest.mark.parametrize("scatter", [STEADY, {}], ids=["steady", "scatter"])
@pytest.mark.parametrize("target_tilt, expect", [(0.25, "end_stop"), (-0.7, "backoff_limit")])
def test_target_just_beyond_the_tilt_stop_does_not_cycle_into_the_stop(tmp_path, target_tilt, expect, scatter):
    """Real SV3C, a restore: the goto target sat a few pixels above
    the upper tilt stop. The fine loop reached the stop short of it, backed off
    (shortest pulse > 2x the error), re-approached into the stop - eight times -
    and ended right after a back-off with -25 px. In the simulator the body stops
    at -1.5 deg, half the gear slack below the motor limit. The shortest pulse moves
    6.5 deg/s x 0.31 s = 2.0 deg = 12.7 px, so the two ways part at 6.3 px: a target at
    +0.25 leaves 11.0 px (same-direction pushes that move nothing -> end stop), one at
    -0.7 leaves 5.0 px (< half a quantum -> back-off cycle, the SV3C pattern).
    With pulses that scatter by 8 % a short one can put one more correction between the
    back-offs; "no closer after so many tries" may then come before "backed off twice"."""
    # this reproduction was built on the "motor" end-stop model; kept as it was
    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-3.0, end_stop_model="motor", **scatter)
    model = _true_model(rig.sim_camera.params)
    ref = rig.sim_camera.world.render(0.0, target_tilt, 1.0)
    with _settled_session(rig, tmp_path) as s:
        s.pulse(tilt=-1, duration_ms=300)  # the approach is a reversal, as on the SV3C
        res = visual_align(s, ref, model, focal_px=model.focal_wide_px, tilt_deg=0.0,
                           cfg=AlignConfig(deadband_px=2.0, max_iterations=10))
    hist = res["history"]
    seq = [(round(e["dy"], 1), e.get("tilt_dir"), e.get("tilt_ms")) for e in hist]
    pushes_into_stop = sum(1 for e in hist if (e.get("response") or {}).get("tilt", {}).get("observed_px", 99) < 1.0)
    assert pushes_into_stop <= 2, seq
    assert sum(1 for e in hist if e.get("tilt_backoff")) <= 2, seq
    assert not hist[-1].get("backoff"), seq  # never end right after a back-off
    assert abs(res["final_dy"]) <= 12.0, seq
    if expect == "end_stop":
        assert res["status"] == "end_stop" and res["end_stop"] == {"tilt": 1}, seq
    else:
        assert res["status"] == "quantized", seq
        assert hist[-1].get("tilt_backoff_limit") or scatter == {}, seq
    assert res["ok"]  # the camera cannot do better; callers apply their own pixel limit
