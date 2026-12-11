"""Local motion in the view (a real-camera run): zoomed in at the home view,
a near object swinging in the wind filled the frame. The settle check never saw
two matching frames, the return home aborted on that, and the automatic retry
could not even start (stationarity check). The motion verdict is now decided on
the stable majority of the image, returns finish without a settled frame, and
recovery sessions zoom out before they judge stillness."""

from __future__ import annotations

import json
import math

import cv2
import pytest

from image_guided_ptz import settle
from image_guided_ptz.control import zoom_to_stop
from image_guided_ptz.mapping import KeyframeMap, localize
from image_guided_ptz.session import SafetyAbort, Session
from image_guided_ptz.vision.align import FeatureAligner

from test_goto_benchmark import sim_map  # noqa: F401 - module fixture
from test_mapping import _sim_rig

OBJECT_AT = (5.0, -8.0)


def _swinging_object(lon=OBJECT_AT[0], lat=OBJECT_AT[1]):
    return (lon, lat, 3.0, 0.6, 1.7)  # radius 3 deg, swings +-0.6 deg every 1.7 s


def _session(rig, tmp_path, **kw):
    return Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path, install_signals=False,
                   return_home=False, **kw)


def test_the_swinging_object_swings_and_fills_the_zoomed_view():
    world = _sim_rig(seed=4, swinging_object=_swinging_object()).sim_camera.world
    a = world.render(*OBJECT_AT, 8.0, t=0.0)
    b = world.render(*OBJECT_AT, 8.0, t=0.4)
    c = settle.compare(a, b)
    assert settle.verdict(c) != "still", c  # the same limit as the recorded SV3C frames: nothing to decide on
    wa, wb = world.render(0.0, -8.0, 1.0, t=0.0), world.render(0.0, -8.0, 1.0, t=0.4)
    assert cv2.absdiff(wa, wb).max() > 60  # wide: the swinging object visibly moves ...
    assert settle.verdict(settle.compare(wa, wb)) == "still"  # ... but the stable majority holds still


def test_settles_with_a_swinging_object_in_the_wide_view(tmp_path):
    rig = _sim_rig(seed=4, start_pan=0.0, start_tilt=-8.0, swinging_object=_swinging_object())
    with _session(rig, tmp_path, settle_s=0.5) as s:
        s.settled_frame()
        for direction in (1, -1, 1):
            s.pulse(pan=direction, duration_ms=400)
            s.settled_frame()
    assert all(e["settled"] for e in s.settle_log), s.settle_log
    assert max(e["reads"] for e in s.settle_log) <= 4, s.settle_log


def test_camera_drift_is_still_caught_with_the_swinging_object_in_view(tmp_path):
    rig = _sim_rig(seed=4, start_pan=0.0, start_tilt=-8.0, swinging_object=_swinging_object())
    real_pulse = rig.driver.pulse

    def pulse_then_drift(*a, **kw):
        rec = real_pulse(*a, **kw)
        rig.sim_camera.start_motion(rig.clock.now(), 1, 0, 0, 1.0)  # keeps panning, never stopped
        return rec

    rig.driver.pulse = pulse_then_drift
    with pytest.raises(settle.NotSettled):
        with _session(rig, tmp_path, settle_s=0.5, settle_max_extra_s=2.0) as s:
            s.pulse(pan=1, duration_ms=400)
            s.settled_frame()


def test_zoomed_onto_the_swinging_object_a_recovery_session_zooms_out_before_it_judges(tmp_path):
    rig = _sim_rig(seed=4, start_pan=OBJECT_AT[0], start_tilt=OBJECT_AT[1], start_zoom=8.0,
                   swinging_object=_swinging_object())
    with pytest.raises(SafetyAbort, match="not stationary"):
        with _session(rig, tmp_path / "strict"):
            pass
    with _session(rig, tmp_path / "recovery", recovery_start=True) as s:
        assert s.start_unverified and not s.settle_strict
        zoom_to_stop(s, -1)
        s.require_still()  # at the wide stop the stable majority is still
        assert not s.start_unverified and s.settle_strict
    assert rig.sim_camera.true_pose()[2] < 1.05
    assert any(e["event"] == "stationarity_unverified" for e in s.events)


def test_a_recovery_session_still_aborts_when_something_else_moves_the_camera(tmp_path):
    rig = _sim_rig(seed=4, start_pan=OBJECT_AT[0], start_tilt=OBJECT_AT[1], start_zoom=8.0,
                   swinging_object=_swinging_object())
    with pytest.raises(SafetyAbort, match="not stationary at the wide stop"):
        with _session(rig, tmp_path, recovery_start=True) as s:
            zoom_to_stop(s, -1)
            rig.sim_camera.start_motion(rig.clock.now(), 1, 0, 0, 1.0)  # another controller pans
            s.require_still()


def test_restore_from_a_view_zoomed_onto_a_swinging_object(sim_map, tmp_path):  # noqa: F811
    """A real case: `restore --target home` aborted with
    'camera not stationary before start: shift 4.2px'."""
    from image_guided_ptz.stages.restore import restore_from_home_file

    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    swinging_object = _swinging_object(12.0, -8.0)
    rig = _sim_rig(seed=5, start_zoom=8.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, start_pan=12.0,
                   swinging_object=swinging_object)
    ref = rig.sim_camera.world.render(-10.0, -8.0, 1.0, t=0.0)
    loc = localize(m, FeatureAligner(), ref)
    assert loc.success
    cv2.imwrite(str(tmp_path / "home.jpg"), ref)
    (tmp_path / "home.json").write_text(json.dumps(
        {"reference": "home.jpg", "wide_pose": [loc.pan, loc.tilt], "start_zoom": 1.0}))
    rep = restore_from_home_file(rig, tmp_path / "home.json", m, model, sim=True, out=tmp_path / "rep")
    assert rep["summary"]["error"] is None, rep["summary"]["error"]
    assert rep["start_unverified"] and rep["stationarity_recheck"]
    fc = rep["final_check"]
    assert fc["success"] and abs(fc["dx"]) <= 8 and abs(fc["dy"]) <= 8, rep["summary"]
    assert math.isclose(rig.sim_camera.true_pose()[0], -10.0, abs_tol=1.5)


def test_recovery_zooms_out_although_the_failed_journal_nets_to_zero(tmp_path, monkeypatch):
    """A check run: the failed calibrate session had zoomed out at the wide stop
    (2 pulses, no effect) and its lost return zoomed in by the same pulses: the journal
    nets to zero, the camera stood at 3x. The recovery trusted the journal.
    Regression guard only: the simulator's return also copes without the zoom-out (its
    matching survives the scale gap that made the real return fail)."""
    import image_guided_ptz.session as session_mod
    from image_guided_ptz.stages.recover import recover_last_session

    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path / "sessions")
    rig = _sim_rig(seed=4, start_pan=-20.0, start_tilt=-8.0, start_zoom=1.0)
    with Session(rig.driver, rig.frames, name="failed", clock=rig.clock, install_signals=False,
                 return_home=False) as s:
        for z in (-1, -1, 1, 1):  # at the wide stop the zoom-outs do nothing
            s.pulse(zoom=z, duration_ms=1500)
            s.settled_frame()
    assert rig.sim_camera.true_pose()[2] > 2.0
    res = recover_last_session(rig)
    assert res["ok"], res
    assert rig.sim_camera.true_pose()[2] < 1.05
    assert math.isclose(rig.sim_camera.true_pose()[0], -20.0, abs_tol=0.5)
