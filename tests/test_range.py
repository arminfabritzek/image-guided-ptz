from __future__ import annotations

import pytest

from image_guided_ptz.stages.range import run_range

from test_mapping import _sim_rig
from test_session_bringup import _true_model


def _setup(**overrides):
    rig = _sim_rig(**overrides)
    params = rig.sim_camera.params
    model = _true_model(params)
    model.tilt_offset_deg = params.start_tilt
    return rig, params, model


def _home_ok(report):
    fc = report["return_home"]["final_check"]
    assert fc["success"] and abs(fc["dx"]) <= 8 and abs(fc["dy"]) <= 8, report["return_home"]


def test_range_finds_tilt_and_pan_stops(tmp_path):
    # small sim: pan stops +-60, tilt -30..+6, start at tilt -8 (zoomed in)
    rig, params, model = _setup(seed=11, start_zoom=2.0)
    rep = run_range(rig, model, sim=True, out=tmp_path)
    s = rep["summary"]
    half_bl_tilt = params.backlash_tilt_deg / 2
    half_bl_pan = params.backlash_pan_deg / 2
    # the camera body lags the motor by half the gear slack when pressed into a stop
    assert s["tilt_up"]["end"] == "stop" and s["tilt_up"]["limit_deg"] == pytest.approx(params.tilt_limits[1] - half_bl_tilt, abs=2.0)
    assert s["tilt_down"]["end"] == "stop" and s["tilt_down"]["limit_deg"] == pytest.approx(params.tilt_limits[0] + half_bl_tilt, abs=2.0)
    assert s["pan_plus"]["end"] == "stop" and s["pan_plus"]["limit_deg"] == pytest.approx(params.pan_limits[1] - half_bl_pan, abs=2.0)
    assert s["pan_minus"]["end"] == "stop" and s["pan_minus"]["limit_deg"] == pytest.approx(params.pan_limits[0] + half_bl_pan, abs=2.0)
    assert s["pan_endless"] is False
    # never more than one stalled pulse into a stop per sweep
    for sw in rep["sweeps"].values():
        assert sum(1 for r in sw["steps"] if r.get("end_stop")) <= 1
    _home_ok(rep)


def test_range_blind_sector_stops_and_comes_back(tmp_path):
    # a plain grey wall right of +25 deg world longitude: pan + becomes blind before the stop at +60
    rig, params, model = _setup(seed=12, blind_pan_sector=(25.0, 200.0))
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path)
    plus = rep["summary"]["pan_plus"]
    assert plus["end"] == "blind", rep["sweeps"]["pan_plus"]["end"]
    assert plus["at_least_deg"] < params.pan_limits[1] and plus["chain_restored"]
    assert "blind beyond" in plus["note"]
    # the camera never reached the + stop while blind (at most two blind pulses)
    blind = [r for r in rep["sweeps"]["pan_plus"]["steps"] if not r["matched"] and not r.get("blind_back")]
    assert len(blind) == 2
    assert rep["summary"]["pan_minus"]["end"] == "stop"
    assert rep["summary"]["pan_endless"] == "unknown"
    _home_ok(rep)


def test_range_endless_pan_terminates(tmp_path):
    rig, params, model = _setup(seed=13, pan_endless=True)
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path, cap_pan_deg=400.0)
    plus = rep["summary"]["pan_plus"]
    assert plus["end"] == "wrap"
    assert 300.0 < rep["sweeps"]["pan_plus"]["travel_vo_deg"] <= 400.0 + 15.0
    assert rep["summary"]["pan_endless"] is True and "pan_minus" not in rep["sweeps"]
    assert rep["pulses_total"] <= 220
    _home_ok(rep)


def test_range_cap_without_wrap_match(tmp_path):
    # cap below 300 deg: the sweep must stop at the cap and call the pan "unknown", not endless
    rig, params, model = _setup(seed=14, pan_endless=True)
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path, cap_pan_deg=60.0)
    assert rep["sweeps"]["pan_plus"]["end"] == "cap"
    assert rep["sweeps"]["pan_plus"]["travel_vo_deg"] < 60.0 + 15.0
    assert rep["summary"]["pan_endless"] == "unknown"
    _home_ok(rep)
