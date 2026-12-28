from __future__ import annotations

import pytest

from image_guided_ptz.session import SafetyAbort, Session
from image_guided_ptz.stages.range import Tracker, drive_to, run_range

from test_mapping import _sim_rig
from test_session_bringup import STEADY, _true_model, assert_home


def _setup(**overrides):
    rig = _sim_rig(**overrides)
    params = rig.sim_camera.params
    model = _true_model(params)
    model.tilt_offset_deg = params.start_tilt
    return rig, params, model


def test_range_finds_tilt_and_pan_stops(tmp_path):
    # small sim: pan stops +-60, tilt -30..+6, start at tilt -8 (zoomed in)
    rig, params, model = _setup(seed=11, start_zoom=2.0)
    start = rig.sim_camera.true_pose()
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
    assert_home(rep["return_home"], rig, start)


def test_range_blind_sector_stops_and_comes_back(tmp_path):
    # a plain grey wall right of +25 deg world longitude: pan + becomes blind before the stop at +60.
    # Steady pulses: they rest at 46 and 57 deg. At 53 a strip of a few columns is left of the scenery,
    # too much for "plain" and too little to measure, and the picture never counts as settled
    rig, params, model = _setup(seed=12, blind_pan_sector=(25.0, 200.0), **STEADY)
    start = rig.sim_camera.true_pose()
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
    assert_home(rep["return_home"], rig, start)


def test_range_endless_pan_terminates(tmp_path):
    rig, params, model = _setup(seed=13, pan_endless=True)
    start = rig.sim_camera.true_pose()
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path, cap_pan_deg=400.0)
    plus = rep["summary"]["pan_plus"]
    assert plus["end"] == "wrap"
    assert 300.0 < rep["sweeps"]["pan_plus"]["travel_vo_deg"] <= 400.0 + 15.0
    assert rep["summary"]["pan_endless"] is True and "pan_minus" not in rep["sweeps"]
    assert rep["pulses_total"] <= 220
    assert_home(rep["return_home"], rig, start)


def test_range_cap_without_wrap_match(tmp_path):
    # cap below 300 deg: the sweep must stop at the cap and call the pan "unknown", not endless
    rig, params, model = _setup(seed=14, pan_endless=True)
    start = rig.sim_camera.true_pose()
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path, cap_pan_deg=60.0)
    assert rep["sweeps"]["pan_plus"]["end"] == "cap"
    assert rep["sweeps"]["pan_plus"]["travel_vo_deg"] < 60.0 + 15.0
    assert rep["summary"]["pan_endless"] == "unknown"
    assert_home(rep["return_home"], rig, start)


def _tracked(rig, model, tmp_path):
    return Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                   return_home=False)


def test_the_way_back_stops_at_an_end_stop_and_leaves_it_again(tmp_path):
    """A stop between the camera and the view it drives back to. A pulse of 1 s moves 8.3 deg: from
    36 deg two whole ones, most of a third, and the fourth stands still at the stop at 60. One short
    pulse checks that, nothing more goes into the stop; one pulse of 0.6 s leads 5 deg away from it."""
    rig, params, model = _setup(seed=11, start_pan=36.0, backlash_pan_deg=0.4, **STEADY)
    with _tracked(rig, model, tmp_path) as s:
        tr = Tracker(s, model, (0.0, 0.0), s.settled_or_new())
        rows = drive_to(tr, "pan", 60.0, ms_max=1000)
        sent = [(p.pan, p.duration_ms) for p in s.pulses]
    shares = [r["observed_deg"] / r["predicted_deg"] for r in rows[:-1]]
    assert all(x > 0.6 for x in shares[:-2]) and max(shares[-2:]) < 0.2, shares  # far from the limit of 0.4
    assert [bool(r.get("end_stop")) for r in rows] == [False, False, False, True, False, False], rows
    assert sent == [(1, 1000)] * 4 + [(1, 600), (-1, 600)], sent
    assert rig.sim_camera.true_pose()[0] < params.pan_limits[1] - 3.0


@pytest.mark.parametrize("nth", [3, 8, 9])
def test_one_picture_from_before_the_pulse_is_no_end_of_the_range(tmp_path, monkeypatch, nth):
    """A stream that hangs shows the view from before the pulse: 10 deg or more were turned, none are seen."""
    rig, params, model = _setup(seed=11, **STEADY)
    start, frames, real = rig.sim_camera.true_pose(), [], Session.settled_frame

    def settled(self, *a, **kw):
        frames.append(real(self, *a, **kw))
        return frames[-2] if len(frames) == nth else frames[-1]

    monkeypatch.setattr(Session, "settled_frame", settled)
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path)
    checks = [r["observed_deg"] for sw in rep["sweeps"].values() for r in sw["steps"] if r.get("stop_check")]
    assert max(checks) > 5.0, checks
    for end, limit in (("pan_plus", params.pan_limits[1]), ("pan_minus", params.pan_limits[0])):
        found = rep["summary"][end]
        assert found["end"] == "stop" and found["limit_deg"] == pytest.approx(limit, abs=2.5), found
    assert_home(rep["return_home"], rig, start)


def test_gear_slack_larger_than_the_model_knows_is_no_end_of_the_range(tmp_path):
    """The camera was last turned the other way, and its 9 deg of slack take most of the first pulse of 11.4."""
    rig, params, _ = _setup(seed=11, backlash_pan_deg=9.0, **STEADY)
    model = _setup(seed=11, backlash_pan_deg=0.4, **STEADY)[2]
    rig.driver.pulse(pan=-1, duration_ms=1500)
    rig.clock.sleep(5.0)
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path)
    plus = rep["sweeps"]["pan_plus"]
    assert plus["end"] == "stop" and plus["travel_vo_deg"] > 40.0, plus  # the stop is at 60


def test_the_guard_against_foreign_movement_rests_only_while_blind(tmp_path, vision):
    """Two looks that match no earlier view, and somebody else turns the camera 5 deg between
    them: the sweep cannot tell and goes on. Once a view matches again, the same movement ends it."""
    rig, params, model = _setup(seed=11, **STEADY)
    pan, tilt, _ = rig.sim_camera.true_pose()
    vision.on("align", nth=(1, 2), ref_near=(pan, tilt, 2.0), cur_near=(pan + 11.0, tilt, 9.0)).miss()

    def somebody_else():
        rig.driver.pulse(pan=1, duration_ms=600)
        rig.clock.sleep(3.0)

    with _tracked(rig, model, tmp_path) as s:
        tr = Tracker(s, model, (0.0, 0.0), s.settled_or_new())
        assert s.guard_external
        assert not tr.step("pan", 1, 600, "t")["matched"]
        somebody_else()
        assert not tr.step("pan", 1, 600, "t")["matched"] and not s.external_events
        assert tr.step("pan", -1, 1500, "t")["matched"] and s.guard_external
        somebody_else()
        with pytest.raises(SafetyAbort):
            tr.step("pan", 1, 600, "t")
        assert len(s.external_events) == 1
