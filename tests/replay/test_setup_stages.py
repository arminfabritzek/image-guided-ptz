"""Faults in the first stages of the setup: which axes move, where the zoom ends."""

from __future__ import annotations

import math
from types import SimpleNamespace

import tape

from image_guided_ptz.drivers.simulated import SimParams
from image_guided_ptz.stages import bringup, setup
from image_guided_ptz.stages.calibrate import Calibrator


def _rig(s: tape.TapeSession) -> SimpleNamespace:
    s.name = "tape"
    return SimpleNamespace(driver=s, frames=s, clock=s.clock, info="tape")


def test_an_axis_behind_large_gear_slack_is_not_dead(tmp_path, monkeypatch):
    """fixed in d9f96aa. The first tilt-down pulse only took up 4 deg of gear slack; one pulse
    decided, and the setup refused a camera that works."""
    s = tape.TapeSession(tape.load("bringup_gear_slack")["looks"], by_axis=True)
    monkeypatch.setattr(bringup, "Session", lambda *a, **k: s)
    monkeypatch.setattr(bringup, "FeatureAligner", lambda *a, **k: s)
    rep = bringup.run_bringup(_rig(s), out=tmp_path, sim=True)
    assert rep["summary"]["tilt"]["moves"] and rep["summary"]["tilt"]["sign_ok"], rep["summary"]["tilt"]
    assert rep["summary"]["pan"]["moves"]


def test_a_missed_return_of_the_bringup_ends_at_the_wide_stop(tmp_path, monkeypatch):
    """fixed in 85b5ed4. The bring-up did not get back to its start view and left the zoom just off
    the wide stop. No zoom pulse is small enough to come back to such a view: calibrate failed."""
    rec = tape.load("bringup_missed_return")
    s = tape.TapeSession(rec["looks"])
    monkeypatch.setattr(bringup, "run_bringup", lambda *a, **k: {"summary": rec["summary"]})
    monkeypatch.setattr(setup, "Session", lambda *a, **k: s)
    runner = setup.SetupRunner(_rig(s), setup.SetupConfig(data_dir=tmp_path / "data", report_dir=tmp_path / "rep", sim=True))
    runner.stage_bringup()
    assert runner.state["return_misses"] == ["bringup"]
    assert s.sent and all((a, d) == ("zoom", -1) for a, d, *_ in s.sent), "the zoom stays off the wide stop"
    assert s.zoom_estimate == 1.0


def test_the_tele_stop_is_found_although_the_scale_scatters(tmp_path):
    """fixed in c0eb86f. At the tele stop the scale of two pictures of the same view scatters by up
    to 2 %, and many pairs do not match at all. The loop used up its pulses and the scatter
    became the zoom speed."""
    s = tape.TapeSession(tape.load("tele_stop_scatter")["looks"])
    cal = Calibrator(s, tmp_path)
    cal.aligner, cal.frame = s, s.read()
    res = cal.zoom_to_stop(1, 1500, max_pulses=30)
    assert res["reached_stop"], [c["scale"] for c in res["chain"]]
    assert math.exp(res["total_ln_scale"]) < SimParams.zoom_max
