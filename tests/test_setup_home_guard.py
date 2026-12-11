"""The setup starts only at the known home view.

A real setup started where a place visit had left the camera (zoomed on a chair).
The setup takes its start direction as the home view, so it now compares the start
image with the existing home view first and stops before any pulse if they differ.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from image_guided_ptz.stages.setup import HOME_GUARD_MESSAGE, SetupConfig, check_start_at_home, run_setup

from test_mapping import _sim_rig
from test_setup import SIM


def _home_file(tmp_path, image) -> Path:
    d = tmp_path / "global"
    (d / "views").mkdir(parents=True)
    cv2.imwrite(str(d / "views" / "home.jpg"), image)
    f = d / "home.json"
    f.write_text(json.dumps({"views": {"home": {"reference": "views/home.jpg", "wide_pose": [0.0, 0.0]}}}))
    return f


def _count_pulses(rig):
    sent = []
    real = rig.driver.pulse

    def spy(*a, **kw):
        sent.append(kw)
        return real(*a, **kw)

    rig.driver.pulse = spy
    return sent


def test_a_start_away_from_home_stops_before_any_pulse(tmp_path):
    # the home reference shows another direction: the camera "was left elsewhere"
    other = _sim_rig(**{**SIM, "start_tilt": -25.0})
    home = _home_file(tmp_path, other.frames.read().image)
    rig = _sim_rig(**SIM)
    sent = _count_pulses(rig)
    res = run_setup(rig, SetupConfig(data_dir=tmp_path / "data", report_dir=tmp_path / "rep", sim=True,
                                     home_reference=home))
    assert res["status"] == "not_at_home", res
    assert res["message"] == HOME_GUARD_MESSAGE and "Nach Hause" in res["message"]
    assert not sent  # not a single pulse
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    inv = state["invocations"][-1]
    assert inv["status"] == "not_at_home" and not inv["home_check"]["ok"], inv
    assert all((st or {}).get("status") in (None, "pending") for st in state.get("stages", {}).values())


def test_a_start_at_home_passes_the_check(tmp_path):
    rig = _sim_rig(**SIM)
    home = _home_file(tmp_path, rig.frames.read().image)
    chk = check_start_at_home(rig, home.parent / "views" / "home.jpg")
    assert chk["ok"], chk
    assert abs(chk["dx"]) < 3 and abs(chk["dy"]) < 3


def test_new_home_skips_the_check(tmp_path):
    other = _sim_rig(**{**SIM, "start_tilt": -25.0})
    home = _home_file(tmp_path, other.frames.read().image)
    rig = _sim_rig(**SIM)
    sent = _count_pulses(rig)
    res = run_setup(rig, SetupConfig(data_dir=tmp_path / "data", report_dir=tmp_path / "rep", sim=True,
                                     home_reference=home, new_home=True, max_seconds=1.0))
    assert res["status"] != "not_at_home", res
    assert sent  # bring-up ran (the first stage of an invocation always runs)
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    assert state["invocations"][-1]["home_check"] == {"skipped": "--new-home"}
