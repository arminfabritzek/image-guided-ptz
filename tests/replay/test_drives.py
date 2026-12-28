"""Faults while driving: end stops, the return, the fast drive."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import tape

from image_guided_ptz.control import move_by
from image_guided_ptz.stages import fast, places


def test_the_first_pulse_in_the_gear_slack_is_no_end_stop():
    """fixed in ffa5a5b. The first tilt pulse of the map stage ran half in the gear slack: 21.7
    of 44.2 px. It was taken for the lower end stop, the map got 9 instead of 32 views and the
    zoom table had no spot."""
    rec = tape.load("gear_slack")
    s = tape.TapeSession(rec["looks"])
    out = move_by(s, tape.model("gear_slack"), 0.0, rec["tilt_deg"], label="extend")
    assert out["stalled"] == {}
    assert [(a, d) for a, d, *_ in s.sent] == [("tilt", -1), ("tilt", -1)]  # what is missing is driven again
    assert out["predicted_deg"]["tilt"] == pytest.approx(rec["tilt_deg"], abs=0.5)


def _found_in_turn(monkeypatch, locations):
    """The directions the recorded camera was found in, one after the other."""
    left = [tape.found(x) for x in locations]
    monkeypatch.setattr(fast, "near_localization", lambda *a, **k: left.pop(0) if len(left) > 1 else left[0])


def test_only_the_axis_of_a_fast_drive_that_is_off_is_corrected(tmp_path, monkeypatch):
    """fixed in 0462052. The drive ended 4.2 deg off in pan and 0.4 deg in tilt; tilt was
    driven again as well. Small steps are less exact than that."""
    rec = tape.load("fast_drive_one_axis_off")
    m = tape.bare_map(tmp_path / "map", {**rec["map"], "pairs": []})
    s = tape.TapeSession([])
    _found_in_turn(monkeypatch, rec["found"])
    out = fast.fast_move(s, m, tape.model(), tuple(rec["goal"]), start=tuple(rec["start"]),
                         gain=fast.DriveGain(values=rec["gain"], directions=rec["directions"]))
    assert out["ok"] and out["corrections"] == 1, out
    first = [a for a, *_ in s.sent].index("tilt") + 1  # pan is driven before tilt
    assert [a for a, *_ in s.sent[first:]] == ["pan"], s.sent


def _fast_home(tmp_path, monkeypatch, rec):
    """The fast return home on a tape; also the session."""
    m = tape.bare_map(tmp_path / "map", {**rec["map"], "pairs": []})
    runner = places.PlaceRunner(tmp_path, m=m, model=tape.model())
    runner.gain.values, runner.gain.directions = dict(rec["gain"]), dict(rec["directions"])
    cv2.imwrite(str(tmp_path / "home.png"), np.full((224, 400, 3), 128, np.uint8))
    monkeypatch.setattr(runner, "home_view", lambda: places.HomeView(tmp_path / "home.png", tuple(rec["goal"]), 1.0))
    s = tape.TapeSession(rec["looks"])
    monkeypatch.setattr(runner, "_fast_session", lambda *a, **k: s)
    _found_in_turn(monkeypatch, rec["found"])
    rig = SimpleNamespace(clock=s.clock, driver=s, frames=s)
    # recorded before the way home came closer than "near enough": the tape ends there
    near_enough = getattr(runner, "_fast_to_view", None)
    if near_enough is not None:  # the code before the repair had no such step
        monkeypatch.setattr(runner, "_fast_to_view", lambda *a, fine: near_enough(*a))
    return runner._fast_home(rig, tuple(rec["start"]), None), s


def test_a_fast_return_that_ends_far_off_is_corrected_once(tmp_path, monkeypatch):
    """fixed in d7c625f. The camera pans slower than its model says and ended 9.8 deg short of
    home, too far for the alignment. The fast return gave up at once."""
    out, s = _fast_home(tmp_path, monkeypatch, tape.load("fast_return_far_off"))
    assert out is not None and out["ok"], s.sent


def test_a_fast_return_accepts_what_small_steps_can_reach(tmp_path, monkeypatch):
    """fixed in 40211f8. Commands take 0.3 s, small steps come out too long and the view swings
    around home: 7, -15, 9, -11, 15 px. The return gave up although it had been close enough."""
    out, s = _fast_home(tmp_path, monkeypatch, tape.load("fast_return_swings"))
    assert out is not None and out["ok"], s.sent
    assert abs(out["final_check"]["dx"]) <= out["tolerance_px"]["pan"]
