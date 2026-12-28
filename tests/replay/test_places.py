"""Faults while a place is saved or visited."""

from __future__ import annotations

import math
from contextlib import contextmanager
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import tape

from image_guided_ptz.places import target_from_pose
from image_guided_ptz.stages import goto, places

GATE = (-23.4, -3.9, 4.8)  # the place of the demo


def _runner(tmp_path) -> places.PlaceRunner:
    grid = [[p, t, p, t] for p in (-40.0, -20.0, 0.0, 20.0, 40.0) for t in (-20.0, -8.0, 0.0)]
    m = tape.bare_map(tmp_path / "map", {"focal": 360.8093, "width": 400, "height": 224, "views": grid, "pairs": []})
    return places.PlaceRunner(tmp_path, m=m, model=tape.model())


def _on_tape(monkeypatch, runner, s, wide) -> SimpleNamespace:
    """The runner works on the tape; the way to the place is over, the camera stands near it."""
    @contextmanager
    def session(*_, **__):
        yield s

    here = tape.found(wide)
    monkeypatch.setattr(runner, "_session", session)
    monkeypatch.setattr(runner, "_wide_start", lambda _s: (here, False))
    monkeypatch.setattr(runner, "_read_ref", lambda _t: np.full((224, 400, 3), 128, np.uint8))
    monkeypatch.setattr(goto, "goto_pose", lambda *a, **k: {"ok": True, "legs": []})
    monkeypatch.setattr(places, "localize", lambda *a, **k: here)
    s.zoom_estimate = 1.0
    return SimpleNamespace(clock=s.clock, driver=s, frames=s)


def _create(tmp_path, monkeypatch, run, want):
    runner = _runner(tmp_path)
    s = tape.TapeSession(run["looks"])
    rig = _on_tape(monkeypatch, runner, s, run["wide"])
    try:
        runner.create(rig, "Gate", target_from_pose(runner.m, *want))
        error = ""
    except places.PlaceError as exc:
        error = str(exc)
    return s, runner.store.load(), error


@pytest.mark.parametrize("number", range(2))
def test_centring_after_the_zoom_does_not_steer_on_a_wrong_match(tmp_path, monkeypatch, number):
    """fixed in ffa5a5b. After the zoom to 4.77x a match said 0.2x or 0.46x and turned the picture
    by 114 or 179 deg. The camera drove up to 14 deg away and the place was refused: one demo in six."""
    run = tape.load("place_centring_wrong_match")["runs"][number]
    s, saved, error = _create(tmp_path, monkeypatch, run, GATE)
    assert s.driven("create:recentre") == [], error
    assert error == "" and saved[0].zoom == pytest.approx(run["ended_at"][2], rel=0.03)


@pytest.mark.parametrize("number", range(4))
def test_no_recorded_wrong_match_moves_the_camera(tmp_path, monkeypatch, number):
    """fixed in ffa5a5b. The same fault on Linux x86_64, where GitHub met it: the first match
    while centring, of four other runs."""
    case = tape.load("centring_first_looks")["cases"][number]
    s = tape.TapeSession(case["looks"])
    real = places.visual_align

    def only_the_centring(session, *a, **k):
        if k.get("label") == "create:recentre":
            real(s, *a, **k)
            raise places.PlaceError("the recording ends here")
        return real(session, *a, **k)

    monkeypatch.setattr(places, "visual_align", only_the_centring)
    _create(tmp_path, monkeypatch, tape.load("place_centring_wrong_match")["runs"][0], GATE)
    assert s.sent == [], case["looks"][0]


def test_a_place_is_not_saved_when_the_spot_was_lost_on_the_way(tmp_path, monkeypatch):
    """fixed in defe45a. The camera steered on matches, moved ten times and lost the spot. The place
    was saved as a success where the camera happened to stand, 3.4 deg beside it."""
    run = tape.load("place_lost_while_centring")["runs"][0]
    s, saved, error = _create(tmp_path, monkeypatch, run, GATE)
    assert len(s.driven("create:recentre")) > 0
    assert saved == [] and "not saved" in error


def test_a_spot_beyond_the_end_stop_is_not_saved(tmp_path, monkeypatch):
    """fixed in ad80c61. The spot lies 4 deg above the upper tilt stop: the wide view shows it, a
    picture at 5x does not. The place was saved as a success."""
    run = tape.load("place_beyond_the_stop")["runs"][0]
    _, saved, error = _create(tmp_path, monkeypatch, run, tuple(run["want"]))
    assert saved == [] and "cannot turn far enough" in error


def test_a_visit_that_arrived_at_a_wrong_zoom_tries_again(tmp_path, monkeypatch):
    """fixed in 197c7ab. The first zoom step matched nothing and was guessed; the visit ended at
    1.38 times the zoom of the place, well centred, and counted as missed."""
    rec = tape.load("visit_wrong_zoom")
    runner = _runner(tmp_path)
    s = tape.TapeSession(rec["looks"])
    rig = _on_tape(monkeypatch, runner, s, rec["wide"])
    for name in ("gate.png", "gate_wide.png"):
        cv2.imwrite(str(tmp_path / name), np.full((224, 400, 3), 128, np.uint8))
    place = places.Place(name="Gate", slug="gate", **rec["place"], reference="gate.png",
                         wide_reference="gate_wide.png", created_utc="")
    res = runner.visit(rig, place, save_frame=False)
    assert res["hit"] and res.get("fallback_zoom"), (res.get("error"), res["final"])


def test_a_weak_match_still_tells_the_zoom(tmp_path, monkeypatch):
    """fixed in 4d6e284. A visit started zoomed in, on a match of 20 inliers near the known direction.
    Its zoom was thrown away: a follower that took over while zooming out did not know the zoom."""
    from image_guided_ptz.session import Preempted

    rec = tape.load("start_zoomed_weak_match")
    runner = _runner(tmp_path)
    runner._remember_pose(rec["near"]["pan"], rec["near"]["tilt"], rec["near"]["zoom"], "visit")
    monkeypatch.setattr(goto, "stable_localization", lambda *a, **k: (tape.found(rec["start"]), []))
    s = tape.TapeSession(rec["looks"], stop_after=1)  # taken over before the second pulse
    with pytest.raises(Preempted):
        runner._wide_start(s)
    # the first pulse is not looked at: from the start zoom the estimate follows by calculation
    by_model = math.exp(runner.model.zoom.ln_change(-1, s.sent[0][2]))
    assert s.zoom_estimate == pytest.approx(rec["start"]["zoom"] * by_model)
