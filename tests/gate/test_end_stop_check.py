"""A second look before a relative move reports an end stop."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from image_guided_ptz.control import STALL_CHECK_MAX_MS, move_by
from image_guided_ptz.session import Session

from test_mapping import _sim_rig
from test_session_bringup import _true_model


def _setup(**kw):
    """A camera with more than twice the gear slack its calibration knows."""
    rig = _sim_rig(**{"seed": 3, "tilt_limits": (-45.0, 0.0), "start_tilt": -20.0, **kw})
    model = _true_model(rig.sim_camera.params)
    for key in ("tilt+", "tilt-"):
        model.axes[key].backlash_deg = 3.0
    return rig, model


def _session(rig, tmp_path):
    return Session(rig.driver, rig.frames, name="stop", clock=rig.clock, out_dir=tmp_path / "s",
                   install_signals=False, return_home=False)


def test_leftover_gear_slack_is_no_end_stop(tmp_path):
    """After a change of direction the first pulse can end inside the slack; the next one
    then moves the picture far less than expected, in the middle of the range."""
    rig, model = _setup(backlash_tilt_deg=7.5)
    with _session(rig, tmp_path) as s:
        s.pulse(tilt=1, duration_ms=1200)
        s.settled_frame()
        first = move_by(s, model, 0.0, -1.0)
        assert not first["stalled"]
        res = move_by(s, model, 0.0, -4.0)
        assert not res["stalled"], res["chunks"]
        assert any(c.get("stall_check") for c in res["chunks"]), res["chunks"]
    # what the move reports is what the camera did, not what the slack swallowed
    before = rig.sim_camera.pose_at(s.pulses[1].t_stop_ack + 1.0)[1]
    assert res["predicted_deg"]["tilt"] == pytest.approx(rig.sim_camera.true_pose()[1] - before, abs=1.0)


@pytest.mark.parametrize("end_stop", ["camera", "motor"])
def test_a_real_end_stop_is_still_found_with_one_short_pulse_more(tmp_path, end_stop):
    rig, model = _setup(backlash_tilt_deg=3.0, end_stop_model=end_stop)
    with _session(rig, tmp_path) as s:
        res = move_by(s, model, 0.0, -60.0)
        checks = [p for p in rig.sim_camera.pulse_log if p["tilt"] < 0]
    assert res["stalled"] == {"tilt": -1}, res["chunks"]
    look = res["chunks"][-1]["stall_check"]
    assert look["stop"] and look["check_ms"] <= 600, look
    assert checks[-1]["duration_ms"] == look["check_ms"]  # nothing drives on into the stop
    assert rig.sim_camera.pulse_log[-1]["tilt"] > 0  # and the camera backs off


def test_one_false_match_is_no_end_stop(tmp_path, monkeypatch):
    """The first picture after the pulse seems to show no motion, the second one does: no
    further pulse, and the move goes on."""
    rig, model = _setup(backlash_tilt_deg=3.0)
    with _session(rig, tmp_path) as s:
        s.pulse(tilt=-1, duration_ms=900)
        s.settled_frame()
        real = s.aligner.align
        calls = {"n": 0}

        def align(a, b, **kw):
            calls["n"] += 1
            r = real(a, b, **kw)
            return dataclasses.replace(r, pixel_dx=0.0, pixel_dy=0.0) if calls["n"] == 2 else r

        monkeypatch.setattr(s.aligner, "align", align)
        monkeypatch.setattr(s, "check_external_motion", lambda: calls.update(n=1))
        n0 = len(s.pulses)
        res = move_by(s, model, 0.0, -4.0)
    assert res["chunks"][0]["observed_px"] == 0.0
    assert not res["stalled"] and len(s.pulses) - n0 == 1, res["chunks"]


def _against_the_stop(tmp_path, monkeypatch, change, *, tilt=-8.0):
    """Pan into the end stop; ``change(result, n)`` alters the n-th match of the move.
    Returns the move and the milliseconds pushed against the stop."""
    rig = _sim_rig(seed=3, tilt_limits=(-88.0, 0.0), start_tilt=tilt, pan_limits=(-80.0, 80.0), start_pan=79.9)
    model = _true_model(rig.sim_camera.params)
    with _session(rig, tmp_path) as s:
        s.guard_external = False
        s.pulse(pan=1, duration_ms=1500)
        s.settled_frame()
        n0, real, n = len(s.pulses), s.aligner.align, {"n": 0}

        def align(a, b, **kw):
            n["n"] += 1
            return change(real(a, b, **kw), n["n"])

        monkeypatch.setattr(s.aligner, "align", align)
        res = move_by(s, model, 60.0, 0.0, tilt_deg=tilt)
        return res, [p.duration_ms for p in s.pulses[n0:] if p.pan > 0]


def test_pictures_that_do_not_match_do_not_clear_an_end_stop(tmp_path, monkeypatch):
    res, pushed = _against_the_stop(tmp_path, monkeypatch, lambda r, n: r if n < 3 else dataclasses.replace(r, success=False))
    assert res["stalled"] == {"pan": 1} and len(pushed) == 2, res["chunks"]
    assert res["chunks"][0]["stall_check"]["check_px"] is None


@pytest.mark.parametrize("tilt", [-8.0, -60.0, -75.0])
def test_wind_does_not_push_longer_into_the_end_stop(tmp_path, monkeypatch, tilt):
    """Looking steeply down a pan hardly moves the picture, and a gust looked like a camera
    that is free: 7 s against the stop instead of 2 s."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        with monkeypatch.context() as mp:
            res, pushed = _against_the_stop(
                tmp_path / str(seed), mp, lambda r, n: dataclasses.replace(r, pixel_dx=(r.pixel_dx or 0.0) + rng.normal(0, 4.0)),
                tilt=tilt)
        assert res["stalled"] == {"pan": 1} and sum(pushed[1:]) <= STALL_CHECK_MAX_MS, (seed, pushed)
        assert sum(pushed) <= 2000 + STALL_CHECK_MAX_MS


@pytest.mark.parametrize("gust", [(2,), (3,)])
def test_one_gust_does_not_clear_an_end_stop(tmp_path, monkeypatch, gust):
    """One picture of the still view, or one after the short pulse, seems to have moved."""
    res, pushed = _against_the_stop(tmp_path, monkeypatch,
                                    lambda r, n: dataclasses.replace(r, pixel_dx=-60.0) if n in gust else r)
    assert res["stalled"] == {"pan": 1} and len(pushed) == 2, res["chunks"]


def test_a_swaying_picture_does_not_clear_an_end_stop(tmp_path, monkeypatch):
    """Every picture after the short pulse is 8 px off: far less than the pulse would show."""
    res, pushed = _against_the_stop(tmp_path, monkeypatch, lambda r, n: dataclasses.replace(r, pixel_dx=-8.0) if n >= 3 else r)
    assert res["stalled"] == {"pan": 1} and len(pushed) == 2, res["chunks"]


def test_three_frames_after_the_short_pulse_must_agree(tmp_path, monkeypatch):
    """A gust over the first two of them."""
    res, pushed = _against_the_stop(tmp_path, monkeypatch,
                                    lambda r, n: dataclasses.replace(r, pixel_dx=-60.0) if n in (3, 4) else r)
    assert res["stalled"] == {"pan": 1} and len(pushed) == 2, res["chunks"]


def test_the_short_pulse_is_never_longer_than_800_ms(tmp_path, monkeypatch):
    """At 60 degrees down, 30 px of the picture need a longer pan than that."""
    res, pushed = _against_the_stop(tmp_path, monkeypatch, lambda r, n: r, tilt=-60.0)
    look = res["chunks"][0]["stall_check"]
    assert res["stalled"] == {"pan": 1} and len(pushed) == 2
    assert look["check_ms"] == pushed[1] == 800, look


def test_no_short_pulse_where_it_could_not_show(tmp_path, monkeypatch):
    res, pushed = _against_the_stop(tmp_path, monkeypatch, lambda r, n: r, tilt=-75.0)
    look = res["chunks"][0]["stall_check"]
    assert res["stalled"] == {"pan": 1} and len(pushed) == 1, look
    assert "check_ms" not in look and look["check_expected_px"] < 20


def test_a_stop_cannot_be_explained_away_twice(tmp_path, monkeypatch):
    """14.5 s against the stop with a camera that swayed 16 px."""
    def change(r, n):  # move, second frame still, three looks after the short pulse moved
        return dataclasses.replace(r, pixel_dx=0.0 if n % 5 in (1, 2) else -60.0)

    res, pushed = _against_the_stop(tmp_path, monkeypatch, change)
    assert res["stalled"] == {"pan": 1} and len(pushed) == 4, res["chunks"]
    first, second = (c["stall_check"] for c in res["chunks"])
    assert not first["stop"] and second["stop"] and second["cleared_in_a_row"] == 2


def test_cleared_checks_with_progress_between_do_not_add_up(tmp_path, monkeypatch):
    """Every other pulse of a free camera seems to have done nothing."""
    rig = _sim_rig(seed=3, tilt_limits=(-88.0, 0.0), start_tilt=-8.0, pan_limits=(-80.0, 80.0), start_pan=-70.0)
    model = _true_model(rig.sim_camera.params)
    with _session(rig, tmp_path) as s:
        s.guard_external = False
        s.pulse(pan=1, duration_ms=1500)
        s.settled_frame()
        real, n = s.aligner.align, {"n": 0}

        def align(a, b, **kw):  # still; two frames that show it (cleared); the next pulse shows at once
            n["n"] += 1
            r = real(a, b, **kw)
            return dataclasses.replace(r, pixel_dx=0.0) if n["n"] % 4 == 1 else r

        monkeypatch.setattr(s.aligner, "align", align)
        res = move_by(s, model, 60.0, 0.0, tilt_deg=-8.0)
    assert sum("stall_check" in c for c in res["chunks"]) >= 2 and not res["stalled"], res["chunks"]
