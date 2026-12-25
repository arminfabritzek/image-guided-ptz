"""Endless pan or end stops? A wrong "endless" is expensive: the other stop is never measured and
the camera takes a short way that does not exist, into the stop."""

from __future__ import annotations

import pytest

from image_guided_ptz.stages import range as rng
from image_guided_ptz.stages.range import WRAP_MIN_INLIERS, WRAP_TRAVEL_DEG, _wrapped, run_range

from test_range import _setup
from test_session_bringup import assert_home

START = -160.0


def _run(tmp_path, *, focal=1.0, speed=1.0, **params):
    rig, _p, model = _setup(seed=12, **params)
    model.focal_wide_px *= focal
    for fit in model.axes.values():
        fit.speed_dps *= speed
    start = rig.sim_camera.true_pose()
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path)
    return rep, rep["summary"], rig, start


@pytest.mark.parametrize("inliers", [9, WRAP_MIN_INLIERS - 1, None], ids=["nine points", "one too few", "good match"])
@pytest.mark.parametrize("pan, near", [(-320.0, 16.0), (-335.0, 8.0)], ids=["320 deg", "335 deg"])
def test_seeing_the_first_view_again_does_not_make_a_camera_with_stops_endless(tmp_path, vision, inliers, pan, near):
    """A camera with 350 deg between its stops truly sees its first view again from the other end,
    in every further picture; a chance match (8 to 9 points) says the same."""
    vision.on("align", ref_near=(START, -3.0, 15.0), cur_near=(START - pan, -3.0, near)).wrong(pan=pan, inliers=inliers)
    rep, s, rig, start = _run(tmp_path, pan_limits=(-175.0, 175.0), start_pan=START)
    assert s["pan_endless"] is False, s
    assert s["pan_plus"]["end"] == s["pan_minus"]["end"] == "stop"
    # start-relative; the camera stays half its gear slack short of a stop
    assert s["pan_plus"]["limit_deg"] == pytest.approx(175.0 - START, abs=2.5)
    assert s["pan_minus"]["limit_deg"] == pytest.approx(-175.0 - START, abs=2.5)
    assert_home(rep["return_home"], rig, start)


@pytest.mark.parametrize("focal", [0.96, 1.0, 1.04])
@pytest.mark.parametrize("speed", [0.87, 1.15], ids=["faster than its model", "slower than its model"])
def test_a_true_endless_pan_is_found_although_focal_length_and_speed_are_off(tmp_path, focal, speed):
    """Focal length and speed as far off as on the real camera."""
    rep, s, *_ = _run(tmp_path, pan_endless=True, focal=focal, speed=speed)
    sweep = rep["sweeps"]["pan_plus"]
    assert s["pan_endless"] is True and sweep["wrapped_by"] == "first view passed", s
    assert "pan_minus" not in rep["sweeps"]
    assert sweep["first_view_seen"][-1]["full_turn_deg"] == pytest.approx(360.0, rel=0.06)
    assert sweep["travel_vo_deg"] < 400.0
    assert rep["return_home"]["ok"], rep["return_home"]


def test_an_endless_pan_whose_first_view_is_never_matched_again(tmp_path, monkeypatch):
    """Then only the odometry can tell, with its own error on top."""
    # by position a rule cannot tell this look from the camera's first steps, after one turn it is there again
    monkeypatch.setattr(rng, "_look_at_first", lambda *_: None)
    rep, s, *_ = _run(tmp_path, pan_endless=True)
    sweep = rep["sweeps"]["pan_plus"]
    assert s["pan_endless"] is True and sweep["wrapped_by"] == "travel", s
    assert WRAP_TRAVEL_DEG < sweep["travel_vo_deg"] < 400.0 + 12.0


def test_the_cap_before_a_full_turn_leaves_it_open(tmp_path):
    rig, _p, model = _setup(seed=12, pan_endless=True)
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path, cap_pan_deg=350.0)
    s = rep["summary"]
    assert s["pan_endless"] == "unknown" and s["pan_plus"]["end"] == s["pan_minus"]["end"] == "cap"


def _look(past, turn):
    return {"past_first_deg": past, "full_turn_deg": turn, "inliers": 60}


@pytest.mark.parametrize("looks, travel, by", [
    ([], 388.7, None),
    ([], 388.9, "travel"),
    ([_look(0.5, 361.0), _look(9.9, 361.0)], 371.0, None),
    ([_look(0.5, 361.0), _look(10.1, 361.0)], 371.0, "first view passed"),
    ([_look(10.1, 361.0)], 371.0, None),  # one look alone
    ([_look(0.5, 358.9), _look(10.1, 361.0)], 371.0, None),  # two that do not agree
    ([_look(-19.0, 361.0), _look(-9.5, 340.0), _look(10.1, 361.0)], 371.0, "first view passed"),
])
def test_what_proves_more_than_a_full_turn(looks, travel, by):
    assert _wrapped(looks, travel) == by
