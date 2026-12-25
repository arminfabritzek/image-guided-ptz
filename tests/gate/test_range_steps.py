"""One wrong look must not become an end of the range."""

from __future__ import annotations

import pytest

from image_guided_ptz.stages.range import run_range

from test_range import _setup
from test_session_bringup import assert_home


def _ends_are_true_or_open(s, params):
    for end, limit in (("pan_plus", params.pan_limits[1]), ("pan_minus", params.pan_limits[0])):
        assert s[end]["end"] != "stop" or s[end]["limit_deg"] == pytest.approx(limit, abs=2.5), s


@pytest.mark.parametrize("nth", [4, (4, 5), 9, 20])
def test_a_weak_match_that_stands_still_is_no_end_stop(tmp_path, vision, nth):
    rig, params, model = _setup(seed=11)
    vision.on("align", nth=nth, cur_near=(0.0, -8.0, 40.0)).wrong(pan=-11.0, inliers=9)
    start = rig.sim_camera.true_pose()
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path)
    _ends_are_true_or_open(rep["summary"], params)
    assert rep["summary"]["pan_plus"]["end"] == rep["summary"]["pan_minus"]["end"] == "stop"
    assert_home(rep["return_home"], rig, start)


@pytest.mark.parametrize("points", [8, 24])
def test_single_true_steps_with_few_points_do_not_break_the_chain(tmp_path, vision, points):
    """A real camera had two of 668, with 9 and 16 points. They fit the pulse and count."""
    rig, params, model = _setup(seed=11)
    vision.on("align", nth=range(5, 30, 4)).inliers(points)  # a sweep has 36 looks or more
    start = rig.sim_camera.true_pose()
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path)
    _ends_are_true_or_open(rep["summary"], params)
    assert any(t.get("inliers") == points for x in rep["sweeps"].values() for t in x["steps"])
    assert_home(rep["return_home"], rig, start)


@pytest.mark.parametrize("points", [9, 11])
@pytest.mark.parametrize("endless", [False, True])
def test_a_scene_with_little_detail_everywhere_is_left_open(tmp_path, vision, points, endless):
    """No stop at a wrong place, no "endless" without a proof, and no endless drive. (No map
    could be built there either: its pairs need 25 points too.)"""
    rig, params, model = _setup(seed=11, pan_endless=endless)
    vision.on("align").inliers(points)
    rep = run_range(rig, model, axes="pan", sim=True, out=tmp_path)
    s = rep["summary"]
    assert s["pan_endless"] == "unknown" and rep["pulses_total"] < 80
    assert s["tilt_up"]["end"] == s["pan_plus"]["end"] == s["pan_minus"]["end"] == "blind"
