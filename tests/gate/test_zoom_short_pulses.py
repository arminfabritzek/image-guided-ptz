"""Pan and tilt speed at zoom: a line through short and long pulses. One wrong short pulse tilts it."""

from __future__ import annotations

import pytest

from image_guided_ptz.session import Session
from image_guided_ptz.stages.zoomcheck import ZOOM_LONG_REPEATS, measure_axis_speeds

from test_mapping import _sim_rig
from test_session_bringup import _true_model


def _speeds(tmp_path, rounds):
    rig = _sim_rig(seed=4, pan_zoom_speed_exp=1.0, tilt_zoom_speed_exp=1.0, start_zoom=2.0, start_tilt=-20.0,
                   speed_noise=0.0, duration_jitter_s=0.0)
    model = _true_model(rig.sim_camera.params)
    model.speed_scale = [[1.0, 1.0], [8.0, 0.125]]
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 return_home=False) as s:
        return measure_axis_speeds(s, model, 2.0, long_repeats=rounds)


@pytest.mark.parametrize("nth, pan, left_out", [
    (4, 3.0, 1),  # the first short pulse: 3.8 instead of 1.0 deg
    (5, 3.0, 2),  # the second: the good first one looks like gear slack beside it, so the level does not count
    (4, -3.0, 0), (5, -3.0, 0),  # 1.8 deg, less than twice the median: stays, 9 % on the speed
])
def test_a_wrong_short_pulse_does_not_make_a_wrong_speed(tmp_path, vision, nth, pan, left_out):
    vision.on("align", nth=nth).wrong(pan=pan, inliers=9)
    speeds = _speeds(tmp_path, ZOOM_LONG_REPEATS)
    assert sum(bool(r.get("excluded")) for r in speeds["pan"]["pulses"]) == left_out
    assert speeds["pan"]["valid"] is (left_out < 2) and speeds["tilt"]["valid"]
    for sp in speeds.values():
        assert sp["long_confirmed"]
        assert not sp["valid"] or sp["speed_dps_at_zoom"] == pytest.approx(6.5 / 2, rel=0.16)


def test_right_short_pulses_all_count_and_one_round_is_not_confirmed(tmp_path):
    for sp in _speeds(tmp_path, 1).values():
        assert sp["valid"] and sp["long_confirmed"] is False
        assert not any(r.get("excluded") for r in sp["pulses"])
