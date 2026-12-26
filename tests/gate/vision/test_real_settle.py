"""Settling with real pictures: one camera whose smear outlasts the stop, one view with a
swinging object. Every other settle test runs on the stand-in (``tests/gate/test_settle.py``)."""

from __future__ import annotations

import cv2
import numpy as np

from image_guided_ptz import settle
from image_guided_ptz.session import Session

from test_mapping import _sim_rig
from test_settle import _pulse_and_settle


def test_settle_waits_out_latency_and_a_blur_tail(tmp_path):
    slow = dict(seed=4, latency_s=0.6, blur_tail_s=0.8, blur_sigma=4.0, end_stop_model="camera")
    # a fixed wait as it used to be: the frame is still smeared
    _, frame, clean = _pulse_and_settle(_sim_rig(**slow), tmp_path / "a", settle_s=0.5, settle_check=False)
    assert settle.sharpness(frame.image) < 0.8 * settle.sharpness(clean)  # measured 0.07
    s, frame, clean = _pulse_and_settle(_sim_rig(**slow), tmp_path / "b", settle_s=0.5)
    entry = s.settle_log[-1]
    assert entry["settled"] and entry["seconds"] > 0.6 + 0.8 and entry["reads"] >= 3, entry  # measured 2.56 s, 7 reads
    # measured 0.94. The last change was 0.12 of the 0.15 allowed: one read earlier or later is
    # possible, a smeared frame (0.07) is not. The strict 0.9 is checked with exact pictures.
    assert settle.sharpness(frame.image) > settle.SMEAR_SUSPECT_RATIO * settle.sharpness(clean)


def test_the_swinging_object_swings_and_fills_the_zoomed_view():
    world = _sim_rig(seed=4, swinging_object=(5.0, -8.0, 3.0, 0.6, 1.7)).sim_camera.world
    a, b = world.render(5.0, -8.0, 8.0, t=0.0), world.render(5.0, -8.0, 8.0, t=0.4)
    c = settle.compare(a, b)
    assert settle.verdict(c) != "still" and c["shift_px"] > settle.SHIFT_MAX_PX, c  # measured 29.7 px of 1
    wa, wb = world.render(0.0, -8.0, 1.0, t=0.0), world.render(0.0, -8.0, 1.0, t=0.4)
    assert cv2.absdiff(wa, wb).max() > 60  # wide: the swinging object visibly moves (measured 254) ...
    c = settle.compare(wa, wb)
    # ... but the stable majority holds still: measured 0.013 px of 1, 15 of 16 cells, sharpness 0.001 of 0.15
    assert settle.verdict(c) == "still" and c["cells_agree"] >= 12, c


def test_a_swinging_object_covers_a_part_of_the_zoomed_view():
    """The view of ``test_visit_with_a_swinging_object_in_the_zoomed_view``: really a view with a
    large moving thing in it, and not one filled by it."""
    params = dict(seed=5, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    with_it = _sim_rig(**params, swinging_object=(3.0, -8.0, 5.5, 1.2, 2.5)).sim_camera.world
    views = [w.render(0.0, -8.0, 2.3, noise=False).astype(int) for w in (with_it, _sim_rig(**params).sim_camera.world)]
    covered = float((np.abs(views[0] - views[1]).sum(axis=2) > 0).mean())
    assert 0.07 < covered < 0.67, covered  # measured 0.22


def test_a_session_accepts_the_real_picture_of_a_still_camera(tmp_path):
    rig = _sim_rig(seed=4)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path, install_signals=False,
                 return_home=False) as s:
        s.settled_frame()
    assert s.settle_log[-1]["settled"] and s.settle_log[-1]["reads"] == 2, s.settle_log
