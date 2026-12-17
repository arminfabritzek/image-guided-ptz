"""Real "settled" check instead of a fixed wait: motion smear can outlast the
stop (darkness, heavy stream compression, other cameras)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from image_guided_ptz import settle
from image_guided_ptz.session import Session

from test_mapping import _sim_rig


def _img(world, pan=5.0, tilt=-8.0, zoom=1.0):
    return world.render(pan, tilt, zoom)


@pytest.fixture(scope="module")
def world():
    return _sim_rig(seed=4).sim_camera.world


def test_compare_rules(world):
    a, b = _img(world), _img(world)  # same view, fresh noise
    assert settle.is_settled(settle.compare(a, b))
    assert not settle.is_settled(settle.compare(a, a.copy()))  # identical bytes: a cached snapshot
    assert not settle.is_settled(settle.compare(a, _img(world, pan=5.3)))  # still moving (a few px)
    smeared = cv2.GaussianBlur(a, (0, 0), 1.5)
    c = settle.compare(smeared, b)
    assert c["shift_px"] < 1.0 and not settle.is_settled(c)  # no shift, but the smear is still clearing
    h, w = a.shape[:2]
    zoom = cv2.warpAffine(b, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.01), (w, h), borderMode=cv2.BORDER_REFLECT)
    c = settle.compare(a, zoom)
    # zoom still running: the cells move apart about the centre (no common shift), the fit sees the zoom
    assert c["zoom_px"] > 1.0 and c["majority"] and not settle.is_settled(c)
    assert not settle.is_settled(settle.compare(b, smeared))  # refocus starting: sharp -> blurred is not settled either
    flat = np.full_like(a, 128)
    noisy = np.clip(flat + np.random.default_rng(0).normal(0, 1.0, a.shape), 0, 255).astype(np.uint8)
    assert settle.is_settled(settle.compare(flat, noisy))  # textureless: same image is enough


def _pulse_and_settle(rig, tmp_path, **session_kw):
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path, install_signals=False,
                 return_home=False, **session_kw) as s:
        s.settled_frame()
        s.pulse(pan=1, duration_ms=400)
        frame = s.settled_frame()
        pose = rig.sim_camera.true_pose()
        clean = rig.sim_camera.world.render(*pose)
        return s, frame, clean


@pytest.mark.parametrize("seed", [4, 1, 10, 12])
def test_settle_waits_out_latency_and_a_blur_tail(tmp_path, seed):
    # two smeared frames early in the tail can look alike; without SMEAR_SUSPECT_RATIO
    # seeds 1, 10 and 12 took a smeared frame with OpenCV 4, all four with OpenCV 5
    slow = dict(seed=seed, latency_s=0.6, blur_tail_s=0.8, blur_sigma=4.0)
    # legacy fixed wait: the frame is still smeared
    s, frame, clean = _pulse_and_settle(_sim_rig(**slow), tmp_path / "a", settle_s=0.5, settle_check=False)
    assert settle.sharpness(frame.image) < 0.8 * settle.sharpness(clean)
    # settled check with the same minimum: waits until the smear is gone, logs the time
    s, frame, clean = _pulse_and_settle(_sim_rig(**slow), tmp_path / "b", settle_s=0.5)
    entry = s.settle_log[-1]
    assert entry["settled"] and entry["seconds"] > 1.5 and entry["reads"] >= 3, entry
    assert settle.sharpness(frame.image) > 0.9 * settle.sharpness(clean)
    assert entry["last_pulse"]["pan"] == 1.0
    assert any(e["event"] == "settle" for e in s.events)


def test_settle_is_quick_on_a_fast_camera(tmp_path):
    s, frame, clean = _pulse_and_settle(_sim_rig(seed=4), tmp_path, settle_s=0.5)
    entry = s.settle_log[-1]
    assert entry["settled"] and entry["reads"] == 2 and entry["seconds"] < 1.2, entry


def test_timeout_is_not_settled_instead_of_moving_on(tmp_path):
    """A camera that keeps drifting after the stop never gives two matching frames."""
    rig = _sim_rig(seed=4)
    real_pulse = rig.driver.pulse

    def pulse_then_drift(*a, **kw):
        rec = real_pulse(*a, **kw)
        rig.sim_camera.start_motion(rig.clock.now(), 1, 0, 0, 1.0)  # keeps panning, never stopped
        return rec

    rig.driver.pulse = pulse_then_drift
    with pytest.raises(settle.NotSettled, match="not settled"):
        _pulse_and_settle(rig, tmp_path, settle_s=0.5, settle_max_extra_s=2.0)


def test_slowly_fading_smear_counts_as_settled_known_limit(tmp_path):
    """Documented limit: a smear that fades by less than 5 % sharpness per read
    (time constant 30 s) is not told apart from a settled image."""
    s, frame, clean = _pulse_and_settle(_sim_rig(seed=4, blur_tail_s=30.0, blur_sigma=4.0), tmp_path, settle_s=0.5)
    assert s.settle_log[-1]["settled"]
    assert settle.sharpness(frame.image) < 0.5 * settle.sharpness(clean)


def test_a_frozen_stream_never_counts_as_settled(tmp_path):
    rig = _sim_rig(seed=4)
    frozen = rig.frames.read()
    real_read = rig.frames.read
    calls = {"n": 0}

    def read():
        calls["n"] += 1
        return frozen if calls["n"] > 6 else real_read()  # the stream freezes after the session start

    rig.frames.read = read
    with pytest.raises(settle.NotSettled):
        _pulse_and_settle(rig, tmp_path, settle_s=0.5, settle_max_extra_s=1.5)


def test_aggregate_reports_settle_times_per_axis(tmp_path):
    s, _, _ = _pulse_and_settle(_sim_rig(seed=4, latency_s=0.6, blur_tail_s=0.8), tmp_path / "sess", settle_s=0.5)
    rep = settle.aggregate([tmp_path / "sess" / "journal.jsonl"])
    assert rep["all"]["n"] == len(s.settle_log) and rep["all"]["not_settled"] == 0
    assert rep["by_axis"]["pan"]["seconds_max"] > 1.0
