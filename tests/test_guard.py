"""External-motion guard: no alarm on degraded frames of a still camera
(on a real camera 6 of 8 zoomed sessions aborted), still alarms on a foreign move."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from image_guided_ptz import guard
from image_guided_ptz.session import SafetyAbort, Session
from image_guided_ptz.vision.align import FeatureAligner

from test_mapping import _sim_rig


def _degrade(img: np.ndarray, sigma: float = 2.6, seed: int = 0) -> np.ndarray:
    """Refocusing blur plus sensor/JPEG noise: features exist but stop matching."""
    rng = np.random.default_rng(seed)
    b = cv2.GaussianBlur(img, (0, 0), sigma).astype(np.float32)
    b += rng.normal(0, 5.0, size=b.shape).astype(np.float32)
    return np.clip(b, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def world():
    return _sim_rig(seed=11, start_zoom=3.5, start_tilt=-8.0).sim_camera.world


def test_degraded_frame_of_a_still_camera_is_not_motion(world):
    al = FeatureAligner()
    ref = world.render(5.0, -8.0, 3.5)
    cur = _degrade(world.render(5.0, -8.0, 3.5))
    assert not al.align(ref, cur).success  # the real-camera failure: no feature match
    assert guard.legacy_decide(al, ref, [cur, _degrade(world.render(5.0, -8.0, 3.5), seed=1)]) == "moved"
    v = guard.classify(al, ref, cur)
    assert v.state == "still" and v.evidence == "dense", v


@pytest.mark.parametrize("pose,zoom,expect", [
    ((5.6, -8.0), 3.5, "features"),  # small pan (~0.6 deg, ~6 % of the zoomed view)
    ((5.0, -8.0), 2.4, None),  # foreign zoom-out
    ((14.0, -8.0), 3.5, None),  # large pan: almost no overlap
])
def test_foreign_move_is_motion(world, pose, zoom, expect):
    al = FeatureAligner()
    ref = world.render(5.0, -8.0, 3.5)
    for cur in (world.render(*pose, zoom), _degrade(world.render(*pose, zoom))):
        v = guard.classify(al, ref, cur)
        assert v.state == "moved", v
        if expect and cur is not None and v.evidence == "features":
            assert v.details["shift_px"] > 2 * 2.5


def test_decide_needs_two_moved_in_a_row():
    S, M, I = (guard.GuardVerdict(x, "") for x in ("still", "moved", "inconclusive"))
    assert guard.decide([M, M]) == "moved"
    assert guard.decide([M, I, M]) == "inconclusive"
    assert guard.decide([I, M, M]) == "moved"
    assert guard.decide([M, S]) == "still"
    assert guard.decide([I, I, I]) == "inconclusive"


def test_session_survives_degraded_frames_and_aborts_on_a_foreign_move(tmp_path, monkeypatch):
    rig = _sim_rig(seed=11, start_zoom=3.5, start_tilt=-8.0)
    real_render = rig.sim_camera.world.render
    calls = {"n": 0}

    def flaky_render(pan, tilt, zoom, **kw):  # every third frame is a refocusing frame
        calls["n"] += 1
        img = real_render(pan, tilt, zoom, **kw)
        return _degrade(img, seed=calls["n"]) if calls["n"] % 3 == 0 else img

    monkeypatch.setattr(rig.sim_camera.world, "render", flaky_render)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 return_home=False) as s:
        for i in range(12):
            s.settled_frame()
            s.pulse(pan=1 if i % 2 else -1, duration_ms=150)
        assert not s.external_events
        s.settled_frame()
        seg = rig.sim_camera.start_motion(rig.clock.now(), 1, 0, 0, 1.0)  # someone else pans
        rig.clock.sleep(0.6)
        rig.sim_camera.stop_motion(seg, rig.clock.now())
        with pytest.raises(SafetyAbort, match="moved without our command"):
            s.pulse(pan=1, duration_ms=150)


def test_recorder_dumps_frames_and_injects_without_aborting(tmp_path):
    rig = _sim_rig(seed=11, start_zoom=3.5, start_tilt=-8.0)
    rec = guard.GuardRecorder(tmp_path / "rec", [guard.Injection(at_pulse=3, axis="pan", direction=1, duration_ms=600)])
    guard.ACTIVE_RECORDER = rec
    try:
        with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                     return_home=False) as s:
            for i in range(6):
                s.settled_frame()
                s.pulse(pan=1 if i % 2 else -1, duration_ms=150)
    finally:
        guard.ACTIVE_RECORDER = None
    rows = [json.loads(x) for x in (tmp_path / "rec" / "index.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and len(list((tmp_path / "rec").glob("check_*_ref.jpg"))) == 6
    inj = [r for r in rows if r["injected"]]
    assert len(inj) == 1 and inj[0]["new"] == "moved" and inj[0]["legacy"] == "moved"
    assert all(r["new"] == "still" for r in rows if not r["injected"])


def test_focus_breathing_is_not_motion_but_a_real_zoom_is(world):
    """Real recording, one check: after a zoom move the image scale drifted by
    1-2 % with a 3-6 px shift (autofocus breathing) and the old rule alarmed."""
    al = FeatureAligner()
    ref = world.render(5.0, -8.0, 3.5)
    breathing = guard.classify(al, ref, world.render(5.0, -8.0, 3.5 * 0.985))
    assert breathing.state != "moved", breathing
    real_zoom = guard.classify(al, ref, world.render(5.0, -8.0, 3.5 * 0.85))
    assert real_zoom.state == "moved", real_zoom


def test_low_inlier_match_is_not_trusted(world, monkeypatch):
    """A match with 8 inliers produced a bogus 158 px shift on the real camera."""
    al = FeatureAligner()
    ref = world.render(5.0, -8.0, 3.5)
    real = al.align

    def weak(a, b):
        import dataclasses

        return dataclasses.replace(real(a, b), inliers=8, pixel_dx=158.0)

    monkeypatch.setattr(al, "align", weak)
    cur = world.render(5.0, -8.0, 3.5)
    v = guard.classify(al, ref, cur)
    assert v.state == "still" and v.evidence == "stable majority", v
    # without a stable-majority verdict the weak match still is not trusted: the dense check decides
    from image_guided_ptz import settle

    monkeypatch.setattr(settle, "compare", lambda a, b: {"majority": None})
    v = guard.classify(al, ref, cur)
    assert v.state == "still" and v.evidence == "dense", v
