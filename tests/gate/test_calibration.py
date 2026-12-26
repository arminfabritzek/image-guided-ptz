from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from image_guided_ptz.clock import VirtualClock
from image_guided_ptz.drivers.simulated import SimCamera, SimulatedDriver, SimulatedFrameSource
from image_guided_ptz.motion_model import MotionModel, fit_axis
from image_guided_ptz.session import Session
from image_guided_ptz.stages.calibrate import Calibrator, fit_zoom, run_calibration
from image_guided_ptz.stages.common import Rig
from image_guided_ptz.vision.align import FeatureAligner


def _rig(small_world, clock=None, **overrides) -> Rig:
    params, world = small_world
    params = replace(params, **overrides)
    world.params = params
    cam = SimCamera(params, clock or VirtualClock(), world)
    return Rig(SimulatedDriver(cam, max_pulse_ms=2000), SimulatedFrameSource(cam), cam.clock, "sim", cam)


def test_fit_axis_rejects_outliers():
    windows = [0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.2]
    angles = [0.65, 1.3, 1.95, 3.25, 5.2, 7.8, 2.0]  # last one hit an end stop
    fit = fit_axis(windows, angles)
    assert fit.speed_dps == pytest.approx(6.5, rel=0.02)
    assert fit.n == 6


def test_quick_calibration_recovers_simulated_truth(small_world, tmp_path):
    rig = _rig(small_world, start_zoom=1.8, tilt_limits=(-55.0, 25.0))
    report = run_calibration(rig, quick=True, out=tmp_path / "cal", save_to=None)
    p = rig.sim_camera.params
    s = report["summary"]
    assert s["focal_px"] == pytest.approx(p.focal_wide, rel=0.02)
    assert s["tilt_offset_deg"] == pytest.approx(p.start_tilt, abs=0.5)
    assert s["start_zoom_estimate"] == pytest.approx(1.8, rel=0.05)
    for key in ("pan+", "pan-", "tilt+", "tilt-"):
        assert s["axes"][key]["speed_dps"] == pytest.approx(6.5, rel=0.05), key
    model = MotionModel.load(tmp_path / "cal" / "calibration.yaml")
    assert model.source == "calibration"
    pan, tilt, zoom = rig.sim_camera.true_pose()
    assert abs(pan - p.start_pan) < 0.5 and abs(tilt - p.start_tilt) < 0.5
    assert zoom == pytest.approx(1.8, rel=0.05)


def test_the_tele_stop_is_found_although_the_measured_scale_scatters(small_world, tmp_path):
    """Seen on Linux x86_64: at the tele stop the scale between two frames of the same view
    scattered by 1-4 %, never twice below 0.4 %. The loop ran through all its pulses and the
    scatter became the zoom speed (0.026 instead of 0.46 1/s), so every later zoom pulse was
    far too long and the zoom table stayed empty."""
    import math

    rig = _rig(small_world, zoom_max=4.0)
    p = rig.sim_camera.params
    scatter = [1.0177, 1.0397, 0.9753, 1.0194, 0.9900]  # step sizes of that run

    class ScatteringAligner(FeatureAligner):
        n = 0

        def align(self, a, b, **kw):
            r = super().align(a, b, **kw)
            if r.scale and rig.sim_camera.true_pose()[2] > p.zoom_max - 1e-6 and abs(math.log(r.scale)) < 0.01:
                self.n += 1
                r = replace(r, scale=scatter[self.n % len(scatter)])
            return r

    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s",
                 install_signals=False, return_home=False) as s:
        cal = Calibrator(s, tmp_path)
        cal.aligner = ScatteringAligner()
        cal.frame = s.settled_or_new()
        res = cal.zoom_to_stop(1, 1500, max_pulses=30)
        assert cal.aligner.n >= 1
    assert res["reached_stop"] and res["pulses"] <= 12, [c["scale"] for c in res["chain"]]
    assert math.exp(res["total_ln_scale"]) == pytest.approx(p.zoom_max, rel=0.1)
    zf, _ = fit_zoom(res["chain"], [], 0.0)
    assert zf.rate_in == pytest.approx(p.zoom_rate, rel=0.2)


def test_a_slowing_zoom_is_not_taken_for_the_tele_stop():
    """Zoom steps of two real SV3C setups (window s, ln scale): the zoom slows down towards
    the stop, and its last moving step (13 % of the median speed) must still count."""
    from image_guided_ptz.stages.calibrate import _tele_stall_ln

    for steps in ([(1.516, 0.4799), (1.519, 0.599), (1.518, 0.6458), (1.519, 0.3131), (1.520, 0.0735)],
                  [(0.631, 0.167), (1.354, 0.4728), (1.029, 0.41), (0.911, 0.3546), (0.928, 0.3671), (0.916, 0.1865),
                   (1.529, 0.1575)]):
        chain = [{"window_s": w, "scale": 2.718281828 ** ln} for w, ln in steps]
        for k in range(1, len(chain) + 1):
            assert steps[k - 1][1] > _tele_stall_ln(chain[:k])
        assert _tele_stall_ln(chain + [{"window_s": 1.525, "scale": 1.0001}]) > 0.0001


class _TurnClock:
    """Virtual time for two threads: exactly one of them runs, and time moves on to the next
    waiting one when it waits. The timing test reads frames in a second thread; on the real
    clock the machine's load decided how many frames it got and when."""

    def __init__(self):
        self._t, self._members = 0.0, [threading.current_thread()]
        self._until: dict[threading.Thread, float] = {}
        self._turn = self._members[0]
        self._changed = threading.Condition()

    def now(self) -> float:
        return self._t

    def _wait(self, me):
        assert self._changed.wait_for(lambda: self._turn is me, timeout=60)

    def _next(self):
        if self._members and set(self._until) == set(self._members):
            self._turn = min(self._members, key=self._until.__getitem__)  # a tie: who came first
            self._t = max(self._t, self._until.pop(self._turn))
            self._changed.notify_all()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            me = threading.current_thread()
            with self._changed:
                self._until[me] = self._t + seconds
                self._next()
                self._wait(me)

    def join_in(self, thread):
        with self._changed:
            self._members.append(thread)
            self._until[thread] = self._t

    def leave(self, thread):
        with self._changed:
            self._members.remove(thread)
            self._next()

    def threads(self):
        """Stands in for the module ``threading`` where the second thread is started."""
        clock = self

        class Thread(threading.Thread):
            def start(self):
                clock.join_in(self)
                super().start()

            def run(self):
                with clock._changed:
                    clock._wait(self)
                try:
                    super().run()
                finally:
                    clock.leave(self)

            def join(self, timeout=None):
                me = threading.current_thread()
                clock.leave(me)
                super().join(60)
                assert not self.is_alive()
                clock._members.append(me)
                clock._turn = me

        return SimpleNamespace(Thread=Thread, Event=threading.Event)


def test_timing_test_measures_delay_and_speed(small_world, tmp_path, monkeypatch):
    from image_guided_ptz.stages import calibrate as cal_mod

    clock = _TurnClock()
    monkeypatch.setattr(cal_mod, "threading", clock.threads())
    rig = _rig(small_world, clock=clock, latency_s=0.2, read_time_s=0.03)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s",
                 install_signals=False, still_wait_s=0.3) as s:
        cal = Calibrator(s, tmp_path)
        t = cal.timing_test("pan", 1, 600)
    assert t["ok"], {k: v for k, v in t.items() if k != "series"}
    # 0.6 s before the pulse, 0.6 s of it, 2 s after it, a frame every 0.03 s: all of them seen
    assert t["matched"] == t["frames"] >= 100
    # onset = rtt/2 + start delay + latency (+ frame quantization)
    assert 0.2 < t["onset_after_move_s"] < 0.5
    # pixel speed at wide zoom: 6.5 deg/s * f(px/deg)
    f = rig.sim_camera.params.focal_wide
    assert t["speed_px_s"] == pytest.approx(6.5 * f * 3.14159 / 180, rel=0.15)


def test_calibration_backs_off_from_end_stop(small_world, tmp_path):
    """Start at the upper tilt stop (like the SV3C): up pulses must be detected and undone."""
    rig = _rig(small_world, start_tilt=-8.0, tilt_limits=(-55.0, -7.0))
    report = run_calibration(rig, quick=True, out=tmp_path / "cal", save_to=None)
    flagged = [m for m in report["measurements"] if m["end_stop"]]
    assert all(m["axis"] == "tilt" and m["direction"] == 1 for m in flagged)
    assert report["summary"]["axes"]["tilt-"]["speed_dps"] == pytest.approx(6.5, rel=0.08)
    pan, tilt, _ = rig.sim_camera.true_pose()
    assert abs(tilt - (-7.0)) < 1.5 and abs(pan) < 1.0




@pytest.mark.parametrize("blocked_dir", [1, -1])
def test_big_moves_stay_balanced_when_the_stop_blocks_one_direction(small_world, tmp_path, monkeypatch, blocked_dir):
    """A check run (SV3C, home at the upper tilt stop): after step 4 tilt-up was
    blocked from 80 ms on; the big moves then drove down 2 x 2 s, broke off at the blocked
    up move and left the camera ~25 deg below its start view. The block is forced for the
    big moves only (the simulator never drifts into the stop like the SV3C did; step 4
    keeps its speed samples, as on the camera). Blocked down: the big moves go up first
    and hit the simulator's real upper stop at 0 deg."""
    from image_guided_ptz.stages import calibrate as cal_mod

    real_blocked = cal_mod.Calibrator.blocked
    monkeypatch.setattr(cal_mod.Calibrator, "blocked",
                        lambda self, axis, direction, duration_ms=0:
                        (axis == "tilt" and direction == blocked_dir and duration_ms >= 2000)
                        or real_blocked(self, axis, direction, duration_ms))
    rig = _rig(small_world, start_tilt=-8.0, tilt_limits=(-55.0, 0.0))
    report = run_calibration(rig, quick=True, out=tmp_path / "cal", save_to=None, zoom_table=False)
    big_tilt = [m for m in report["measurements"] if m["axis"] == "tilt" and m["extra"].get("big")]
    away = [m for m in big_tilt if m["direction"] == -blocked_dir and m["kind"] != "backoff"]
    back = [m for m in big_tilt if m["direction"] == blocked_dir]
    if blocked_dir > 0:
        assert len(away) == 2 and len(back) == 2, [(m["direction"], m["kind"]) for m in big_tilt]
    else:  # the first move up hits the stop at 0 deg, is backed off, nothing to undo
        assert len(away) == 1 and away[0]["end_stop"] and not back, [(m["direction"], m["kind"]) for m in big_tilt]
    p = rig.sim_camera.params
    assert report["summary"]["focal_px"] == pytest.approx(p.focal_wide, rel=0.03)
    assert report["return_home"]["ok"], report["return_home"]
    _, tilt, zoom = rig.sim_camera.true_pose()
    assert abs(tilt - (-8.0)) < 0.5 and zoom < 1.05


def test_a_lost_return_does_not_undo_zoom_pulses_that_hit_the_wide_stop(small_world, tmp_path, monkeypatch):
    """A check run: the start view was at the wide stop; step 2's zoom-out pulses
    changed nothing, but a lost return dead-reckoned them back as a 3x zoom-in. Once the
    zoom-out chain reached the stop the session knows its zoom (1x) and its wide frame."""
    import dataclasses

    from image_guided_ptz.stages import calibrate as cal_mod

    real_return = cal_mod.return_home

    def lost_first(session, model):
        real_align = session.aligner.align
        calls = {"n": 0}

        def align(a, b, **kw):
            calls["n"] += 1
            r = real_align(a, b, **kw)
            return dataclasses.replace(r, success=False, quality=0.0) if calls["n"] == 1 else r

        session.aligner.align = align
        return real_return(session, model)

    monkeypatch.setattr(cal_mod, "return_home", lost_first)
    rig = _rig(small_world, start_zoom=1.0)
    cam = rig.sim_camera
    seen = {"zoom_max": 1.0, "dr_zoom": 0}
    real_pulse = rig.driver.pulse

    def spy(*a, **kw):
        rec = real_pulse(*a, **kw)
        seen["zoom_max"] = max(seen["zoom_max"], cam.true_pose()[2])
        return rec

    rig.driver.pulse = spy
    report = run_calibration(rig, quick=True, out=tmp_path / "cal", save_to=None, zoom_table=False)
    rh = report["return_home"]
    assert not (rh.get("dead_reckoning") or {}).get("net_ln_zoom"), rh.get("dead_reckoning")
    assert seen["zoom_max"] < 1.05, seen
    assert rh["ok"], rh
    assert cam.true_pose()[2] < 1.05


def _steps(*lns, window=1.5):
    import math

    return [{"window_s": window, "scale": math.exp(ln)} for ln in lns]


def test_the_tele_stop_limit_has_a_ceiling():
    """One wrong match can fake a very high zoom rate; a tenth of that is still a real step."""
    from image_guided_ptz.stages.calibrate import TELE_STALL_MAX_LN, _tele_stall_ln

    assert _tele_stall_ln(_steps(2.5, 0.1)) == TELE_STALL_MAX_LN < 0.1


def test_the_tele_rule_does_not_end_a_zoom_out(small_world, tmp_path):
    """Zooming out the wide stop is exact (0.4 %); a slow last stretch still moves."""
    import math

    rig = _rig(small_world, start_zoom=3.0)
    scales = [0.6, 0.6, 0.6, 0.97, 0.97, 0.97, 1.0, 1.0]

    class Scripted(FeatureAligner):
        n = 0

        def align(self, a, b, **kw):
            r = replace(super().align(a, a, **kw), scale=scales[min(self.n, len(scales) - 1)])
            self.n += 1
            return r

    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s",
                 install_signals=False, return_home=False) as s:
        cal = Calibrator(s, tmp_path)
        cal.aligner = Scripted()
        cal.frame = s.settled_or_new()
        res = cal.zoom_to_stop(-1, 1500, max_pulses=30)
    assert [c["scale"] for c in res["chain"]] == scales
    assert res["total_ln_scale"] == pytest.approx(sum(math.log(x) for x in scales))


def test_steps_at_the_tele_stop_are_no_zoom_speed():
    chain = _steps(0.5, 0.5) + [{**c, "stalled": True} for c in _steps(0.03, 0.02, 0.04, 0.03)]
    assert fit_zoom(chain, [], 0.0)[0].rate_in == pytest.approx(0.5 / 1.5, rel=0.05)
