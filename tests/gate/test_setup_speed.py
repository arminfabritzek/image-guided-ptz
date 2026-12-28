"""The setup gets faster without measuring less: short waits that the pictures justify,
pictures searched for features once, searches that begin where the camera should be."""

from __future__ import annotations

import json
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from image_guided_ptz import settle, testing
from image_guided_ptz.clock import RealClock
from image_guided_ptz.drivers.simulated import SimCamera, SimulatedDriver, SimulatedFrameSource, small_test_params
from image_guided_ptz.mapping import KeyframeMap
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.stages import localize as lz
from image_guided_ptz.stages import setup as st
from image_guided_ptz.stages import setup_drive
from image_guided_ptz.stages.calibrate import Calibrator
from image_guided_ptz.stages.setup import SetupConfig, run_setup
from image_guided_ptz.stages.setup_drive import LOOK_WAIT_MIN_S, LookSession, look_wait_s, picture_delay_s
from image_guided_ptz.vision.align import FEATURES_KEPT, FeatureAligner

from test_mapping import _sim_rig

SIM = dict(seed=3, start_zoom=1.0, tilt_limits=(-45.0, 0.0), pan_limits=(-80.0, 80.0), start_tilt=0.0)


# ------------------------------------------------------------- features kept
def test_a_picture_is_searched_for_features_once(small_world, monkeypatch):
    _, world = small_world
    aligner = FeatureAligner()
    searched = []
    real = FeatureAligner._detect
    monkeypatch.setattr(FeatureAligner, "_detect", lambda self, img: searched.append(1) or real(self, img))
    a, b, c = (world.render(p, -8.0, 1.0) for p in (0.0, 3.0, 6.0))
    first = aligner.align(a, b)
    second = aligner.align(b.copy(), c)  # as after the next pulse: the last picture is the reference now
    assert len(searched) == 3
    fresh = FeatureAligner()
    assert first.to_dict() == fresh.align(a, b).to_dict()
    assert second.to_dict() == fresh.align(b, c).to_dict()


def test_a_changed_picture_is_searched_again_and_old_ones_are_dropped(small_world):
    _, world = small_world
    aligner = FeatureAligner()
    img = world.render(0.0, -8.0, 1.0)
    before = aligner.extract(img)
    img[:, :200] = 0  # drawn into the same array
    assert len(aligner.extract(img)) != len(before)
    for k in range(FEATURES_KEPT + 3):
        aligner.extract(np.full_like(img, k))
    assert len(aligner._kept) == FEATURES_KEPT


# --------------------------------------------------------------- the wait
def test_the_wait_follows_the_picture_delay_not_one_late_still_time():
    # the timings of a real setup: one of four moves was still only after 1.76 s
    timing = [{"onset_after_move_s": 0.379, "still_after_stop_s": 0.588}, {"onset_after_move_s": 0.354, "still_after_stop_s": 0.537},
              {"onset_after_move_s": 0.440, "still_after_stop_s": None}, {"onset_after_move_s": 0.459, "still_after_stop_s": 1.758}]
    assert picture_delay_s(timing) == 0.459
    assert look_wait_s(0.459, 1.758) == pytest.approx(0.559)
    assert look_wait_s(0.1, 1.5) == LOOK_WAIT_MIN_S
    assert look_wait_s(2.0, 1.5) == 1.5  # never longer than before
    # nothing measured, or one value only: the wait stays as it was
    assert picture_delay_s(timing[:1]) is None and picture_delay_s([{"ok": False}]) is None
    assert look_wait_s(None, 1.758) == 1.758


def _session(tmp_path, *, delay, **sim):
    rig = _sim_rig(seed=4, **sim)
    p = rig.sim_camera.params
    model = MotionModel.prior(p.width, p.height)
    model.notes = {"settle_s": 1.76, **({} if delay is None else {"picture_delay_s": delay})}
    return rig, LookSession.for_model(rig.driver, rig.frames, name="t", clock=rig.clock, model=model, return_home=False,
                                      out_dir=tmp_path / "s", install_signals=False)


@pytest.mark.parametrize("latency", [0.25, 0.6, 1.2])
def test_a_short_wait_still_ends_on_a_picture_of_the_new_view(tmp_path, latency):
    rig, session = _session(tmp_path, delay=latency + 0.05, latency_s=latency)
    with session as s:
        for ms, d in ((80, 1), (80, 1), (600, 1), (80, -1), (1500, -1)):
            s.pulse(pan=d, duration_ms=ms)
            stopped = rig.clock.now()
            frame = s.settled_frame()
            pan = rig.sim_camera.pose_at(frame.t_received - latency)[0]
            assert pan == pytest.approx(rig.sim_camera.true_pose()[0], abs=0.02)
            assert rig.clock.now() - stopped < max(1.76, latency + 0.15) + settle.INTERVAL_S + 0.2
        assert s.settle_log[0]["min_s"] == pytest.approx(min(1.76, max(LOOK_WAIT_MIN_S, latency + 0.15)))


class LatePictures(SimulatedFrameSource):
    """The pictures fall behind by ``extra`` seconds for a while, then catch up."""

    extra = 0.0
    since = math.inf
    hold = 0.0

    def lag(self, t):
        # pictures come slowly while the delay grows (0.7 s per second), and fast afterwards
        full = self.since + self.extra / 0.7 + self.hold
        return max(0.0, min(self.extra, 0.7 * (t - self.since), self.extra - 2.0 * (t - full)))

    def read(self):
        frame = super().read()
        t = frame.t_received - self.camera.params.latency_s - self.lag(frame.t_received)
        pose = self.camera.pose_at(t)
        self.shown = {**getattr(self, "shown", {}), frame.seq: t}
        frame.image = self.camera.world.render(*pose, t=t)
        return frame


@pytest.mark.parametrize("moment", [-3.0, -1.0, 0.0])  # when the delay begins to grow, before the pulse
@pytest.mark.parametrize("extra", [0.8, 1.2, 1.5])
def test_no_picture_from_before_the_pulse_is_taken_for_its_result(tmp_path, extra, moment):
    """The delay was measured, then the network gets slow: two old pictures look still."""
    rig = _sim_rig(seed=4, latency_s=0.3)
    source = rig.frames = LatePictures(rig.sim_camera)
    p = rig.sim_camera.params
    model = MotionModel.prior(p.width, p.height)
    model.notes = {"settle_s": 1.76, "picture_delay_s": 0.41}
    with LookSession.for_model(rig.driver, rig.frames, name="t", clock=rig.clock, model=model, return_home=False,
                               out_dir=tmp_path / "s", install_signals=False) as s:
        assert s.look_s < 0.6
        for axis, d in (("pan", 1), ("pan", 1), ("tilt", -1), ("pan", -1)):
            s.settled_or_new()
            source.extra, source.since, source.hold = extra, rig.clock.now(), 4.0
            rig.clock.sleep(-moment)
            s.guard_external = False  # its look costs time in which the delay goes on growing
            s.pulse(duration_ms=80, **{axis: d})
            sent = s.pulses[-1].t_stop_ack
            frame = s.settled_frame()
            assert source.shown[frame.seq] > sent, (axis, d, source.shown[frame.seq] - sent)
            rig.clock.sleep(12.0)  # the pictures have caught up
            s.settled_frame()


@pytest.mark.parametrize("matched, still_check_px, moved", [
    (1.5, 1.5, False),  # sway in the wind: the still check alone would call it a move
    (0.0, 20.0, False),  # the matched features count alone
    (12.0, 0.0, True),
    (None, 1.5, False),  # nothing matched: the still check decides, by the same distance
    (None, 12.0, True),
])
def test_a_camera_that_sways_has_not_shown_the_move(monkeypatch, matched, still_check_px, moved):
    picture = testing.plain()
    result = SimpleNamespace(success=matched is not None, pixel_dx=matched, pixel_dy=None if matched is None else 0.0)
    monkeypatch.setattr(setup_drive.settle, "compare", lambda before, after: {"shift_px": still_check_px})
    monkeypatch.setattr(setup_drive.settle, "verdict", lambda c: "moving")
    aligner = SimpleNamespace(align=lambda before, after: result)
    assert setup_drive.shows_the_move(picture, picture, aligner) is moved


def test_a_pulse_that_moves_nothing_gets_the_full_wait_and_two_pulses_do_too(tmp_path):
    rig, session = _session(tmp_path, delay=0.3, tilt_limits=(-45.0, -8.0), start_tilt=-8.0)
    with session as s:
        s.pulse(pan=1, duration_ms=300)
        s.settled_frame()
        s.pulse(tilt=1, duration_ms=80)  # at the end stop
        stopped = s.pulses[-1].t_stop_ack
        s.settled_frame()
        assert rig.clock.now() - stopped >= 1.76
        s.pulse(pan=1, duration_ms=300)
        s.pulse(pan=1, duration_ms=80)  # the picture before shows only that one of them moved it
        s.settled_frame()
        assert s.settle_log[-1]["min_s"] == 1.76


def test_the_full_wait_stays_after_a_zoom_pulse_and_without_a_measured_delay(tmp_path):
    _, session = _session(tmp_path / "a", delay=0.3)
    with session as s:
        s.pulse(zoom=1, duration_ms=300)
        s.pulse(pan=1, duration_ms=300)  # the zoom pulse has not been waited for yet
        s.settled_frame()
        s.pulse(pan=1, duration_ms=300)
        s.settled_frame()
        assert [e["min_s"] for e in s.settle_log] == pytest.approx([1.76, 0.4])
    _, session = _session(tmp_path / "b", delay=None)
    with session as s:
        s.pulse(pan=1, duration_ms=300)
        s.settled_frame()
        assert s.settle_log[0]["min_s"] == 1.76


def test_the_full_wait_follows_a_pulse_that_failed(tmp_path, monkeypatch):
    """It is not on the list of pulses, but the camera may have moved or zoomed."""
    rig, session = _session(tmp_path, delay=0.3)
    with session as s:
        real = rig.driver.pulse

        def failing(*a, **kw):
            real(*a, **kw)
            raise ConnectionError("lost")

        monkeypatch.setattr(rig.driver, "pulse", failing)
        with pytest.raises(ConnectionError):
            s.pulse(zoom=1, duration_ms=300)
        monkeypatch.setattr(rig.driver, "pulse", real)
        s.guard_external = False  # as on the way home; otherwise the setup stops here
        s.pulse(pan=1, duration_ms=300)
        s.settled_frame()
        s.pulse(pan=1, duration_ms=300)
        s.settled_frame()
        assert [e["min_s"] for e in s.settle_log] == pytest.approx([1.76, 0.4])


def test_a_view_that_never_settles_is_given_up_at_the_same_time_as_before(tmp_path, monkeypatch):
    rig, session = _session(tmp_path, delay=0.3)
    monkeypatch.setattr(settle, "is_settled", lambda *a, **kw: False)
    with session as s:
        s.pulse(pan=1, duration_ms=300)
        t = rig.clock.now()
        with pytest.raises(settle.NotSettled):
            s.settled_frame()
        assert rig.clock.now() - t == pytest.approx(1.76 + settle.MAX_EXTRA_S, abs=0.5)
        assert s.settle_max_extra_s is None


def test_a_picture_that_may_be_smeared_gets_the_full_wait(tmp_path):
    """A blur that clears over many seconds: two early pictures are blurred alike."""
    sharp = {}
    for delay in (0.3, None):
        rig, session = _session(tmp_path / str(delay), delay=delay, blur_tail_s=4.0)
        with session as s:
            s.pulse(pan=1, duration_ms=800)
            t = rig.clock.now()
            sharp[delay] = settle.sharpness(s.settled_frame().image)
            assert rig.clock.now() - t >= 1.76
    assert sharp[0.3] >= 0.8 * sharp[None]


def test_pictures_that_are_kept_are_taken_after_the_full_wait(tmp_path):
    rig, session = _session(tmp_path, delay=0.3)
    with session as s:
        s.pulse(pan=1, duration_ms=300)
        stopped = s.pulses[-1].t_stop_ack
        quick = s.settled_frame()
        kept = s.rested_frame()
        assert quick.t_received - stopped < 1.76 <= kept.t_received - stopped
        assert s.rested_frame() is kept


def test_the_calibration_measures_the_picture_delay():
    """On the real clock: the measurement needs a reader beside the pulse."""
    params = small_test_params(latency_s=0.3, start_delay_s=0.06)
    cam = SimCamera(params, RealClock())
    from image_guided_ptz.session import Session
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp, \
            Session(SimulatedDriver(cam), SimulatedFrameSource(cam), name="t", clock=cam.clock, return_home=False,
                    out_dir=Path(tmp), install_signals=False, still_wait_s=0.2) as s:
        cal = Calibrator(s, Path(tmp))
        delay = picture_delay_s([cal.timing_test("pan", d, 600) for d in (1, -1)])
    assert delay is not None and 0.3 < delay < 0.8


# ------------------------------------------------------------ whole setups
def _timing(self, axis, direction, duration_ms):
    """What ``timing_test`` gives on a real clock, with one late still time as on a real camera."""
    p = self.s.driver.camera.params
    self.s.pulse(duration_ms=duration_ms, note="cal:timing", **{axis: direction})
    self.last_dir[axis] = direction
    self.frame = None
    return {"ok": True, "axis": axis, "direction": direction, "onset_after_move_s": p.latency_s + p.start_delay_s + 0.05,
            "still_after_stop_s": 1.76 if (axis, direction) == ("tilt", 1) else p.latency_s + p.coast_s, "speed_px_s": None}


@pytest.fixture(scope="module")
def two_step_setup(tmp_path_factory):
    """A setup without the zoom measurement, then the zoom measurement alone."""
    tmp = tmp_path_factory.mktemp("setup")
    counts: dict[str, int] = {}
    stage = ["-"]
    waits: list[float] = []
    out: dict = {"counts": counts, "waits": waits, "data": tmp / "data"}
    with pytest.MonkeyPatch.context() as mp:
        import image_guided_ptz.session as session_mod
        import image_guided_ptz.stages.common as common_mod
        import image_guided_ptz.stages.goto as goto_mod
        import image_guided_ptz.stages.map_extend as extend_mod
        import image_guided_ptz.stages.setup_drive as drive_mod

        mp.setattr(session_mod, "SESSIONS_DIR", tmp / "sessions")
        mp.setattr(common_mod, "REPORTS_DIR", tmp / "reports")
        mp.setattr(Calibrator, "timing_test", _timing)
        real = lz.localize
        real_settled = LookSession.settled_frame

        def settled(self, seconds=None):
            frame = real_settled(self, seconds)
            if self.name == "setup-home":
                out.setdefault("home_waits", []).append(self.settle_log[-1]["min_s"])
            return frame

        mp.setattr(LookSession, "settled_frame", settled)

        def counting(m, aligner, image, **kw):
            if kw.get("prior") is None:
                counts[stage[0]] = counts.get(stage[0], 0) + 1
            return real(m, aligner, image, **kw)

        for mod in (goto_mod, extend_mod, drive_mod, st):
            mp.setattr(mod, "localize", counting)
        for name in st.STAGES:
            fn = getattr(st.SetupRunner, f"stage_{name}")

            def staged(self, fn=fn, name=name):
                stage[0] = name
                return fn(self)

            mp.setattr(st.SetupRunner, f"stage_{name}", staged)
        rig = _sim_rig(**SIM)
        out["rig"] = rig
        cfg = dict(data_dir=tmp / "data", report_dir=tmp / "rep", sim=True)
        out["first"] = run_setup(rig, SetupConfig(**cfg, skip_zoom=True))
        out["first_seconds"] = rig.clock.now()
        out["first_model"] = MotionModel.load(tmp / "data" / "calibration.yaml")
        out["first_report"] = (tmp / "rep" / "setup_report.md").read_text()
        out["first_counts"] = dict(counts)
        out["second"] = run_setup(rig, SetupConfig(**cfg, redo_zoom=True))
        out["model"] = MotionModel.load(tmp / "data" / "calibration.yaml")
        out["state"] = json.loads((tmp / "data" / "setup_state.json").read_text())
    return out


def test_without_the_zoom_measurement_the_map_is_ready_and_zoomed_places_are_blocked(two_step_setup):
    r = two_step_setup
    assert r["first"]["status"] == "done"
    v = r["first"]["verdict"]
    assert v["result"] == "ZOOM_INCOMPLETE" and not v["reasons"]  # never a PASS
    assert "--skip-zoom" in v["warnings"][0] and "--redo-zoom" in v["warnings"][0]
    assert "Not measured" in r["first_report"]
    mdl = r["first_model"]
    assert mdl.zoom_blocked_reason(1.0) is None
    assert mdl.zoom_blocked_reason(2.0) and mdl.zoom_blocked_reason(3.8)
    assert mdl.zoom_table_status()["missing"] == list(st_levels())


def st_levels():
    from image_guided_ptz.stages.zoomcheck import ZOOM_SPEED_LEVELS

    return ZOOM_SPEED_LEVELS


def test_the_zoom_measurement_can_follow_later_on_its_own(two_step_setup):
    r = two_step_setup
    assert r["second"]["verdict"]["result"] == "PASS", r["second"]["verdict"]
    assert r["model"].zoom_blocked_reason(3.8) is None
    stages = r["state"]["stages"]
    assert [stages[n]["attempts"] for n in ("map", "localization", "selfcheck")] == [1, 1, 1]  # nothing else ran again


def test_the_setup_searches_the_whole_map_only_where_the_position_is_unknown(two_step_setup):
    counts = two_step_setup["counts"]
    # before: 14 in the self-check of such a setup, 4 at home, 4 or more for the zoom
    assert counts.get("selfcheck", 0) <= 3  # the blind move at its end has to be found on the whole map
    assert counts.get("selfcheck", 0) >= 1
    assert counts.get("home", 0) <= 1 and counts.get("zoom", 0) <= 2


def test_the_home_picture_is_taken_after_the_full_wait(two_step_setup):
    import cv2

    home = cv2.imread(str(two_step_setup["data"] / "views" / "home.jpg"))
    assert home is not None
    waits = two_step_setup["home_waits"]
    assert waits and waits[-1] == pytest.approx(1.76)  # the last look of the stage is the picture kept


def test_the_measured_delay_is_kept_for_the_later_stages(two_step_setup):
    notes = two_step_setup["model"].notes
    assert notes["settle_s"] == pytest.approx(1.76)  # as before, for all other drives
    p = two_step_setup["rig"].sim_camera.params
    assert notes["picture_delay_s"] == pytest.approx(p.latency_s + p.start_delay_s + 0.05)


# ----------------------------------------------------- leave-one-out test
def test_the_leave_one_out_test_gives_the_same_result_with_several_workers(two_step_setup):
    def run(workers):
        ev = lz.evaluate_map(KeyframeMap.load(two_step_setup["data"] / "map"), seed=1, sample=8, workers=workers)
        for row in ev["rows"]:
            row["global"].pop("seconds")
            row["local"].pop("seconds")
        return json.dumps(ev["rows"])

    assert run(1) == run(4)


def test_the_leave_one_out_test_queues_no_pictures(two_step_setup, monkeypatch):
    queued = []

    class Watching(lz.ThreadPoolExecutor):
        def submit(self, fn, *a, **kw):
            queued.append([type(x) for x in a])
            return super().submit(fn, *a, **kw)

    monkeypatch.setattr(lz, "ThreadPoolExecutor", Watching)
    lz.evaluate_map(KeyframeMap.load(two_step_setup["data"] / "map"), sample=3)
    assert len(queued) == 3 and not any(np.ndarray in q for q in queued)


def test_a_stop_ends_the_leave_one_out_test_at_the_next_pair(two_step_setup, monkeypatch):
    m = KeyframeMap.load(two_step_setup["data"] / "map")
    pairs = []
    real = FeatureAligner._match

    def slow(self, ref, cur):
        pairs.append(time.monotonic())
        time.sleep(0.05)
        return real(self, ref, cur)

    monkeypatch.setattr(FeatureAligner, "_match", slow)
    stopped = []

    class Stopping(lz.ThreadPoolExecutor):
        def submit(self, *a, **kw):
            if len(pairs) >= 3:
                stopped.append(time.monotonic())
                raise KeyboardInterrupt
            time.sleep(0.1)
            return super().submit(*a, **kw)

    monkeypatch.setattr(lz, "ThreadPoolExecutor", Stopping)
    with pytest.raises(KeyboardInterrupt):
        lz.evaluate_map(m, workers=2)
    assert time.monotonic() - stopped[0] < 1.0
    assert len(pairs) < len(m.keyframes)
