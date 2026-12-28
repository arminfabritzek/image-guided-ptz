"""Fewer looks on the way: the same end, with fewer searches of the whole map and fewer waits."""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import image_guided_ptz.control as control_mod
import image_guided_ptz.mapping as mapping_mod
import image_guided_ptz.stages.goto as goto_mod
import image_guided_ptz.stages.restore as restore_mod
from image_guided_ptz import geometry as geo
from image_guided_ptz import testing
from image_guided_ptz.control import QUICK_ZOOM_MAX_SERIES, return_home, zoom_to_stop
from image_guided_ptz.mapping import LocalizationResult, localize
from image_guided_ptz.places import target_from_pose
from image_guided_ptz.session import Cancelled, Preempted, Session
from image_guided_ptz.stages.recover import recover_last_session
from image_guided_ptz.vision.align import FeatureAligner

from test_goto_benchmark import _true_model
from test_places_sim import _rig
from test_wide_start import CAMERA, START_PAN, TILTS, _is_right, runner, wide_map  # noqa: F401 - fixtures

END_STOPS = ["camera", "motor"]
WHOLE_MAP_S = 15.0  # one frame against a map of 80 views on a small network storage device


def _slow_map(monkeypatch, rig):
    """The whole-map searches; each takes as long as on a small computer."""
    whole = []
    real = goto_mod.localize

    def localize_slowly(*a, **k):
        if k.get("prior") is None:
            whole.append(rig.sim_camera.true_pose())
            rig.clock.sleep(WHOLE_MAP_S)
        return real(*a, **k)

    monkeypatch.setattr(goto_mod, "localize", localize_slowly)
    return whole


@pytest.mark.parametrize("end_stop", END_STOPS)
@pytest.mark.parametrize("hint", [None, (-80.0, -8.0)])
def test_home_from_far_below_the_map_searches_the_whole_map_seldom(runner, monkeypatch, end_stop, hint):  # noqa: F811
    # turned down by hand (a hint is wrong then), and nothing to recognise down there
    rig = _rig(start_pan=START_PAN, start_tilt=-58.0, tilt_limits=TILTS, end_stop_model=end_stop,
               zoom_blind_region=(START_PAN, -75.0, 45.0, 0.9))
    if hint:
        runner._remember_pose(*hint, 1.0, "test")
    whole = _slow_map(monkeypatch, rig)
    t0 = rig.clock.now()
    res = runner.go_home(rig)
    assert res["ok"], res
    pan, tilt = runner.home_view().wide_pose
    assert _is_right(SimpleNamespace(success=True, pan=pan, tilt=tilt), rig, runner.m)
    print("whole", len(whole), "seconds", rig.clock.now() - t0)
    assert len(whole) <= 6 and rig.clock.now() - t0 < 150, (len(whole), rig.clock.now() - t0)


def _zoom_out(rig, model, **kw):
    with Session(rig.driver, rig.frames, name="test", clock=rig.clock, return_home=False, **kw) as s:
        t0 = rig.clock.now()
        return zoom_to_stop(s, -1, quick=model), s, rig.clock.now() - t0


@pytest.mark.parametrize("end_stop", END_STOPS)
@pytest.mark.parametrize("zoom", [2.0, 4.5])
def test_from_strong_zoom_most_of_the_way_out_goes_in_one_series(runner, end_stop, zoom):  # noqa: F811
    rig = _rig(start_pan=START_PAN, start_zoom=zoom, tilt_limits=TILTS, end_stop_model=end_stop)
    res, s, _ = _zoom_out(rig, runner.model)
    assert res["reached_stop"] and rig.sim_camera.true_pose()[2] == pytest.approx(1.0, abs=1e-6)
    assert s.zoom_estimate == 1.0
    assert s.start_zoom_estimate == pytest.approx(zoom, rel=0.05)  # from a match, for a recovery
    assert [e["value"] for e in s.events if e["event"] == "start_zoom"] == [pytest.approx(zoom, rel=0.05)]
    assert len(s.settle_log) <= 4, "one step, one series, two pulses at the stop"
    assert res["quick_series"] == 1
    assert max(p.duration_ms for p in s.pulses) <= 1500, "Stop must not wait longer than with the usual steps"


def test_at_the_wide_stop_nothing_pushes_in_a_series(runner):  # noqa: F811
    rig = _rig(start_pan=START_PAN, start_zoom=1.0, tilt_limits=TILTS)
    res, s, _ = _zoom_out(rig, runner.model)
    assert res["reached_stop"] and res["quick_series"] == 0 and len(s.pulses) == 2


def test_a_plain_view_does_not_push_on_and_on(runner):  # noqa: F811
    rig = _rig(start_pan=START_PAN, start_zoom=1.0, tilt_limits=TILTS)
    with Session(rig.driver, rig.frames, name="test", clock=rig.clock, return_home=False, guard_external=False) as s:
        s.aligner = SimpleNamespace(align=lambda *a, **k: SimpleNamespace(
            success=False, scale=None, rotation_deg=None, pixel_dx=None, pixel_dy=None, quality=0.0))
        res = zoom_to_stop(s, -1, max_pulses=5, quick=runner.model)
    assert not res["reached_stop"] and res["quick_series"] == 1


def test_a_camera_that_ignores_long_zoom_pulses_is_not_taken_for_wide(runner, monkeypatch):  # noqa: F811
    rig = _rig(start_pan=START_PAN, start_zoom=3.0, tilt_limits=TILTS)
    real = rig.driver.pulse

    ignored = []

    def pulse(**k):
        if k.get("zoom") and k["duration_ms"] > 1000:
            ignored.append(rig.sim_camera.true_pose()[2])
            return real(**{**k, "zoom": 0.0, "pan": 1, "duration_ms": 20})  # too short to turn it
        return real(**k)

    monkeypatch.setattr(rig.driver, "pulse", pulse)
    res, _, _ = _zoom_out(rig, runner.model)
    assert ignored and max(ignored) > 1.5, "the series was sent, far from wide, and did nothing"
    assert 2 <= res["quick_series"] <= QUICK_ZOOM_MAX_SERIES
    assert res["reached_stop"] and rig.sim_camera.true_pose()[2] == pytest.approx(1.0, abs=1e-6)


def test_stop_counts_between_two_pulses_of_the_series(runner, monkeypatch):  # noqa: F811
    rig = _rig(start_pan=START_PAN, start_zoom=8.0, tilt_limits=TILTS)
    stop = threading.Event()
    sent = []
    real = rig.driver.pulse

    def pulse(**k):
        sent.append(k["duration_ms"])
        if len(sent) == 2:  # the first of the series
            stop.set()
        return real(**k)

    monkeypatch.setattr(rig.driver, "pulse", pulse)
    with pytest.raises(Cancelled):
        _zoom_out(rig, runner.model, cancel_event=stop)
    assert len(sent) == 2


def test_the_whole_map_compares_the_likely_views_first_with_the_same_answer(runner, monkeypatch):  # noqa: F811
    m, aligner = runner.m, FeatureAligner()
    monkeypatch.setattr(mapping_mod, "PRESELECT_VIEWS", 3)  # this map has only eight views
    assert len(m.keyframes) > 2 * mapping_mod.PRESELECT_VIEWS
    compared = []
    real = FeatureAligner.align_features
    monkeypatch.setattr(FeatureAligner, "align_features", lambda self, *a, **k: compared.append(1) or real(self, *a, **k))
    for kf in m.keyframes:
        compared.clear()
        quick = localize(m, aligner, m.image(kf), exclude={kf.id})
        n = len(compared)
        with monkeypatch.context() as mp:
            mp.setattr(mapping_mod, "PRESELECT_ENOUGH", 10**9)
            full = localize(m, aligner, m.image(kf), exclude={kf.id})
        assert (quick.success, quick.keyframe, quick.inliers, quick.pan) == (full.success, full.keyframe, full.inliers, full.pan)
        assert n == (mapping_mod.PRESELECT_VIEWS if full.inliers >= 100 else len(m.keyframes) - 1)


def test_a_view_nothing_matches_strongly_is_still_compared_with_every_view(runner, monkeypatch):  # noqa: F811
    m, aligner = runner.m, FeatureAligner()
    monkeypatch.setattr(mapping_mod, "PRESELECT_VIEWS", 3)
    compared = []
    real = FeatureAligner.align_features
    monkeypatch.setattr(FeatureAligner, "align_features", lambda self, *a, **k: compared.append(1) or real(self, *a, **k))
    assert not localize(m, aligner, testing.plain()).success
    assert len(compared) == len(m.keyframes)


def test_a_settled_view_is_not_waited_for_a_second_time():
    rig = _rig(start_zoom=1.0)
    with Session(rig.driver, rig.frames, name="test", clock=rig.clock, return_home=False, settle_s=2.0) as s:
        s.pulse(pan=1, duration_ms=300)
        s.settled_frame()
        s.settled_frame()
        s.pulse(pan=1, duration_ms=300)
        s.settled_frame()
        s._settle_proven = False  # as after a wait that ran out
        s.settled_frame()
        assert [e["min_s"] for e in s.settle_log] == [2.0, 0.0, 2.0, 2.0]
        assert all(e["reads"] >= 2 for e in s.settle_log)  # two fresh frames each time


def test_a_lost_alignment_looks_first_where_the_last_leg_ended(runner, monkeypatch):  # noqa: F811
    """The real case: a leg taken for an end stop, its end located, the alignment too far away."""
    rig = _rig(start_pan=START_PAN, start_zoom=1.0, tilt_limits=TILTS)
    real_align, real_move, calls = goto_mod.visual_align, goto_mod.move_by, []

    def align(*a, **k):
        calls.append(k["label"])
        return {"status": "lost", "history": []} if len(calls) == 1 else real_align(*a, **k)

    def move_by(*a, **k):
        res = real_move(*a, **k)
        return {**res, "stalled": {"pan": -1}} if k["label"] == "goto:coarse" else res

    monkeypatch.setattr(goto_mod, "visual_align", align)
    monkeypatch.setattr(goto_mod, "move_by", move_by)
    whole = _slow_map(monkeypatch, rig)
    with runner._session(rig, "test", home_fn=lambda *a, **k: {"ok": True}) as s:
        pan, tilt, _ = rig.sim_camera.true_pose()
        res = goto_mod.goto_pose(s, runner.m, runner.model, (START_PAN - 50.0, -8.0), current=(pan, tilt))
    assert res["ok"] and calls == ["goto:visual", "goto:visual-retry"], res
    assert not whole


def test_a_weak_match_where_the_last_leg_ended_still_asks_the_whole_map(monkeypatch):
    weak = LocalizationResult(True, pan=0.0, tilt=0.0, zoom=1.0, inliers=60, max_inliers=60)
    right = LocalizationResult(True, pan=9.0, tilt=0.0, zoom=1.0, inliers=90, max_inliers=90)
    frame = SimpleNamespace(image=None)
    s = SimpleNamespace(settled_or_new=lambda: frame, read=lambda: frame, aligner=None, log=lambda *a, **k: None)
    monkeypatch.setattr(goto_mod, "localize", lambda *a, prior=None, **k: right if prior is None else weak)
    assert goto_mod.confirmed_localization(s, None, (0.0, 0.0), where="goto:lost")[0] is right


def _tilt_search(runner, monkeypatch, near, free_deg):  # noqa: F811
    """Steps and whole-map searches when nothing is recognised before ``free_deg`` further up."""
    at, searched = [0.0], [0.0]

    def move_by(s, model, pan, tilt, **kw):
        at[0] += tilt
        return {"stalled": False}

    def look(s, m, prior=None, where=""):
        seen = prior is None and at[0] >= free_deg
        if prior is None:
            searched.append(at[0])
        return LocalizationResult(seen, pan=0.0, tilt=at[0], zoom=1.0, inliers=200 * seen), []

    monkeypatch.setattr(restore_mod, "move_by", move_by)
    monkeypatch.setattr(restore_mod, "stable_localization", look)
    loc, steps = restore_mod.tilt_up_search(CAMERA, runner.m, runner.model, LocalizationResult(False), near)
    return loc, steps, searched


@pytest.mark.parametrize("near", [None, (170.0, -55.0)])
@pytest.mark.parametrize("dps", [2.0, 6.0, 12.0, 60.0])
def test_the_search_upwards_asks_the_whole_map_every_two_thirds_of_a_picture(runner, monkeypatch, near, dps):  # noqa: F811
    monkeypatch.setattr(runner.model.axes["tilt+"], "speed_dps", dps)
    vfov = runner.m.vfov()
    loc, steps, searched = _tilt_search(runner, monkeypatch, near, 1e9)
    assert not loc.success
    assert sum(s["tilt_deg"] for s in steps) == pytest.approx(2 * vfov)  # as far as before
    gaps = np.diff(searched)
    assert max(gaps) <= 2 / 3 * vfov + 1e-6  # no map is passed unseen
    assert len(gaps) <= 4  # before: 6 without a hint


def test_the_search_upwards_takes_fewer_moves(runner, monkeypatch):  # noqa: F811
    monkeypatch.setattr(runner.model.axes["tilt+"], "speed_dps", 60.0)
    loc, steps, searched = _tilt_search(runner, monkeypatch, (170.0, -55.0), 1.2 * runner.m.vfov())
    assert loc.success and len(steps) == 2 and len(searched) == 3  # before: 4 steps


def _session(rig, model, **kw):
    return Session(rig.driver, rig.frames, name="test", clock=rig.clock, settle_s=2.0,
                   home_fn=lambda s: return_home(s, model), **kw)


@pytest.mark.parametrize("latency", [0.25, 1.0, 1.3, 1.6])
@pytest.mark.parametrize("earlier", [0, 1])
@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_after_a_failed_pulse_the_old_picture_does_not_stand_for_the_view(runner, monkeypatch, latency, earlier, error):  # noqa: F811
    """Pictures arrive late: right after an interrupted pulse they still show the view before it."""
    rig = _rig(start_pan=START_PAN, tilt_limits=TILTS, latency_s=latency)
    start = rig.sim_camera.true_pose()
    real, sent = rig.driver.pulse, []

    def pulse(**k):
        sent.append(k)
        record = real(**k)
        if len(sent) == earlier + 1:
            raise error("in the middle")
        return record

    monkeypatch.setattr(rig.driver, "pulse", pulse)
    with pytest.raises(error):
        with _session(rig, runner.model) as s:
            for _ in range(earlier):
                s.pulse(pan=-1, duration_ms=200)
                s.settled_frame()
            waits = len(s.settle_log)
            s.pulse(pan=-1, duration_ms=400)  # raises; the way home begins at once
    rig.clock.sleep(4.0)
    end = rig.sim_camera.true_pose()
    assert s.settle_log[waits]["min_s"] == 2.0
    assert s.home_result["ok"], s.home_result
    assert geo.angular_distance(start[:2], end[:2]) < 1.2, (start, end)


def test_after_a_failed_pulse_the_last_settled_picture_is_not_reused(runner, monkeypatch):  # noqa: F811
    rig = _rig(start_pan=START_PAN, tilt_limits=TILTS)

    def pulse(**k):
        raise RuntimeError("no answer")

    with Session(rig.driver, rig.frames, name="test", clock=rig.clock, return_home=False) as s:
        assert s.settled_or_new() is s.start_frame
        monkeypatch.setattr(rig.driver, "pulse", pulse)
        with pytest.raises(RuntimeError):
            s.pulse(pan=1, duration_ms=200)
        assert s.settled_or_new() is not s.start_frame


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("pan_ms", [0, 1000])
@pytest.mark.parametrize("zoom", [2.0, 3.0])
def test_a_session_killed_after_the_zoom_out_is_brought_back(runner, zoom, pan_ms, known):  # noqa: F811
    rig = _rig(start_pan=START_PAN, start_zoom=zoom, tilt_limits=TILTS)
    start = rig.sim_camera.true_pose()
    s = runner._session(rig, "place-visit-x", home_fn=None)
    s.install_signals = False
    s.__enter__()  # never left: the process is killed
    s.zoom_estimate = start[2] if known else None
    assert zoom_to_stop(s, -1, quick=runner.model)["quick_series"]
    if pan_ms:
        s.pulse(pan=-1, duration_ms=pan_ms)
    s._journal.close()
    s._journal = None
    s._limits.close()  # its process is gone: the recovery's decisions are not told to it
    res = recover_last_session(rig, s.out_dir, runner.model)
    end = rig.sim_camera.true_pose()
    # not res["ok"]: the last zoom step often misses its 3 %, with the measured way out as well.
    # The shortest zoom pulse coasts by up to 14 %: as near as one of them, and it says how near
    assert res["status"] in ("aligned", "quantized"), res
    looks = res["history"]
    steps = [abs(math.log(b["scale"] / a["scale"])) for a, b in zip(looks, looks[1:]) if a.get("zoom_ms")]
    assert abs(math.log(end[2] / zoom)) <= max(0.03, steps[-1]) + 0.02, (start, end, steps)
    assert end[2] / zoom == pytest.approx(res["final_scale"], rel=0.02), (start, end, res)
    assert geo.angular_distance(start[:2], end[:2]) < 0.7, (start, end)


def test_a_job_that_takes_over_in_the_series_gets_the_calculated_zoom(runner):  # noqa: F811
    rig = _rig(start_pan=START_PAN, start_zoom=8.0, tilt_limits=TILTS)
    s = Session(rig.driver, rig.frames, name="test", clock=rig.clock, return_home=False,
                preempt=lambda: len(s.pulses) == 2)
    with pytest.raises(Preempted):
        with s:
            s.zoom_estimate = 8.0
            zoom_to_stop(s, -1, quick=runner.model)
    rig.clock.sleep(1.0)
    now = rig.sim_camera.true_pose()[2]
    # by calculation only: off by a share of the way, with a motor that scatters
    assert 1.2 < now < 5.0 and abs(math.log(s.zoom_estimate / now)) <= 0.3 * math.log(8.0 / now), (now, s.zoom_estimate)


def test_the_series_goes_on_from_the_zoom_the_step_before_it_measured(runner):  # noqa: F811
    """From 1.4x the first step is measured and reaches the stop nearly; a job that takes over
    after it must not get the 1.4x from before that step."""
    rig = _rig(start_pan=START_PAN, start_zoom=1.4, tilt_limits=TILTS, speed_noise=0.0, duration_jitter_s=0.0)
    s = Session(rig.driver, rig.frames, name="test", clock=rig.clock, return_home=False,
                preempt=lambda: len(s.pulses) == 1)
    with pytest.raises(Preempted):
        with s:
            s.zoom_estimate = 1.4
            zoom_to_stop(s, -1, quick=runner.model)
    rig.clock.sleep(1.0)
    now = rig.sim_camera.true_pose()[2]
    assert now < 1.2 and s.zoom_estimate == pytest.approx(now, rel=0.05), (now, s.zoom_estimate)


def test_a_series_that_ended_short_of_the_stop_leaves_the_zoom_unknown(runner, monkeypatch):  # noqa: F811
    rig = _rig(start_pan=START_PAN, start_zoom=4.0, tilt_limits=TILTS)
    with Session(rig.driver, rig.frames, name="test", clock=rig.clock, return_home=False) as s:
        s.zoom_estimate = 1.6  # a wrong match said so
        res = zoom_to_stop(s, -1, quick=runner.model, max_pulses=1)
        assert not res["reached_stop"] and s.zoom_estimate is None


def _match(scale, dx=0.0, dy=0.0, success=True):
    return SimpleNamespace(success=success, scale=scale, rotation_deg=0.0, pixel_dx=dx, pixel_dy=dy, quality=0.9,
                           inliers=14)


def _start_zoom(matches, known=None, way_ln=0.0):
    """What is logged when the wide view matches the start view and the view before the series like this."""
    wide, start, on_the_way = (SimpleNamespace(image=np.zeros((225, 400), np.uint8)) for _ in range(3))
    answers = {id(start.image): matches[0], id(on_the_way.image): matches[1]}
    s = SimpleNamespace(start_frame=start, aligner=SimpleNamespace(align=lambda a, b: answers[id(b)]))
    return control_mod._start_zoom_after_quick(s, known, wide, on_the_way, way_ln)


# seen in the simulator, 400 px wide: 6x taken for 1.11x, 10x for 2.84x
@pytest.mark.parametrize("false", [(1.11, 53.0), (1.11, -53.0), (2.84, 194.0)])
def test_a_match_whose_centre_moved_does_not_tell_the_start_zoom(false):
    scale, off = false
    good = _match(3.0, dx=20.0)  # 6.7 px of the wide picture: a zoom axis beside the centre
    for bad in (_match(scale, dx=off), _match(scale, dy=off)):
        assert _start_zoom((bad, good), way_ln=np.log(0.5)) == pytest.approx(6.0)
        assert _start_zoom((bad, bad)) is None
        assert _start_zoom((bad, bad), known=6.0) == 6.0
    assert _start_zoom((good, bad)) == 3.0


def test_the_centre_may_move_as_far_as_the_zoom_axis_is_off_at_any_zoom():
    for zoom in (1.2, 3.0, 10.0):
        off = 15.0 * (zoom - 1)  # axis 15 px beside the centre of a picture 400 px wide
        assert _start_zoom((_match(zoom, dx=off), _match(None, success=False))) == zoom


@pytest.mark.parametrize("said", [1.6, 2.0, 8.0])
def test_a_wrong_zoom_from_the_map_does_not_win_over_the_picture(runner, said):  # noqa: F811
    rig = _rig(start_pan=START_PAN, start_zoom=3.0, tilt_limits=TILTS)
    s = _session(rig, runner.model)
    with s:
        s.zoom_estimate = said
        assert zoom_to_stop(s, -1, quick=runner.model)["quick_series"]
    assert [e["value"] for e in s.events if e["event"] == "start_zoom"] == [pytest.approx(3.0, rel=0.05)]


EXACT = {"speed_noise": 0.0, "duration_jitter_s": 0.0}


@pytest.mark.parametrize("said, logged, scatter", [
    (4.0, [4.0], {}),
    (1.6, [], {}),
    (2.0, [], EXACT),  # half the true zoom lies on the edge: with scatter it is a matter of chance
    (2.5, [2.5], EXACT),  # known limit: wrong, but not wrong enough to end the way out short
])
def test_only_a_far_too_low_zoom_from_the_map_is_ruled_out_by_the_way_out(runner, monkeypatch, said, logged, scatter):  # noqa: F811
    """No picture tells the start zoom here, so the map's is the last resort. A wrong one that is
    logged only starts the way home: then the start picture decides, as exactly as the shortest
    zoom pulse allows (it coasts by up to 14 %, see docs/decisions.md)."""
    real = FeatureAligner.align
    rig = _rig(start_pan=START_PAN, start_zoom=4.0, tilt_limits=TILTS, **scatter)
    s = _session(rig, runner.model)
    with s:
        s.zoom_estimate = said
        start = s.start_frame.image
        no = _match(None, success=False)
        tell = control_mod._start_zoom_after_quick
        with monkeypatch.context() as patch:
            patch.setattr(FeatureAligner, "align",
                          lambda self, a, b, *k, **kw: no if b is start else real(self, a, b, *k, **kw))
            patch.setattr(control_mod, "_start_zoom_after_quick",
                          lambda session, known, wide, on, ln: tell(session, known, wide, None, ln))
            assert zoom_to_stop(s, -1, quick=runner.model)["reached_stop"]
    assert [e["value"] for e in s.events if e["event"] == "start_zoom"] == logged
    if logged:
        assert rig.sim_camera.true_pose()[2] == pytest.approx(4.0, rel=0.14)


@pytest.mark.parametrize("cut_ms", [None, 1000, 700, 400])
def test_a_calculated_wide_stop_is_not_handed_over(runner, cut_ms):  # noqa: F811
    unknown = 0
    for taken_at in (1, 2, 3, 4):
        rig = _rig(start_pan=START_PAN, start_zoom=8.0, tilt_limits=TILTS)
        real, sent = rig.driver.pulse, []

        def pulse(real=real, sent=sent, clock=rig.clock, **k):
            sent.append(k)
            wanted = k["duration_ms"]
            if cut_ms is None or wanted <= cut_ms:
                return real(**k)
            res = real(**{**k, "duration_ms": cut_ms})
            clock.sleep((wanted - cut_ms) / 1000)
            return res

        rig.driver.pulse = pulse
        s = Session(rig.driver, rig.frames, name="test", clock=rig.clock, return_home=False, guard_external=False,
                    preempt=lambda sent=sent, n=taken_at: len(sent) >= n)
        with pytest.raises(Preempted):
            with s:
                s.zoom_estimate = 8.0
                zoom_to_stop(s, -1, quick=runner.model)
        assert s.zoom_estimate is None or s.zoom_estimate > 1.0, (taken_at, rig.sim_camera.true_pose()[2])
        unknown += s.zoom_estimate is None
    assert unknown, "the calculation never came to the wide stop: nothing tested"


def test_the_pictures_of_a_new_place_get_the_full_wait(runner):  # noqa: F811
    rig = _rig(start_pan=0.0, tilt_limits=TILTS)
    waits = []
    real = Session.settled_frame

    def settled_frame(self, seconds=None):
        frame = real(self, seconds)
        waits.append((self.settle_log[-1]["min_s"], frame, self.settle_s))
        return frame

    kf = runner.m.nearest(0.0, -8.0, n=1)[0]
    with pytest.MonkeyPatch.context() as mp:
        saved = []
        mp.setattr(Session, "settled_frame", settled_frame)
        mp.setattr(runner, "_save_place", lambda *a, **k: saved.append(a) or (_ for _ in ()).throw(StopIteration))
        with pytest.raises(StopIteration):
            runner.create(rig, "x", target_from_pose(runner.m, kf.pan, kf.tilt, 2.0))
    pictures = [saved[0][4], saved[0][5]]  # reference, wide reference
    for image in pictures:
        (min_s, full), = [(w, settle) for w, frame, settle in waits if frame.image is image]
        assert min_s == full


@pytest.mark.parametrize("end_stop", END_STOPS)
def test_a_fast_camera_comes_up_in_single_long_pulses(runner, monkeypatch, end_stop):  # noqa: F811
    rig = _rig(start_pan=START_PAN, start_tilt=-58.0, tilt_limits=TILTS, end_stop_model=end_stop, tilt_speed_dps=20.0,
               zoom_blind_region=(START_PAN, -75.0, 45.0, 0.9))
    model = _true_model(rig.sim_camera.params)
    model.tilt_offset_deg = runner.model.tilt_offset_deg
    monkeypatch.setattr(runner, "model", model)
    steps = []
    real = restore_mod.move_by
    monkeypatch.setattr(restore_mod, "move_by", lambda *a, **k: steps.append((a[3], real(*a, **k))) or steps[-1][1])
    res = runner.go_home(rig)
    assert res["ok"], res
    pan, tilt = runner.home_view().wide_pose
    # steps of this fast axis are 6 deg, so it may miss its home by more than the others
    # (home_tolerance_max_px, 3.6 deg here); 1.1 deg measured
    assert _is_right(SimpleNamespace(success=True, pan=pan, tilt=tilt), rig, runner.m, within=3.0)
    assert steps and all(len(mv["chunks"]) == 1 for _, mv in steps)
    assert steps[0][0] == pytest.approx(2 / 3 * runner.m.vfov())
