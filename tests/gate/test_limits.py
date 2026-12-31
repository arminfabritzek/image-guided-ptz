"""Every decision that hangs on a limit: what it says below, at and above it.

The table is written by hand. A changed limit, a ``<`` that became ``<=`` or a new name fails
here, also where no other test comes close enough to the limit to notice."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import image_guided_ptz
from image_guided_ptz import control, focus, learning, limits, mapping
from image_guided_ptz.control import AlignConfig, within_return_tolerance
from image_guided_ptz.mapping import LocalizationResult
from image_guided_ptz.session import Session
from image_guided_ptz.stages import calibrate, fast, gaps, goto, map_extend, places, setup, setup_drive, zoomcheck
from image_guided_ptz.stages import range as rng

from test_mapping import _sim_rig

# name, side that is accepted, the answer exactly at the limit, the limit in the code
ROWS = [
    ("align.centred", "under", True, "cfg.deadband_px"),
    ("align.known_scale", "under", True, "KNOWN_SCALE_TOL_LN"),
    ("align.progress", "under", False, "best_err * 0.9"),
    ("align.second_look", "under", True, "SECOND_LOOK_MAX_OFF * image.shape[1]"),
    ("align.second_look_zoom", "under", True, "SECOND_LOOK_MAX_LN"),
    ("align.second_picture", "over", True, "cfg.stall_fraction * predicted"),
    ("align.shortest_pulse", "over", False, "2.0 * need_px"),
    ("align.stall_at_once", "over", True, "2.0 * step_quantum"),
    ("align.stall_expected", "over", True, "max(6.0, 0.75 * step_quantum)"),
    ("align.stall_moved", "under", False, "cfg.stall_fraction * predicted"),
    ("align.stall_twice", "count", True, "2"),
    ("align.sure", "count", True, "SURE_MATCH_INLIERS"),
    ("align.zoom", "under", True, "cfg.zoom_tolerance"),
    ("align.zoom_tries", "count", True, "5"),
    ("calibration.end_stop", "under", False, "limit * expected"),
    ("calibration.end_stop_expected", "over", True, "20"),
    ("calibration.focal_shift", "over", False, "0.12 * width"),
    ("drive.check_expected", "under", False, "STALL_MIN_PREDICTED_PX"),
    ("drive.check_moved", "under", False, "enough"),
    ("drive.end_stop", "under", False, "stall_fraction * predicted_px"),
    ("drive.end_stop_expected", "over", True, "STALL_MIN_PREDICTED_PX"),
    ("drive.second_look", "over", True, "stall_px"),
    ("drive.shortest_pulse", "under", False, "0.6 * fit.angle(min_ms)"),
    ("fast.arrived", "under", True, "cfg.tolerance_deg"),
    ("fast.gain", "over", True, "GAIN_LIMITS[0]"),
    ("fast.gain", "under", True, "GAIN_LIMITS[1]"),
    ("fast.good_enough", "under", True, "min(cfg.good_enough_deg, cfg.tolerance_deg)"),
    ("follow.alone", "over", False, "alone"),
    ("follow.keeps_up", "under", True, "turns[axis]"),
    ("follow.zoom_room", "under", True, "room"),
    ("focus.found_again", "under", False, "GUARD_LOW * max(values)"),
    ("focus.give_up", "over", False, "GIVE_UP_SHARE * len(visits)"),
    ("focus.helped", "over", True, "GUARD_HELPED * value"),
    ("focus.peak", "under", False, "MIN_PEAK * float(np.median(values))"),
    ("focus.still_sharp", "over", True, "GUARD_LOW * self.reference"),
    ("gap.located", "count", True, "LOCATED_INLIERS"),
    ("gap.map_agrees", "under", True, "CHAIN_SLACK_DEG"),
    ("gap.step", "over", False, "CHAIN_SLACK_DEG"),
    ("home.residual", "under", True, "tolerance['pan']"),
    ("home.residual", "under", True, "tolerance['tilt']"),
    ("learn.blur", "over", False, "MAX_BLUR"),
    ("learn.confirm_agrees", "over", False, "CONFIRM_AGREE_DEG"),
    ("learn.confirm_points", "count", True, "MIN_FEATURES"),
    ("learn.contradiction", "over", False, "CONTRADICTION_DEG"),
    ("learn.dark", "under", False, "MIN_BRIGHTNESS"),
    ("learn.expected", "over", False, "slack_deg"),
    ("learn.gain", "under", False, "MIN_GAIN * best"),
    ("learn.reference", "count", True, "SUPPORT_MIN_INLIERS"),
    ("learn.reference_again", "count", True, "CONFIRM_MIN_INLIERS"),
    ("learn.reference_agrees", "over", False, "REF_AGREE_SHARE"),
    ("learn.reference_gain", "under", False, "MIN_GAIN * n"),
    ("learn.reference_strong", "count", True, "STRONG_INLIERS"),
    ("learn.reject", "under", True, "REJECT_DEG"),
    ("learn.reject_at_once", "over", False, "REJECT_AT_ONCE_DEG"),
    ("learn.reject_strong", "count", True, "STRONG_INLIERS"),
    ("learn.same_view", "under", False, "SAME_SHARE * textured.sum()"),
    ("learn.spread", "under", False, "SPREAD_MIN"),
    ("learn.still", "over", False, "STILL_MAX_PX"),
    ("learn.still_zoom", "over", False, "0.01"),
    ("learn.strong", "count", True, "s.enough"),
    ("learn.support_sum", "count", True, "SUPPORT_MIN_SUM"),
    ("learn.washed_out", "over", False, "MAX_BRIGHTNESS"),
    ("learned.agrees", "under", True, "LEARNED_AGREE_DEG"),
    ("learned.contradiction", "over", False, "LEARNED_AGREE_DEG"),
    ("localize.first_views", "count", True, "PRESELECT_ENOUGH"),
    ("localize.frames_agree", "under", True, "agree_deg"),
    ("localize.strong", "count", True, "NEAR_STRONG_INLIERS"),
    ("localize.without_learned", "count", True, "LEARNED_NOT_NEEDED"),
    ("map.break", "over", False, "BREAK_DEG"),
    ("map.cause", "under", True, "CAUSE_SHARE * other.cost"),
    ("map.drift", "over", False, "drift_warn_deg"),
    ("map.pair_inliers", "count", True, "MIN_EDGE_INLIERS"),
    ("map.pair_pose", "over", False, "EDGE_CONSISTENCY_DEG"),
    ("place.final_zoom", "under", True, "CREATE_ZOOM_AGREE_LN"),
    ("place.looks_agree", "under", True, "CREATE_ZOOM_AGREE_LN"),
    ("place.step_chain", "over", False, "0.5"),
    ("place.step_chain", "under", False, "2.0"),
    ("place.step_chain_way", "over", True, "-ZOOM_WRONG_WAY_LN"),
    ("place.step_wide", "over", False, "0.5"),
    ("place.step_wide", "under", False, "2.0"),
    ("place.step_wide_way", "over", True, "-ZOOM_WRONG_WAY_LN"),
    ("place.unmeasured", "over", False, "CREATE_MAX_UNMEASURED_LN"),
    ("place.zoom_is_off", "over", False, "ALIGNED_MAX_LN_SCALE"),
    ("place.zoom_reached", "over", True, "-under"),
    ("place.zoom_reached", "under", True, "over"),
    ("range.back_end_stop", "under", False, "0.4 * row['predicted_deg']"),
    ("range.end_stop", "under", False, "stall_fraction * row['predicted_deg']"),
    ("range.first_view", "count", True, "WRAP_MIN_INLIERS"),
    ("range.full_turn", "over", False, "360.0 * WRAP_SCALE_TOL"),
    ("range.looks_agree", "under", True, "WRAP_AGREE_DEG"),
    ("range.past_first", "over", True, "WRAP_BEYOND_DEG"),
    ("range.step_points", "count", True, "MIN_STEP_INLIERS"),
    ("range.stop_check", "over", True, "stall_fraction * row['predicted_deg']"),
    ("range.travel", "over", False, "WRAP_TRAVEL_DEG"),
    ("range.weak_step", "under", True, "WEAK_STEP_MAX_OFF * predicted"),
    ("setup.move_seen", "over", False, "MOVED_PX"),
    ("setup.start_density", "under", False, "START_MIN_DENSITY_RATIO * ref"),
    ("setup.start_inliers", "under", False, "START_MIN_INLIERS"),
    ("setup.start_near_wall", "over", False, "START_MAX_NONROT"),
    ("setup.start_neighbours", "count", True, "2"),
    ("setup.zoom_probe_response", "over", True, "ZOOM_PROBE_MIN_RESPONSE"),
    ("setup.zoom_probe_shift", "under", True, "ZOOM_PROBE_MAX_SHIFT_PX"),
    ("setup.zoom_spot_home", "over", True, "ZOOM_SPOT_MIN_HOME_FOV * hf"),
    ("setup.zoom_spots_apart", "under", False, "hf"),
    ("visit.centred", "under", True, "ALIGNED_MAX_FOV"),
    ("visit.in_frame", "under", True, "IN_FRAME_FRAC * h"),
    ("visit.in_frame", "under", True, "IN_FRAME_FRAC * w"),
    ("visit.start_agrees", "under", True, "START_AGREES_DEG"),
    ("visit.zoom", "under", True, "ALIGNED_MAX_LN_SCALE"),
    ("zoom.start_centred", "under", True, "ZOOM_AXIS_OFF_MAX * wide.image.shape[1]"),
    ("zoom_level.bunched", "under", False, "ZOOM_LEVEL_MIN_GAP_LN"),
    ("zoom_level.cut_short", "under", False, "(1.0 - CUT_SHORT_FRACTION) * longest"),
    ("zoom_level.distinct", "over", True, "ZOOM_LEVEL_MIN_GAP_LN"),
    ("zoom_level.engaged", "over", False, "STILL_PX"),
    ("zoom_level.enough", "count", True, "ZOOM_FINE_MIN_DISTINCT"),
    ("zoom_level.in_slack", "under", False, "STILL_FRACTION * crow['deg']"),
    ("zoom_level.in_slack", "under", False, "STILL_FRACTION * shorts[1]['deg']"),
    ("zoom_level.jump", "over", False, "math.log(ZOOM_JUMP_FACTOR)"),
    ("zoom_level.jump_gap", "under", True, "ZOOM_JUMP_MIN_GAP_LN"),
    ("zoom_level.long_agree", "over", False, "LONG_AGREE_FRACTION"),
    ("zoom_level.long_pulse", "over", False, "LONG_MAX_FOV_FRACTION * fov"),
    ("zoom_level.no_jump", "under", True, "ZOOM_JUMP_SAME_LN"),
    ("zoom_level.repeat_moved", "under", False, "STILL_FRACTION * ref"),
    ("zoom_level.repeat_still", "under", False, "STILL_PX"),
    ("zoom_level.short_agree", "over", False, "med / STILL_FRACTION"),
    ("zoom_level.short_agree", "under", False, "STILL_FRACTION * med"),
    ("zoom_level.small_move", "under", False, "SMALL_MOVE_FRACTION * expected"),
    ("zoom_level.takeup", "over", False, "TAKEUP_MOVED_PX"),
    ("zoom_stop.still", "under", False, "0.004"),
]

VALUES = {
    (control, "KNOWN_SCALE_TOL_LN"): 0.25, (control, "STALL_MIN_PREDICTED_PX"): 20.0,
    (rng, "WRAP_MIN_INLIERS"): 25, (rng, "WRAP_SCALE_TOL"): 0.08, (rng, "WRAP_BEYOND_DEG"): 10.0,
    (rng, "MIN_STEP_INLIERS"): 25, (rng, "WEAK_STEP_MAX_OFF"): 0.5,
    (rng, "WRAP_AGREE_DEG"): 2.0, (rng, "WRAP_TRAVEL_DEG"): pytest.approx(388.8),
    (places, "ZOOM_WRONG_WAY_LN"): 0.05,
    (places, "CREATE_ZOOM_AGREE_LN"): 0.10, (places, "CREATE_MAX_UNMEASURED_LN"): 0.25, (places, "IN_FRAME_FRAC"): 0.25,
    (places, "ALIGNED_MAX_FOV"): 0.03, (places, "ALIGNED_MAX_LN_SCALE"): 0.10, (places, "START_AGREES_DEG"): 2.0,
    (goto, "NEAR_STRONG_INLIERS"): 100, (goto, "LOC_AGREE_DEG"): 2.0,
    (map_extend, "MIN_EDGE_INLIERS"): 25, (map_extend, "EDGE_CONSISTENCY_DEG"): 3.0,
    (setup, "START_MIN_INLIERS"): 50, (setup, "START_MIN_DENSITY_RATIO"): 0.6, (setup, "START_MAX_NONROT"): 0.10,
    (setup, "ZOOM_SPOT_MIN_HOME_FOV"): 0.75, (setup, "ZOOM_SPOT_MOVED_HOME_FOV"): 0.80,
    (setup, "ZOOM_SPOT_MAX_MOVE_FOV"): 0.15, (setup, "ZOOM_PROBE_MAX_SHIFT_PX"): 0.15,
    (setup, "ZOOM_PROBE_MIN_RESPONSE"): 0.8,
    (zoomcheck, "ZOOM_LEVEL_MIN_GAP_LN"): 0.02, (zoomcheck, "ZOOM_FINE_MIN_DISTINCT"): 3,
    (zoomcheck, "TAKEUP_MOVED_PX"): 3.0, (zoomcheck, "STILL_PX"): 1.5, (zoomcheck, "STILL_FRACTION"): 0.5,
    (zoomcheck, "SMALL_MOVE_FRACTION"): 0.25, (zoomcheck, "CUT_SHORT_FRACTION"): 0.2, (zoomcheck, "LONG_AGREE_FRACTION"): 0.35,
    (zoomcheck, "LONG_MAX_FOV_FRACTION"): 0.4,
    (fast, "GAIN_LIMITS"): (0.7, 1.3),
    (control, "SURE_MATCH_INLIERS"): 25, (control, "SECOND_LOOK_MAX_OFF"): 0.03, (control, "SECOND_LOOK_MAX_LN"): 0.10,
    (control, "STALL_MIN_MOVED_PX"): 10.0, (control, "ZOOM_AXIS_OFF_MAX"): 0.05,
    (mapping, "PRESELECT_ENOUGH"): 100, (mapping, "LEARNED_NOT_NEEDED"): 100,
    (mapping, "BREAK_DEG"): 5.0, (mapping, "CAUSE_SHARE"): 0.6, (mapping, "LENS_OFF_MIN"): 0.1, (mapping, "JUDGED_MIN_INLIERS"): 25,
    (mapping, "ELEVATION_OFF_MIN_DEG"): 1.5,
    (mapping, "JUDGED_NONROT_DEG"): 0.6, (mapping, "AGREES_DEG"): 3.0, (setup_drive, "MOVED_PX"): 3.0,
    (zoomcheck, "ZOOM_JUMP_FACTOR"): 1.35, (zoomcheck, "ZOOM_JUMP_MIN_GAP_LN"): 0.15, (zoomcheck, "ZOOM_JUMP_SAME_LN"): 0.15,
    (gaps, "LOCATED_INLIERS"): 100, (gaps, "CHAIN_SLACK_DEG"): 5.0,
    (focus, "MIN_PEAK"): 1.3, (focus, "GUARD_LOW"): 0.6, (focus, "GUARD_HELPED"): 1.2, (focus, "GIVE_UP_SHARE"): 0.5,
    (learning, "MIN_BRIGHTNESS"): 45.0, (learning, "MAX_BRIGHTNESS"): 225.0, (learning, "MAX_BLUR"): 0.42,
    (learning, "STILL_MAX_PX"): 2.0, (learning, "MIN_FEATURES"): 60, (learning, "MIN_GAIN"): 1.5,
    (learning, "STRONG_INLIERS"): 100, (learning, "SUPPORT_MIN_INLIERS"): 15, (learning, "SUPPORT_MIN_SUM"): 40,
    (learning, "CONFIRM_MIN_INLIERS"): 40, (learning, "CONFIRM_AGREE_DEG"): 3.0, (learning, "CONTRADICTION_DEG"): 3.0,
    (learning, "LEARNED_AGREE_DEG"): 3.0, (learning, "REJECT_DEG"): 5.0, (learning, "REJECT_AT_ONCE_DEG"): 8.0,
    (learning, "SAME_SHARE"): 0.5, (learning, "SPREAD_MIN"): 0.5, (learning, "REF_AGREE_SHARE"): 0.02,
}


def _in_the_code() -> set[tuple[str, str, bool, str]]:
    found, step_names = set(), set()
    for path in Path(image_guided_ptz.__file__).parent.rglob("*.py"):
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(n, ast.Call) or not n.args:
                continue
            if getattr(n.func, "id", "") == "_step_fits":
                step_names.add(n.args[0].value)
            if getattr(getattr(n.func, "value", None), "id", "") != "limits" or n.func.attr == "Tally":
                continue
            strict = any(k.arg == "strict" and k.value.value for k in n.keywords)
            name = n.args[0].value if isinstance(n.args[0], ast.Constant) else ""
            found.add((name, n.func.attr, not strict, ast.unparse(n.args[2])))
    shared = {f for f in found if not f[0]}  # two decisions in one helper
    return found - shared | {(name, *f[1:]) for f in shared for name in step_names}


def test_every_named_decision_has_its_row():
    code, table = _in_the_code(), set(ROWS)
    assert not code - table, "in the code, without a row"
    assert not table - code, "a row that the code no longer has"


def test_the_limits_have_their_values():
    assert {f"{m.__name__}.{k}": getattr(m, k) for m, k in VALUES} == {f"{m.__name__}.{k}": v for (m, k), v in VALUES.items()}
    c, f = AlignConfig(), fast.FastConfig()
    assert (c.deadband_px, c.zoom_tolerance, c.stall_fraction) == (3.0, 0.02, 0.25)
    assert (f.tolerance_deg, f.good_enough_deg) == (2.0, 2.0)


@pytest.mark.parametrize("name, side, at", [r[:3] for r in ROWS], ids=[f"{r[0]} {r[1]}" for r in ROWS])
def test_below_at_and_above(name, side, at):
    if side == "count":
        assert [limits.count(name, n, 25) for n in (24, 25, 26)] == [False, at, True]
        return
    ask, limit = getattr(limits, side), 0.1
    answers = [ask(name, v, limit, strict=not at) for v in (math.nextafter(limit, 0), limit, math.nextafter(limit, 1))]
    assert answers == ([True, at, False] if side == "under" else [False, at, True])
    assert all(type(a) is bool for a in answers) and ask(name, math.nan, limit) is False


# ------------------------------------------------------------------ the same through the program
def _loc(pan, inliers):
    return LocalizationResult(True, pan, 0.0, 1.0, 0.0, 1, inliers, 0.9)


@pytest.mark.parametrize("dx, dy, ok", [(8.0, 12.0, True), (8.001, 0.0, False), (0.0, -12.001, False)])
def test_way_home(dx, dy, ok):
    assert within_return_tolerance({"success": True, "dx": dx, "dy": dy}, {"pan": 8.0, "tilt": 12.0}) is ok


@pytest.mark.parametrize("dx, scale, in_frame, hit", [
    (12.0, 1.0, True, True), (12.01, 1.0, True, False),  # 0.03 of 400 px
    (100.0, 1.0, True, False), (100.01, 1.0, False, False),
    (0.0, math.exp(0.0999), True, True), (0.0, math.exp(0.1001), True, False),
])
def test_result_of_a_visit(dx, scale, in_frame, hit):
    match = SimpleNamespace(success=True, pixel_dx=dx, pixel_dy=0.0, scale=scale, quality=0.9, inliers=50)
    res = places.final_check(SimpleNamespace(align=lambda *_, **_k: match), None, np.zeros((224, 400, 3), np.uint8), 400.0)
    assert (res["in_frame"], res["hit"]) == (in_frame, hit)


@pytest.mark.parametrize("inliers, off, kept", [(25, 0.0, True), (24, 0.0, False), (25, 2.99, True), (25, 3.01, False)])
def test_a_pair_of_map_views(monkeypatch, inliers, off, kept):
    monkeypatch.setattr(map_extend, "relative_from_homography", lambda *_: (10.0, 0.0, 0.0))
    m = SimpleNamespace(K=lambda: None)
    a, b = SimpleNamespace(pan=0.0, tilt=0.0), SimpleNamespace(pan=10.0 - off, tilt=0.0)
    res = map_extend._check_edge(m, a, b, {"success": True, "H": np.eye(3), "inliers": inliers})
    assert (res == {}) is kept


@pytest.mark.parametrize("gap, n", [(0.0199, 1), (0.0201, 2)])
def test_two_zoom_levels_are_different(gap, n):
    assert len(zoomcheck.distinct_zooms([2.0, 2.0 * math.exp(gap)])) == n


@pytest.mark.parametrize("ratio, learned", [(0.699, False), (0.7, True), (1.3, True), (1.301, False)])
def test_what_a_fast_drive_learns_from(ratio, learned):
    gain = fast.DriveGain()
    gain.learn("pan", 1, ratio)
    assert bool(gain.values) is learned


@pytest.mark.parametrize("pans, ok", [((0.0, 2.0), True), ((0.0, 2.001), False), ((0.0, 9.0, 7.5), True)])
def test_two_frames_agree_where_the_camera_looks(monkeypatch, pans, ok):
    answers = iter([_loc(p, 40) for p in pans] + [LocalizationResult(False)] * 3)
    monkeypatch.setattr(goto, "localize", lambda *_a, **_k: next(answers))
    s = SimpleNamespace(settled_or_new=lambda: SimpleNamespace(image=None), read=lambda: SimpleNamespace(image=None),
                        aligner=None, log=lambda *_a, **_k: None)
    assert goto.stable_localization(s, None)[0].success is ok


@pytest.mark.parametrize("inliers, frames", [(100, 1), (99, 3)])
def test_one_strong_look_is_enough(monkeypatch, inliers, frames):
    asked = []
    monkeypatch.setattr(goto, "localize", lambda *_a, **_k: asked.append(1) or _loc(1.0, inliers))
    s = SimpleNamespace(settled_or_new=lambda: SimpleNamespace(image=None), read=lambda: SimpleNamespace(image=None),
                        aligner=None, log=lambda *_a, **_k: None)
    assert goto.near_localization(s, None, (0.0, 0.0)).success and len(asked) == frames


@pytest.mark.parametrize("dx, used", [(48.0, 0), (48.01, 1)])
def test_a_shift_large_enough_for_the_focal_length(dx, used):
    m = SimpleNamespace(success=True, H=np.eye(3), axis="pan", dx=dx, dy=0.0)
    assert calibrate.estimate_focal_and_tilt([m], 400, 224, 360.0)["n_homographies"] == used


# ------------------------------------------------------------------ the journal
def test_the_journal_says_how_close_it_was(tmp_path):
    rig = _sim_rig(seed=1)
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path, install_signals=False) as s:
        assert limits.under("drive.end_stop", 0.4905, 0.5, strict=True)
        assert not limits.under("drive.end_stop", 1.0, 0.5, strict=True)
        assert not limits.count("map.pair_inliers", 23, 25)
        assert limits.over("setup.start_near_wall", math.inf, 0.1, strict=True)
        with Session(rig.driver, rig.frames, name="inner", clock=rig.clock, out_dir=tmp_path / "inner",
                     install_signals=False, return_home=False):
            limits.count("map.pair_inliers", 300, 25)
        limits.count("map.pair_inliers", 28, 25)
        assert s.events
    limits.under("drive.end_stop", 0.5, 0.5)  # no session: nobody to tell
    told = [json.loads(line) for line in (tmp_path / "journal.jsonl").read_text().splitlines()]
    near = [{k: v for k, v in e.items() if k not in ("t", "wall", "event")} for e in told if e["event"] == "limit"]
    assert near == [
        {"name": "drive.end_stop", "value": 0.4905, "limit": 0.5, "distance": 0.019, "passed": True},
        {"name": "map.pair_inliers", "value": 23.0, "limit": 25.0, "distance": 2.0, "passed": False, "count": True},
    ]
    names = [e["names"] for e in told if e["event"] == "limits"]
    assert len(names) == 1
    assert names[0]["drive.end_stop"] == {"n": 2, "near": 1, "least": 0.019}
    assert names[0]["map.pair_inliers"] == {"n": 2, "near": 1, "least": 2.0}
    assert names[0]["setup.start_near_wall"] == {"n": 1, "near": 0, "least": None}


def test_the_journal_has_the_summary_after_an_error_too(tmp_path):
    rig = _sim_rig(seed=1)
    with pytest.raises(ValueError):
        with Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path, install_signals=False):
            limits.count("map.pair_inliers", 25, 25)
            raise ValueError
    assert '"event": "limits"' in (tmp_path / "journal.jsonl").read_text().splitlines()[-1]
    assert limits._OPEN.get() is None
