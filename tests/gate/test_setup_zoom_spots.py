"""Zoom stage of the setup: steady spots only, a failed level moves on, no partial table.

A real setup run (SV3C) measured the zoom speeds at a keyframe whose image
centre was not steady (phase correlation 0.43, 0.30 px between still frames; steady
spots 0.94-0.99 and <= 0.06 px). At 3.8x four take-up pulses did not match, the level
had no pan row, and the setup stored the rest as its table. Now the probe rejects such
a spot and a level that fails at one spot is measured at the next. Without every level
the setup keeps map and home but ends "ZOOM_INCOMPLETE" with a warning; the
table holds only the gap-free measured part, zoomed places beyond it are blocked, and
``--redo-zoom`` runs the zoom stage alone later.

One simulated setup up to the home stage is built per module; each test runs only the
zoom stage on a copy, with a simulator stand-in at the first spot of the rule.

Tests that need a certain course of events (this spot, this level fails, then that one) move
without scatter. With it, 8 % per pulse, chance decides as well: all fine levels and the four
further tries can land on two zooms, and the first spot is given up at 2.2x, rightly, before what
the test is about (seeds 49 and 54); or an extra row looks like a step (seed 52). The spots still
change with the seed, because the map is built with scatter. The whole stage with scatter is run by
test_setup.py, test_zoom_speed.py and the campaign, and for a camera whose speed jumps by
test_a_speed_jump_with_scatter_gives_a_complete_table here.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest
import yaml

from image_guided_ptz import geometry as geo
from image_guided_ptz.mapping import KeyframeMap, localize
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import SafetyAbort
from image_guided_ptz.stages import setup as st
from image_guided_ptz.stages.setup import SetupConfig, run_setup
from image_guided_ptz.stages.zoomcheck import ZOOM_FINE_MAX, ZOOM_FINE_MIN_DISTINCT, ZOOM_SPEED_LEVELS, distinct_zooms
from image_guided_ptz.vision.align import FeatureAligner

from test_mapping import _sim_rig
from test_session_bringup import STEADY

# wider pan than test_setup's world (+-80): room for zoom spots far apart. How many a world
# gives (1 to 4) depends on the map, and that on the platform's last digits; the tests that
# move on to the next spot need two, so the first world with two is taken
SIM = dict(start_zoom=1.0, tilt_limits=(-45.0, 0.0), pan_limits=(-150.0, 150.0), start_tilt=0.0)
SEEDS = (3, 1, 4, 5, 2, 6, 7, 8)


def _cfg(root, **kw):
    return SetupConfig(data_dir=root / "data", report_dir=root / "rep", sim=True, **kw)


@pytest.fixture(scope="module")
def to_home(tmp_path_factory):
    counts = {}
    for seed in SEEDS:
        base = tmp_path_factory.mktemp(f"zoom_spots_{seed}")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(st, "STAGES", st.STAGES[:st.STAGES.index("home") + 1])
            run_setup(_sim_rig(**SIM, seed=seed), _cfg(base))
        state = json.loads((base / "data" / "setup_state.json").read_text())
        assert state["stages"]["home"]["status"] == "done", state["stages"]
        m = KeyframeMap.load(base / "data" / "map")
        bounds = state["stages"]["map"].get("bounds") or {}
        home = tuple(state["stages"]["home"]["summary"]["home_pose"])
        spots = st.zoom_spots(m, home_pose=home, pan_limits=None if bounds.get("pan_endless") else tuple(bounds.get("pan") or ()) or None)
        counts[seed] = len(spots)
        if len(spots) >= 2:
            top = st.tilt_top(m, bounds, home)
            return base, spots, [st.zoom_measure_pose(sp, top) for sp in spots], seed
    pytest.fail(f"no simulated world with two zoom spots: {counts}")


def _zoom_only(to_home, tmp_path, monkeypatch, runs=1, cfg=None, steady=True, **sim):
    base, _, _, seed = to_home
    shutil.copytree(base / "data", tmp_path / "data")
    monkeypatch.setattr(st, "STAGES", st.STAGES[:st.STAGES.index("zoom") + 1])
    rig = _sim_rig(**{**SIM, "seed": seed, **(STEADY if steady else {}), **sim})
    results = []
    for _ in range(runs):
        results.append(run_setup(rig, _cfg(tmp_path, **(cfg or {}))))
        if results[-1]["status"] != "paused":
            break
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    zoom = json.loads((tmp_path / "rep" / "zoom.json").read_text())
    return results, state, zoom, rig


def _levels_by_spot(zoom):
    out: dict[int, list[float]] = {}
    for t in zoom["spots"]:
        out[t["id"]] = list(t.get("levels_done") or [])
    return out


def test_an_unsteady_spot_is_not_measured(to_home, tmp_path, monkeypatch):
    _, spots, poses, _ = to_home
    first = spots[0]
    pan, tilt = poses[0]
    # leaves shimmering at the rule's first spot. At this textured spot it shows as shift:
    # 0.30-0.38 px between still frames, correlation 0.80-0.87 (the real unsteady keyframe:
    # 0.30 px, 0.43; steady spots <= 0.06 px). The earlier limits (0.6 px, 0.3) let it pass.
    _, state, zoom, _ = _zoom_only(to_home, tmp_path, monkeypatch, steady=False, shimmer_region=(pan, tilt, 5.0, 50.0))
    assert state["stages"]["zoom"]["status"] == "done", state["stages"]["zoom"].get("error")
    entry = next(t for t in zoom["spots"] if t["id"] == first["id"])
    assert entry["status"] == "unsteady", entry
    pr = entry["probe"]
    assert pr["min_response"] < st.ZOOM_PROBE_MIN_RESPONSE or pr["max_shift_px"] > st.ZOOM_PROBE_MAX_SHIFT_PX, pr
    assert not entry.get("levels_done")
    for t in zoom["spots"]:
        if t.get("levels_done"):
            assert t["probe"]["ok"] and t["probe"]["min_response"] >= st.ZOOM_PROBE_MIN_RESPONSE, t
    assert all(lv.get("spot") != first["id"] for lv in state["stages"]["zoom"]["progress"]["levels"])
    md = (tmp_path / "rep" / "setup_report.md").read_text()
    assert f"Rejected: keyframe {first['id']}: image centre not steady" in md


def test_a_level_that_fails_at_a_spot_is_measured_at_the_next(to_home, tmp_path, monkeypatch, vision):
    from image_guided_ptz.stages import zoomcheck as zc

    _, spots, poses, _ = to_home
    first = spots[0]
    pan, tilt = poses[0]
    if first["tilt"] > tilt:
        # just below the upper stop: with the usual margin of 3 deg a level before 3.8x can end there (seed
        # 58: the camera ran into it, and the next spot measured the rest). More room, so only the rule fails
        more = 5.0
        monkeypatch.setattr(st, "ZOOM_TILT_STOP_MARGIN_DEG", st.ZOOM_TILT_STOP_MARGIN_DEG + more)
        tilt -= more
    # at the first spot no pair of pictures matches from 3x on, once the zoom range is known
    # (stand-in for the real unsteady keyframe at 3.8x: still pictures, nothing to match)
    measure = zc.measure_zoom_speeds

    def nothing_matches_here(*a, **kw):
        if not vision.rules:
            vision.on("align", cur_zoom_above=3.0, cur_near=(pan, tilt, 9.0)).miss()
        return measure(*a, **kw)

    monkeypatch.setattr(zc, "measure_zoom_speeds", nothing_matches_here)
    _, state, zoom, _ = _zoom_only(to_home, tmp_path, monkeypatch)
    assert state["stages"]["zoom"]["status"] == "done", state["stages"]["zoom"].get("error")
    by_spot = _levels_by_spot(zoom)
    entry = next(t for t in zoom["spots"] if t["id"] == first["id"])
    assert entry["status"] == "level_failed" and entry["failed_level"] == 3.8, entry
    assert by_spot[first["id"]] == [lv for lv in ZOOM_SPEED_LEVELS if lv < 3], by_spot  # the fine levels stay
    second = [t for t in zoom["spots"] if 3.8 in (t.get("levels_done") or [])]
    assert len(second) == 1 and second[0]["id"] != first["id"], by_spot
    assert geo.angular_distance(tuple(second[0]["measure_pose"]), (pan, tilt)) > 9.0
    # every level counted once; the table holds a row above 3x for both axes
    done = state["stages"]["zoom"]["progress"]["done"]
    assert sorted(done) == sorted(ZOOM_SPEED_LEVELS), done
    cal = yaml.safe_load((tmp_path / "data" / "calibration.yaml").read_text())
    for axis in ("pan", "tilt"):
        zs = [z for z, _ in cal["speed_scale_axis"][axis]]
        assert max(zs) > 3.0, (axis, zs)
    md = (tmp_path / "rep" / "setup_report.md").read_text()
    assert f"Keyframe {first['id']}: zoom level 3.8× failed" in md and "from there count" in md


def test_without_every_level_the_setup_says_zoom_incomplete_and_redo_completes_it(to_home, tmp_path, monkeypatch):
    # nowhere can the image be matched from 3x on: 3.8x is missing at every spot
    results, state, zoom, _ = _zoom_only(to_home, tmp_path, monkeypatch, zoom_blind_region=(0.0, 0.0, 180.0, 3.0))
    zs = state["stages"]["zoom"]
    assert zs["status"] == "done", zs.get("error")  # map, home and the rest are kept
    summ = zs["summary"]
    assert summ["complete"] is False and summ["levels_missing"] == [3.8], summ
    failed = [t for t in zoom["spots"] if t.get("status") == "level_failed"]
    assert 1 <= len(failed) <= st.ZOOM_SPOT_TRIES, zoom["spots"]
    assert "the zoom level 3.8× failed" in summ["reason"], summ["reason"]
    v = results[-1]["verdict"]
    assert v["result"] == "ZOOM_INCOMPLETE" and not v["reasons"], v
    assert "Zoom table incomplete: missing levels 3.8×" in v["warnings"][0], v
    assert "--redo-zoom" in v["warnings"][0]
    # the table holds only what was measured, without a gap, and says so
    cal = yaml.safe_load((tmp_path / "data" / "calibration.yaml").read_text())
    zt = cal["notes"]["zoom_table"]
    assert zt["complete"] is False and zt["missing"] == [3.8] and 2.0 < zt["valid_up_to"] < 2.6, zt
    for axis in ("pan", "tilt"):
        assert max(z for z, _ in cal["speed_scale_axis"][axis]) <= zt["valid_up_to"] + 1e-9
    md = (tmp_path / "rep" / "setup_report.md").read_text()
    assert "**Result: ZOOM_INCOMPLETE**" in md and "> **Warning:** Zoom table incomplete" in md

    # later, on a calm day: only the zoom stage again; the levels done stay, 3.8x is added
    rig = _sim_rig(**SIM, seed=to_home[3], **STEADY)
    res = run_setup(rig, _cfg(tmp_path, redo_zoom=True))
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    zs = state["stages"]["zoom"]
    assert res["verdict"]["result"] == "PASS", res["verdict"]
    assert zs["summary"]["complete"] is True and zs["redone"][0]["complete"] is False, zs.get("redone")
    assert sorted(zs["progress"]["done"]) == sorted(ZOOM_SPEED_LEVELS)
    new_levels = [lv["target"] for lv in zs["progress"]["levels"]][-1:]
    assert new_levels == [3.8], zs["progress"]["levels"]  # only the missing level was measured
    cal = yaml.safe_load((tmp_path / "data" / "calibration.yaml").read_text())
    assert cal["notes"]["zoom_table"]["complete"] is True
    assert max(z for z, _ in cal["speed_scale_axis"]["pan"]) > 3.0


def test_all_spots_unsteady_gives_a_wind_warning_and_no_zoom_table(to_home, tmp_path, monkeypatch):
    # leaves moving everywhere (a windy day), strong enough for richly textured spots too: at 50
    # grey levels one still correlated 0.88 (the real unsteady spot: 0.43). Only while the probe
    # looks: this strong it would also keep the camera from finding the spots
    probe = st.centre_probe

    def windy(s, *a, **kw):
        world = s.driver.camera.world
        calm = world.params
        world.params = replace(calm, shimmer_region=(0.0, -20.0, 180.0, 90.0))
        try:
            return probe(s, *a, **kw)
        finally:
            world.params = calm

    monkeypatch.setattr(st, "centre_probe", windy)
    results, state, zoom, _ = _zoom_only(to_home, tmp_path, monkeypatch, steady=False)
    summ = state["stages"]["zoom"]["summary"]
    assert state["stages"]["zoom"]["status"] == "done"
    assert summ["complete"] is False and summ["levels_missing"] == list(ZOOM_SPEED_LEVELS), summ
    assert all(t["status"] == "unsteady" for t in zoom["spots"]), zoom["spots"]
    assert "unsteady image centre" in summ["reason"] and "wind" in summ["reason"], summ["reason"]
    assert results[-1]["verdict"]["result"] == "ZOOM_INCOMPLETE"
    cal = yaml.safe_load((tmp_path / "data" / "calibration.yaml").read_text())
    assert not cal.get("speed_scale_axis") and cal["notes"]["zoom_table"]["valid_up_to"] == 1.0


def test_the_zoom_stage_pauses_between_levels_and_continues(to_home, tmp_path, monkeypatch):
    from image_guided_ptz.stages import calibrate

    ranges: list[int] = []
    measure_range = calibrate.measure_zoom_range
    monkeypatch.setattr(calibrate, "measure_zoom_range", lambda *a, **kw: ranges.append(1) or measure_range(*a, **kw))
    results, state, _, _ = _zoom_only(to_home, tmp_path, monkeypatch, runs=8, cfg={"max_seconds": 420})
    zs = state["stages"]["zoom"]
    assert zs["status"] == "done", zs.get("error")
    assert zs.get("chunks_paused", 0) >= 1, zs
    assert [r["status"] for r in results][:-1] == ["paused"] * (len(results) - 1)
    # every wanted level counts once and is measured once. One exception by design: when the time
    # runs out before the gaps between the fine levels are filled, the last of them comes again
    levels = [lv for lv in zs["progress"]["levels"] if not lv.get("fill")]
    assert sorted(zs["progress"]["done"]) == sorted(ZOOM_SPEED_LEVELS)
    targets = [lv["target"] for lv in levels]
    if targets.count(ZOOM_FINE_MAX) == 2:
        first = targets.index(ZOOM_FINE_MAX)
        before = distinct_zooms([lv["reached"] for lv in levels[:first + 1] if not lv.get("same_zoom_as")])
        assert len(before) < ZOOM_FINE_MIN_DISTINCT, levels
        del targets[first]
    assert sorted(targets) == sorted(ZOOM_SPEED_LEVELS), levels
    # the zoom range is measured once, not again after a pause
    assert len(ranges) == 1
    assert zs["progress"]["zoom_fit"]["zoom_max"] >= 3.0
    rows = zs["progress"]["rows"]
    assert len(rows["pan"]) == len(rows["tilt"]) == len({round(math.log(r[0]), 2) for r in rows["pan"]})


def _step(below, above):
    return {f"{a}_zoom_speed_table": ((1.0, 1.0), (below, 1.0), (above, 0.3)) for a in ("pan", "tilt")}


def test_the_setup_measures_more_where_the_speed_jumps(to_home, tmp_path, monkeypatch):
    # this camera turns at 30 % from 2.9x on; the planned levels leave 2.2x to 3.8x open
    results, state, _, _ = _zoom_only(to_home, tmp_path, monkeypatch, runs=8, cfg={"max_seconds": 700}, **_step(2.7, 2.9))
    prog = state["stages"]["zoom"]["progress"]
    assert state["stages"]["zoom"]["status"] == "done" and len(results) > 1  # also across a pause
    assert sorted(prog["done"]) == sorted(ZOOM_SPEED_LEVELS)
    measured = [e for e in prog["extra"] if e["done"]]
    assert measured and all(2.2 < e["target"] < 3.8 for e in measured), prog["extra"]
    cal = yaml.safe_load((tmp_path / "data" / "calibration.yaml").read_text())
    for axis in ("pan", "tilt"):
        assert any(2.3 < z < 3.6 for z, _ in cal["speed_scale_axis"][axis]), cal["speed_scale_axis"]


def test_a_speed_jump_with_scatter_gives_a_complete_table(to_home, tmp_path, monkeypatch):
    """Which further rows are measured is left to chance here; the table is complete and they stay few."""
    _, state, _, _ = _zoom_only(to_home, tmp_path, monkeypatch, steady=False, **_step(2.7, 2.9))
    zs = state["stages"]["zoom"]
    assert zs["status"] == "done" and zs["summary"]["complete"] and len(zs["progress"]["extra"]) <= 3, zs["summary"]


@pytest.mark.parametrize("error, tries", [("tilt: end stop", 2), ("pan: end stop", 2), ("zoom step not measured", 1)])
def test_an_extra_level_that_fails_is_left_out(to_home, tmp_path, monkeypatch, error, tries):
    """After a stop it is tried once more at its spot, as a planned level is; for any other reason it is not."""
    import image_guided_ptz.stages.zoomcheck as zc

    real, tilts = zc.measure_zoom_speeds, []
    # room enough that no planned level needs the one repeat of the spot first (as at seed 58)
    monkeypatch.setattr(st, "ZOOM_TILT_STOP_MARGIN_DEG", 8.0)

    def measure(s, mdl, *, levels, rows, before_level, **kw):
        if levels[0] in ZOOM_SPEED_LEVELS:
            return real(s, mdl, levels=levels, rows=rows, before_level=before_level, **kw)
        before_level(levels[0])
        tilts.append((levels[0], s.driver.camera.true_pose()[1]))
        # as the measurement hands it over: the reason is at the level
        return {"levels": [{"target": levels[0], "reached": levels[0], "failed": True, "error": error}], "rows": rows,
                "done": [], "paused": False, "failed_level": levels[0]}

    monkeypatch.setattr(zc, "measure_zoom_speeds", measure)
    _, state, _, _ = _zoom_only(to_home, tmp_path, monkeypatch, **_step(2.7, 2.9))
    zs = state["stages"]["zoom"]
    assert zs["status"] == "done" and zs["summary"]["complete"] is True, zs
    assert [(e["done"], e["error"]) for e in zs["progress"]["extra"]] == [(False, error)]  # said once, and why not
    assert len(tilts) == tries and len({target for target, _ in tilts}) == 1, tilts
    (spot,) = zs["progress"]["tried"]
    assert ("driven_to_again" in spot) is (tries == 2), spot
    assert len([t for t in zs["progress"]["tried"] if t["status"] == "used"]) == 1  # and no other spot for it


@pytest.mark.parametrize("fails", ["no match on the way", SafetyAbort("too dark")])
def test_the_table_stays_when_the_way_back_for_an_extra_level_fails(to_home, tmp_path, monkeypatch, fails):
    import image_guided_ptz.stages.zoomcheck as zc
    from image_guided_ptz.stages import goto

    real, drive, asked = zc.measure_zoom_speeds, goto.goto_pose, []
    monkeypatch.setattr(st, "ZOOM_TILT_STOP_MARGIN_DEG", 8.0)  # as above

    def measure(s, mdl, *, levels, rows, **kw):
        if levels[0] in ZOOM_SPEED_LEVELS:
            return real(s, mdl, levels=levels, rows=rows, **kw)
        asked.append(levels[0])
        return {"levels": [{"target": levels[0], "reached": levels[0], "failed": True, "error": "tilt: end stop"}], "rows": rows,
                "done": [], "paused": False, "failed_level": levels[0]}

    def back(*args, **kw):
        if not asked:
            return drive(*args, **kw)
        if isinstance(fails, str):
            return {"error": fails}
        raise fails

    monkeypatch.setattr(zc, "measure_zoom_speeds", measure)
    monkeypatch.setattr(goto, "goto_pose", back)
    _, state, _, _ = _zoom_only(to_home, tmp_path, monkeypatch, **_step(2.7, 2.9))
    zs = state["stages"]["zoom"]
    assert zs["status"] == "done" and zs["attempts"] == 1 and zs["summary"]["complete"], zs
    assert len(asked) == 1 and [e["done"] for e in zs["progress"]["extra"]] == [False], zs["progress"]["extra"]
    assert ("could not be used again" if isinstance(fails, str) else "too dark") in zs["progress"]["extra"][0]["error"]
    assert [t["status"] for t in zs["progress"]["tried"]] == ["used"], zs["progress"]["tried"]  # and no other spot


@pytest.mark.parametrize("cut", ["ctrl-c", "ctrl-c on the drive", "pause", "unsteady spot"])
def test_a_repeat_of_an_extra_level_that_is_cut_short_costs_nothing(to_home, tmp_path, monkeypatch, cut):
    """After a stop the extra level gets its second try. Whatever cuts that short, the complete table stays,
    and the next run ends the stage."""
    import image_guided_ptz.stages.zoomcheck as zc
    from image_guided_ptz.stages import goto

    real, drive, probe, asked, hit = zc.measure_zoom_speeds, goto.goto_pose, st.centre_probe, [], []
    monkeypatch.setattr(st, "ZOOM_TILT_STOP_MARGIN_DEG", 8.0)  # as above

    def measure(s, mdl, *, levels, rows, **kw):
        if levels[0] in ZOOM_SPEED_LEVELS:
            return real(s, mdl, levels=levels, rows=rows, **kw)
        asked.append(levels[0])
        if len(asked) == 2 and not hit:
            hit.append(cut)
            if cut == "ctrl-c":
                raise KeyboardInterrupt
            if cut == "pause":
                return {"levels": [], "rows": rows, "done": [], "paused": True, "failed_level": None}
        return {"levels": [{"target": levels[0], "reached": levels[0], "failed": True, "error": "tilt: end stop"}], "rows": rows,
                "done": [], "paused": False, "failed_level": levels[0]}

    def back(*args, **kw):
        if asked and not hit and cut == "ctrl-c on the drive":
            hit.append(cut)
            raise KeyboardInterrupt
        return drive(*args, **kw)

    def look(s, **kw):
        found = probe(s, **kw)
        if asked and cut == "unsteady spot":
            hit.append(cut)
            return {**found, "ok": False}
        return found

    def written():
        state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
        return state["stages"]["zoom"], yaml.safe_load((tmp_path / "data" / "calibration.yaml").read_text())["notes"]["zoom_table"]

    monkeypatch.setattr(zc, "measure_zoom_speeds", measure)
    monkeypatch.setattr(goto, "goto_pose", back)
    monkeypatch.setattr(st, "centre_probe", look)
    try:
        _zoom_only(to_home, tmp_path, monkeypatch, **_step(2.7, 2.9))
    except KeyboardInterrupt:
        assert cut.startswith("ctrl-c")
    zs, table = written()
    assert hit and table["complete"], (hit, table)
    if zs["status"] != "done":
        run_setup(_sim_rig(**{**SIM, "seed": to_home[3], **STEADY, **_step(2.7, 2.9)}), _cfg(tmp_path))
        zs, table = written()
    assert zs["status"] == "done" and zs["summary"]["complete"] and table["complete"], zs
    assert all(t["status"] == "used" for t in zs["progress"]["tried"]), zs["progress"]["tried"]


@pytest.mark.parametrize("ends", [SafetyAbort("too dark"), KeyboardInterrupt()])
def test_whatever_ends_an_extra_level_the_complete_table_stays(to_home, tmp_path, monkeypatch, ends):
    import image_guided_ptz.stages.zoomcheck as zc

    real, asked = zc.measure_zoom_speeds, []

    def measure(s, mdl, *, levels, **kw):
        if levels[0] in ZOOM_SPEED_LEVELS:
            return real(s, mdl, levels=levels, **kw)
        asked.append(levels[0])
        mdl.speed_scale_axis["pan"] = [[1.0, 1.0], [2.0, 9.0]]  # left half-way
        s.pulse(zoom=1, duration_ms=800)
        raise ends

    monkeypatch.setattr(zc, "measure_zoom_speeds", measure)
    stopped = isinstance(ends, KeyboardInterrupt)
    if stopped:
        with pytest.raises(KeyboardInterrupt):
            _zoom_only(to_home, tmp_path, monkeypatch, **_step(2.7, 2.9))
        state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    else:
        _, state, _, rig = _zoom_only(to_home, tmp_path, monkeypatch, **_step(2.7, 2.9))
    zs = state["stages"]["zoom"]
    assert len(asked) == 1 and [e["done"] for e in zs["progress"]["extra"]] == [False], zs["progress"]["extra"]
    if not stopped:
        assert zs["status"] == "done" and zs["attempts"] == 1 and zs["summary"]["complete"], zs
        assert "too dark" in zs["progress"]["extra"][0]["error"]
        assert rig.sim_camera.true_pose()[2] == pytest.approx(1.0, abs=0.02)  # not left zoomed in
    cal = yaml.safe_load((tmp_path / "data" / "calibration.yaml").read_text())
    assert cal["notes"]["zoom_table"]["complete"]
    assert 9.0 not in [f for _, f in cal["speed_scale_axis"]["pan"]] and len(cal["speed_scale_axis"]["pan"]) > 3


def test_extra_levels_are_few_and_not_worth_another_spot(to_home, tmp_path, monkeypatch):
    import image_guided_ptz.stages.zoomcheck as zc

    real, asked = zc.measure_zoom_speeds, []

    def measure(s, mdl, *, levels, rows, before_level, **kw):
        if levels[0] in ZOOM_SPEED_LEVELS:
            return real(s, mdl, levels=levels, rows=rows, before_level=before_level, **kw)
        asked.append(levels[0])
        return {"levels": [], "rows": rows, "done": [], "paused": False, "failed_level": levels[0], "error": "no match"}

    monkeypatch.setattr(zc, "measure_zoom_speeds", measure)
    monkeypatch.setattr(zc, "jump_level", lambda table, rows, tried, **kw: 2.5 + 0.1 * len(tried))
    _, state, _, rig = _zoom_only(to_home, tmp_path, monkeypatch)
    assert state["stages"]["zoom"]["status"] == "done" and len(asked) == 3, asked

    # ended after the last planned level: none of the spots is in use any more
    zs = state["stages"]["zoom"]
    zs.update(status="pending")
    zs["progress"].update(extra=[], complete=False)
    (tmp_path / "data" / "setup_state.json").write_text(json.dumps(state))
    asked.clear()
    run_setup(rig, _cfg(tmp_path))
    state = json.loads((tmp_path / "data" / "setup_state.json").read_text())
    assert state["stages"]["zoom"]["status"] == "done" and not asked, asked


def test_one_extra_row_is_enough_where_the_speed_changes_evenly(to_home, tmp_path, monkeypatch):
    # slows down with 1/zoom: big differences between the levels, but no step
    _, state, _, _ = _zoom_only(to_home, tmp_path, monkeypatch, pan_zoom_speed_exp=1.0, tilt_zoom_speed_exp=1.0)
    prog = state["stages"]["zoom"]["progress"]
    extra = prog["extra"]
    assert 1 <= len(extra) <= 2, extra  # one per gap at most
    assert any(e.get("as_expected") for e in extra), extra  # one row did tell that there is no step
    # One that crept into a stop is left out of the table (docs/decisions.md), and for no other reason
    levels = {lv["target"]: lv for lv in prog["levels"]}
    for e in extra:
        if e["done"]:
            assert e["as_expected"], extra
        else:
            level = levels[e["target"]]
            assert level["failed"] and "end stop" in level["error"], level
            zooms = [row[0] for axis in ("pan", "tilt") for row in prog["rows"][axis]]
            assert zooms and all(abs(z - level["reached"]) > 0.01 for z in zooms), prog["rows"]


def test_which_failed_levels_ran_into_a_stop():
    assert st.ran_into_stop("tilt: end stop", -20.0, 0.0, None)
    assert st.ran_into_stop("tilt: speed not positive", -40.5, 0.0, -43.5)
    assert not st.ran_into_stop("tilt: speed not positive", -20.0, 0.0, -43.5)  # no stop near
    assert not st.ran_into_stop("pan: speed not positive", -40.5, 0.0, -43.5)
    assert not st.ran_into_stop("zoom step not measured", -40.5, 0.0, -43.5)
    assert not st.ran_into_stop(None, -40.5, 0.0, None)


@pytest.mark.parametrize("times", [1, 2])
def test_a_level_that_ended_at_an_end_stop_is_repeated_once_at_its_spot(to_home, tmp_path, monkeypatch, times):
    """The measurement creeps a little with every level; near a stop it can end there. Upward, into the stop: the
    repeat is measured further below it, and a creep downward could end beside that place."""
    from image_guided_ptz.stages import zoomcheck

    _, spots, poses, _ = to_home
    real, failures, starts = zoomcheck.measure_zoom_speeds, [], []

    def crept(s, mdl, *, levels, rows, **kw):
        cam = s.driver.camera
        starts.append(cam.true_pose()[:2])
        if len(failures) < times:  # as if 1.8x had been measured down to the stop
            failures.append(levels[0])
            s.pulse(tilt=1, duration_ms=2000)
            starts.append(cam.true_pose()[:2])
            return {"levels": [{"target": levels[0], "reached": levels[0], "failed": True, "error": "tilt: end stop"}],
                    "rows": rows, "done": [], "paused": False, "failed_level": levels[0], "error": None}
        return real(s, mdl, levels=levels, rows=rows, **kw)

    monkeypatch.setattr(zoomcheck, "measure_zoom_speeds", crept)
    _, state, zoom, rig = _zoom_only(to_home, tmp_path, monkeypatch)
    first = zoom["spots"][0]
    assert first["id"] == spots[0]["id"] and first["driven_to_again"]["error"] == "tilt: end stop"
    # Driven back to the spot, not measured where it had crept to. Compared with where the setup wants to
    # measure, on its own map: the first drive may itself have ended 0.8 deg beside it
    m, goal = KeyframeMap.load(tmp_path / "data" / "map"), tuple(first["measure_pose"])
    crept_to, again = (localize(m, FeatureAligner(), rig.sim_camera.world.render(*p, 1.0), prior=goal) for p in starts[1:3])
    assert geo.angular_distance((again.pan, again.tilt), goal) < 1.0
    assert not crept_to.success or geo.angular_distance((crept_to.pan, crept_to.tilt), goal) > 1.5
    if times == 1:
        assert first["status"] == "used" and len(zoom["spots"]) == 1, zoom["spots"]
        assert state["stages"]["zoom"]["summary"]["complete"]
    else:  # a stop that is really there: the next spot, as before
        assert first["status"] == "level_failed" and first["failed_level"] == 1.8
        assert zoom["spots"][1]["id"] != first["id"]


@pytest.mark.parametrize("further", [True, False])
def test_a_level_that_crept_into_a_stop_is_repeated_further_from_it(to_home, tmp_path, monkeypatch, further):
    """At 3.8x every round begins its way up 3.5 deg higher than the last one, each time alike. Repeated at the
    same distance the level ended in the stop again and was given up at that spot (as at seed 58)."""
    from image_guided_ptz.session import Session
    from image_guided_ptz.stages import zoomcheck

    _, spots, _, _ = to_home
    pulse, begun = Session.pulse, []

    def too_far(self, *args, note="", **kw):
        if note.startswith("zoomcheck:pan"):  # a new level
            begun.clear()
        if note == "zoomcheck:tilt+1:takeup_check" and self.zoom_estimate > 3.0:
            pose = self.driver.camera.true_pose
            begun.append(pose()[1])
            for _ in range(12):  # the take-up ends higher than it should, or in the stop
                if pose()[1] >= begun[0] + 3.5 * (len(begun) - 1):
                    break
                pulse(self, tilt=1, duration_ms=200, note="too far")
        return pulse(self, *args, note=note, **kw)

    monkeypatch.setattr(Session, "pulse", too_far)
    monkeypatch.setattr(MotionModel, "backlash_deg", lambda self, key: 2.8)
    monkeypatch.setattr(zoomcheck, "jump_level", lambda *a, **kw: None)  # no further rows
    monkeypatch.setattr(st, "zoom_spots", lambda *a, **kw: [dict(sp, tilt=0.0) for sp in spots])  # below the upper stop
    if not further:  # as it was: the case is one the rule is needed for
        monkeypatch.setattr(st, "zoom_margin_after_a_stop", lambda mdl: st.ZOOM_TILT_STOP_MARGIN_DEG)
    _, state, zoom, _ = _zoom_only(to_home, tmp_path, monkeypatch, **_step(2.7, 2.9))
    first = zoom["spots"][0]
    assert first["driven_to_again"] == {"level": 3.8, "error": "tilt: end stop"}, zoom["spots"]
    if further:  # without, another spot may still complete the table (seed 60)
        assert state["stages"]["zoom"]["summary"]["complete"], zoom["spots"]
    assert first["status"] == ("used" if further else "level_failed"), zoom["spots"]
    if further:
        assert len(zoom["spots"]) == 1, zoom["spots"]
        assert first["measure_pose"][1] == pytest.approx(first["tilt_top"] - 3.0 - 3 * 2.8)


@pytest.mark.parametrize("up, down, margin", [(0.0, 0.0, 3.0), (0.67, 0.5, 5.01), (2.0, 3.0, 12.0)])
def test_how_far_from_the_stops_a_level_is_repeated(up, down, margin):
    model = SimpleNamespace(backlash_deg={"tilt+": up, "tilt-": down}.get)
    assert st.zoom_margin_after_a_stop(model) == pytest.approx(margin)
    # whatever the room between the stops: never nearer to one than at the first try, never beyond one
    for bottom in (-60.0, -25.0, -20.0, -8.0, -5.0):
        for tilt in (0.0, bottom / 2, bottom):
            before, again = (st.zoom_measure_pose({"pan": 0.0, "tilt": tilt}, 0.0, bottom, m)[1]
                             for m in (st.ZOOM_TILT_STOP_MARGIN_DEG, margin))
            assert min(-again, again - bottom) >= min(-before, before - bottom, margin) - 1e-9, (bottom, tilt, before, again)
            assert min(-again, again - bottom) >= min(margin, -bottom / 2) - 1e-9


@pytest.mark.parametrize("skip", [False, True])
def test_skip_zoom_leaves_out_further_levels_when_all_planned_ones_are_done(to_home, tmp_path, monkeypatch, skip):
    """The setup paused after the planned levels, one of the further ones was still open."""
    from image_guided_ptz.stages import zoomcheck

    monkeypatch.setattr(zoomcheck, "jump_level", lambda *a, **kw: None)
    results, state, _, rig = _zoom_only(to_home, tmp_path, monkeypatch)
    zoom = state["stages"]["zoom"]
    assert zoom["summary"]["complete"]
    zoom["status"] = "pending"
    zoom["progress"].pop("complete")
    zoom["progress"]["tried"][-1]["status"] = "in_use"
    (tmp_path / "data" / "setup_state.json").write_text(json.dumps(state))
    asked = []
    monkeypatch.setattr(zoomcheck, "jump_level", lambda *a, **kw: None if asked else 2.9)

    def measured(s, mdl, *, levels, rows, **kw):
        asked.append(levels)
        return {"levels": [], "rows": rows, "done": [], "paused": False, "failed_level": None, "error": "stub"}

    monkeypatch.setattr(zoomcheck, "measure_zoom_speeds", measured)
    run_setup(rig, _cfg(tmp_path, skip_zoom=skip))
    zoom = json.loads((tmp_path / "data" / "setup_state.json").read_text())["stages"]["zoom"]
    assert asked == ([] if skip else [(2.9,)])
    assert zoom["summary"]["complete"] and not zoom["summary"].get("left_out")
    assert zoom["progress"]["tried"][-1]["status"] == "used"
