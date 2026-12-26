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
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace

import pytest
import yaml

from image_guided_ptz import geometry as geo
from image_guided_ptz.mapping import KeyframeMap
from image_guided_ptz.stages import setup as st
from image_guided_ptz.stages.setup import SetupConfig, run_setup
from image_guided_ptz.stages.zoomcheck import ZOOM_FINE_MAX, ZOOM_FINE_MIN_DISTINCT, ZOOM_SPEED_LEVELS, distinct_zooms

from test_mapping import _sim_rig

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


def _zoom_only(to_home, tmp_path, monkeypatch, runs=1, cfg=None, **sim):
    base, _, _, seed = to_home
    shutil.copytree(base / "data", tmp_path / "data")
    monkeypatch.setattr(st, "STAGES", st.STAGES[:st.STAGES.index("zoom") + 1])
    rig = _sim_rig(**SIM, seed=seed, **sim)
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
    _, state, zoom, _ = _zoom_only(to_home, tmp_path, monkeypatch, shimmer_region=(pan, tilt, 5.0, 50.0))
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
    rig = _sim_rig(**SIM, seed=to_home[3])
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
    results, state, zoom, _ = _zoom_only(to_home, tmp_path, monkeypatch)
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
