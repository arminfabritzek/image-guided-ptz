"""A map whose views do not fit together although their pictures match: the user is told where and what
the likely cause is, and the map stays exactly as it is."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz import mapping
from image_guided_ptz.mapping import Keyframe, KeyframeMap, find_breaks, judge_breaks, optimize_poses
from image_guided_ptz.stages import map_extend
from image_guided_ptz.stages import setup as setup_stage
from image_guided_ptz.stages.map_extend import run_map_extend
from image_guided_ptz.stages.mapping import run_mapping
from image_guided_ptz.stages.setup import SetupRunner, check_home_view

from test_mapping import _sim_rig
from test_session_bringup import _true_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay"))
import tape  # noqa: E402

SIZE = (400, 224)
FOCAL = 460.0  # 47 deg wide
START = 7  # the start view, in the middle of the upper row


def _map(root, truth, held, *, lens=1.0, wrong=(), weak=(), rng=None):
    """A map as noted (``held``) of a camera that really looked at ``truth``: every pair that overlaps
    matches. ``lens``: the calibrated focal length is this much of the true one. ``wrong``: further
    matches ``(i, j, d_pan)`` that put view j beside its place, left out. ``weak``: views with few points."""
    m = KeyframeMap(root, FOCAL * lens, *SIZE, meta={"fixed_keyframe": 0, "tilt_offset_deg": held[0][1]})
    k = geo.intrinsics(FOCAL, *SIZE)

    def match(i, j, d_pan=0.0):
        to = geo.rotation_world_to_cam(truth[j][0] + d_pan, truth[j][1])
        h = k @ to @ geo.rotation_world_to_cam(*truth[i]).T @ np.linalg.inv(k)
        if rng is not None:  # half a pixel, as a real match
            h = np.array([[1, 0, rng.normal(0, 0.5)], [0, 1, rng.normal(0, 0.5)], [0, 0, 1.0]]) @ h
        return h.tolist()

    for i, (p, t) in enumerate(held):
        m.keyframes.append(Keyframe(i, p, t, 1.0, "", "", "", 128.0, dr_pan=p, dr_tilt=t))
    for i in range(len(truth)):
        for j in range(i + 1, len(truth)):
            if geo.angular_distance(truth[i], truth[j]) < 32 and geo.overlap_points(np.array(match(i, j)), SIZE, SIZE):
                points = 20 if i in weak or j in weak else 120
                m.edges.append({"i": i, "j": j, "success": True, "inliers": points, "quality": 0.9, "H": match(i, j)})
    for i, j, d_pan in wrong:
        m.edges.append({"i": i, "j": j, "success": False, "inliers": 120, "quality": 0.9, "H": match(i, j, d_pan)})
    return m


def _measured(root, *, lens=1.0, elevation=0.0, seed=0, **kw):
    """A map of 60 views as the setup solves it, with a calibration that is wrong in the lens or in the
    elevation of the start view. ``seed`` None: matches without noise."""
    truth = [(16.0 * c - 112.0, t) for t in (-12.0, -24.0, -36.0, -48.0) for c in range(15)]
    held = [(p / lens, truth[START][1] + (t - truth[START][1]) / lens + elevation) for p, t in truth]
    m = _map(root, truth, held, lens=lens, rng=None if seed is None else np.random.default_rng(seed), **kw)
    optimize_poses(m, fixed=START)
    return m


def _all(m):
    return json.dumps([[(k.pan, k.tilt) for k in m.keyframes], m.edges, m.meta])


@pytest.mark.parametrize("lens", [0.7, 0.75, 1.2, 1.36])
def test_a_wrong_lens_width_is_named_and_not_the_elevation(tmp_path, lens):
    """The elevation is right here. Solved with it free, the map would fit its matches and be up to 30 deg off."""
    m = _measured(tmp_path, lens=lens)
    kept = _all(m)
    out = judge_breaks(m, START)
    assert len(out["breaks"]) >= 2 and out["cause"] == "lens", out
    assert out["lens"]["hfov_deg"] == pytest.approx(geo.hfov_deg(FOCAL, SIZE[0]), abs=1.0)
    assert _all(m) == kept


@pytest.mark.parametrize("elevation", [20.0, -20.0])
def test_a_wrong_elevation_is_named_and_not_the_lens(tmp_path, elevation):
    m = _measured(tmp_path, elevation=elevation)
    kept = _all(m)
    out = judge_breaks(m, START)
    assert out["cause"] == "elevation" and out["elevation"]["off_deg"] == pytest.approx(-elevation, abs=1.0), out
    assert _all(m) == kept


def test_nothing_is_named_when_both_are_wrong(tmp_path):
    out = judge_breaks(_measured(tmp_path, lens=1.2, elevation=12.0), START)
    assert out["breaks"] and out["cause"] is None, out


def test_a_small_error_of_the_lens_is_not_named(tmp_path, monkeypatch):
    m = _measured(tmp_path, lens=1.08)
    monkeypatch.setattr(mapping, "BREAK_DEG", 0.5)  # it breaks nothing by itself
    out = judge_breaks(m, START)
    assert out["breaks"] and out["lens"]["cost"] < mapping.CAUSE_SHARE * out["elevation"]["cost"] and out["cause"] is None, out


def test_a_lens_that_does_not_explain_the_breaks_is_not_their_cause(tmp_path):
    """The lens is 14 % off, which bends this map but breaks nothing. The break is a wrong match."""
    m = _measured(tmp_path, lens=1.14, wrong=[(40, 41, -7.0)])
    out = judge_breaks(m, START)
    assert [b["views"] for b in out["breaks"]] == [[40, 41]], out
    assert out["lens"]["cost"] < mapping.CAUSE_SHARE * out["elevation"]["cost"] and out["cause"] is None, out


def _sound(root, **kw):
    truth = [(14.0 * c, t) for c in range(8) for t in (-20.0, -32.0)]
    return _map(root, truth, truth, **kw)


@pytest.mark.parametrize("wrong", [
    [(4, 6, 12.0)],  # one wrong match
    [(4, 6, 12.0), (5, 9, -9.0)],  # two that say different things
    [(4, 6, 12.0), (5, 6, 12.0), (8, 6, 12.0)],  # a fence that repeats: all say the same
])
def test_wrong_matches_are_named_without_a_cause(tmp_path, wrong):
    m = _sound(tmp_path, wrong=wrong)
    kept = _all(m)
    out = judge_breaks(m, 0)
    assert [b["views"] for b in out["breaks"]] == [[i, j] for i, j, _ in wrong] and out["cause"] is None, out
    assert _all(m) == kept


@pytest.mark.parametrize("shift", [8.0, 12.0, -12.0])
@pytest.mark.parametrize("n", [2, 3, 4])
def test_wrong_matches_that_close_the_ring_change_nothing(tmp_path, n, shift):
    """25 columns nearly all the way round. The first and the last look alike and agree with each other."""
    truth = [(14.0 * c, t) for c in range(25) for t in (-15.0, -27.0)]
    ends = [(0, 48), (1, 49), (0, 49), (1, 48)][:n]
    m = _map(tmp_path, truth, truth, wrong=[(i, j, shift) for i, j in ends])
    m.edges = [e for e in m.edges if not e["success"] or abs(truth[e["i"]][0] - truth[e["j"]][0]) < 180]
    kept = _all(m)
    out = judge_breaks(m, 0)
    assert len(out["breaks"]) == n and out["cause"] is None, out
    assert _all(m) == kept


def test_a_view_that_hangs_on_weak_matches_stays_with_the_others(tmp_path):
    m = _measured(tmp_path, lens=1.36, weak={40})
    kept = _all(m)
    out = judge_breaks(m, START)
    assert out["cause"] == "lens" and not any(40 in b["views"] for b in out["breaks"])
    assert _all(m) == kept


@pytest.mark.parametrize("off, broken", [(4.9, False), (5.1, True)])
def test_from_where_on_two_views_are_held_apart(tmp_path, off, broken):
    """The turn moves what both pictures show by nearly as much as the view: compared to that distance."""
    m = _sound(tmp_path)
    m.edges = [next(e for e in m.edges if (e["i"], e["j"]) == (4, 6))]

    def seen():
        poses = np.array([(k.pan, k.tilt) for k in m.keyframes])
        return float(mapping._off_deg(mapping._apart(m, mapping._judged_pairs(m)[0], poses))[0])

    m.keyframes[6].tilt += 5.0
    m.keyframes[6].tilt += off - seen()
    assert seen() == pytest.approx(off, abs=0.05) and bool(find_breaks(m)) is broken


@pytest.mark.parametrize("points, stretched, judged", [(25, 1.0, True), (24, 1.0, False), (120, 1.25, False)])
def test_which_matches_are_judged(tmp_path, points, stretched, judged):
    """Too few points, or a picture that no turn of the camera explains (something near), say nothing."""
    m = _sound(tmp_path, wrong=[(4, 6, 12.0)])
    m.edges = m.edges[-1:]
    m.edges[0].update(inliers=points, H=(np.diag([1.0, stretched, 1.0]) @ np.asarray(m.edges[0]["H"])).tolist())
    assert bool(find_breaks(m)) is judged


def test_a_map_without_matches_has_no_break(tmp_path):
    m = _sound(tmp_path)
    m.edges = []
    assert judge_breaks(m, 0) == {"breaks": [], "cause": None}


@pytest.mark.parametrize("name", ["map_all_round_1", "map_all_round_2", "start_view_far_neighbour"])
def test_a_sound_recorded_map_has_no_break(tmp_path, name):
    m = tape.bare_map(tmp_path / "map", tape.load(name))
    optimize_poses(m, fixed=1)
    assert judge_breaks(m, 1) == {"breaks": [], "cause": None}


def test_an_elevation_as_calibrated_is_not_named(tmp_path, monkeypatch):
    """It explains the breaks best here, but is only a little off: "about 1 deg lower" explains nothing."""
    monkeypatch.setattr(mapping, "BREAK_DEG", 0.1)
    monkeypatch.setattr(mapping, "AGREES_DEG", 90.0)
    for elevation, cause in ((1.0, None), (4.0, "elevation")):
        out = judge_breaks(_measured(tmp_path, elevation=elevation, seed=None), START)
        assert out["breaks"] and out["elevation"]["off_deg"] == pytest.approx(-elevation, abs=0.3), out
        assert out["elevation"]["cost"] < mapping.CAUSE_SHARE * out["lens"]["cost"] and out["cause"] == cause, out


def _bent(root, hfov, bend):
    """A map in its right place of a camera with a lens that bends the picture; the width is right."""
    focal = geo.focal_from_hfov(hfov, SIZE[0])
    truth = [(0.4 * hfov * c, t) for c in range(6) for t in (-15.0, -15.0 - 0.25 * hfov)]
    m = KeyframeMap(root, focal, *SIZE, meta={"fixed_keyframe": 0, "tilt_offset_deg": -15.0})
    xs, ys = np.meshgrid(np.linspace(0, SIZE[0], 41), np.linspace(0, SIZE[1], 23))
    here = np.column_stack([xs.ravel(), ys.ravel()])
    seen = geo.rays(here, focal, SIZE, bend)
    for i, (p, t) in enumerate(truth):
        m.keyframes.append(Keyframe(i, p, t, 1.0, "", "", "", 128.0, dr_pan=p, dr_tilt=t))
        for j in range(i):
            v = seen @ geo.rotation_world_to_cam(*truth[i]) @ geo.rotation_world_to_cam(*truth[j]).T
            ahead = v[:, 2] > 0.1
            want = v[ahead, :2] / v[ahead, 2:]
            u = want
            for _ in range(60):  # where the bent lens draws it
                u = 0.5 * u + 0.5 * want / (1.0 + bend * (u ** 2).sum(axis=1, keepdims=True))
            there = u * focal + np.array(SIZE) / 2.0
            both = ((there >= 0) & (there <= SIZE)).all(axis=1)
            if both.sum() >= 60:
                h, _ = cv2.findHomography(here[ahead][both], there[both], 0)
                m.edges.append({"i": i, "j": j, "success": True, "inliers": 120, "quality": 0.9, "H": h.tolist()})
    return m


@pytest.mark.parametrize("hfov, bend, silent", [(45.0, 0.1, False), (90.0, 0.0, False), (90.0, 0.3, True)])
def test_a_map_with_hardly_a_pair_to_judge_is_not_called_sound(tmp_path, monkeypatch, hfov, bend, silent):
    m = _bent(tmp_path / "map", hfov, bend)
    assert len(m.edges) >= 10
    out = judge_breaks(m, 0)
    assert ("not_judged" in out) is silent, out
    if silent:
        left_out, of = out["not_judged"]
        assert of == len(m.edges) and left_out > of / 2
    m.save()
    run = _map_stage(monkeypatch, tmp_path / "map", _true_model(_sim_rig(seed=1).sim_camera.params))
    run.stage_map()
    run.stage_map()  # said once
    assert sum("could not be judged" in n for n in run.state.get("notes", [])) == silent, run.state


def test_the_start_view_of_the_real_map_is_still_accepted(tmp_path):
    """With the left out pairs taken into the map its start view was refused: near objects."""
    m = tape.bare_map(tmp_path / "map", tape.load("map_break"))
    start = (m.keyframes[1].pan, m.keyframes[1].tilt)
    before = check_home_view(m, start)
    judge_breaks(m, 1)
    assert check_home_view(m, start) == before and before["problems"] == []


# ------------------------------------------------------------------ in the setup
@pytest.fixture(params=["elevation", "lens"])
def built(request, tmp_path):
    """A map as the setup makes it, by a camera whose start view or lens was measured wrongly."""
    rig = _sim_rig(seed=21, start_zoom=1.0, tilt_limits=(-80.0, 0.0), start_tilt=-25.0, hfov_wide_deg=40.0,
                   speed_noise=0.0, duration_jitter_s=0.0)
    model = _true_model(rig.sim_camera.params)
    model.tilt_offset_deg = -5.0 if request.param == "elevation" else -25.0  # true: -25
    if request.param == "lens":
        model.focal_wide_px *= 1.36
    run_mapping(rig, model=model, out=tmp_path / "seed", map_dir=tmp_path / "map", pan_half_span_deg=20, tilt_span_deg=0)
    top = model.tilt_offset_deg + (0.0 if request.param == "elevation" else 15.0)
    rep = run_map_extend(rig, model, map_dir=tmp_path / "map", source_map=None, pan_range=(-140, 60),
                         tilt_range=(top, top - 36.0), overlap=0.6, sim=True, out=tmp_path / "more")
    return request.param, tmp_path / "map", rep, model


def _map_stage(monkeypatch, folder, model):
    """The setup's map stage on a map with no cell left."""
    monkeypatch.setattr(map_extend, "run_map_extend", lambda *a, **k: {"summary": {"stopped": "frontier exhausted"}})
    run = object.__new__(SetupRunner)
    run.data, run.work, run.rig, run.ran_this_invocation = folder.parent, folder.parent / "work", None, False
    run.cfg = SimpleNamespace(overlap=0.6, sim=True, tilt_span_deg=40.0)
    run.state = {"stages": {}}
    for name in ("_copy_json", "_check_return"):
        monkeypatch.setattr(run, name, lambda *a, **k: None, raising=False)
    monkeypatch.setattr(run, "remaining", lambda: None, raising=False)
    model.save(run.data / "calibration.yaml")
    return run


def test_the_setup_says_what_is_wrong_and_changes_nothing(built, monkeypatch):
    which, folder, rep, model = built
    assert rep["breaks"] == find_breaks(KeyframeMap.load(folder)) and rep["summary"]["breaks"] >= 2
    run = _map_stage(monkeypatch, folder, model)
    files = {f: f.read_bytes() for f in (folder / "map.json", run.data / "calibration.yaml")}
    result = run.stage_map()
    assert result["breaks"]["cause"] == which, result["breaks"]
    assert json.loads((run.data / "setup_state.json").read_text())["notes"] == run.state["notes"]  # a crash keeps it
    run.stage_map()  # and once more after a restart: said once
    (note,) = run.state["notes"]
    assert "do not fit together" in note and "Likely cause: " in note and "The map was not changed" in note
    assert ("the start view looks about 20 deg lower" in note) if which == "elevation" else ("the lens shows about 40 deg" in note), note
    assert {f: f.read_bytes() for f in files} == files


def test_the_setup_is_silent_about_a_sound_map_and_honest_about_a_doubtful_one(tmp_path, monkeypatch):
    model = _true_model(_sim_rig(seed=1).sim_camera.params)
    for name, wrong in (("sound", []), ("doubtful", [(4, 6, 12.0)])):
        folder = tmp_path / name / "map"
        _sound(folder, wrong=wrong).save()
        run = _map_stage(monkeypatch, folder, model)
        run.stage_map()
        notes = run.state.get("notes", [])
        assert len(notes) == len(wrong), notes
        assert all("near pan 35, tilt -20 (" in n and "The cause is not clear (a lens that bends" in n for n in notes), notes


def test_a_map_that_is_sound_now_loses_the_note_of_the_run_before(tmp_path, monkeypatch):
    folder = tmp_path / "map"
    _sound(folder, wrong=[(4, 6, 12.0)]).save()
    run = _map_stage(monkeypatch, folder, _true_model(_sim_rig(seed=1).sim_camera.params))
    run.state["notes"] = ["home: something else"]
    run.stage_map()
    assert len(run.state["notes"]) == 2
    _sound(folder).save()
    run.stage_map()
    assert run.state["notes"] == ["home: something else"]
    assert json.loads((run.data / "setup_state.json").read_text())["notes"] == run.state["notes"]


def test_the_setup_asks_about_the_view_the_map_was_solved_from(tmp_path, monkeypatch):
    """Not view 0: the elevation as calibrated is known of the start view only."""
    folder = tmp_path / "map"
    m = _measured(folder, elevation=20.0)
    m.meta["fixed_keyframe"] = START
    m.save()
    asked = []
    monkeypatch.setattr(setup_stage, "judge_breaks", lambda m, fixed: asked.append(fixed) or judge_breaks(m, fixed))
    run = _map_stage(monkeypatch, folder, _true_model(_sim_rig(seed=1).sim_camera.params))
    run.stage_map()
    assert asked == [START]
    (note,) = run.state["notes"]
    assert "the start view looks about 20 deg lower" in note, note
