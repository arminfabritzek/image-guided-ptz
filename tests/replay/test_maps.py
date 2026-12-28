"""Faults that showed on finished maps: poses, the start view, the warning of a bent map."""

from __future__ import annotations

import numpy as np
import pytest
import tape

from image_guided_ptz import mapping
from image_guided_ptz.geometry import homography_between, intrinsics, rotation_world_to_cam
from image_guided_ptz.mapping import KeyframeMap, optimize_poses
from image_guided_ptz.places import target_from_pose
from image_guided_ptz.stages.setup import check_home_view


@pytest.mark.parametrize("name, right_span", [("map_all_round_1", 300.0), ("map_all_round_2", 297.0)])
def test_a_match_of_the_first_and_the_last_view_does_not_squeeze_the_map(tmp_path, name, right_span):
    """fixed in ffa5a5b. The camera turned almost all the way round, and its first and last
    views matched. The map was squeezed by up to 80 deg, and later drives missed."""
    m = tape.bare_map(tmp_path / "map", tape.load(name))
    out = optimize_poses(m, fixed=1)
    pans = [k.pan for k in m.keyframes]
    assert out["edge_residual_deg_max"] < 5.0  # 2.1 and 1.8; the fault gives 204 and 214
    assert max(pans) - min(pans) == pytest.approx(right_span, abs=5.0)


def _start_view_map(tmp_path, data, case) -> KeyframeMap:
    """The start view and its neighbours where the recorded matches put them."""
    ids = sorted({n[k] for n in case["neighbours"] for k in ("i", "j")})
    views = {case["view"]: case["pose"]}
    for n in case["neighbours"]:
        rel = [a + b for a, b in zip(n["rel"], n["residual"], strict=True)]
        sign, other = (1, n["j"]) if n["i"] == case["view"] else (-1, n["i"])
        views[other] = [p + sign * d for p, d in zip(case["pose"], rel, strict=True)]
    return tape.bare_map(tmp_path / "map", {
        **data, "focal": case["focal"], "views": [[*views[i], *views[i]] for i in ids],
        "pairs": [[ids.index(n["i"]), ids.index(n["j"]), n["inliers"], 0.9, n["H"]] for n in case["neighbours"]]})


@pytest.mark.parametrize("number", range(4))
def test_something_moving_in_front_of_the_start_view_does_not_refuse_it(tmp_path, number):
    """fixed in ffa5a5b. An object swings in front of two of the three closest neighbours and
    bends their matches as a near wall would. The start view was refused as home."""
    data = tape.load("start_view_moving_object")
    case = data["cases"][number]
    m = _start_view_map(tmp_path, data, case)
    res = check_home_view(m, tuple(case["pose"]))
    assert m.keyframes[res["keyframe"]].pan == pytest.approx(case["pose"][0])  # judged on the view meant
    assert not [p for p in res["problems"] if "shift against" in p], res["problems"]
    assert res["nonrot_median"] == pytest.approx(case["judged"], rel=1e-3)  # 0.007 to 0.059, limit 0.10


def test_a_sound_map_gives_no_warning_far_to_the_left(tmp_path):
    """fixed in 4edf4ef. Every place left of pan -100 was called distorted, a number measured on
    one camera."""
    m = tape.bare_map(tmp_path / "map", {**tape.load("map_sound"), "pairs": []})
    assert min(k.pan for k in m.keyframes) < -110.0
    assert target_from_pose(m, -110.0, -10.0, 1.0).warnings == []


def test_a_weak_match_of_a_distant_view_does_not_refuse_the_start_view(tmp_path):
    """fixed in 9494248. The start view matches the views beside it well, a distant one weakly.
    The median over all of them refused it as home."""
    data = tape.load("start_view_far_neighbour")
    m = tape.bare_map(tmp_path / "map", data)
    res = check_home_view(m, tuple(data["views"][data["start"]][:2]))
    assert res["keyframe"] == data["start"]
    assert res["problems"] == []


def test_built_a_retry_is_not_refused_for_an_object_beside_the_start_view(tmp_path):
    """fixed in ffa5a5b. BUILT, not recorded: this stands for the fifth failure on GitHub ("a retry
    brings the camera back"), which never happened again in 74 runs. Its likely cause: an object
    swings at the start view, bends the matches with the two closest views, and the setup refuses
    the start view as home."""
    focal, size = 400 / 2 / np.tan(np.radians(29.0)), (400, 224)
    poses = [(0.0, 0.0), (12.0, 0.0), (-14.0, 0.0), (0.0, -10.0), (20.0, 0.0), (-24.0, 0.0)]
    k = intrinsics(focal, *size)
    pairs = []
    for other in range(1, len(poses)):
        h = homography_between(poses[0], poses[other], k, k)
        if other <= 2:
            h = np.diag([1.0, 1.12, 1.0]) @ h  # the object moved between the two pictures
        pairs.append([0, other, 150, 0.9, np.ravel(h).tolist()])
    m = tape.bare_map(tmp_path / "map", {"focal": focal, "width": size[0], "height": size[1],
                                         "views": [[*p, *p] for p in poses], "pairs": pairs})
    res = check_home_view(m, poses[0])
    assert not [p for p in res["problems"] if "shift against" in p], res["problems"]


def test_a_map_that_tears_where_good_matches_are_left_out_is_reported(tmp_path):
    """fixed in e96a614. The finished map of a real camera tore: eight pairs across the tear matched with up
    to 193 points, but the map held them 11 to 17 deg apart. They were left out, and nobody was told. Drives
    across ended up to 18 deg beside their goal and needed a second correction.

    The likely cause is the lens: 49 deg wide instead of the 36 the calibration measured. That explains
    all pairs with the elevation as it was; the elevation alone leaves three times the error."""
    m = tape.bare_map(tmp_path / "map", tape.load("map_break"))
    judge = getattr(mapping, "judge_breaks", None)  # the code before the repair has nothing to call
    out = judge(m, fixed=1) if judge else {"breaks": [], "cause": None}
    named = {tuple(b["views"]): b["off_deg"] for b in out["breaks"]}
    assert min(named.get((43, 57), 0.0), named.get((22, 57), 0.0)) > 10.0, named
    assert out["cause"] == "lens" and 47.0 < out["lens"]["hfov_deg"] < 50.0, out
