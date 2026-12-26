from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from image_guided_ptz.mapping import KeyframeMap, localize
from image_guided_ptz.stages.map_extend import covered, plan_cells, run_map_extend
from image_guided_ptz.stages.mapping import run_mapping
from image_guided_ptz.vision.align import FeatureAligner

from test_mapping import _sim_rig
from test_session_bringup import STEADY, _true_model, assert_home


# simulator truth of every keyframe of the source map, by keyframe id, in the source
# map's frame (filled by the ``source_map`` fixture)
_SOURCE_TRUTH: dict[str, object] = {}


def _record_truth(mp, rig, truth: dict[int, tuple[float, float]], origin: tuple[float, float, float]):
    """Record the simulator's true camera pose whenever a keyframe is added, in the
    map frame: pan relative to the map session's true start pan, tilt absolute with
    the start view at ``tilt_offset_deg`` (``origin`` = true start pan, true start
    tilt, tilt_offset_deg). The camera does not move between capture and ``add``."""
    real_add = KeyframeMap.add
    pan0, tilt0_true, tilt0_map = origin

    def add(self, *a, **kw):
        kf = real_add(self, *a, **kw)
        pan, tilt, _ = rig.sim_camera.true_pose()
        truth[kf.id] = (pan - pan0, tilt - tilt0_true + tilt0_map)
        return kf

    mp.setattr(KeyframeMap, "add", add)


def _true_pose_errors(m: KeyframeMap, truth: dict[int, tuple[float, float]]) -> dict[int, float]:
    """Angular distance (deg) between each keyframe's final map pose and the truth."""
    assert {k.id for k in m.keyframes} == set(truth), (sorted(truth), [k.id for k in m.keyframes])
    return {k.id: math.hypot(k.pan - truth[k.id][0], k.tilt - truth[k.id][1]) for k in m.keyframes}


# Keyframe poses against the simulator truth (seeds 21-27, both end-stop
# models, equal within 0.02 deg): source map max 0.05-0.18 deg; extended map max 0.26-0.83 deg,
# median 0.19-0.22. Without the first keyframe anchored to the start view (the earlier
# code) the same seeds gave source maps up to 3.2 deg off (seed 25, edge
# residual 0.36) and extended medians up to 3.2 - while seed 21 looked fine (0.38).
SOURCE_TRUE_POSE_MAX_DEG = 0.5
TRUE_POSE_MAX_DEG = 1.0
TRUE_POSE_MEDIAN_DEG = 0.4


def _build_source_map(mp, tmp, seed: int):
    """One row of keyframes (+-20 deg pan) with the true pose of each recorded."""
    import image_guided_ptz.session as session_mod
    import image_guided_ptz.stages.common as common_mod

    mp.setattr(session_mod, "SESSIONS_DIR", tmp / "sessions")
    mp.setattr(common_mod, "REPORTS_DIR", tmp / "reports")
    rig = _sim_rig(seed=seed, start_zoom=2.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    model = _true_model(rig.sim_camera.params)
    model.tilt_offset_deg = rig.sim_camera.params.start_tilt
    pan0, tilt0, _ = rig.sim_camera.true_pose()
    origin = (pan0, tilt0, model.tilt_offset_deg)
    truth: dict[int, tuple[float, float]] = {}
    _record_truth(mp, rig, truth, origin)
    run_mapping(rig, model=model, out=tmp / "rep", map_dir=tmp / "map", pan_half_span_deg=20, tilt_span_deg=0)
    return tmp / "map", model, truth, origin


@pytest.fixture(scope="module")
def source_map(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("srcmap")
    with pytest.MonkeyPatch.context() as mp:  # module scope: conftest isolation is not active yet
        map_dir, model, truth, origin = _build_source_map(mp, tmp, seed=21)
    _SOURCE_TRUTH.update(truth=truth, origin=origin)
    return map_dir, model


def test_plan_cells_serpentine_and_coverage(source_map):
    map_dir, _ = source_map
    m = KeyframeMap.load(map_dir)
    cells = plan_cells(m, (-50, 50), (-8, -40))
    assert cells[0][3] == pytest.approx(-8) and cells[-1][3] == pytest.approx(-40)
    row1 = [c for c in cells if c[0] == 1]
    assert row1[0][2] > row1[-1][2]  # second row runs back
    todo = [c for c in cells if not covered(m, c[2], c[3])]
    assert 0 < len(todo) < len(cells)  # the source map already covers part of the top row


def test_extend_in_two_chunks_resumes_and_keeps_source(source_map, tmp_path):
    src_dir, model = source_map
    digest = hashlib.sha256((src_dir / "map.json").read_bytes()).hexdigest()
    n_src = len(KeyframeMap.load(src_dir).keyframes)
    target = tmp_path / "map_full"
    rig = _sim_rig(seed=21, start_zoom=1.6, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, start_pan=5.0)  # same world as the source map
    # new keyframes are recorded in the SOURCE map's frame (same world, same pan origin)
    truth = dict(_SOURCE_TRUTH["truth"])
    with pytest.MonkeyPatch.context() as mp:
        _record_truth(mp, rig, truth, _SOURCE_TRUTH["origin"])
        r1, r2 = _extend_twice(rig, model, target, src_dir, tmp_path)
    s1, s2 = r1["summary"], r2["summary"]
    assert s1["error"] is None, s1
    assert s1["added"] >= 3 and s1["stopped"] == "max_cells" and s1["cells_remaining"] > 0
    assert s2["keyframes_before"] == s1["keyframes_after"]
    assert s2["cells_remaining"] == 0, r2["skipped"]
    assert s2["source_keyframe_drift"]["max_deg"] < 0.5
    # a broken graph shows residuals of several degrees; 14 runs (seeds 21-27, settle check on/off)
    # spread 0.32-0.81 deg with the same median (0.51/0.53): 0.6 failed 3 of 7 seeds either way.
    # with the first map keyframe registered against the start view: seeds 21-27 give
    # 0.43-1.36 (old code 0.36-0.80), while the true pose error of the extended map fell
    # from 0.2-3.0 deg median (5 of 7 seeds over 1 deg) to 0.18-0.22. The maximum edge
    # residual does not track the true error (old seed 25: 0.36 residual, 3.4 deg off).
    assert s2["pose_graph_residual_deg_max"] < 1.5
    # the residual limit above checks only that neighbours agree; a map can agree
    # with itself and still sit degrees beside the truth (old seed 25: residual 0.36,
    # 3.4 deg off). Every keyframe's final pose against the simulator truth:
    err = _true_pose_errors(KeyframeMap.load(target), truth)
    assert max(err.values()) < TRUE_POSE_MAX_DEG, sorted(err.items(), key=lambda kv: -kv[1])[:5]
    assert float(np.median(list(err.values()))) < TRUE_POSE_MEDIAN_DEG, err
    # the source map is untouched; the copy grew and keeps the fixed keyframe
    assert hashlib.sha256((src_dir / "map.json").read_bytes()).hexdigest() == digest
    m = KeyframeMap.load(target)
    assert len(m.keyframes) == s2["keyframes_after"] > n_src
    assert m.meta["source_keyframes"] == n_src and len(m.meta["extend_chunks"]) == 2
    assert (target / "mosaic.jpg").exists()
    assert not list((tmp_path / "r2").glob("*.jpg"))  # reports get JSON only
    # a view below the original single row, sharing no image with it, now localizes, and
    # only in the extended map. The view used to sit at tilt -38, which still overlapped
    # the row (centre -8, image 34.5 deg high) by about 4 deg; with OpenCV 5.1 the source
    # map matched that strip with 15 inliers (the minimum) and the test failed on a false
    # premise. Its top edge now lies 1 deg below the row's bottom edge.
    src = KeyframeMap.load(src_dir)
    tilt = min(k.tilt for k in src.keyframes) - src.vfov() - 1.0
    view = rig.sim_camera.world.render(-35.0, tilt, 1.0)
    aligner = FeatureAligner()
    assert not localize(src, aligner, view).success
    loc = localize(m, aligner, view)
    assert loc.success and loc.pan == pytest.approx(-35.0, abs=1.5) and loc.tilt == pytest.approx(tilt, abs=1.5)


def _extend_twice(rig, model, target, src_dir, tmp_path):
    kwargs = dict(map_dir=target, source_map=src_dir, pan_range=(-50, 50), tilt_range=(-8, -40), sim=True)
    start = rig.sim_camera.true_pose()
    r1 = run_map_extend(rig, model, max_cells=4, out=tmp_path / "r1", **kwargs)
    assert_home(r1["return_home"], rig, start)
    start = rig.sim_camera.true_pose()
    r2 = run_map_extend(rig, model, out=tmp_path / "r2", **kwargs)  # resume
    assert_home(r2["return_home"], rig, start)
    return r1, r2


def test_source_map_keyframes_sit_at_their_true_poses(source_map):
    """The source map alone (one row, first keyframe anchored to the start view)."""
    src_dir, _ = source_map
    err = _true_pose_errors(KeyframeMap.load(src_dir), _SOURCE_TRUTH["truth"])
    assert max(err.values()) < SOURCE_TRUE_POSE_MAX_DEG, err


def test_map_offset_case_sits_at_true_poses(tmp_path):
    """Seed 25: without the start-view anchor every keyframe of this map sat ~3.2 deg
    beside the truth while its neighbours agreed to 0.36 deg - the case the residual
    check cannot see."""
    with pytest.MonkeyPatch.context() as mp:
        map_dir, _, truth, _ = _build_source_map(mp, tmp_path, seed=25)
    err = _true_pose_errors(KeyframeMap.load(map_dir), truth)
    assert max(err.values()) < SOURCE_TRUE_POSE_MAX_DEG, err


def test_extend_refuses_to_write_into_source(source_map, tmp_path):
    from image_guided_ptz.stages.map_extend import prepare_map_dir

    src_dir, _ = source_map
    with pytest.raises(SystemExit, match="source map"):
        prepare_map_dir(src_dir, src_dir)
    with pytest.raises(SystemExit, match="no map"):
        prepare_map_dir(tmp_path / "empty", None)


@pytest.mark.parametrize("off, kept", [((0.0, 0.0), True), ((2.0, 0.0), True), ((0.0, -2.0), True),
                                       ((4.0, 0.0), False), ((0.0, 4.0), False), ((20.0, 0.0), False)])
@pytest.mark.parametrize("a, b", [((0.0, -8.0), (15.0, -8.0)), ((172.0, -8.0), (-173.0, -8.0)),
                                  ((-179.0, -20.0), (179.0, -8.0))])
def test_a_pair_that_disagrees_with_the_localized_poses_is_left_out(tmp_path, a, b, off, kept):
    """The limit is 3 deg; 180 deg is no border: 172 and -173 deg are 15 deg apart."""
    from image_guided_ptz import geometry as geo
    from image_guided_ptz.mapping import Keyframe
    from image_guided_ptz.stages.map_extend import MIN_EDGE_INLIERS, _check_edge

    m = KeyframeMap(tmp_path, 360.0, 400, 224)
    first, second = (Keyframe(i, *pose, 1.0, "", "", "", 0.0) for i, pose in enumerate((a, b)))
    h = geo.homography_between(a, (b[0] + off[0], b[1] + off[1]), m.K(), m.K())
    edge = {"success": True, "H": h.tolist(), "inliers": MIN_EDGE_INLIERS}
    out = _check_edge(m, first, second, edge)
    assert out == {} if kept else (out["success"] is False and "disagrees" in out["rejected"]), out
    assert "inliers" in _check_edge(m, first, second, {**edge, "inliers": MIN_EDGE_INLIERS - 1})["rejected"]


def test_extend_visits_only_the_frontier(source_map, tmp_path):
    """Cells beyond reach of every keyframe are not visited: the chunk stops instead
    (real camera: 29 of 38 visits far from the map were all skipped)."""
    src_dir, model = source_map
    rig = _sim_rig(seed=21, start_zoom=1.6, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, start_pan=5.0)
    r = run_map_extend(rig, model, map_dir=tmp_path / "mf", source_map=src_dir, pan_range=(-150, 150),
                       tilt_range=(-8, -8), sim=True, max_cells=3, reach_fov=0.75, out=tmp_path / "r")
    assert r["summary"]["error"] is None
    m = KeyframeMap.load(src_dir)
    hf = m.hfov()
    for k in r["skipped"]:
        to_src = min(abs(k["pan"] - kf.pan) for kf in m.keyframes)
        assert to_src <= 0.75 * hf + (r["summary"]["added"] + 1) * hf, k  # grown frontier, never a far jump
    assert not [k for k in r["skipped"] if k["reason"] == "not localized"], r["skipped"]


def test_extend_with_high_overlap(source_map, tmp_path):
    """`--overlap 0.6` (used on the real camera's near-field left side):
    smaller grid steps, cells still localize and the session
    returns home."""
    src_dir, model = source_map
    m = KeyframeMap.load(src_dir)
    lo = plan_cells(m, (-50, 50), (-8, -40), overlap=0.3)
    hi = plan_cells(m, (-50, 50), (-8, -40), overlap=0.6)
    assert len(hi) > len(lo)
    pans = sorted({round(c[2], 3) for c in hi})
    assert max(b - a for a, b in zip(pans, pans[1:])) <= 0.4 * m.hfov() + 1e-6
    rig = _sim_rig(seed=21, start_zoom=1.6, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, start_pan=5.0)
    start = rig.sim_camera.true_pose()
    r = run_map_extend(rig, model, map_dir=tmp_path / "mf", source_map=src_dir, pan_range=(-50, 50),
                       tilt_range=(-8, -40), sim=True, max_cells=4, overlap=0.6, out=tmp_path / "r")
    s = r["summary"]
    assert s["error"] is None, s
    assert s["added"] >= 3, r["skipped"]
    assert not [k for k in r["skipped"] if k["reason"] == "not localized"], r["skipped"]
    assert_home(r["return_home"], rig, start)


def test_uncoverable_cells_are_tried_once_across_chunks(source_map, tmp_path, monkeypatch):
    """Real setup run: on the distorted far left a new keyframe does
    not land in its planned cell, the cell never counts as covered and every
    chunk tried it again (11 keyframes for 3 cells). Each cell is tried once."""
    import image_guided_ptz.stages.map_extend as mx

    src_dir, model = source_map
    real_covered = mx.covered
    monkeypatch.setattr(mx, "covered", lambda m, pan, tilt, overlap=0.3: pan > -25 and real_covered(m, pan, tilt, overlap))
    rig = _sim_rig(seed=21, start_zoom=1.6, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, start_pan=5.0)
    kwargs = dict(map_dir=tmp_path / "mf", source_map=src_dir, pan_range=(-50, 30), tilt_range=(-8, -24), sim=True)
    tried: list[tuple[float, float]] = []
    for i in range(12):
        r = run_map_extend(rig, model, max_cells=4, out=tmp_path / f"r{i}", **kwargs)
        tried += [tuple(a["planned"]) for a in r["added"]] + [(k["pan"], k["tilt"]) for k in r["skipped"]]
        if r["summary"]["stopped"] != "max_cells":
            break
    else:
        pytest.fail("the extension never finished")
    assert len(tried) == len(set(tried)), sorted(tried)
    assert r["summary"]["cells_remaining"] == 0 and r["summary"]["cells_tried_not_covered"] > 0
    assert (tmp_path / "mf" / mx.ATTEMPTS_FILE).exists()


@pytest.mark.parametrize("broken_at", ["while driving", "at the next look"])
def test_a_break_in_the_middle_leaves_the_views_and_the_tried_cells_on_disk(source_map, tmp_path, monkeypatch, broken_at):
    """Killed after two new views: both are in the map on disk, and the cell it was driving to
    counts as tried. The next run goes on from there and tries none of them again."""
    import image_guided_ptz.stages.map_extend as mx

    src_dir, model = source_map
    rig = _sim_rig(seed=21, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, start_pan=5.0)
    kwargs = dict(map_dir=tmp_path / "mf", source_map=src_dir, pan_range=(-50, 50), tilt_range=(-8, -24), sim=True)
    n_src = len(KeyframeMap.load(src_dir).keyframes)
    added: list[int] = []
    real_add, real_move, real_look = KeyframeMap.add, mx.move_by, mx.localize

    def add(self, *a, **kw):
        kf = real_add(self, *a, **kw)
        added.append(kf.id)
        return kf

    def move(*a, **kw):
        if len(added) == 2 and broken_at == "while driving":
            raise KeyboardInterrupt("killed")
        return real_move(*a, **kw)

    def look(*a, **kw):
        if len(added) == 2 and broken_at == "at the next look":
            raise KeyboardInterrupt("killed")
        return real_look(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(KeyframeMap, "add", add)
        mp.setattr(mx, "move_by", move)
        mp.setattr(mx, "localize", look)
        with pytest.raises(KeyboardInterrupt, match="killed"):
            run_map_extend(rig, model, out=tmp_path / "r1", **kwargs)
    m = KeyframeMap.load(tmp_path / "mf")
    assert len(m.keyframes) == n_src + 2 and {k.id for k in m.keyframes[-2:]} == set(added)
    assert all(m.image(k).size for k in m.keyframes)  # the pictures are there as well
    cells = mx.load_attempts(tmp_path / "mf")["cells"]
    assert sorted(v for v in cells.values() if v.startswith("keyframe")) == sorted(f"keyframe {i}" for i in added), cells
    assert list(cells.values()).count("tried") == 1, cells  # the one it was driving to

    rep = run_map_extend(rig, model, out=tmp_path / "r2", **kwargs)
    assert rep["summary"]["keyframes_before"] == n_src + 2 and rep["cells_tried_before"] == len(cells)
    again = {mx._cell_key(*a["planned"]) for a in rep["added"]} | {mx._cell_key(k["pan"], k["tilt"]) for k in rep["skipped"]}
    assert not again & set(cells), again


@pytest.mark.parametrize("scatter", [STEADY, {}], ids=["steady", "scatter"])
@pytest.mark.parametrize("room_deg", [30.0, 0.0])
def test_the_first_pulse_of_a_session_in_the_gear_slack_is_no_end_stop(room_deg, scatter):
    """A session does not know which way the gears were pressed last. The first tilt down of a map
    chunk ran in the slack, was taken for the lower stop, and all rows below were left out: a map
    of 9 instead of 32 views, sometimes without a spot for the zoom table. A real stop still shows.
    The first pulse is sized for 4.5 deg, 3 of them run in the slack: the picture moves a third of
    what was expected, less than a half is suspect."""
    from image_guided_ptz.control import move_by
    from image_guided_ptz.session import Session

    rig = _sim_rig(seed=5, tilt_limits=(-12.0 - room_deg, 0.0), start_tilt=-8.0 if room_deg else -12.0, **scatter)
    model = _true_model(rig.sim_camera.params)
    tilt = rig.sim_camera.state.tilt
    if room_deg:  # last pressed upwards: the whole slack comes first
        tilt.motor = tilt.cam + tilt.backlash / 2
    before = tilt.cam
    with Session(rig.driver, rig.frames, name="t", clock=rig.clock, settle_s=1.5, return_home=False) as s:
        mv = move_by(s, model, 0.0, -4.5)
    moved = rig.sim_camera.true_pose()[1] - before
    if room_deg:
        assert mv["stalled"] == {}, mv
        if scatter:
            assert mv["chunks"][0].get("maybe_slack"), mv
            assert moved == pytest.approx(-4.5, abs=0.1) and mv["predicted_deg"]["tilt"] == pytest.approx(moved, abs=0.1)
        elif mv["chunks"][0].get("maybe_slack"):
            assert moved == pytest.approx(-4.5, abs=1.5) and mv["predicted_deg"]["tilt"] == pytest.approx(moved, abs=1.0)
        else:  # by chance the pulse went more than half of the way, so nothing was suspect (seed 94: 2.4 deg)
            assert -4.5 - 1.5 < moved < -4.5 / 2, mv
            assert mv["predicted_deg"]["tilt"] == pytest.approx(-4.5, abs=0.1), mv  # open: docs/decisions.md
    else:
        assert mv["stalled"] == {"tilt": -1}, mv
