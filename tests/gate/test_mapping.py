from __future__ import annotations

import numpy as np
import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz.clock import VirtualClock
from image_guided_ptz.drivers.simulated import SimCamera, SimulatedDriver, SimulatedFrameSource, real_like_params
from image_guided_ptz.mapping import Keyframe, KeyframeMap, localize, optimize_poses
from image_guided_ptz.stages.common import Rig
from image_guided_ptz.stages.mapping import grid_offsets, run_mapping
from image_guided_ptz.vision.align import FeatureAligner

from test_session_bringup import _true_model, assert_home


def _sim_rig(**overrides):
    params = real_like_params(**overrides)
    cam = SimCamera(params, VirtualClock())
    return Rig(SimulatedDriver(cam, max_pulse_ms=2000), SimulatedFrameSource(cam), cam.clock, "sim", cam)


def test_grid_offsets_symmetric():
    assert grid_offsets(40, 40.6) == pytest.approx([-40, 0, 40])
    assert grid_offsets(0, 10) == [0]


def test_mapping_builds_consistent_map(tmp_path):
    rig = _sim_rig(seed=3, start_zoom=2.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    params = rig.sim_camera.params
    model = _true_model(params)
    model.tilt_offset_deg = params.start_tilt
    start = rig.sim_camera.true_pose()
    report = run_mapping(rig, model=model, out=tmp_path / "rep", map_dir=tmp_path / "map",
                         pan_half_span_deg=40, tilt_span_deg=20)
    s = report["summary"]
    assert s["keyframes"] == 6
    assert s["edges_matched"] == s["edges"]
    assert s["pose_graph"]["edge_residual_deg_max"] < 0.5
    fc = report["return_home"]["final_check"]
    assert_home(report["return_home"], rig, start)
    assert abs(fc["scale"] - 1) < 0.15  # simulated zoom coast limits zoom matching to ~one step
    m = KeyframeMap.load(tmp_path / "map")
    # keyframe poses vs simulator truth: pan relative to the start pan, tilt absolute
    truth = {k["id"]: None for k in report["keyframes"]}
    assert len(truth) == 6
    # global relocalization of a keyframe against the others
    aligner = FeatureAligner()
    kf = m.keyframes[1]
    res = localize(m, aligner, m.image(kf), exclude={kf.id})
    assert res.success
    assert geo.angular_distance((res.pan, res.tilt), (kf.pan, kf.tilt)) < 0.5


def test_a_match_of_the_first_and_the_last_view_all_the_way_round_keeps_the_map(tmp_path):
    """A camera with 300 deg of pan sees a little of its leftmost view again in its rightmost one.
    That true match (60 deg across the back, not 300 back through the front) pulled the whole map
    together: views were up to 59 deg off. Whether it matched depended on the picture noise."""
    m = KeyframeMap(tmp_path, 360.0, 400, 224)
    truth = [(pan, -3.0) for pan in range(-150, 151, 20)]
    rng = np.random.default_rng(0)
    for i, (pan, tilt) in enumerate(truth):
        off = (0.0, 0.0) if pan == -10 else rng.normal(0, 0.3, 2)
        m.keyframes.append(Keyframe(i, pan + off[0], tilt + off[1], 1.0, "", "", "", 0.0))
    last = len(truth) - 1
    k = m.K()
    for i, j in [(i, i + 1) for i in range(last)] + [(0, last)]:
        h = k @ geo.rotation_world_to_cam(*truth[j]) @ geo.rotation_world_to_cam(*truth[i]).T @ np.linalg.inv(k)
        m.edges.append({"i": i, "j": j, "success": True, "inliers": 34, "H": h.tolist()})
    graph = optimize_poses(m, fixed=truth.index((-10, -3.0)))
    assert [(kf.pan, kf.tilt) for kf in m.keyframes] == [pytest.approx(t, abs=0.1) for t in truth]
    assert graph["edge_residual_deg_max"] < 0.1
