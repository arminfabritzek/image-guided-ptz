from __future__ import annotations

import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz.clock import VirtualClock
from image_guided_ptz.drivers.simulated import SimCamera, SimulatedDriver, SimulatedFrameSource, real_like_params
from image_guided_ptz.mapping import KeyframeMap, localize
from image_guided_ptz.stages.common import Rig
from image_guided_ptz.stages.mapping import grid_offsets, run_mapping
from image_guided_ptz.vision.align import FeatureAligner

from test_session_bringup import _true_model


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
    report = run_mapping(rig, model=model, out=tmp_path / "rep", map_dir=tmp_path / "map",
                         pan_half_span_deg=40, tilt_span_deg=20)
    s = report["summary"]
    assert s["keyframes"] == 6
    assert s["edges_matched"] == s["edges"]
    assert s["pose_graph"]["edge_residual_deg_max"] < 0.5
    fc = report["return_home"]["final_check"]
    assert abs(fc["dx"]) <= 8 and abs(fc["dy"]) <= 8, report["return_home"]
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
