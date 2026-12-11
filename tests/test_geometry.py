from __future__ import annotations

import numpy as np
import pytest

from image_guided_ptz import geometry as geo

W, H = 800, 448
F = geo.focal_from_hfov(58.0, W)
K = geo.intrinsics(F, W, H)


@pytest.mark.parametrize("pose", [(0, 0), (30, -12), (-75, 20), (170, -5)])
def test_rotation_is_orthonormal_and_points_along_pose(pose):
    r = geo.rotation_cam_to_world(*pose)
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert geo.pan_tilt_of(r[:, 2]) == pytest.approx(pose, abs=1e-9)


def test_pixel_direction_round_trip_and_centre_pose():
    pose = (12.0, -8.0)
    d = geo.pixel_to_direction(600, 100, pose, F, W, H)
    assert geo.direction_to_pixel(d, pose, F, W, H) == pytest.approx((600, 100), abs=1e-6)
    assert geo.pixel_to_pose(W / 2, H / 2, pose, F, W, H) == pytest.approx(pose, abs=1e-9)
    target = geo.pixel_to_pose(W, H / 2, (0.0, 0.0), F, W, H)
    assert target[0] == pytest.approx(29.0, abs=1e-6) and target[1] == pytest.approx(0.0, abs=1e-9)


def test_pan_right_moves_scene_left_and_tilt_up_moves_scene_down():
    h = geo.homography_between((0, 0), (5, 0), K, K)
    p = h @ np.array([W / 2, H / 2, 1.0])
    assert p[0] / p[2] < W / 2
    h = geo.homography_between((0, 0), (0, 5), K, K)
    p = h @ np.array([W / 2, H / 2, 1.0])
    assert p[1] / p[2] > H / 2


@pytest.mark.parametrize("a,b", [((0, -10), (14, -10)), ((20, 5), (8, -9)), ((-40, -30), (-25, -30))])
def test_pose_from_homography_recovers_relative_pose(a, b):
    h = geo.homography_between(a, b, K, K) * 3.7  # arbitrary scale
    pose, roll = geo.pose_from_homography(a, h, K, K)
    assert pose == pytest.approx(b, abs=1e-6)
    assert abs(roll) < 1e-6


def test_focal_estimate_from_rotation_homographies():
    hs = [geo.homography_between((0, -10), (15, -10), K, K), geo.homography_between((0, -10), (0, 2), K, K)]
    f, diag = geo.estimate_focal(hs, W, H)
    assert f == pytest.approx(F, rel=1e-3)
    assert not diag["grid_min_at_edge"]


def test_tilt_from_pan_axis():
    for tilt in (-25.0, -5.0, 0.0, 12.0):
        r_rel = geo.rotation_world_to_cam(10, tilt) @ geo.rotation_cam_to_world(0, tilt)
        axis, angle = geo.rotation_axis_angle(r_rel)
        est, roll = geo.tilt_from_pan_axis(axis)
        assert est == pytest.approx(tilt, abs=1e-6) and abs(roll) < 1e-6
        assert angle == pytest.approx(10.0, abs=1e-6)


def test_wrap_and_angular_distance():
    assert geo.wrap_deg(190) == pytest.approx(-170)
    assert geo.angular_distance((0, 0), (10, 0)) == pytest.approx(10)
