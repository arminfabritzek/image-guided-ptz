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


# Worked out without this package, from direction vectors: where the centre of the first view
# lies in the second one (800 x 450 px, 58 deg wide, focal length 721.62 px). The simulator
# and the stand-in calculate with this module, so an error in it would cancel out there.
@pytest.mark.parametrize("a, b, zoom, x, y", [
    ((0, 0), (5, 0), 1, 336.87, 225.00),
    ((0, 0), (0, 5), 1, 400.00, 288.13),
    ((179, 0), (-179, 0), 1, 374.80, 225.00),
    ((0, -30), (10, -30), 1, 290.23, 229.80),
    ((0, -60), (10, -60), 1, 337.11, 229.77),
    ((0, -20), (10, -5), 2, 152.55, 619.38),
    ((12, 7), (3, -2), 2.5, 687.15, -63.52),
])
def test_where_a_view_lies_in_another_one_by_hand(a, b, zoom, x, y):
    f = geo.focal_from_hfov(58.0, 800)
    assert f == pytest.approx(721.62, abs=0.005)
    h = geo.homography_between(a, b, geo.intrinsics(f, 800, 450), geo.intrinsics(f * zoom, 800, 450))
    p = h @ np.array([400.0, 225.0, 1.0])
    assert (p[0] / p[2], p[1] / p[2]) == pytest.approx((x, y), abs=0.0051)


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
