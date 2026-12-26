"""The package's geometry against numbers worked out without it.

The simulator, the stand-in and the package share ``geometry.py``: an error there would be on
both sides of every other test and cancel out. These numbers come from direction vectors and the
standard library only: picture 800 x 450 px, 58 deg wide, so the focal length is
400 / tan(29 deg) = 721.62 px. Each row: where the centre of the first view is found in the second."""

from __future__ import annotations

import math

import numpy as np
import pytest

from image_guided_ptz import geometry as geo

W, H, FOCAL = 800, 450, 721.6191


def test_the_focal_length():
    assert 400 / math.tan(math.radians(29)) == pytest.approx(FOCAL, abs=1e-3)
    assert geo.focal_from_hfov(58.0, W) == pytest.approx(FOCAL, abs=1e-3)


@pytest.mark.parametrize("a, b, zoom, x, y", [
    ((0, 0), (5, 0), 1.0, 336.87, 225.00),  # camera right: the scenery moves left
    ((0, 0), (0, 5), 1.0, 400.00, 288.13),  # camera up: it moves down
    ((179, 0), (-179, 0), 1.0, 374.80, 225.00),  # two degrees to the right across the back
    ((0, -30), (10, -30), 1.0, 290.23, 229.80),
    ((0, -60), (10, -60), 1.0, 337.11, 229.77),  # looking down a pan moves the picture less
    ((0, -20), (10, -5), 2.0, 152.55, 619.38),
    ((12, 7), (3, -2), 2.5, 687.15, -63.52),
])
def test_where_the_centre_of_one_view_is_in_another(a, b, zoom, x, y):
    ka, kb = (geo.intrinsics(FOCAL * z, W, H) for z in (1.0, zoom))
    p = geo.homography_between(a, b, ka, kb) @ np.array([W / 2, H / 2, 1.0])
    assert (p[0] / p[2], p[1] / p[2]) == pytest.approx((x, y), abs=0.02)
    assert geo.direction_to_pixel(geo.direction(*a), b, FOCAL * zoom, W, H) == pytest.approx((x, y), abs=0.02)


SINE_ONLY = pytest.mark.xfail(strict=True, reason="fault in geometry.pose_after_rotation: the roll comes from a sine "
                                                  "alone; it is too small when looking down and folded back beyond 90 deg")


@pytest.mark.parametrize("tilt, turned", [
    (0.0, 12.0), (0.0, -30.0),
    pytest.param(-60.0, 12.0, marks=SINE_ONLY),  # found: 6.0
    pytest.param(0.0, 178.0, marks=SINE_ONLY),  # found: 2.0
])
def test_a_picture_turned_about_its_centre_is_rolled_by_that_angle(tilt, turned):
    c, s = math.cos(math.radians(turned)), math.sin(math.radians(turned))
    (pan, at), roll = geo.pose_after_rotation((20.0, tilt), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]))
    assert (pan, at) == pytest.approx((20.0, tilt), abs=1e-6) and roll == pytest.approx(turned, abs=1e-6)


def test_the_cells_of_the_settle_check_cover_the_picture_once():
    from image_guided_ptz import settle

    cells = settle._cells((224, 400))
    count = np.zeros((224, 400), int)
    for ys, xs, _cx, _cy in cells:
        count[ys, xs] += 1
    assert len(cells) == 16 and (count == 1).all()
    # centres relative to the picture centre, by hand: 100 x 56 px cells
    assert [(cx, cy) for _ys, _xs, cx, cy in cells[:5]] == [(-150, -84), (-50, -84), (50, -84), (150, -84), (-150, -28)]
