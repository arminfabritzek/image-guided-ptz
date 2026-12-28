"""What the stand-in replaces, one function at a time, on real pictures.

Without these tests the gate would not notice a fault inside them: every other gate test
gets its shift, sharpness and match from the simulator's own numbers."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz import focus, guard, settle
from image_guided_ptz.clock import VirtualClock
from image_guided_ptz.drivers.simulated import SimCamera, SimulatedFrameSource, SimWorld, real_like_params, small_test_params
from image_guided_ptz.stages import setup as setup_stage
from image_guided_ptz.vision.align import FeatureAligner, Features

W, H = 400, 224


@pytest.fixture(scope="module")
def world():
    return SimWorld(small_test_params())


@pytest.fixture(scope="module")
def view(world):
    return world.render(5.0, -8.0, 1.0)


def _moved(img, dx, dy):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]),
                          borderMode=cv2.BORDER_REFLECT)


# ------------------------------------------------------------------ sharpness
def test_a_smeared_picture_is_less_sharp(world, view):
    sharp = settle.sharpness(view)
    # the settle check needs a drop of more than SHARPNESS_CHANGE_MAX (0.15); measured 0.53
    assert settle.sharpness(world.smear(view, 1.5)) < (1 - settle.SHARPNESS_CHANGE_MAX) * sharp
    # and calls a frame suspect below SMEAR_SUSPECT_RATIO (0.5); measured 0.06
    assert settle.sharpness(world.smear(view, 4.0)) < settle.SMEAR_SUSPECT_RATIO * sharp
    # noise of the sensor is no sharpness: the same view again, measured 0.0002 apart
    assert settle.sharpness(world.render(5.0, -8.0, 1.0)) == pytest.approx(sharp, rel=0.05)


def test_the_sharpness_change_is_that_of_the_chosen_cells(world, view):
    half = view.copy()
    half[:, W // 2:] = world.smear(view, 4.0)[:, W // 2:]
    cells = [{"cx": cx, "cy": cy} for _ys, _xs, cx, cy in settle._cells((H, W))]
    left, right = [c for c in cells if c["cx"] < 0], [c for c in cells if c["cx"] > 0]
    assert len(left) == len(right) == 8
    limit = settle.SHARPNESS_CHANGE_MAX
    assert abs(settle._cell_sharpness_change(view, half, left)) < limit  # measured 0.0
    assert settle._cell_sharpness_change(view, half, right) < -limit  # measured -0.95
    assert settle._cell_sharpness_change(half, view, right) > limit  # measured +5.5


# ------------------------------------------------------------------ shift
def test_the_shift_between_two_pictures_has_the_right_sign_and_size(view):
    a = settle._grey(view)
    dx, dy, response = settle._phase_shift(a, settle._grey(_moved(view, 3, -2)))
    assert (dx, dy) == pytest.approx((3.0, -2.0), abs=0.3)  # measured 2.999, -1.995
    assert response > settle.CELL_MIN_RESPONSE  # measured 0.99
    assert settle._phase_shift(a, a)[:2] == pytest.approx((0.0, 0.0), abs=1e-6)  # its own offset is taken off


@pytest.mark.parametrize("size", [(400, 224), (100, 56), (200, 112), (133, 75)])
def test_the_shift_has_no_offset_of_its_own_at_any_size(view, size):
    a = settle._grey(cv2.resize(view, size, interpolation=cv2.INTER_AREA))
    dx, dy, _ = settle._phase_shift(a, _moved(a, 2, 1))
    assert (dx, dy) == pytest.approx((2.0, 1.0), abs=0.3)  # measured at most 0.05 off


@pytest.mark.parametrize("other", [(80.0, -8.0, 1.0), (-60.0, -20.0, 1.0), (5.0, -8.0, 3.0)])
def test_two_different_sceneries_give_no_clear_shift(world, view, other):
    response = settle._phase_shift(settle._grey(view), settle._grey(world.render(*other)))[2]
    assert response < settle.FULL_MIN_RESPONSE  # 0.1; measured 0.013 to 0.026


def test_only_the_cell_that_moved_moves(world, view):
    again = world.render(5.0, -8.0, 1.0)
    first = (slice(0, H // 4), slice(0, W // 4))
    again[first] = _moved(again, 6, 0)[first]
    again[H // 4:H // 2, 0:W // 4] = 128  # and one below it shows nothing
    again[-(H // 4):, -(W // 4):] = world.render(80.0, -8.0, 1.0)[-(H // 4):, -(W // 4):]  # the last: something else
    cells = settle.cell_motion(settle._grey(view), settle._grey(again))
    assert [(c["cx"], c["cy"]) for c in (cells[0], cells[-1])] == [(-150.0, -84.0), (150.0, 84.0)]
    assert cells[0]["reliable"] and (cells[0]["dx"], cells[0]["dy"]) == pytest.approx((6.0, 0.0), abs=0.6)  # measured 5.82
    assert not cells[4]["reliable"] and not cells[-1]["reliable"]  # response -0.05 of 0.3
    for c in cells[1:4] + cells[5:-1]:
        assert c["reliable"] and np.hypot(c["dx"], c["dy"]) < 0.3, c  # measured at most 0.08


def test_compare_rules(world, view):
    a, b = view, world.render(5.0, -8.0, 1.0)  # same view, fresh noise
    assert settle.is_settled(settle.compare(a, b))  # measured 0.005 px of 1, sharpness 0.0002 of 0.15
    assert not settle.is_settled(settle.compare(a, a.copy()))  # identical bytes: a cached snapshot
    c = settle.compare(a, world.render(5.6, -8.0, 1.0))  # still moving
    assert c["shift_px"] > settle.SHIFT_MAX_PX and settle.verdict(c) == "moving"  # measured 4.06 px
    smeared = world.smear(a, 1.5)
    c = settle.compare(smeared, b)
    # no shift, but the smear is still clearing: measured 0.04 px, sharpness +1.14 of 0.15
    assert c["shift_px"] < settle.SHIFT_MAX_PX and settle.verdict(c) == "moving"
    # refocus starting: sharp -> blurred is not settled either, measured -0.54
    assert settle.verdict(settle.compare(b, smeared)) == "moving"
    zoom = cv2.warpAffine(b, cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1.04), (W, H), borderMode=cv2.BORDER_REFLECT)
    c = settle.compare(a, zoom)
    # zoom still running: the cells move apart about the centre (no common shift), the fit sees it
    assert c["zoom_px"] > settle.SHIFT_MAX_PX and c["majority"] and not settle.is_settled(c)  # measured 4.37 px
    flat = np.full_like(a, 128)
    noisy = np.clip(flat + np.random.default_rng(0).normal(0, 1.0, a.shape), 0, 255).astype(np.uint8)
    c = settle.compare(flat, noisy)
    assert not c["textured"] and settle.is_settled(c)  # same image is enough: measured 0.65 of 3 grey levels


# ------------------------------------------------------------------ the centre of a zoom spot
def test_the_centre_is_cut_out_of_the_middle():
    img = np.arange(H * W, dtype=np.int32).reshape(H, W)
    cut = setup_stage._centre(img, 0.25)  # 100 x 56 of 400 x 224
    assert cut.shape == (56, 100)
    assert np.array_equal(cut, img[84:140, 150:250])


def test_only_what_lies_in_the_centre_counts_as_centre_texture(view):
    middle = (slice(84 - 8, 140 + 8), slice(150 - 8, 250 + 8))
    empty_centre, only_centre = view.copy(), np.full_like(view, 128)
    empty_centre[middle] = 128
    only_centre[middle] = view[middle]
    assert setup_stage.centre_features(empty_centre) == 0
    assert setup_stage.centre_features(only_centre) == setup_stage.centre_features(view) > 20  # measured 88


# ------------------------------------------------------------------ the coarse picture of the guard
def test_the_thumbnails_tell_the_shift_and_whether_it_is_the_same_view(world, view):
    d = guard.dense_compare(view, _moved(view, 20, -10))
    assert (d["dx"], d["dy"]) == pytest.approx((20.0, -10.0), abs=2.5)  # one thumbnail pixel; measured 19.9, -9.6
    assert d["response"] > guard.DENSE_RESPONSE_MIN  # 0.15; measured 0.88
    assert guard.dense_compare(view, world.render(5.0, -8.0, 1.0))["ncc0"] > guard.NCC_SAME  # 0.8; measured 0.99999
    assert guard.dense_compare(view, world.render(80.0, -8.0, 1.0))["ncc0"] < guard.NCC_CHANGED  # 0.55; measured -0.28
    assert not guard.dense_compare(view, np.full_like(view, 128))["textured"]


# ------------------------------------------------------------------ points and matches
def test_saved_points_stay_where_they_were(view, tmp_path):
    feats = FeatureAligner().extract(view)
    feats.to_npz(tmp_path / "f.npz")
    loaded = Features.from_npz(tmp_path / "f.npz")
    assert len(feats) > 100 and np.abs(loaded.points - feats.points).max() <= 0.01


def test_the_same_scenery_gives_many_more_pairs_than_another(world, view):
    """What the ratio limit is for. False pairs always exist, often more than ``min_matches``;
    the true ones must outnumber them by far."""
    aligner = FeatureAligner()
    here = aligner.extract(view)
    pairs = [len(aligner._match(here, aligner.extract(world.render(*at, 1.0))))
             for at in ((8.0, -8.0), (80.0, -8.0), (-60.0, -20.0), (100.0, 0.0), (-100.0, -15.0))]
    # measured 161 against at most 23 (Mac), 167 against 21 (x86): 7 times as many; with a ratio limit of 0.9 it is 1.9 times
    assert pairs[0] > 2.3 * max(pairs[1:]), pairs


@pytest.mark.parametrize("a, b", [
    ((0.0, 0.0, 1.0), (15.0, 0.0, 1.0)),
    ((0.0, 0.0, 1.0), (0.0, -15.0, 1.0)),
    ((0.0, -30.0, 1.0), (12.0, -30.0, 1.0)),
    ((12.0, -2.0, 1.0), (3.0, -14.0, 1.0)),
])
def test_a_real_match_agrees_with_the_geometry(world, a, b):
    """The whole picture, not only its middle: points stretched by 4 % in height move the
    middle by 2.6 to 4 px at 10 to 15 deg of tilt. Limit: one pixel, what the settle check
    calls "has not moved"; the alignment needs six."""
    r = FeatureAligner().align(world.render(*a), world.render(*b))
    assert r.success, r.reason
    k = [geo.intrinsics(world.params.focal_wide * z, W, H) for z in (a[2], b[2])]
    true = geo.homography_between(a[:2], b[:2], *k)
    worst = 0.0
    for x, y in ((W / 2, H / 2), (0.4 * W, 0.35 * H), (0.6 * W, 0.65 * H)):
        p, q = (h @ np.array([x, y, 1.0]) for h in (true, r.H))
        worst = max(worst, float(np.hypot(*(p[:2] / p[2] - q[:2] / q[2]))))
    assert worst < 1.0  # measured at most 0.15 (Mac), 0.22 (x86, with and without AVX)


def test_the_focus_sharpness_does_not_depend_on_the_light_and_peaking_marks_edges():
    image = SimulatedFrameSource(SimCamera(real_like_params(seed=5, start_tilt=-8.0), VirtualClock())).read().image
    dark, blurred = (image * 0.5).astype(np.uint8), cv2.GaussianBlur(image, (0, 0), 3.0)
    whole = focus.sharpness(image)
    assert focus.sharpness(dark) == pytest.approx(whole, rel=0.15)
    assert focus.sharpness(blurred) < 0.5 * whole
    sharp, soft = (int((focus.peaking(i) == (200, 40, 255)).all(axis=-1).sum()) for i in (image, blurred))
    assert sharp > 20 * max(1, soft)
