"""The stand-in itself: its picture, its geometry and its chosen errors.

Every other gate test believes what the stand-in says about a view. Its geometry is
therefore compared here with numbers worked out by hand, not with the package's own
formulas: an error in those would be in both."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from image_guided_ptz import guard, mapping, settle, testing
from image_guided_ptz.drivers import simulated as sim
from image_guided_ptz.stages import goto
from image_guided_ptz.vision.align import FeatureAligner, Features

# 90 deg across 400 px: the focal length is 200 px, and half the width is tan(45 deg) of it
EASY = sim.small_test_params(hfov_wide_deg=90.0, tilt_limits=(-80.0, 60.0))
CX, CY = 200.0, 112.0


@pytest.fixture(scope="module")
def easy():
    return sim.SimWorld(EASY)


def _maps_to(world, a, b, point=(CX, CY)):
    """Where the scenery at ``point`` of view ``a`` is found in view ``b``."""
    r = FeatureAligner().align(world.render(*a), world.render(*b))
    assert r.success, r.reason
    q = r.H @ np.array([*point, 1.0])
    return q[0] / q[2], q[1] / q[2], r


# ------------------------------------------------------------------ geometry, by hand
@pytest.mark.parametrize("b, expected", [
    # tan(26.565 deg) = 0.5, x 200 px = 100 px
    ((26.56505, 0.0, 1.0), (100.0, 112.0)),  # camera turns right: the scenery moves left
    ((-26.56505, 0.0, 1.0), (300.0, 112.0)),
    ((0.0, 14.03624, 1.0), (200.0, 162.0)),  # camera up (tan = 0.25): the scenery moves down
    ((0.0, -14.03624, 1.0), (200.0, 62.0)),
])
def test_sign_and_size_of_pan_and_tilt(easy, b, expected):
    x, y, r = _maps_to(easy, (0.0, 0.0, 1.0), b)
    assert (x, y) == pytest.approx(expected, abs=0.35)
    assert (r.pixel_dx, r.pixel_dy) == pytest.approx((expected[0] - 200, expected[1] - 112), abs=0.35)


def test_the_points_themselves_move_as_the_matrix_says(easy):
    """Looking down 60 deg, 10 deg of pan are only a small move in the picture:
    0.0868 to the left and 0.0066 down per 0.9962 of depth, x 200 px."""
    x, y, r = _maps_to(easy, (0.0, -60.0, 1.0), (10.0, -60.0, 1.0))
    assert (x, y) == pytest.approx((200 - 17.43, 112 + 1.32), abs=0.35)
    assert r.reprojection_rmse < 0.4 and r.inliers == r.good_matches


def test_the_way_round_behind_the_camera_is_short():
    world = sim.SimWorld(replace(EASY, pan_endless=True))
    x, y, _r = _maps_to(world, (179.0, 0.0, 1.0), (-179.0, 0.0, 1.0))
    assert (x, y) == pytest.approx((200 - 6.98, 112.0), abs=0.35)  # 2 deg to the right: tan = 0.0349
    same = testing.read_view(world.render(-181.0, 0.0, 1.0)), testing.read_view(world.render(179.0, 0.0, 1.0))
    assert same[0].pan == same[1].pan == 179.0


def test_zoom_in_makes_things_larger(easy):
    x, y, r = _maps_to(easy, (0.0, 0.0, 1.0), (0.0, 0.0, 2.0), point=(250.0, 132.0))
    assert (x, y) == pytest.approx((300.0, 152.0), abs=0.35)  # twice as far from the centre
    assert r.scale == pytest.approx(2.0, abs=0.01)
    _x, _y, back = _maps_to(easy, (0.0, 0.0, 2.0), (0.0, 0.0, 1.0))
    assert back.scale == pytest.approx(0.5, abs=0.005)


def test_field_of_view(easy):
    """90 deg wide, 53.13 deg at 2x (tan = 0.5): views further apart share nothing."""
    def common(pan, zoom):
        a, b = (FeatureAligner().extract(easy.render(p, 0.0, zoom)) for p in (-pan / 2, pan / 2))
        return len(FeatureAligner()._match(a, b))

    assert common(75.0, 1.0) > 3 and common(90.5, 1.0) == 0
    assert common(45.0, 2.0) > 3 and common(53.5, 2.0) == 0


def test_a_pulse_to_the_right_turns_the_picture_to_the_left(easy):
    camera, driver, frames = sim.make_sim(EASY, world=easy)
    before = frames.read().image
    driver.pulse(pan=1.0, duration_ms=1000)  # 6.5 deg/s: about 6.5 deg, 23 px
    camera.clock.sleep(2.0)
    r = FeatureAligner().align(before, frames.read().image)
    assert r.pixel_dx == pytest.approx(-23.0, abs=3.0) and abs(r.pixel_dy) < 1.0


def test_as_many_matches_as_real_pictures_give(small_world):
    """Real matching in the drawn small world, 11 directions: 344 for the same view (inliers
    341), 117 (109) at 20 deg, 45 (25) at 45 deg, 71 (56) at 2x, 28 (10) at 4.8x."""
    world, aligner = small_world[1], FeatureAligner()

    def matches(pan, zoom):
        found = [aligner.align(world.render(p, -12.0, 1.0), world.render(p + pan, -12.0, zoom)).good_matches
                 for p in range(-50, 51, 10)]
        return float(np.median(found))

    assert 250 < matches(0.0, 1.0) < 450
    assert 80 < matches(20.0, 1.0) < 160
    assert 25 < matches(45.0, 1.0) < 65
    assert 40 < matches(0.0, 2.0) < 100
    assert matches(0.0, 4.8) < 15


# ------------------------------------------------------------------ the picture
VIEW = (12.34567, -7.65432, 1.5)


def _jpeg(img, quality):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_UNCHANGED)


@pytest.mark.parametrize("changed", [
    lambda i: i,
    lambda i: _jpeg(i, 70),
    lambda i: _jpeg(_jpeg(i, 92), 85),
    lambda i: cv2.cvtColor(i, cv2.COLOR_BGR2GRAY),
    lambda i: _jpeg(cv2.resize(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (320, 179), interpolation=cv2.INTER_AREA), 85),
    lambda i: cv2.resize(i, (1280, 720)),
    lambda i: i // 12,
    lambda i: (i * 0.05).astype(np.uint8),
    lambda i: _jpeg(cv2.resize(i // 12, (320, 179), interpolation=cv2.INTER_AREA), 90),
    lambda i: cv2.GaussianBlur(i, (0, 0), 1.5),
    lambda i: np.clip(i.astype(float) + np.random.default_rng(0).normal(0, 6, i.shape), 0, 255).astype(np.uint8),
], ids=["itself", "jpeg", "jpeg twice", "grey", "small grey jpeg", "larger", "a twelfth", "a twentieth", "small dark jpeg", "blur",
        "noise"])
@pytest.mark.parametrize("params", [sim.small_test_params(), sim.SimParams(width=640, height=360)], ids=["400", "640"])
def test_the_view_can_be_read_after_what_programs_do_with_pictures(changed, params):
    img = changed(sim.SimWorld(params).render(*VIEW, t=3.21))
    v = testing.read_view(img)
    assert (v.pan, v.tilt, v.time_s) == (12.34567, -7.65432, 3.21)
    assert v.zoom == pytest.approx(1.5, abs=2e-5)
    assert (v.height, v.width) == img.shape[:2]


def test_the_picture_is_of_medium_brightness_and_not_grey(easy):
    img = easy.render(*VIEW)
    assert abs(float(img[..., 1].mean()) - 128) < 5
    assert float(np.abs(img[..., 2].astype(int) - img[..., 0]).mean()) > 20
    assert float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std()) > 30


def test_every_frame_is_another_picture(easy):
    assert not np.array_equal(easy.render(*VIEW), easy.render(*VIEW))
    assert np.array_equal(easy.render(*VIEW, noise=False), easy.render(*VIEW, noise=False))


def test_a_covered_place_hides_only_what_lies_under_it(easy):
    clean = easy.render(*VIEW)
    painted = clean.copy()
    painted[56:168, 100:200] = (90, 90, 90)  # cells are 8 px wide: from 96 on
    a, b = FeatureAligner().extract(clean), FeatureAligner().extract(painted)
    inside = (a.points[:, 0] > 104) & (a.points[:, 0] < 196) & (a.points[:, 1] > 60) & (a.points[:, 1] < 164)
    outside = (a.points[:, 0] < 96) | (a.points[:, 0] >= 200) | (a.points[:, 1] < 56) | (a.points[:, 1] >= 168)
    found = {tuple(p) for p in b.points}
    assert inside.sum() > 10 and not any(tuple(p) in found for p in a.points[inside])
    assert all(tuple(p) in found for p in a.points[outside])


def test_the_view_is_still_known_with_two_fifths_covered(easy):
    img = easy.render(*VIEW)
    rng = np.random.default_rng(5)
    mask = np.zeros(img.shape[:2], np.uint8)
    while (mask > 0).mean() < 0.4:
        cv2.circle(mask, (int(rng.integers(400)), int(rng.integers(224))), 12, 255, -1)
    for fill in (cv2.blur(img, (101, 101)), np.zeros_like(img), np.full_like(img, 255)):
        out = np.where(mask[..., None] > 0, fill, img)
        assert testing.read_view(out).pan == 12.34567


def test_text_on_the_picture_stays_at_its_pixels_and_painting_it_over_removes_it(easy):
    """What the map learning of 0.4.0 looks for: points at the same place in pictures of
    different directions, gone once the place is painted over."""
    def text(img):
        cv2.putText(img, "CAMERA 1  12:34", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return img

    def sticking(a, b):
        fa, fb = FeatureAligner().extract(a), FeatureAligner().extract(b)
        pairs = FeatureAligner()._match(fa, fb)
        return [m for m in pairs if np.hypot(*(fa.points[m.queryIdx] - fb.points[m.trainIdx])) < 1.0], fa

    a, b = text(easy.render(-20.0, 0.0, 1.0)), text(easy.render(20.0, 0.0, 1.0))
    assert not sticking(easy.render(-20.0, 0.0, 1.0), easy.render(20.0, 0.0, 1.0))[0]
    same, features = sticking(a, b)
    assert len(same) > 10
    mask = np.zeros(a.shape[:2], np.uint8)
    for m in same:
        cv2.circle(mask, tuple(int(v) for v in features.points[m.queryIdx]), 12, 255, -1)
    cleaned = np.where(mask[..., None] > 0, cv2.blur(a, (101, 101)), a)
    assert len(sticking(cleaned, b)[0]) <= 5


def test_a_strange_picture_is_an_error_and_an_empty_one_shows_nothing(easy):
    strange = np.random.default_rng(1).integers(0, 255, (224, 400, 3)).astype(np.uint8)
    with pytest.raises(testing.NotASimulatorPicture):
        FeatureAligner().extract(strange)
    with pytest.raises(testing.NotASimulatorPicture):
        settle.compare(easy.render(*VIEW), strange)
    with pytest.raises(testing.NotASimulatorPicture):  # a part of a picture has lost its place
        guard.dense_compare(easy.render(*VIEW)[50:170, 50:300], easy.render(*VIEW))
    with pytest.raises(testing.NotASimulatorPicture):
        FeatureAligner()._match(*(Features(np.zeros((9, 2)), np.ones(9), np.ones((9, 128), np.uint8), 400, 224, "sift"),) * 2)
    view = easy.render(*VIEW)
    small_thing = testing.plain()
    small_thing[100:124, 200:224] = view[100:124, 200:224]
    assert len(FeatureAligner().extract(small_thing)) == 0
    for empty in (testing.plain(), testing.dark(view)):
        assert empty.shape == view.shape and len(FeatureAligner().extract(empty)) == 0
        assert not FeatureAligner().align(view, empty).success
        assert not settle.compare(empty, empty)["textured"]


def test_features_survive_a_file(easy, tmp_path, monkeypatch):
    monkeypatch.delenv("PTZ_TEST_SHAKE", raising=False)  # it changes every answer on purpose
    aligner = FeatureAligner()
    a, b = aligner.extract(easy.render(0, 0, 1.0)), aligner.extract(easy.render(5, 0, 1.0))
    a.to_npz(tmp_path / "a.npz")
    again = Features.from_npz(tmp_path / "a.npz")
    assert aligner.align_features(again, b).homography == aligner.align_features(a, b).homography


def test_spoiled_points_spoil_the_result(easy):
    """The matrix comes from the views in the pictures. It must still notice what happens to the points."""
    aligner = FeatureAligner()
    a, b = aligner.extract(easy.render(*A)), aligner.extract(easy.render(*B))
    clean = aligner.align_features(a, b)

    def spoiled(change):
        r = aligner.align_features(replace(a, points=change(a.points).astype(np.float32)), b)
        assert r.success
        return r

    moved = spoiled(lambda p: p + np.array([-3.0, 0.0]))  # reference points 3 px left: the match lands 3 px right
    # 10 deg aside the picture is stretched by 1 / cos(10 deg)^2 = 1.031 at its centre;
    # the points scatter: up to 0.17 px off with seeds 0 to 99
    assert moved.pixel_dx - clean.pixel_dx == pytest.approx(3.0 * 1.031, abs=0.3)
    assert abs(moved.pixel_dy - clean.pixel_dy) < 0.3
    tall = spoiled(lambda p: (p - [CX, CY]) * [1.0, 0.98] + [CX, CY])
    assert tall.H[1, 1] - clean.H[1, 1] == pytest.approx(0.02, abs=0.008)
    coarse = spoiled(lambda p: np.round(p / 4) * 4)
    assert coarse.homography != clean.homography
    assert coarse.reprojection_rmse > 3 * clean.reprojection_rmse
    assert spoiled(lambda p: np.round(p * 100) / 100).pixel_dx == clean.pixel_dx


# ------------------------------------------------------------------ the scenery
def test_other_scenery_does_not_match(easy):
    r = FeatureAligner().align(easy.render(0, 0, 1.0), sim.SimWorld(replace(EASY, seed=1)).render(0, 0, 1.0))
    assert not r.success and r.good_matches == 0
    again = sim.SimWorld(EASY)
    assert FeatureAligner().align(easy.render(0, 0, 1.0), again.render(0, 0, 1.0)).success


def test_a_blind_sector_shows_nothing_and_a_covered_one_less():
    world = sim.SimWorld(replace(EASY, blind_pan_sector=(-60.0, 60.0)))
    assert len(FeatureAligner().extract(world.render(0, 0, 2.0))) == 0
    assert settle.compare(world.render(0, 0, 2.0), world.render(0, 0, 2.0))["textured"] is False
    free, snow = sim.SimWorld(EASY), sim.SimWorld(EASY)
    snow.panorama = snow.panorama.copy()
    snow.panorama[:, : snow.panorama.shape[1] // 2] = 230  # white from the left edge to pan 0
    a, b = (FeatureAligner().extract(w.render(0, 0, 1.0)) for w in (free, snow))
    assert 0.3 < len(b) / len(a) < 0.7 and b.points[:, 0].min() > 195


def test_a_match_follows_a_swinging_object_that_fills_the_view():
    p = sim.small_test_params(swinging_object=(0.0, -8.0, 3.0, 0.6, 1.7))
    world, aligner = sim.SimWorld(p), FeatureAligner()
    # after a quarter of a period it stands 0.6 deg (tan = 0.01047) to the right; the camera has not moved.
    # Focal length at 8x: 8 * 200 / tan(29 deg) = 2886 px
    pictures = [(world.render(0, -8, z, t=0.0), world.render(0, -8, z, t=0.425)) for z in (1.0, 8.0)]
    wide, close = (aligner.align(*p) for p in pictures)
    assert wide.success and abs(wide.pixel_dx) < 0.5
    assert close.success and close.pixel_dx == pytest.approx(2886 * 0.01047, abs=1.0)
    assert settle.verdict(settle.compare(*pictures[0])) == "still"
    assert settle.verdict(settle.compare(*pictures[1])) != "still"


def test_smear_lowers_the_sharpness_until_it_has_cleared(easy):
    sharp = easy.render(*VIEW)
    smeared, less = easy.smear(easy.render(*VIEW), 3.0), easy.smear(easy.render(*VIEW), 1.0)
    assert settle.sharpness(smeared) < settle.sharpness(less) < settle.sharpness(sharp)
    assert not settle.is_settled(settle.compare(smeared, less)) and settle.is_settled(settle.compare(sharp, easy.render(*VIEW)))
    assert len(FeatureAligner().extract(smeared)) < len(FeatureAligner().extract(sharp)) / 3


# ------------------------------------------------------------------ chosen errors
A, B = (0.0, 0.0, 1.0), (10.0, 0.0, 1.0)  # 10 deg: 35.3 px


def _align(world, a=A, b=B):
    return FeatureAligner().align(world.render(*a), world.render(*b))


def test_the_third_comparison_fails(easy, vision):
    vision.on("align", nth=3).miss()
    assert [_align(easy).success for _ in range(4)] == [True, True, False, True]


def test_chosen_errors_of_a_match(easy, vision):
    vision.on("align", nth=1).shift(px=12, py=-5)
    vision.on("align", nth=2).rotate(178)
    vision.on("align", nth=3).scale(0.56)
    vision.on("align", nth=4).inliers(8)
    r = _align(easy)
    assert (r.pixel_dx, r.pixel_dy) == pytest.approx((-35.3 + 12, -5), abs=0.4)
    assert abs(_align(easy, b=A).rotation_deg) == pytest.approx(178, abs=0.1)
    assert _align(easy, b=A).scale == pytest.approx(0.56, abs=0.003)
    r = _align(easy)
    assert r.inliers == 8 and r.good_matches > 50


def test_a_wrong_place_looks_like_a_good_match(easy, vision):
    vision.on("align", cur_zoom_below=1.5, ref_near=(45.0, 0.0, 5.0)).wrong(pan=40, inliers=9)
    here = easy.render(5.0, 0.0, 1.0)
    aligner = FeatureAligner()
    true, wrong = (aligner.align(easy.render(p, 0.0, 1.0), here) for p in (0.0, 45.0))
    assert true.inliers > 50 and true.pixel_dx == pytest.approx(-17.5, abs=0.4)
    assert wrong.success and wrong.inliers == 9 and abs(wrong.pixel_dx) < 0.4


def test_a_wrong_search_in_the_map(easy, vision):
    """Every comparison of the chosen search is wrong, wherever the search was imported."""
    vision.on("localize", nth=2).wrong(pan=40)
    seen = []
    real = testing._REAL["localize"]
    testing._REAL["localize"] = lambda _m, aligner, image: seen.append(aligner.align(easy.render(45.0, 0.0, 1.0), image).pixel_dx)
    try:
        for _ in range(3):
            goto.localize(None, FeatureAligner(), easy.render(5.0, 0.0, 1.0))
    finally:
        testing._REAL["localize"] = real
    assert seen[0] == pytest.approx(168, abs=1) and abs(seen[1]) < 0.4 and seen[2] == pytest.approx(168, abs=1)


def test_chosen_errors_of_a_frame(vision):
    camera, driver, frames = sim.make_sim(sim.small_test_params())
    vision.on("read", nth=2).late(frames=1)
    vision.on("read", nth=3).smear(2.0)
    vision.on("read", nth=4).dark()
    vision.on("read", nth=6).late(seconds=1.0)
    first, second, third, fourth = (frames.read().image for _ in range(4))
    assert np.array_equal(first, second)
    assert testing.read_view(third).smear == 2.0
    assert testing.read_view(fourth) is None and fourth.max() < 10
    driver.pulse(pan=1.0, duration_ms=1000)
    camera.clock.sleep(0.5)
    now, before = (testing.read_view(frames.read().image) for _ in range(2))
    assert before.pan < now.pan - 1.0


def test_a_chosen_error_that_never_happens_fails_the_test(easy):
    for choose, why in [
        (lambda v: v.on("align", nth=5).miss(), "happened 0 of 1 times"),
        (lambda v: v.on("align", cur_zoom_above=3).miss(), "0 calls met the conditions"),
        (lambda v: v.on("align"), "no error chosen"),
        (lambda v: v.on("align").wrong(pan=120), "never changed a match"),
        (lambda v: v.on("align", colour="red").miss(), "unknown condition"),
        (lambda v: v.on("smell").miss(), "unknown kind"),
        (lambda v: v.on("read").rotate(5), "not an error of"),
    ]:
        with pytest.raises(testing.RuleError, match=why), testing.chosen_errors() as v:
            choose(v)
            _align(easy)
    with pytest.raises(testing.RuleError, match="agree"), testing.chosen_errors() as v:
        v.on("align").inliers(5000)
        _align(easy)


# ------------------------------------------------------------------ chance
def test_seed_0_gives_the_numbers_the_simulator_always_had(monkeypatch):
    monkeypatch.setenv("PTZ_TEST_SEED", "0")
    p = sim.small_test_params(seed=5)
    camera = sim.SimCamera(p, world=sim.SimWorld(p))
    assert camera._rng.random() == np.random.default_rng(7).random()
    assert camera.world._rng.random() == np.random.default_rng(6).random()
    monkeypatch.setenv("PTZ_TEST_SEED", "1")
    assert sim.SimCamera(p, world=camera.world)._rng.random() != np.random.default_rng(7).random()


def test_another_seed_is_another_small_error_and_the_same_question_gets_the_same_answer(easy, monkeypatch):
    monkeypatch.delenv("PTZ_TEST_SHAKE", raising=False)
    a, b, aligner = easy.render(*A), easy.render(*B), FeatureAligner()
    monkeypatch.setenv("PTZ_TEST_SEED", "0")
    first = aligner.align(a, b)
    aligner.align(b, a)
    assert aligner.align(a, b) == first
    monkeypatch.setenv("PTZ_TEST_SEED", "1")
    other = aligner.align(a, b)
    assert other.homography != first.homography
    assert abs(other.pixel_dx - first.pixel_dx) < 0.4


# ------------------------------------------------------------------ switching
def test_the_real_functions_come_back(easy):
    names = [(FeatureAligner, "_match"), (FeatureAligner, "_fit"), (FeatureAligner, "extract"), (settle, "sharpness"),
             (settle, "cell_motion"), (guard, "dense_compare"), (goto, "localize"), (mapping, "localize"),
             (sim.SimWorld, "render"), (sim.SimWorld, "smear"), (sim.SimulatedFrameSource, "read"), (sim, "make_panorama")]
    on = [getattr(*n) for n in names]
    assert goto.localize is mapping.localize
    testing.uninstall()
    try:
        off = [getattr(*n) for n in names]
        assert all(f.__module__ != testing.__name__ for f in off) and goto.localize is mapping.localize
        with testing.installed(seed=3):
            assert os.environ["PTZ_TEST_SEED"] == "3"
            with pytest.raises(RuntimeError):
                testing.install()
        assert [getattr(*n) for n in names] == off
    finally:
        testing.install()
    assert [getattr(*n) for n in names] == on


def test_a_child_process_can_have_it_too(tmp_path):
    env = testing.child_env(tmp_path / "start")
    code = ("from image_guided_ptz.drivers import simulated as s; from image_guided_ptz import testing as t; "
            "print(t.read_view(s.SimWorld(s.small_test_params()).render(1.5, -2, 1.0)).pan)")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert out.stdout.strip() == "1.5", out.stderr


def test_the_package_never_switches_it_on():
    package = Path(testing.__file__).parent
    users = [p.name for p in package.rglob("*.py")
             if p.name != "testing.py" and re.search(r"import testing|image_guided_ptz\.testing", p.read_text(encoding="utf-8"))]
    assert users == []


def test_the_seed_reaches_the_tests():
    """tools/seeds.py says which seed it asked for. The hook of tests/gate/vision once took it away
    from every test of the run: 200 runs that proved nothing, all of them with seed 0."""
    asked = os.environ.get("PTZ_TEST_SEED_ASKED")
    assert asked is None or os.environ.get("PTZ_TEST_SEED") == asked
