"""Going home when the camera is lost below the map, and when one frame lies."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import image_guided_ptz.stages.goto as goto_mod
import image_guided_ptz.stages.restore as restore_mod
from image_guided_ptz.mapping import LocalizationResult
from image_guided_ptz.stages.places import PlaceRunner

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_places_sim import _rig, make_place_dir

# below the map's upper row the world is plain (strongly blurred) around the start: a
# stand-in for the real camera that followed a target down onto a plain green screen and
# found too few features there to localize (12-21 inliers per frame, minimum 15)
PLAIN_BELOW = (0.0, -60.0, 45.0, 0.9)


@pytest.fixture
def place_dir(sim_map, tmp_path):  # noqa: F811
    return make_place_dir(sim_map, tmp_path)


def test_lost_below_the_map_tilts_up_until_it_localizes_and_goes_home(place_dir):
    runner = PlaceRunner(place_dir)
    rig = _rig(start_pan=0.0, start_tilt=-40.0, zoom_blind_region=PLAIN_BELOW)
    rep = runner.go_home(rig)
    assert rep["ok"], rep
    p, t, _ = rig.sim_camera.true_pose()
    assert abs(t + 8.0) < 1.0 and abs(p) < 2.0, (p, t)  # home: the keyframe near (0, -8)
    full = json.loads(sorted((place_dir / "stage_reports" / "places_home").glob("restore_*.json"))[-1].read_text())
    steps = full["tilt_search"]
    assert 1 <= len(steps) <= restore_mod.TILT_SEARCH_PULSES and steps[-1]["success"], steps
    assert not any(f["success"] for f in full["localization_frames"])  # lost at the start


def test_lost_below_the_map_without_the_search_stays_where_it_is(place_dir, monkeypatch):
    # the same start without the tilt search: the return gives up and nothing moves
    monkeypatch.setattr(restore_mod, "TILT_SEARCH_PULSES", 0)
    runner = PlaceRunner(place_dir)
    rig = _rig(start_pan=0.0, start_tilt=-40.0, zoom_blind_region=PLAIN_BELOW)
    rep = runner.go_home(rig)
    assert not rep["ok"] and "relocalization failed" in str(rep.get("error")), rep
    p, t, _ = rig.sim_camera.true_pose()
    assert abs(t + 40.0) < 0.5 and abs(p) < 0.5, (p, t)


def _fake_session():
    frame = SimpleNamespace(image=None)
    logged = []
    s = SimpleNamespace(settled_or_new=lambda: frame, read=lambda: frame, aligner=None,
                        log=lambda event, **kw: logged.append((event, kw)))
    return s, logged


def test_one_frame_with_many_inliers_is_not_enough_when_the_next_disagrees(monkeypatch):
    """Real camera: with a person and a dog in front of it, one frame localized with 43
    inliers 18 deg off and the return drove further away. Two frames must agree."""
    wrong = LocalizationResult(True, pan=-3.4, tilt=6.2, zoom=1.07, inliers=43, max_inliers=43)
    none = LocalizationResult(False, max_inliers=13)
    s, logged = _fake_session()
    results = iter([wrong, none, none])
    # the check moved to goto.py (shared with goto and place visits); restore uses that one
    monkeypatch.setattr(goto_mod, "localize", lambda *a, **k: next(results))
    loc, tried = goto_mod.stable_localization(s, m=None)
    assert not loc.success and [d["inliers"] for d in tried] == [43, 0, 0], tried  # the third could still pair
    assert logged[-1][1]["accepted"] is False

    results = iter([none, none])
    loc, tried = goto_mod.stable_localization(s, m=None)
    assert not loc.success and len(tried) == 2  # two failures: the third frame cannot make a pair

    right = LocalizationResult(True, pan=-0.5, tilt=-11.6, zoom=1.0, inliers=20, max_inliers=20)
    right2 = LocalizationResult(True, pan=-0.8, tilt=-12.4, zoom=1.0, inliers=17, max_inliers=17)
    results = iter([right, none, right2])
    loc, tried = goto_mod.stable_localization(s, m=None)
    assert loc.success and loc.inliers == 20 and len(tried) == 3


def test_a_return_that_ends_exactly_on_the_reference_counts_as_within_tolerance():
    """A final check with a residual of exactly 0.0 px was read as missing (``0.0 or 99``)
    and the return reported as failed; a dry run of the home test hit it in the simulator."""
    from image_guided_ptz.control import within_return_tolerance

    tol = {"pan": 8.0, "tilt": 8.0}
    assert within_return_tolerance({"success": True, "dx": 0.27, "dy": 0.0}, tol)
    assert within_return_tolerance({"success": True, "dx": 0.0, "dy": 0.0}, tol)
    assert not within_return_tolerance({"success": True, "dx": 0.27, "dy": None}, tol)
    assert not within_return_tolerance({"success": True, "dx": 9.0, "dy": 0.0}, tol)
