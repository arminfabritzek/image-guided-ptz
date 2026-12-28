"""Where am I? With a hint the camera looks there first, and a wrong hint must not mislead it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import image_guided_ptz.stages.goto as goto_mod
import image_guided_ptz.stages.restore as restore_mod
from image_guided_ptz import geometry as geo
from image_guided_ptz.mapping import LocalizationResult
from image_guided_ptz.stages.mapping import run_mapping
from image_guided_ptz.stages.places import PlaceRunner

from test_goto_benchmark import _sim_rig, _true_model
from test_places_sim import _rig, is_home, make_place_dir, true_direction

START_PAN = 60.0
TILTS = (-60.0, 60.0)  # this camera can look far above its map (the simulated world depends on it)
FOUND_DEG = 1.0  # in the map's own frame, which is 2 to 3 deg off the simulator's
WRONG = (-80.0, -20.0)  # on the map, but none of its pictures there shows the start view


@pytest.fixture(scope="module")
def wide_map(tmp_path_factory):
    """A map so wide that a search near a wrong hint cannot see the right pictures (the map
    of the other tests has six, and nearly all of them are "near")."""
    import image_guided_ptz.session as session_mod
    import image_guided_ptz.stages.common as common_mod

    tmp = tmp_path_factory.mktemp("wide_map")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(session_mod, "SESSIONS_DIR", tmp / "sessions")
        mp.setattr(common_mod, "REPORTS_DIR", tmp / "reports")
        rig = _sim_rig(seed=5, start_zoom=2.0, tilt_limits=TILTS, start_tilt=-8.0)
        model = _true_model(rig.sim_camera.params)
        model.tilt_offset_deg = rig.sim_camera.params.start_tilt
        run_mapping(rig, model=model, out=tmp / "rep", map_dir=tmp / "map", pan_half_span_deg=110, tilt_span_deg=20)
    return tmp / "map", model


@pytest.fixture
def runner(wide_map, tmp_path):
    return PlaceRunner(make_place_dir(wide_map, tmp_path))


def _watch(monkeypatch):
    """The hint of every search; None is a search of the whole map."""
    asked = []
    real = goto_mod.localize

    def localize(*a, **k):
        asked.append(k.get("prior"))
        return real(*a, **k)

    monkeypatch.setattr(goto_mod, "localize", localize)
    return asked


def _wide_start(runner, rig):
    with runner._session(rig, "test", home_fn=lambda *a, **k: {"ok": True}) as s:
        return (*runner._wide_start(s), s.zoom_estimate)


# what the search upwards asks a session for when everything else is replaced
CAMERA = SimpleNamespace(driver=SimpleNamespace(capabilities=SimpleNamespace(max_pulse_ms=2000)))


def _is_right(loc, rig, m, within=FOUND_DEG):
    return loc.success and geo.angular_distance((loc.pan, loc.tilt), true_direction(m, rig)) <= within


def test_the_wrong_hint_is_really_wrong(runner):
    m = runner.m
    near = {k.id for k in m.nearest(*WRONG, n=4, max_deg=m.hfov())}
    seen = {k.id for k in m.keyframes if geo.angular_distance((k.pan, k.tilt), (START_PAN, -8.0)) < 0.8 * m.hfov()}
    assert near and seen and not near & seen


def test_from_a_zoomed_in_view_a_good_hint_needs_no_whole_map(runner, monkeypatch):
    rig = _rig(start_pan=START_PAN, start_zoom=3.0, tilt_limits=TILTS)
    pan, tilt, _ = rig.sim_camera.true_pose()
    runner._remember_pose(pan + 1.0, tilt, 3.0, "test")
    asked = _watch(monkeypatch)
    loc, zoomed_out, zoom = _wide_start(runner, rig)
    assert _is_right(loc, rig, runner.m) and zoomed_out and zoom == 1.0
    assert asked and None not in asked


@pytest.mark.parametrize("zoom", [1.0, 3.0])
def test_a_wrong_hint_ends_at_the_right_place(runner, monkeypatch, zoom):
    rig = _rig(start_pan=START_PAN, start_zoom=zoom, tilt_limits=TILTS)
    runner._remember_pose(*WRONG, zoom, "test")
    asked = _watch(monkeypatch)
    loc, _, _ = _wide_start(runner, rig)
    assert _is_right(loc, rig, runner.m), loc
    assert asked.count(None) == 2, "the whole map once, two frames"


@pytest.mark.parametrize("zoom", [1.0, 3.0])
def test_a_similar_looking_spot_near_a_wrong_hint_does_not_win(runner, monkeypatch, zoom):
    """Every search near the hint finds the same weak match there, as a second window of
    the same kind would; only the whole map shows the better one."""
    rig = _rig(start_pan=START_PAN, start_zoom=zoom, tilt_limits=TILTS)
    runner._remember_pose(*WRONG, zoom, "test")
    real = goto_mod.localize

    def localize(*a, **k):
        if k.get("prior") is None:
            return real(*a, **k)
        at = rig.sim_camera.true_pose()[2]
        return LocalizationResult(True, pan=WRONG[0], tilt=WRONG[1], zoom=at, inliers=80, max_inliers=80)

    monkeypatch.setattr(goto_mod, "localize", localize)
    loc, _, _ = _wide_start(runner, rig)
    assert _is_right(loc, rig, runner.m), loc


def _lost(vision, tilt, **kw):
    """Nothing matches until the camera has come up to -40 deg (as below the map, on plain ground)."""
    vision.on("localize", cur_near=(START_PAN, -60.0, 20.0)).miss()
    return _rig(start_pan=START_PAN, start_tilt=tilt, tilt_limits=TILTS, **kw)


@pytest.mark.parametrize("hint", [None, (START_PAN, -55.0)])
def test_home_from_a_lost_view_searches_the_whole_map_less_often(runner, monkeypatch, vision, hint):
    """One step up is two thirds of the picture height, 23 deg: from -55 deg the camera is lost at
    the start and seen after the first step (-32). Without a hint that is two frames on the whole
    map each time. With one the step asks the whole map only if what it finds near the hint is weak."""
    rig = _lost(vision, -55.0, speed_noise=0.0, duration_jitter_s=0.0)
    if hint:
        runner._remember_pose(*hint, 1.0, "test")
    asked = _watch(monkeypatch)
    res = runner.go_home(rig)
    assert is_home(res, rig, runner), res
    if hint:
        assert asked.count(None) <= 4 and len(asked) > 4, asked
    else:
        assert asked.count(None) == 4, asked


def test_a_lost_camera_with_a_wrong_hint_does_not_tilt_past_the_map(runner, vision):
    """Steps that search only near a wrong direction would end far above the map, where
    the whole map has nothing to show either. From -44 deg; from -48 deg and below the last
    step still sees the top of the map. No map picture is near the hint: an accidental weak
    match there would ask for the whole map too."""
    rig = _lost(vision, -44.0)
    runner._remember_pose(170.0, -55.0, 1.0, "test")
    res = runner.go_home(rig)
    assert is_home(res, rig, runner), res


def test_a_weak_match_while_zoomed_in_does_not_replace_the_hint(runner, monkeypatch):
    """A look-alike near the hint, seen zoomed in: after zooming out the search must start at
    the hint again, not at the look-alike."""
    rig = _rig(start_pan=START_PAN, start_zoom=3.0, tilt_limits=TILTS)
    pan, tilt, _ = rig.sim_camera.true_pose()
    runner._remember_pose(pan + 1.0, tilt, 3.0, "test")
    hint = runner._near()
    real = goto_mod.localize
    wide = []

    def localize(*a, **k):
        zoom = rig.sim_camera.true_pose()[2]
        if zoom > 1.5:
            return LocalizationResult(True, pan=WRONG[0], tilt=WRONG[1], zoom=zoom, inliers=40, max_inliers=40)
        wide.append(k.get("prior"))
        return real(*a, **k)

    monkeypatch.setattr(goto_mod, "localize", localize)
    loc, _, _ = _wide_start(runner, rig)
    assert _is_right(loc, rig, runner.m), loc
    assert wide and set(wide) == {hint}


def test_the_search_upwards_does_not_believe_a_weak_match_near_the_hint(runner, monkeypatch):
    weak = LocalizationResult(True, pan=WRONG[0], tilt=WRONG[1], zoom=1.0, inliers=80, max_inliers=80)
    right = LocalizationResult(True, pan=START_PAN, tilt=-20.0, zoom=1.0, inliers=60, max_inliers=60)
    monkeypatch.setattr(restore_mod, "move_by", lambda *a, **k: {"stalled": False})
    monkeypatch.setattr(restore_mod, "stable_localization",
                        lambda s, m, prior=None, where="": ((right if prior is None else weak), []))
    loc, steps = restore_mod.tilt_up_search(CAMERA, runner.m, runner.model, LocalizationResult(False), WRONG)
    assert loc is right and len(steps) == 1


def test_the_search_upwards_asks_the_whole_map_before_it_has_passed_it(runner, monkeypatch):
    at = {"tilt": -44.0}
    top, bottom = max(k.tilt for k in runner.m.keyframes), min(k.tilt for k in runner.m.keyframes)

    def move_by(s, model, pan, tilt, **kw):
        at["tilt"] += tilt
        return {"stalled": False}

    def look(s, m, prior=None, where=""):
        seen = prior is None and bottom <= at["tilt"] <= top + 0.5 * m.vfov()
        return LocalizationResult(seen, pan=START_PAN, tilt=at["tilt"], zoom=1.0, inliers=200 * seen), []

    monkeypatch.setattr(restore_mod, "move_by", move_by)
    monkeypatch.setattr(restore_mod, "stable_localization", look)
    loc, steps = restore_mod.tilt_up_search(CAMERA, runner.m, runner.model, LocalizationResult(False), (170.0, -55.0))
    assert loc.success and len(steps) <= 4, steps
