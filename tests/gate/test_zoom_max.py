"""The usable zoom after a setup whose drive to the tele stop lost the picture early."""

from __future__ import annotations

import math

import pytest

from image_guided_ptz.motion_model import MotionModel, ZoomFit
from image_guided_ptz.places import PlaceStore, load_or_render_overview, rect_on_image, rect_on_overview
from image_guided_ptz.stages import calibrate, setup as st
from image_guided_ptz.stages.places import PlaceRunner

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_places_sim import _rig, place_dir  # noqa: F401

# what the zoom drive of a real setup gave: two steps matched, the third did not
SHORT = dict(rate_in=0.281, rate_out=0.358, overhead_s=0.019, zoom_max=1.8126, table=[[617.0, 1.1672], [2029.0, 1.8126]])


def _short(data, **note):
    path = data / "calibration.yaml"
    mdl = MotionModel.load(path)
    mdl.zoom = ZoomFit(**SHORT)
    mdl.notes["zoom_table"] = {"complete": True, "missing": [], "reason": None, **note}
    mdl.save(path)
    return path


@pytest.mark.parametrize("note,expect", [
    ({"valid_up_to": 3.72}, 3.72),  # a finished measurement
    ({"valid_up_to": 2.2, "complete": False, "missing": [3.8]}, 2.2),  # only as far as measured
    ({"valid_up_to": 1.0, "complete": False}, 1.0),  # nothing measured (--skip-zoom): the widest zoom only
    ({"valid_up_to": None}, 1.8126),
])
def test_an_existing_file_gives_the_zoom_that_was_measured(place_dir, note, expect):  # noqa: F811
    mdl = MotionModel.load(_short(place_dir, **note))
    assert mdl.zoom.zoom_max == pytest.approx(expect)
    assert (mdl.zoom.rate_in, mdl.zoom.table) == (SHORT["rate_in"], SHORT["table"])
    assert PlaceRunner(place_dir).zoom_max == pytest.approx(expect)  # what places and following use


def test_a_wider_measured_range_stays(place_dir):  # noqa: F811
    mdl = MotionModel.load(_short(place_dir, valid_up_to=3.72))
    mdl.zoom.zoom_max = 7.5  # the drive reached the tele stop
    mdl.take_measured_zoom()
    assert mdl.zoom.zoom_max == 7.5


def test_a_small_rectangle_is_saved_at_the_measured_zoom_and_says_so(place_dir):  # noqa: F811
    _short(place_dir, valid_up_to=3.72)
    runner = PlaceRunner(place_dir)
    m = runner.m
    _, index, g = load_or_render_overview(place_dir, m, px_per_deg=6.0)
    kf = m.keyframes[1]
    x, y = g.pixel(*m.pose_of_pixel(kf, 0.5 * m.width, 0.5 * m.height))

    def rect(zoom):
        w = m.hfov() / zoom * g.px_per_deg / math.cos(math.radians(kf.tilt)) / 2
        h = m.vfov() / zoom * g.px_per_deg / 2
        return rect_on_overview((x - w, y - h, x + w, y + h), g, index, m, runner.zoom_max)

    assert not rect(2.5).warnings
    target = rect(5.0)
    assert target.zoom == pytest.approx(3.72)
    assert len(target.warnings) == 1 and "3.7×" in target.warnings[0]
    f = 0.5 / 5.0
    on_image = rect_on_image((0.5 - f, 0.5 - f, 0.5 + f, 0.5 + f), (kf.pan, kf.tilt), 1.0, m, runner.zoom_max)
    assert on_image.zoom == pytest.approx(3.72) and on_image.warnings
    # the zoom rates are off by a third here, as they were on the camera: the picture decides
    rig = _rig()
    seen = []
    pulse = rig.driver.stop

    def stop(*a, **kw):
        seen.append(rig.sim_camera.true_pose()[2])
        return pulse(*a, **kw)

    rig.driver.stop = stop
    rep = runner.create(rig, "Nest", target)
    place = PlaceStore(place_dir).get("nest")
    assert 3.72 * math.exp(-0.13) <= place.zoom <= 3.72 * math.exp(0.035), rep.get("zoom")
    assert max(seen) == pytest.approx(place.zoom, rel=0.12)
    assert place.requested["warnings"] == target.warnings


def test_a_setup_that_lost_the_picture_on_the_way_in_still_offers_the_measured_zoom(tmp_path, monkeypatch):
    """The whole zoom stage, with a zoom drive that gives a lower bound only."""
    from test_mapping import _sim_rig

    import image_guided_ptz.session as session_mod
    import image_guided_ptz.stages.common as common_mod

    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(common_mod, "REPORTS_DIR", tmp_path / "reports")
    real = calibrate.measure_zoom_range

    def early(cal, model):
        zfit, details = real(cal, model)
        zfit.zoom_max = 1.8126
        return zfit, details

    monkeypatch.setattr(calibrate, "measure_zoom_range", early)
    rig = _sim_rig(seed=3, start_zoom=1.0, tilt_limits=(-45.0, 0.0), pan_limits=(-80.0, 80.0), start_tilt=0.0)
    res = st.run_setup(rig, st.SetupConfig(data_dir=tmp_path / "data", report_dir=tmp_path / "rep", sim=True))
    assert res["verdict"]["result"] == "PASS", res["verdict"]
    import yaml

    d = yaml.safe_load((tmp_path / "data" / "calibration.yaml").read_text())  # the file itself: 0.3.0 reads it too
    top = d["notes"]["zoom_table"]["valid_up_to"]
    assert top > 3.0 and d["zoom"]["zoom_max"] == pytest.approx(top)


def _incomplete(data, up_to):
    path = data / "calibration.yaml"
    mdl = MotionModel.load(path)
    mdl.zoom = ZoomFit()  # as --skip-zoom leaves it: never measured, 10x by default
    mdl.notes["zoom_table"] = {"complete": False, "valid_up_to": up_to, "missing": [3.8], "reason": "left out"}
    mdl.save(path)
    return PlaceRunner(data)


def test_without_a_zoom_measurement_new_places_stay_wide_and_say_why(place_dir):  # noqa: F811
    from image_guided_ptz.places import target_from_pose
    from image_guided_ptz.stages.places import PlaceError

    runner = _incomplete(place_dir, 1.0)
    assert runner.zoom_max == 1.0
    kf = runner.m.keyframes[1]
    target = target_from_pose(runner.m, kf.pan, kf.tilt, 3.0)
    runner.create(_rig(), "Asked", target)
    assert PlaceStore(place_dir).get("asked").zoom == 1.0
    assert "1.0× instead of 3.0×" in target.warnings[-1] and "--redo-zoom" in target.warnings[-1]
    f = 0.5 / 5.0
    drawn = rect_on_image((0.5 - f, 0.5 - f, 0.5 + f, 0.5 + f), (kf.pan, kf.tilt), 1.0, runner.m, runner.zoom_max,
                          image_path=str(runner.m.root / kf.image))
    runner.create(_rig(), "Drawn", drawn)
    place = PlaceStore(place_dir).get("drawn")
    assert place.zoom == 1.0 and "--redo-zoom" in drawn.warnings[-1] and "needs 5.0×" in drawn.warnings[0]
    assert runner.zoom_blocked(place) is None  # it can be visited
    with pytest.raises(PlaceError, match="redo-zoom.*not saved"):
        runner.create_here(_rig(start_zoom=2.5), "Here")


def test_a_place_is_cut_to_the_levels_an_incomplete_table_has(place_dir):  # noqa: F811
    from image_guided_ptz.places import target_from_pose

    runner = _incomplete(place_dir, 2.2)
    kf = runner.m.keyframes[1]
    kept, cut = (target_from_pose(runner.m, kf.pan, kf.tilt, z) for z in (2.0, 4.0))
    runner._limit_zoom(kept)
    runner._limit_zoom(cut)
    assert kept.zoom == 2.0 and not kept.warnings
    assert cut.zoom == 2.2 and cut.warnings


@pytest.mark.parametrize("start", [1.0, 2.5])
def test_following_zooms_only_as_far_as_was_measured(place_dir, monkeypatch, start):  # noqa: F811
    from image_guided_ptz import follow as follow_mod
    from image_guided_ptz.api import PlaceController

    _incomplete(place_dir, 1.0)
    rig = _rig(start_zoom=start)
    ctl = PlaceController(place_dir, rig=rig)
    seen, events = [], []
    ctl.add_listener(events.append, events=("follow_started",))

    def run(self):
        seen.append((self.state.zoom, self.state.zoom_max, rig.sim_camera.true_pose()[2]))
        return {"reason": "target lost"}

    monkeypatch.setattr(follow_mod.Follower, "run", run)
    kf = ctl.runner.m.keyframes[1]
    ctl._run_follow((kf.pan, kf.tilt, start))
    zoom, top, camera = seen[0]
    assert top == 1.0 and zoom == pytest.approx(1.0) and camera == pytest.approx(1.0, abs=0.02)
    assert events[0]["zoom_max"] == 1.0 and "--redo-zoom" in events[0]["zoom_limited"]
