from __future__ import annotations

import json
import math

import pytest

from image_guided_ptz.mapping import KeyframeMap
from image_guided_ptz.stages.restore import HomeViewError, load_views, resolve_view, restore_from_home_file
from image_guided_ptz.stages.views import define_view

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_mapping import _sim_rig


def _rig(**kw):
    base = dict(seed=5, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    base.update(kw)
    return _sim_rig(**base)


def test_flat_home_file_reads_as_day1(tmp_path):
    flat = {"reference": "a.jpg", "wide_pose": [1.0, 2.0], "start_zoom": 7.24, "source": "x"}
    (tmp_path / "home.json").write_text(json.dumps(flat))
    data = load_views(tmp_path / "home.json")
    assert data["default"] == "day1" and data["views"]["day1"]["start_zoom"] == 7.24
    assert resolve_view(tmp_path / "home.json", None)[0] == "day1"
    with pytest.raises(HomeViewError, match="no view"):
        resolve_view(tmp_path / "home.json", "home")


def test_define_zoomed_view_records_reference_before_zooming_out(sim_map, tmp_path):  # noqa: F811
    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    rig = _rig(start_pan=10.0, start_tilt=-15.0, start_zoom=2.5)
    home = tmp_path / "data" / "home.json"
    rep = define_view(rig, model, m, name="zoomed", home_file=home, map_dir=map_dir, sim=True, out=tmp_path / "r")
    v = rep["view"]
    assert v is not None, rep["summary"]
    assert v["start_zoom"] == pytest.approx(2.5, rel=0.15)
    # map coordinates differ from the simulator's world by the map's own gauge (~1 deg):
    # compare with the map's localization of the true wide view in that direction
    from image_guided_ptz.mapping import localize
    from image_guided_ptz.vision.align import FeatureAligner

    ref = localize(m, FeatureAligner(), rig.sim_camera.world.render(10.0, -15.0, 1.0, noise=False))
    assert v["wide_pose"][0] == pytest.approx(ref.pan, abs=0.5) and v["wide_pose"][1] == pytest.approx(ref.tilt, abs=0.5)
    assert (home.parent / v["reference"]).exists() and (home.parent / v["map_dir"] / "map.json").exists()
    fc = rep["return_home"]["final_check"]  # back at the view it defined
    assert fc["success"] and abs(fc["dx"]) <= 8 and abs(fc["dy"]) <= 8
    pan, tilt, zoom = rig.sim_camera.true_pose()
    assert zoom == pytest.approx(2.5, rel=0.15)
    assert load_views(home)["default"] == "zoomed"


def test_home_at_upper_tilt_stop_is_restored(sim_map, tmp_path):  # noqa: F811
    from image_guided_ptz.control import _zoom_by, move_by
    from image_guided_ptz.session import Session

    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    home = tmp_path / "home.json"
    # keep a legacy flat entry: it must survive as "day1" next to the new views
    (tmp_path / "old.jpg").write_bytes(b"")
    home.write_text(json.dumps({"reference": "old.jpg", "wide_pose": [0, 0], "start_zoom": 2.0}))
    rig = _rig(start_pan=6.0, start_tilt=-12.0, start_zoom=1.5)
    rep = define_view(rig, model, m, name="home", home_file=home, map_dir=map_dir, tilt_to_stop=True,
                      set_default=True, sim=True, out=tmp_path / "r")
    v = rep["view"]
    assert v is not None, rep["summary"]
    pp = rig.sim_camera.params  # highest reachable camera tilt under the simulator's end-stop model
    upper = pp.tilt_limits[1] - (pp.backlash_tilt_deg / 2 if pp.end_stop_model == "motor" else 0.0)
    assert v["start_zoom"] == 1.0 and v["at_upper_tilt_stop"]
    assert v["wide_pose"][1] == pytest.approx(upper, abs=1.0)
    assert rig.sim_camera.true_pose()[1] == pytest.approx(upper, abs=0.5)  # stays at the new view
    data = load_views(home)
    assert set(data["views"]) == {"day1", "home"} and data["default"] == "home"
    # drive away (down, sideways, zoomed in), then restore the default view
    with Session(rig.driver, rig.frames, name="away", clock=rig.clock, out_dir=tmp_path / "s", install_signals=False,
                 return_home=False) as s:
        move_by(s, model, -20.0, -15.0, label="away")
        _zoom_by(s, model, math.log(1.8))
    rig.clock.sleep(3.0)
    r = restore_from_home_file(rig, home, None, model, sim=True, out=tmp_path / "rr")
    assert r["summary"]["target"] == "home" and r["summary"]["error"] is None, r["summary"]
    assert "zoom" not in r  # wide view: no zoom pulse after the wide stop
    fc = r["final_check"]
    assert fc["success"] and abs(fc["dx"]) <= 8 and abs(fc["dy"]) <= 8, r["summary"]


def test_cli_parses_lab_stages():
    from image_guided_ptz.cli import build_parser

    a = build_parser().parse_args(["map", "--extend", "--map-dir", "data/map_full", "--pan-from", "-90", "--pan-to", "90",
                                   "--tilt-from", "1", "--tilt-to", "-50", "--max-seconds", "420"])
    assert (a.stage, a.extend, a.pan_from, a.tilt_to, a.max_seconds) == ("map", True, -90.0, -50.0, 420.0)
    a = build_parser().parse_args(["range", "--axes", "pan", "--map-dir", "data/map"])
    assert (a.stage, a.axes) == ("range", "pan")
    a = build_parser().parse_args(["define-view", "--name", "home", "--tilt-to-stop", "--set-default"])
    assert (a.stage, a.name, a.tilt_to_stop, a.set_default) == ("define-view", "home", True, True)
    a = build_parser().parse_args(["restore", "--target", "day1", "--idle-watch", "60"])
    assert (a.target, a.idle_watch) == ("day1", 60.0)
