"""What ``image-guided-ptz places patrol`` tells a script: its exit code."""

from __future__ import annotations

import numpy as np
import pytest

import image_guided_ptz.api as api
from image_guided_ptz import cli
from image_guided_ptz.places import target_from_pose
from image_guided_ptz.session import SafetyAbort
from image_guided_ptz.stages.places import PlaceRunner

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_places_sim import _rig, place_dir  # noqa: F401


def _raises(error):
    def fn(*_a, **_kw):
        raise error
    return fn


@pytest.mark.parametrize("what, code, reason", [
    ("a missed place, and home reached", 0, "nothing due"),
    ("dusk, and home reached", 0, "too dark"),
    ("too dark for the way home", 2, "not home"),
    ("safety stop in a visit", 2, "safety: moved by others"),
    ("too many failed visits", 2, "failed visits in a row"),
    ("way home not confirmed", 2, "nothing due"),
    ("ctrl-c", 130, "interrupted"),
    ("ctrl-c, way home not confirmed", 130, "interrupted"),
])
def test_the_exit_code_of_a_patrol_tells_a_bad_end(place_dir, monkeypatch, capsys, what, code, reason):  # noqa: F811
    rig, runner = _rig(), PlaceRunner(place_dir)
    places = [("left", runner.m.keyframes[0]), ("right", runner.m.keyframes[-1])]
    if what.startswith("too many"):  # as many as may fail
        places.append(("right again", runner.m.keyframes[-1]))
    for name, kf in places:
        runner.create(rig, name, target_from_pose(runner.m, kf.pan, kf.tilt, 1.0), dwell_s=1.0, interval_s=3600.0)
    if what in ("dusk, and home reached", "too dark for the way home"):
        share, read, visit, dark = (0.3 if what.startswith("dusk") else 0.05), rig.frames.read, PlaceRunner.visit, []

        def darker():
            frame = read()
            if dark:
                frame.image = (frame.image * share).astype(np.uint8)
            return frame

        def then_dark(*args, **kw):
            res = visit(*args, **kw)
            dark.append(1)
            return res

        monkeypatch.setattr(rig.frames, "read", darker)
        monkeypatch.setattr(PlaceRunner, "visit", then_dark)
    elif what.startswith("safety"):
        monkeypatch.setattr(PlaceRunner, "visit", _raises(SafetyAbort("moved by others")))
    elif what.startswith("too many"):
        monkeypatch.setattr(PlaceRunner, "visit", lambda _self, _rig, place, **_kw: {
            "slug": place.slug, "hit": False, "in_frame": False, "error": "not found", "seconds": 1.0})
    elif what.startswith("ctrl-c"):
        monkeypatch.setattr(PlaceRunner, "visit", _raises(KeyboardInterrupt()))
    elif what.startswith("a missed"):
        real_visit = PlaceRunner.visit
        monkeypatch.setattr(PlaceRunner, "visit", lambda *args, **kw: {**real_visit(*args, **kw), "hit": False})
    if "not confirmed" in what:
        monkeypatch.setattr(PlaceRunner, "go_home", lambda *_a, **_kw: {"ok": False, "error": None})
    real = api.PlaceController
    monkeypatch.setattr(api, "PlaceController", lambda data, **_kw: real(data, rig=rig))
    args = ["places", "--data-dir", str(place_dir), "patrol", "--stop-when-idle"]
    assert cli.main(args) == code
    assert reason in capsys.readouterr().out
