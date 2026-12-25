"""``~`` in a data folder: a shell expands it, Python code and quoted arguments do not."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from image_guided_ptz import cli
from image_guided_ptz.api import PlaceController
from image_guided_ptz.stages import setup as setup_mod

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_places_sim import make_place_dir


@pytest.fixture
def cam1(sim_map, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("HOME", str(tmp_path))
    data = tmp_path / "ptz-data" / "cam1"
    data.parent.mkdir()
    make_place_dir(sim_map, tmp_path).rename(data)
    return data


def test_the_python_example_of_the_readme_finds_its_folder(cam1):
    assert PlaceController("~/ptz-data/cam1").data_dir == cam1


def test_the_places_command_finds_its_folder(cam1, capsys):
    assert cli.main(["places", "--data-dir", "~/ptz-data/cam1", "overview"]) == 0
    assert json.loads(capsys.readouterr().out)["image"].startswith(str(cam1))


def test_setup_and_set_home_write_into_the_home_folder(cam1, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_rig", lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(setup_mod, "run_setup", lambda rig, cfg: seen.append(cfg.data_dir) or {"status": "paused"})
    monkeypatch.setattr(setup_mod, "set_home", lambda rig, data, **k: seen.append(data) or {"summary": {}})
    cli.main(["setup", "--data-dir", "~/ptz-data/cam1"])
    cli.main(["set-home", "--data-dir", "~/ptz-data/cam1"])
    assert seen == [cam1, cam1]
