"""``image-guided-ptz demo``: the example of the README."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import image_guided_ptz.demo as demo_mod
import image_guided_ptz.session as session_mod
from image_guided_ptz.cli import main

ROOT = Path(__file__).resolve().parents[2]


def test_the_demo_visits_a_place_and_keeps_its_files_together(tmp_path, monkeypatch, capsys):
    # a motor without scatter: with it 1 to 5 of 100 visits at 5x swing in the gear slack and end
    # as "missed" (seed 27). How often they hit is a rate and counted by the campaign (``demo``).
    params = replace(demo_mod.sim_params(), speed_noise=0.0, duration_jitter_s=0.0)
    monkeypatch.setattr(demo_mod, "sim_params", lambda: params)
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path / "other")  # restored after the test
    data = tmp_path / "demo"
    assert main(["demo", "--data-dir", str(data), "--once"]) == 0
    assert "visit to Gate: hit" in capsys.readouterr().out
    assert (data / "map" / "map.json").exists() and (data / "sessions").exists()
    assert not (tmp_path / "other").exists()
    assert main(["demo", "--data-dir", str(data), "--once"]) == 0  # again on the same folder


def test_the_example_script_loads():
    spec = importlib.util.spec_from_file_location("sim_places_demo", ROOT / "examples" / "sim_places_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.main)
