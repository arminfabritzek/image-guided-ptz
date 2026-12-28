"""The comparison between two machines must see what matters and nothing else."""

from __future__ import annotations

import copy
import json
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("compare_pulses", Path(__file__).parents[2] / "tools" / "compare_pulses.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

RUN = {"test": "tests/t.py::test_x", "outcome": "passed", "pulses": [[1.0, 0.0, 0.0, 300], "stop", [0.0, -1.0, 0.0, 120], "stop"],
       "ends": [["goto", "ok", True, "aligned"]], "places": [[["gate", 10.01, -4.5, 2.301]]]}


@pytest.mark.parametrize("change, seen, only_ms", [
    (lambda r: None, False, False),
    (lambda r: r.update(outcome="failed"), True, False),
    (lambda r: r["pulses"].__setitem__(2, [0.0, 1.0, 0.0, 120]), True, False),
    (lambda r: r["pulses"].pop(3), True, False),
    (lambda r: r["pulses"].reverse(), True, False),
    (lambda r: r["pulses"].__setitem__(2, [0.0, -1.0, 0.0, 122]), True, False),
    (lambda r: r["pulses"].__setitem__(2, [0.0, -1.0, 0.0, 121]), True, True),
    (lambda r: r["ends"].__setitem__(0, ["goto", "ok", False, "lost"]), True, False),
    (lambda r: r["places"][0][0].__setitem__(3, 2.302), True, False),
    (lambda r: (r["places"][0][0].__setitem__(3, 2.302), r["pulses"].__setitem__(2, [0.0, -1.0, 0.0, 121])), True, False),
], ids=["same", "outcome", "direction", "a stop less", "order", "2 ms", "1 ms", "session end", "saved zoom", "1 ms and saved zoom"])
def test_what_counts_as_a_difference(change, seen, only_ms):
    other = copy.deepcopy(RUN)
    change(other)
    found, ms = tool.differences(RUN, other)
    assert bool(found) == seen and ms == only_ms


def test_of_a_test_with_threads_only_the_outcome_counts():
    a = {**copy.deepcopy(RUN), "test": "tests/test_places_web_api.py::test_api_listener_busy_pose_and_thread_stop"}
    b = {**copy.deepcopy(a), "pulses": []}
    assert tool.differences(a, b) == ([], False)
    assert tool.differences(a, {**b, "outcome": "failed"})[0]
    suite = "\n".join(p.read_text(encoding="utf-8") for p in Path(__file__).parents[1].rglob("test_*.py"))
    assert all(f"def {name}(" in suite for name in tool.LEFT_OUT)  # a renamed test would be compared again


def test_a_whole_folder_is_compared_per_model_and_a_missing_file_is_no_proof(tmp_path, capsys):
    def write(name, run):
        (tmp_path / name).write_text(json.dumps(run) + "\n", encoding="utf-8")

    for name in ("camera-a", "camera-b", "motor-a"):
        write(name, RUN)
    assert tool.compare_all(str(tmp_path)) == 2 and "missing" in capsys.readouterr().out
    assert tool.compare_all(str(tmp_path / "nothing"), ["a", "b"]) == 2
    capsys.readouterr()
    write("camera-b", {**RUN, "outcome": "failed"})  # a missing file hides no difference
    assert tool.compare_all(str(tmp_path)) == 1 and "DIFFER" in capsys.readouterr().out
    write("camera-b", RUN)
    write("motor-b.gw0", RUN)
    assert tool.compare_all(str(tmp_path)) == 0 == tool.compare_all(str(tmp_path), ["a", "b"])
    capsys.readouterr()
    assert tool.compare_all(str(tmp_path), ["a", "b", "mac"]) == 2
    assert "camera-mac, motor-mac" in capsys.readouterr().out
    write("motor-b.gw0", {**RUN, "outcome": "failed"})
    assert tool.compare_all(str(tmp_path)) == 1


def test_two_machines_that_ran_almost_nothing_prove_nothing(tmp_path, capsys):
    shared = {**RUN, "test": "tests::a_map (shared)", "outcome": "built"}
    for name in ("camera-a", "camera-b", "motor-a", "motor-b"):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in (RUN, {**RUN, "test": "y"}, shared)), encoding="utf-8")
    assert tool.compare_all(str(tmp_path), ["a", "b"], 2) == 0
    capsys.readouterr()
    assert tool.compare_all(str(tmp_path), ["a", "b"], 3) == 1
    assert "motor-b: only 2 tests" in capsys.readouterr().out
