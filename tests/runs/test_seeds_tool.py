"""tools/seeds.py names exactly the runs that fail."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))

import seeds  # noqa: E402

LUCKY = """
import os

def test_lucky():
    assert (os.environ["PTZ_TEST_SEED"], os.environ["PTZ_SIM_END_STOP"]) != ("2", "motor"), "no luck"

def test_sure():
    pass
"""


def test_one_line_per_failing_test_seed_and_model(tmp_path, capfd):
    test = tmp_path / "test_lucky.py"
    test.write_text(LUCKY)
    assert seeds.main([str(test), "--seeds", "1-2", "--jobs", "2"]) == 1
    lines = capfd.readouterr().out.splitlines()
    assert len(lines) == 2 and lines[1] == "4 runs, 8 tests, 1 failed"
    assert "test_lucky  seed 2  motor  AssertionError: no luck" in lines[0]


def test_a_test_that_does_not_exist_is_no_success(tmp_path, capfd):
    assert seeds.main([str(tmp_path / "missing.py"), "--seeds", "0", "--models", "camera"]) == 1
    assert "ended with 4" in capfd.readouterr().out


def test_two_seeds_with_the_same_run_are_a_failure():
    done = {(0, "camera"): "a", (1, "camera"): "b", (2, "camera"): "a", (0, "motor"): "a"}
    assert seeds.same_runs(done) == ["seed 2  camera  the same run as seed 0: the seed did not reach the tests"]


def test_a_gate_test_without_the_asked_seed_fails(monkeypatch, capfd):
    real = seeds.subprocess.run

    def loses_the_seed(cmd, **kw):
        kw["env"].pop("PTZ_TEST_SEED")
        return real(cmd, **kw)

    monkeypatch.setattr(seeds.subprocess, "run", loses_the_seed)
    test = "tests/gate/test_geometry_by_hand.py"
    assert seeds.main([test, "--seeds", "3", "--models", "camera"]) == 1
    assert "does not run with the seed" in capfd.readouterr().out
