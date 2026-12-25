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
