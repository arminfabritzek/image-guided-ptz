"""tools/demo_visits.py: what stops a release, and what is an honest miss."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))

import demo_visits as tool  # noqa: E402

HIT, MISSED = "visit to Gate: hit, 0.40 % of the image width off\n", "visit to Gate: missed, 7.87 % of the image width off\n"
REFUSED = "image-guided-ptz: PlaceError: the drawn spot was lost while centring on it\n"


@pytest.mark.parametrize("code, said, wrong, verdict", [
    (0, HIT, [], "hit"),
    (1, MISSED, [], "honest"),
    (1, REFUSED, [], "honest"),
    (0, HIT, ["visit: said to be there, but 5.0 deg off"], "visit: said"),
    (1, MISSED, ["crash: ZeroDivisionError"], "crash"),
    (0, MISSED, [], "exit 0"),
    (0, "", [], "exit 0"),
    (1, HIT, [], "exit 1"),
    (1, "image-guided-ptz: PlaceError: \n", [], "exit 1"),
    (1, "image-guided-ptz: ValueError: no\n", ["crash: ValueError: no"], "crash"),
    (1, "Traceback (most recent call last):\n", [], "exit 1"),
])
def test_what_a_run_was(code, said, wrong, verdict):
    assert tool.judge(code, said, wrong).startswith(verdict)


@pytest.mark.parametrize("runs, end, done", [
    ([(1, MISSED), (1, REFUSED), (0, HIT)], 0, 3),
    ([(1, MISSED), (1, MISSED), (1, REFUSED)], 1, 3),  # not once in three: something is wrong
    ([(0, HIT), (1, "Traceback\n"), (0, HIT)], 1, 2),  # at once, whatever the others did
])
def test_one_hit_of_three_is_enough_but_no_crash(monkeypatch, runs, end, done):
    seen = []

    def visit(seed, folder):
        seen.append(seed)
        return (*runs[len(seen) - 1], tool.campaign.Run(folder, seed))

    monkeypatch.setattr(tool, "visit", visit)
    assert tool.main([]) == end and len(seen) == done


@pytest.fixture
def visit(tmp_path, monkeypatch):
    import image_guided_ptz.session as session_mod

    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path / "s")  # the demo changes it
    monkeypatch.setenv("PTZ_TEST_SEED", "0")
    return lambda: tool.visit(1, tmp_path / "demo")


def test_the_real_command_is_run_and_the_camera_is_looked_at(visit):
    code, said, run = visit()
    assert tool.judge(code, said, run.violations) in ("hit", "honest"), (said, run.violations)
    assert "map_error_max_deg" in run.numbers
    assert (code == 0) == ("visit_error_deg" in run.numbers)


@pytest.mark.parametrize("error, verdict", [
    (ZeroDivisionError("division by zero"), "crash: ZeroDivisionError"),
    (ValueError("operands could not be broadcast"), "crash: ValueError"),
    ("NotSettled", "honest"),
])
def test_something_that_breaks_inside_a_visit_is_no_honest_miss(visit, monkeypatch, error, verdict):
    """The package turns both into "missed" and a text."""
    from image_guided_ptz.settle import NotSettled
    from image_guided_ptz.stages import places

    def broken(*args, **kwargs):
        raise NotSettled("the picture never came to rest") if error == "NotSettled" else error

    monkeypatch.setattr(places, "visual_align", broken)
    code, said, run = visit()
    assert code == 1 and tool.judge(code, said, run.violations).startswith(verdict), (said, run.violations)


def test_no_map_is_no_honest_miss(visit, monkeypatch):
    from image_guided_ptz.stages import mapping

    def broken(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(mapping, "run_mapping", broken)
    code, said, run = visit()
    assert code == 1 and tool.judge(code, said, run.violations).startswith("no map: RuntimeError"), said
