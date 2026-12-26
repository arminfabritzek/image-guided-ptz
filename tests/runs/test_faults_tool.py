"""tools/faults.py: every fault still fits the code, and its answers are the right ones."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))

import faults  # noqa: E402

TEST = "tests/gate/test_places_pure.py"


@pytest.mark.parametrize("fault", faults.FAULTS, ids=lambda f: f.name)
def test_the_fault_can_be_put_into_the_code(fault, tmp_path):
    """Red after a change of the package: write the fault anew for the new code, do not drop it."""
    assert not faults.misfit(fault)
    for e in fault.edits:
        to = tmp_path / faults.PACKAGE / e.file
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_text((faults.ROOT / faults.PACKAGE / e.file).read_text(encoding="utf-8"), encoding="utf-8")
    faults.put_in(fault, tmp_path)  # compiles
    assert faults.misfit(fault, tmp_path)


def test_there_are_enough_of_each_kind_and_no_name_twice():
    kinds = [f.kind for f in faults.FAULTS]
    assert len({f.name for f in faults.FAULTS}) == len(kinds)
    assert kinds.count("repaired") >= 20 and kinds.count("built") >= 20 and kinds.count("matching") >= 4


def _fault(new, kind="built", old="def slugify("):
    return faults.one("a_fault", kind, "nothing", "places.py", old, new)


def test_found_not_found_and_cannot_be_tried():
    found = faults.try_out(_fault("def slugify(*_a):\n    return 'x'\n\n\ndef _unused("), [TEST], ["camera"])
    assert (found.state, found.model) == ("found", "camera") and found.test.startswith("test_places_pure::")
    harmless = faults.try_out(_fault("def slugify("), [TEST], ["camera"])
    assert harmless.state == "NOT FOUND"
    # an old text that is gone, and a new one that does not run: not "found"
    gone = faults.try_out(_fault("", old="no such text"), [TEST])
    broken = faults.try_out(_fault("def slugify(*_a):\n    return no_such_name\n\n\ndef _unused("), [TEST], ["camera"])
    assert gone.state == broken.state == "ERROR" and "found 0 times" in gone.reason and "NameError" in broken.reason

    assert not faults.failed([found]) and faults.failed([gone]) and faults.failed([broken]) and faults.failed([harmless])
    known = faults.Row(_fault("", kind="matching"), "NOT FOUND")
    assert not faults.failed([known]) and "left to the campaign" in faults.table([known])


def test_the_unchanged_code_must_be_green():
    row = faults.try_out(None, [TEST], ["camera"])
    assert row.state == "green" and row.reason.startswith("camera: 1") and not faults.failed([row])
    assert faults.failed([faults.Row(None, "RED")])
