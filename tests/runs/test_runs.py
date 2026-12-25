"""Layer 2: a few complete runs with real picture matching, on easy scenes.

They show that the parts fit together, which the exact stand-in of tests/gate cannot. Only what
must always hold is asked: every start gets its stop, the camera stays inside the map, no crash,
"arrived" only where the simulator agrees. How often something harder works is a rate and belongs
to ``tools/campaign.py``, which has these same runs as ``easy_*``. A run may stand here only after
200 of them without a failure, far from every limit on its way (docs/campaign/README.md). The one
exception is ``easy_setup``: it only has to finish and to name what is missing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))

import campaign  # noqa: E402

# what else has to be true; the rest may fail with a reason
REQUIRED = {
    "easy_map": {"nine views", "arrives", "home"},
    "easy_patrol": {"both saved", "both reached"},
    "easy_zoom": set(),  # "refused with a reason" is allowed
    "easy_setup": set(),  # PASS, or it says what is missing
    "easy_follow": {"ends when the target is gone"},
}


@pytest.mark.parametrize("model", campaign.MODELS)
@pytest.mark.parametrize("name", REQUIRED)
def test_run(tmp_path, monkeypatch, name, model):
    monkeypatch.setenv("PTZ_SIM_END_STOP", model)
    out = campaign.run_case(name, seed=0, folder=tmp_path / "run")
    assert out["violations"] == []
    missing = {what for what in REQUIRED[name] if not out["says"].get(what)}
    assert not missing, out["reasons"]
    assert all(out["says"].values()) or out["reasons"]
