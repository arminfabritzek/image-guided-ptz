from __future__ import annotations

import os
import tempfile

# before the package is imported: fixtures that outlive one test cannot use the
# per-test folders below and would write sessions into the checkout's data/ folder
_HOME = tempfile.TemporaryDirectory(prefix="igp-tests-")
os.environ["IMAGE_GUIDED_PTZ_HOME"] = _HOME.name

import numpy as np
import pytest

from image_guided_ptz.drivers.simulated import SimWorld, small_test_params


@pytest.fixture(autouse=True)
def _isolate_data_dirs(tmp_path, monkeypatch):
    """Tests never write into the real data/ or reports/ folders."""
    import image_guided_ptz.session as session_mod
    import image_guided_ptz.stages.common as common_mod

    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(common_mod, "REPORTS_DIR", tmp_path / "reports")
    yield


@pytest.fixture(scope="session")
def small_world():
    params = small_test_params()
    return params, SimWorld(params)


@pytest.fixture(autouse=True)
def _fresh_small_world_noise(request):
    """Every test that uses the shared world starts from the same pixel-noise stream.

    The world is shared for speed, and every rendered frame draws noise from its
    generator. One test runs on the real clock, so the number of frames it renders
    (and the noise it draws) depends on machine load; without this reset every later
    test saw different noise from run to run. See docs/decisions.md."""
    if "small_world" in request.fixturenames:
        params, world = request.getfixturevalue("small_world")
        world._rng = np.random.default_rng(params.seed + 1)  # same seed as SimWorld.__init__
    yield
