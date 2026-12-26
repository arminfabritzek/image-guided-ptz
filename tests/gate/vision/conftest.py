"""Small steps with the real picture functions, on a few fixed pictures.

The stand-in is off here (switched by ``tests/conftest.py``): what it replaces is tested in
this folder. Every limit is at least three times as far away as what was measured, so that
another processor cannot reach it; the measured value stands beside it. The pictures are the
same for every ``PTZ_TEST_SEED``."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from image_guided_ptz import testing
from image_guided_ptz.drivers.simulated import SimWorld, small_test_params


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item):
    if Path(__file__).parent not in item.path.parents:  # pytest calls this for the tests of every folder
        return (yield)
    before = os.environ.pop("PTZ_TEST_SEED", None)
    try:
        return (yield)
    finally:
        if before is not None:
            os.environ["PTZ_TEST_SEED"] = before


@pytest.fixture(scope="session")
def small_world():
    """Its own, with drawn scenery: the one of the other gate tests has none."""
    assert not testing.is_installed()
    params = small_test_params()
    return params, SimWorld(params)
