"""Tests in this folder never look at a drawn picture: the stand-in is always on
(switched by ``tests/conftest.py``)."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import pytest

from image_guided_ptz import testing
from image_guided_ptz.drivers.simulated import SimWorld, small_test_params
from image_guided_ptz.stages import places as places_mod


@pytest.fixture(scope="session")
def small_world():
    """Its own: the one of the other tests has drawn scenery."""
    assert testing.is_installed()
    params = small_test_params()
    return params, SimWorld(params)


@pytest.fixture(autouse=True)
def _always_noon(monkeypatch):
    """A patrol reads the time of day: here every test begins at noon, in UTC, whenever and
    wherever it runs. Each look at the clock is a second later (a run is named after it)."""
    looks = iter(range(10**6))

    class Noon(datetime):
        @classmethod
        def now(cls, tz=None):
            at = cls(2026, 6, 1, 12, 0, tzinfo=UTC) + timedelta(seconds=next(looks))
            return at.astimezone(tz) if tz else at.replace(tzinfo=None)

    monkeypatch.setattr(places_mod, "datetime", Noon)
    monkeypatch.setenv("TZ", "UTC")
    if hasattr(time, "tzset"):
        time.tzset()
    yield
    monkeypatch.undo()
    if hasattr(time, "tzset"):
        time.tzset()
