"""Tests in this folder never look at a drawn picture: the stand-in is always on
(switched by ``tests/conftest.py``)."""

from __future__ import annotations

import functools
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import pytest

import image_guided_ptz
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


# what the package did to pixels although the stand-in is on, and no reason is listed for it
_LOOKED: list[str] = []


def _watched(name, real):
    root = Path(image_guided_ptz.__file__).parent.as_posix() + "/"

    @functools.wraps(real)
    def call(*args, **kwargs):
        code = sys._getframe(1).f_code
        path = Path(code.co_filename).as_posix()
        if path.startswith(root) and testing.is_installed():
            from test_picture_functions_have_a_stand_in import LOOKS

            where = f"{path.removeprefix(root)}:{code.co_qualname}"
            if not where.startswith("testing.py:") and where not in LOOKS:
                _LOOKED.append(f"{where} calls cv2.{name}")
        return real(*args, **kwargs)

    return call


def _watch_opencv():
    from test_picture_functions_have_a_stand_in import NO_LOOK

    for name in dir(cv2):
        real = getattr(cv2, name)
        if name not in NO_LOOK and callable(real) and not isinstance(real, type) and not name.startswith("_"):
            setattr(cv2, name, _watched(name, real))


@pytest.fixture(scope="session", autouse=True)
def _opencv_is_watched():
    before = dict(vars(cv2))
    _watch_opencv()
    yield
    for name, real in before.items():
        if getattr(cv2, name) is not real:
            setattr(cv2, name, real)


@pytest.fixture(autouse=True)
def looked_at_pixels(_opencv_is_watched):
    """Fails the test when a picture function without a stand-in was called: on a coded picture its
    answer means nothing. Not raised at once: the package catches errors in some places."""
    _LOOKED.clear()
    yield _LOOKED
    assert not _LOOKED, "without a stand-in (testing.install): " + ", ".join(sorted(set(_LOOKED)))
