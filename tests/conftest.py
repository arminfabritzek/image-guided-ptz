from __future__ import annotations

import functools
import json
import os
import tempfile
from pathlib import Path

# before the package is imported: fixtures that outlive one test cannot use the
# per-test folders below and would write sessions into the checkout's data/ folder
_HOME = tempfile.TemporaryDirectory(prefix="igp-tests-")
os.environ["IMAGE_GUIDED_PTZ_HOME"] = _HOME.name

import pytest

from image_guided_ptz import testing
from image_guided_ptz.drivers.simulated import SimulatedDriver, SimWorld, small_test_params, stream

vision = testing.vision_fixture()
# what a test did to the camera: pulses (pan, tilt, zoom, ms) and Stop calls in their order,
# how every session ended, and the places that were saved
_DONE: dict[str, list] = {"pulses": [], "ends": [], "places": []}


def pytest_addoption(parser):
    group = parser.getgroup("image-guided-ptz")
    group.addoption("--vision", choices=("real", "standin"), default="real",
                    help="how tests outside tests/gate, and those in tests/gate/vision, look at pictures: "
                         "real matching, or the exact stand-in")
    group.addoption("--pulses", metavar="FILE",
                    help="append what every test did to the camera to FILE (parallel: FILE.gw0, ...); compare two such "
                         "files with tools/compare_pulses.py")


def pytest_configure(config):
    if config.getoption("--vision") == "standin":
        testing.install()  # before the test modules are imported: they take functions by name
    if config.getoption("--pulses"):
        _record_what_is_done()


def _record_what_is_done():
    from image_guided_ptz.places import PlaceStore
    from image_guided_ptz.session import Session

    def after(owner, name, note):
        real = getattr(owner, name)

        @functools.wraps(real)
        def recorded(self, *args, **kwargs):
            result = real(self, *args, **kwargs)
            note(self, result, *args)
            return result

        setattr(owner, name, recorded)

    def session_end(s, _result, exc_type, *_):
        home = s.home_result or {}
        _DONE["ends"].append([s.name, exc_type.__name__ if exc_type else "ok", home.get("ok"), home.get("status")])

    after(SimulatedDriver, "pulse", lambda d, r, *_: _DONE["pulses"].append((r.pan, r.tilt, r.zoom, r.duration_ms)))
    after(SimulatedDriver, "stop", lambda *_: _DONE["pulses"].append("stop"))
    after(Session, "__exit__", session_end)
    after(PlaceStore, "save", lambda _s, _r, places: _DONE["places"].append(
        [[p.slug, round(p.pan, 2), round(p.tilt, 2), round(p.zoom, 3)] for p in places]))


def _nothing_done():
    for done in _DONE.values():
        done.clear()


# With the stand-in, chance starts again before every shared fixture, after it and before the
# test: which test builds a shared map first, and how many run in parallel, changes nothing.
@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef, request):
    if fixturedef.scope == "function":
        return (yield)
    before = {k: v[:] for k, v in _DONE.items()}
    _nothing_done()
    testing.restart()
    try:
        return (yield)
    finally:
        testing.restart()
        # its pulses belong to no test: a parallel run builds it in another one
        if any(_DONE.values()):
            _write_pulses(request.config, f"{fixturedef.baseid}::{fixturedef.argname} (shared)", "built")
        for k, v in before.items():
            _DONE[k][:] = v


def _write_pulses(config, name, outcome):
    path = config.getoption("--pulses")
    if path:
        worker = os.environ.get("PYTEST_XDIST_WORKER")
        with open(f"{path}.{worker}" if worker else path, "a", encoding="utf-8") as out:
            out.write(json.dumps({"test": name, "outcome": outcome, **_DONE}) + "\n")


GATE = Path(__file__).parent / "gate"
VISION = GATE / "vision"  # small steps on real pictures: never with the stand-in


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # before any fixture, also a shared one; a fixture that switches would stay on for later tests
    wanted = VISION not in item.path.parents and (
        GATE in item.path.parents or item.config.getoption("--vision") == "standin")
    if wanted and not testing.is_installed():
        testing.install()
    elif not wanted and testing.is_installed():
        testing.uninstall()
    _nothing_done()
    testing.restart()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    # a hook of tests/gate/vision once took the seed away from every test: 200 runs, all with seed 0
    asked = os.environ.get("PTZ_TEST_SEED_ASKED")  # by tools/seeds.py
    if asked is not None and VISION not in item.path.parents:
        assert os.environ.get("PTZ_TEST_SEED") == asked, "this test does not run with the seed it was started with"
    testing.restart()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if call.when == "call":
        _write_pulses(item.config, item.nodeid, report.outcome)
    return report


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
        world._rng = stream("picture", params.seed)  # as in SimWorld.__init__
    yield
