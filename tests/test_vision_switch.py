from __future__ import annotations

from image_guided_ptz import testing


def test_real_vision_is_back_after_the_gate_tests(request, small_world):
    """The gate tests run first and switch the stand-in on; a test out here must not get it by accident."""
    standin = request.config.getoption("--vision") == "standin"
    assert testing.is_installed() == standin
    assert (len(set(small_world[1].panorama[::50, ::50, 0].ravel().tolist())) == 1) == standin
