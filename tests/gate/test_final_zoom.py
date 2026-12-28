"""The last look at a new place: which matches count as a measurement of its zoom."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from image_guided_ptz.stages.places import final_zoom

REACHED = 4.0
IN, OUT = REACHED * math.exp(0.099), REACHED * math.exp(0.101)  # the limit is ln 0.10


def _session(looks):
    """Frames 0, 1, 2, ...; look n gives scale ``looks[n]`` (None: no match, a tuple: with its rotation)."""
    frames = iter(range(1, 100))

    def align(_wide, n):
        look = looks[n - 1]
        scale, turned = look if isinstance(look, tuple) else (look, 0.0)
        return SimpleNamespace(success=scale is not None, scale=scale, rotation_deg=turned)

    return SimpleNamespace(settle_s=1.0, settled_frame=lambda _wait: SimpleNamespace(image=next(frames)),
                           aligner=SimpleNamespace(align=align))


@pytest.mark.parametrize("looks, measured, disagrees, saved_frame", [
    ([4.1], 4.1, None, 1),
    ([IN], IN, None, 1),
    ([1.8, 4.1], 4.1, None, 2),  # the picture that is saved is the measured one
    ([OUT, 4.1], 4.1, None, 2),
    ([None, 1.8, 4.1], 4.1, None, 3),
    ([1.8, 2.5, 4.1], 4.1, None, 3),  # two wrong ones that do not agree
    ([None, None, None], None, None, 1),
    ([1.8, None, None], None, None, 1),
    ([1.8, None, 2.5], None, None, 1),
    ([1.8, 1.8 * math.exp(0.099)], None, 1.8 * math.exp(0.099), 2),
    ([1.8, 1.8 * math.exp(0.101), None], None, None, 1),
    ([OUT, None, OUT], None, OUT, 3),  # the reached zoom itself is wrong
    ([(4.1, 11.0), (4.1, 9.0)], 4.1, None, 2),  # rotated: no zoom at all
])
def test_which_look_counts(looks, measured, disagrees, saved_frame):
    frame, check = final_zoom(_session(looks), None, REACHED)
    assert (check["measured"], check["disagrees"], frame.image) == (measured, disagrees, saved_frame)
    assert len(check["looks"]) == len(looks)  # and not one look more


@pytest.mark.parametrize("scale, measured", [(0.991, 1.0), (0.989, None), (1.0, 1.0)])
def test_the_wide_stop_with_noise_is_one_and_anything_below_is_no_measurement(scale, measured):
    _frame, check = final_zoom(_session([scale, None, None]), None, 1.0)
    assert check["measured"] == measured
