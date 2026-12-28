"""A function of the package that looks at pixels has a stand-in, or a reason why it needs none.

On a coded picture such a function gives a number that means nothing, and a limit then decides
at random: ``learning.blur`` said 0.11 for every picture. The first test finds new ones in the
source, before anything calls them. The second kind of guard is always on (``conftest.py``): a
gate test fails when one of these OpenCV functions is called from a place not listed here.
A function that measures with numpy alone is not found; give it a stand-in all the same."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import cv2
import numpy as np
import pytest

import image_guided_ptz
from image_guided_ptz import testing

# reading, writing, drawing and calculating with points: nothing is measured in a picture
NO_LOOK = {"VideoCapture", "circle", "drawMarker", "drawMatches", "imdecode", "imencode", "imread", "imwrite", "line",
           "perspectiveTransform", "putText", "rectangle", "remap", "resize"}
STAND_IN = "stand-in"
ONLY_FROM = "called only by a function that has a stand-in"
LOOKS = {
    "focus.py:sharpness": STAND_IN,
    "learning.py:blur": STAND_IN,
    "settle.py:sharpness": STAND_IN,
    "settle.py:_phase_shift": STAND_IN,
    "guard.py:dense_compare": STAND_IN,
    "stages/setup.py:centre_features": STAND_IN,
    "drivers/simulated.py:make_panorama": STAND_IN,
    "drivers/simulated.py:SimWorld.render": STAND_IN,
    "drivers/simulated.py:SimWorld.smear": STAND_IN,
    "vision/align.py:ratio_matches": STAND_IN,
    "vision/align.py:FeatureAligner._fit": STAND_IN,
    "drivers/simulated.py:SimWorld._defocus.<locals>.blurred": ONLY_FROM,
    "guard.py:_thumb": ONLY_FROM,
    "settle.py:_laplacian": ONLY_FROM,
    "vision/align.py:FeatureAligner._prepare": ONLY_FROM,
    "vision/align.py:_keypoints": ONLY_FROM,
    # called on coded pictures
    "drivers/simulated.py:snow_panorama": "paints into the scenery, which the stand-in reads (_as_changed)",
    "focus.py:peaking": "colours edges for a person to see; decides nothing",
    "learning.py:MapLearning._unfit": "the mean brightness, which a coded picture has",
    "learning.py:MapLearning._new": "the mean brightness, for the list of learned views",
    "learning.py:MapLearning._clean": "smooths what it paints over; the stand-in takes painted cells as covered",
    "settle.py:_grey": "grey only; the cells stay readable, and what follows has stand-ins",
    "vision/align.py:FeatureAligner.__init__": "creates the detector, looks at nothing",
    "vision/align.py:FeatureAligner._coverage": "the box around points, not pixels",
    "vision/align.py:brightness_stats": "the mean decides (too dark); the detail is only written down",
    "vision/align.py:write_debug": "a picture for a person; decides nothing",
}


def _calls() -> dict[str, set[str]]:
    """Every function of the package that calls OpenCV for more than files and drawing."""
    root, found = Path(image_guided_ptz.__file__).parent, {}

    def walk(node, where, name):
        for child in ast.iter_child_nodes(node):
            inner = name
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                within = f"{name}.<locals>." if isinstance(node, ast.FunctionDef) else f"{name}." if name else ""
                inner = within + child.name
            if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and ast.unparse(child.func.value) == "cv2"
                    and child.func.attr not in NO_LOOK):
                found.setdefault(f"{where}:{name}", set()).add(child.func.attr)
            walk(child, where, inner)

    for path in sorted(root.rglob("*.py")):
        if path.name != "testing.py":
            walk(ast.parse(path.read_text(encoding="utf-8")), path.relative_to(root).as_posix(), "")
    return found


def test_every_function_that_looks_at_pixels_is_listed():
    found = _calls()
    assert not set(found) - set(LOOKS), "new: give it a stand-in in testing.install(), or say here why it needs none"
    assert not set(LOOKS) - set(found), "listed, but no longer in the package"


@pytest.mark.parametrize("where", [k for k, v in LOOKS.items() if v == STAND_IN])
def test_the_stand_in_is_in_its_place(where):
    path, name = where.split(":")
    owner = importlib.import_module("image_guided_ptz." + path.removesuffix(".py").replace("/", "."))
    for part in name.split("."):
        owner = getattr(owner, part)
    assert owner.__module__ == testing.__name__


def test_a_call_from_anywhere_else_fails_the_test(monkeypatch, looked_at_pixels):
    """The guard of ``conftest.py``: a new function, without a stand-in, is called."""
    new = "import cv2\ndef contrast(img):\n    return float(cv2.Laplacian(img, cv2.CV_32F).var())\n"
    names = {}
    exec(compile(new, str(Path(image_guided_ptz.__file__).parent / "new.py"), "exec"), names)
    names["contrast"](np.zeros((8, 8), np.uint8))
    assert looked_at_pixels == ["new.py:contrast calls cv2.Laplacian"]
    looked_at_pixels.clear()  # expected here
    cv2.Laplacian(np.zeros((8, 8), np.uint8), cv2.CV_32F)  # a test itself may look
    assert looked_at_pixels == []
