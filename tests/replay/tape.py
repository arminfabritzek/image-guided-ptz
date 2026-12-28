"""Recorded looks instead of a camera.

A tape holds what the camera's pictures gave in one recorded simulator run: matches (scale,
rotation, offset, inliers) and found directions. ``TapeSession`` stands where the package's
``Session`` stands. The code under test decides and sends pulses; the next look comes from
the tape and not from a picture, so no processor has a say in it.

A look is kept with the number of pulses sent before it. A camera that stands still sees the
same again: the last look of a position repeats. Where the recorded camera never was, the
tape has no answer and says so (``NotRecorded``)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from image_guided_ptz.clock import VirtualClock
from image_guided_ptz.drivers.base import Capabilities, PulseRecord
from image_guided_ptz.frames.base import Frame
from image_guided_ptz.mapping import KeyframeMap, LocalizationResult
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.vision.align import AlignmentResult

TAPES = Path(__file__).parent / "tapes"
RTT_S = 0.03  # of the simulator that made the recordings


class NotRecorded(AssertionError):
    """The code went where the recorded camera never was."""


def load(name: str) -> Any:
    return json.loads((TAPES / f"{name}.json").read_text(encoding="utf-8"))


def match(look: dict[str, Any]) -> AlignmentResult:
    """The recorded result of one picture match."""
    n = look["inliers"]
    return AlignmentResult(
        success=look["success"], method="SIFT", model="homography" if look["success"] else "none",
        reference_keypoints=0, current_keypoints=0, good_matches=n, inliers=n, inlier_ratio=0.0, coverage=0.0,
        reprojection_rmse=None, quality=look["quality"], error_x=None, error_y=None, pixel_dx=look["dx"],
        pixel_dy=look["dy"], scale=look["scale"], rotation_deg=look["rotation"], reason=look.get("reason", ""))


def found(loc: dict[str, Any]) -> LocalizationResult:
    """The recorded result of one search on the map."""
    return LocalizationResult(loc["success"], pan=loc["pan"], tilt=loc["tilt"], zoom=loc["zoom"], inliers=loc["inliers"])


def model(name: str = "demo") -> MotionModel:
    return MotionModel.from_dict(load("models")[name])


def bare_map(root: Path, data: dict[str, Any]) -> KeyframeMap:
    """A map of poses and matches, without pictures. A sixth value of a pair: was it used for the map?"""
    root.mkdir(parents=True, exist_ok=True)
    views = [{"id": i, "pan": v[0], "tilt": v[1], "zoom": 1.0, "captured_utc": "", "image": "", "features": "",
              "brightness": 128.0, "dr_pan": v[2], "dr_tilt": v[3]} for i, v in enumerate(data["views"])]
    edges = [{"i": e[0], "j": e[1], "success": e[5] if len(e) > 5 else True, "inliers": e[2], "quality": e[3],
              "H": np.reshape(e[4], (3, 3)).tolist()} for e in data["pairs"]]
    (root / "map.json").write_text(json.dumps({
        "focal_wide_px": data["focal"], "width": data["width"], "height": data["height"], "keyframes": views,
        "edges": edges}), encoding="utf-8")
    return KeyframeMap.load(root)


class _Tape:
    def __init__(self, looks: list[dict[str, Any]], key: Callable[[], Any]) -> None:
        self._looks: dict[Any, list[dict[str, Any]]] = {}
        for look in looks:
            after = look["after"]
            self._looks.setdefault(tuple(after) if isinstance(after, list) else after, []).append(look)
        self._key = key

    def next(self) -> dict[str, Any]:
        key = self._key()
        left = self._looks.get(key)
        if not left:
            raise NotRecorded(f"no look on the tape after {key} pulses")
        return left.pop(0) if len(left) > 1 else left[0]


class TapeSession:
    """The part of ``Session`` that the deciding functions use.

    ``by_axis``: a look belongs to the n-th pulse of its axis instead of the n-th pulse at
    all, for code that may drive one axis more or less often than the recorded run."""

    def __init__(self, looks: list[dict[str, Any]], *, size: tuple[int, int] = (400, 224), by_axis: bool = False,
                 stop_after: int | None = None) -> None:
        self.clock = VirtualClock()
        self.driver = self
        self.capabilities = Capabilities(variable_speed=False, position_feedback=False, absolute_move=False, zoom=True,
                                         max_pulse_ms=2000)
        self.aligner = self
        self.pulses: list[PulseRecord] = []
        self.sent: list[tuple[str, int, int, str]] = []  # axis, direction, ms, note
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.zoom_estimate: float | None = None
        self.start_zoom_estimate: float | None = None
        self.pose_estimate: tuple[float, float] | None = None
        self.progress: Any = None
        self.home_result: dict[str, Any] | None = None
        self.settle_strict = self.guard_external = True
        self.settle_s = 1.5
        self._size = size
        self._stop_after = stop_after
        self._tape = _Tape(looks, self._axis_count if by_axis else lambda: len(self.pulses))
        self.start_frame = self.wide_start_frame = self._frame()

    def __enter__(self) -> TapeSession:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def _axis_count(self) -> tuple[str, int]:
        if not self.sent:
            return ("", 0)
        axis = self.sent[-1][0]
        return axis, sum(1 for s in self.sent if s[0] == axis)

    def _frame(self, *_: Any, **__: Any) -> Frame:
        t = self.clock.now()
        w, h = self._size
        return Frame(np.full((h, w, 3), 128, np.uint8), t, t, len(self.pulses), "tape")

    read = settled_frame = settled_or_new = rested_frame = _frame

    def settle(self, seconds: float | None = None) -> None:
        self.clock.sleep(1.5 if seconds is None else seconds)

    def log(self, event: str, **data: Any) -> None:
        self.events.append((event, data))

    def pulse(self, pan: float = 0.0, tilt: float = 0.0, zoom: float = 0.0, duration_ms: int = 200,
              speed: float | None = None, *, note: str = "", **_: Any) -> PulseRecord:
        if self._stop_after is not None and len(self.pulses) >= self._stop_after:
            from image_guided_ptz.session import Preempted

            raise Preempted("another job takes the camera over")
        axis, value = next((a, v) for a, v in (("pan", pan), ("tilt", tilt), ("zoom", zoom)) if v)
        t0 = self.clock.now()
        self.clock.sleep(duration_ms / 1000.0 + 2 * RTT_S)
        t1 = self.clock.now()
        rec = PulseRecord(pan, tilt, zoom, duration_ms, speed, t0, t0 + RTT_S, t1 - RTT_S, t1)
        self.pulses.append(rec)
        self.sent.append((axis, 1 if value > 0 else -1, duration_ms, note))
        return rec

    def align(self, *_: Any, **__: Any) -> AlignmentResult:
        return match(self._tape.next())

    def driven(self, note: str) -> list[tuple[str, int, int, str]]:
        """The pulses whose note starts with ``note``."""
        return [s for s in self.sent if s[3].startswith(note)]
