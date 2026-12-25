"""How close a decision was to its limit.

A decision that hangs on a limit is written with :func:`under`, :func:`over` or :func:`count`
instead of a bare comparison. The answer is exactly that of the comparison; the open session
also hears about it. Its journal gets one line for every value closer than 10 % (counts: 2 or
less) and one summary at the end:

    {"event": "limit", "name": "drive.end_stop", "value": 0.4905, "limit": 0.5, "distance": 0.019, "passed": true}
    {"event": "limits", "names": {"drive.end_stop": {"n": 41, "near": 1, "least": 0.019}}}

``distance`` is the gap divided by the larger of the two; for counts it is the difference
itself. ``passed`` is the answer, which is not always the good one: an end stop is "under" its
limit. Not meant for the matcher or for single cells of a picture: too many calls.

A name stands for one decision and has rows below, at and above in ``tests/gate/test_limits.py``."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

NEAR = 0.10
NEAR_COUNT = 2


class Tally:
    """The decisions of one session. ``log`` is the session's."""

    def __init__(self, log: Callable[..., None]) -> None:
        self.log = log
        self.names: dict[str, dict[str, Any]] = {}
        self._before: Tally | None = None

    def open(self) -> None:
        self._before = _OPEN.get()
        _OPEN.set(self)

    def close(self) -> None:
        if _OPEN.get() is self:
            _OPEN.set(self._before)
        if self.names:
            self.log("limits", names=self.names)

    def hear(self, name: str, value: float, limit: float, passed: bool, counted: bool) -> None:
        value, limit = float(value), float(limit)
        gap = abs(value - limit)
        if not counted:
            gap = 0.0 if gap == 0.0 else gap / max(abs(value), abs(limit))
        row = self.names.setdefault(name, {"n": 0, "near": 0, "least": None})
        row["n"] += 1
        if not math.isfinite(gap):
            return
        if row["least"] is None or gap < row["least"]:
            row["least"] = round(gap, 6)
        if gap <= NEAR_COUNT if counted else gap < NEAR:
            row["near"] += 1
            self.log("limit", name=name, value=value, limit=limit, distance=round(gap, 6), passed=passed,
                     **({"count": True} if counted else {}))


# a patrol or a follow job has its session in a thread of its own: one value per thread
_OPEN: ContextVar[Tally | None] = ContextVar("open_tally", default=None)


def _told(name: str, value: float, limit: float, passed: Any, counted: bool = False) -> bool:
    tally = _OPEN.get()
    if tally is not None:
        tally.hear(name, value, limit, bool(passed), counted)
    return bool(passed)


def under(name: str, value: float, limit: float, *, strict: bool = False) -> bool:
    """``value <= limit``, with ``strict`` ``value < limit``."""
    return _told(name, value, limit, value < limit if strict else value <= limit)


def over(name: str, value: float, limit: float, *, strict: bool = False) -> bool:
    """``value >= limit``, with ``strict`` ``value > limit``."""
    return _told(name, value, limit, value > limit if strict else value >= limit)


def count(name: str, value: float, least: float) -> bool:
    """``value >= least`` for things that are counted."""
    return _told(name, value, least, value >= least, counted=True)
