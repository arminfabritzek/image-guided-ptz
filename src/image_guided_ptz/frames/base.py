"""Frame source protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class Frame:
    image: np.ndarray  # BGR
    t_request: float  # clock time read() was called
    t_received: float  # clock time the frame was available to us
    seq: int
    source: str

    @property
    def fetch_s(self) -> float:
        return self.t_received - self.t_request

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


@runtime_checkable
class FrameSource(Protocol):
    name: str

    def read(self) -> Frame:
        """Return a frame that was produced after this call started."""
        ...

    def close(self) -> None: ...
