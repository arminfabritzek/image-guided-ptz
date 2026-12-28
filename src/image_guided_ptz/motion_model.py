"""Motion model: predicted angle = f(axis, direction, pulse duration).

Per axis and direction:  angle = speed * (window - dead_time)  for window > dead_time
where window = commanded duration + mean command overhead. ``dead_time`` is the
net of start delay minus coast and is fitted from data (it can be negative).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from image_guided_ptz import geometry as geo

AXIS_KEYS = ("pan+", "pan-", "tilt+", "tilt-")


@dataclass
class AxisFit:
    speed_dps: float
    dead_time_s: float = 0.0
    overhead_s: float = 0.0
    residual_deg: float = 0.0
    n: int = 0
    backlash_deg: float = 0.0
    min_effective_ms: int = 60

    def angle(self, duration_ms: float) -> float:
        window = duration_ms / 1000.0 + self.overhead_s
        return max(0.0, self.speed_dps * (window - self.dead_time_s))

    def duration_ms(self, angle_deg: float) -> float:
        if angle_deg <= 0:
            return 0.0
        return (angle_deg / self.speed_dps + self.dead_time_s - self.overhead_s) * 1000.0


@dataclass
class ZoomFit:
    """ln(zoom factor) = rate * (window - dead_time) from the wide stop, per direction."""

    rate_in: float = math.log(10.0) / 5.0
    rate_out: float = math.log(10.0) / 5.0
    dead_time_s: float = 0.0
    overhead_s: float = 0.0
    zoom_max: float = 10.0
    table: list[list[float]] = field(default_factory=list)  # [cumulative_ms, scale]

    def ln_change(self, direction: int, duration_ms: float) -> float:
        window = duration_ms / 1000.0 + self.overhead_s - self.dead_time_s
        rate = self.rate_in if direction > 0 else self.rate_out
        return max(0.0, window) * rate * (1 if direction > 0 else -1)

    def duration_ms(self, ln_delta: float) -> float:
        rate = self.rate_in if ln_delta > 0 else self.rate_out
        return (abs(ln_delta) / rate + self.dead_time_s - self.overhead_s) * 1000.0


def fit_axis(windows_s: Sequence[float], angles_deg: Sequence[float]) -> AxisFit:
    """Least-squares fit angle = v * (window - d0) on points with clear motion."""
    w = np.asarray(windows_s, dtype=float)
    a = np.asarray(angles_deg, dtype=float)
    keep = a > 0.05
    w, a = w[keep], a[keep]
    if w.size < 2:
        raise ValueError("need at least two pulses with visible motion")
    keep = np.ones(w.size, dtype=bool)
    v, d0 = 0.0, 0.0
    for _ in range(3):  # iterative outlier rejection (end-stop hits, odd pulses)
        ww, aa = w[keep], a[keep]
        if ww.size < 2:
            break
        if np.ptp(ww) < 1e-6:
            v, d0 = float(np.mean(aa / ww)), 0.0
        else:
            slope, intercept = np.polyfit(ww, aa, 1)
            v = float(slope)
            d0 = float(-intercept / slope) if slope != 0 else 0.0
        residual = a - v * (w - d0)
        mad = float(np.median(np.abs(residual[keep] - np.median(residual[keep])))) * 1.4826
        new_keep = np.abs(residual) <= np.maximum(3.0 * mad, 0.05 + 0.05 * np.abs(a))
        if new_keep.sum() < 2 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    residual = a[keep] - v * (w[keep] - d0)
    return AxisFit(
        speed_dps=v,
        dead_time_s=d0,
        residual_deg=float(np.std(residual, ddof=1)) if residual.size > 2 else 0.0,
        n=int(keep.sum()),
    )


@dataclass
class MotionModel:
    axes: dict[str, AxisFit]
    focal_wide_px: float
    width: int
    height: int
    tilt_offset_deg: float = 0.0  # absolute elevation of the start view
    zoom: ZoomFit = field(default_factory=ZoomFit)
    source: str = "prior"
    notes: dict[str, Any] = field(default_factory=dict)
    # Pulses that reverse the axis' previous direction lose the gear slack.
    # Separate fits per key; if missing, derived from ``axes`` and ``backlash_deg``.
    reversal: dict[str, AxisFit] = field(default_factory=dict)
    # Pan/tilt angular speed factor vs zoom, [[zoom, factor], ...] (factor 1 at the
    # wide stop). The SV3C slows down ~3x when zoomed in; the gear slack stays a
    # fixed angle, so reversals at zoom need longer pulses.
    speed_scale: list[list[float]] = field(default_factory=lambda: [[1.0, 1.0]])
    # optional per-axis override of ``speed_scale`` (e.g. tilt measured separately)
    speed_scale_axis: dict[str, list[list[float]]] = field(default_factory=dict)
    # optional per-axis fixed part of a same-direction pulse at zoom, [[zoom, deg], ...]:
    # angle = slope * window + intercept. A speed factor alone cannot describe the
    # zoomed SV3C (3.6x: pan 80 ms moved 1.5x, 800 ms 0.75x the scaled model).
    intercept_axis: dict[str, list[list[float]]] = field(default_factory=dict)

    def speed_factor(self, zoom: float = 1.0, axis: str | None = None) -> float:
        rows = self.speed_scale_axis.get(axis) if axis else None
        return _interp_ln(zoom, rows or self.speed_scale, default=1.0)

    # a zoomed place within this (ln) above the measured range still counts as covered
    ZOOM_COVER_TOL_LN = 0.05

    def zoom_table_status(self) -> dict[str, Any]:
        """The setup's verdict on the zoom tables (``notes["zoom_table"]``): complete, or
        valid only up to ``valid_up_to`` with the ``missing`` levels and the ``reason``.
        A model without that note (hand values, older setups) counts as complete."""
        zt = (self.notes or {}).get("zoom_table") or {}
        return {"complete": bool(zt.get("complete", True)), "valid_up_to": zt.get("valid_up_to"),
                "missing": list(zt.get("missing") or []), "reason": zt.get("reason")}

    def take_measured_zoom(self) -> None:
        """Set the usable zoom to what the zoom tables were measured for.

        The zoom range comes from one drive to the tele stop, picture against picture. If a
        pair does not match, that drive ends early and gives a lower bound only: a real
        camera kept 1.8x there, while its levels were then measured up to 3.7x. Those levels
        are zooms the camera was seen at, so they count; nothing beyond them does. The zoom
        rates stay: every zoom move is measured in the picture and corrected by it.

        An incomplete table (also one left out with ``--skip-zoom``) is the limit itself:
        without any level only the widest zoom is left, not a default of 10x."""
        st = self.zoom_table_status()
        measured = st["valid_up_to"]
        if not st["complete"]:
            self.zoom.zoom_max = max(1.0, float(measured or 1.0))
        elif measured is not None and float(measured) > self.zoom.zoom_max:
            self.zoom.zoom_max = float(measured)

    def zoom_blocked_reason(self, zoom: float) -> str | None:
        """None if pan/tilt at ``zoom`` are covered by measured zoom tables; else the
        reason why a place at that zoom must not be driven (the incomplete table is never
        used beyond what was measured). Wide views (<= 1.05x) are always covered."""
        if zoom <= 1.05:
            return None
        st = self.zoom_table_status()
        if st["complete"]:
            return None
        top = float(st["valid_up_to"] or 1.0)
        if top > 1.05 and math.log(zoom / top) <= self.ZOOM_COVER_TOL_LN:
            return None
        missing = ", ".join(f"{z:.1f}×" for z in st["missing"]) or "–"
        measured = f"measured only up to {top:.1f}×" if top > 1.05 else "no zoom level measured"
        return (f"Zoom table incomplete ({measured}; missing {missing}"
                + (f"; reason: {st['reason']}" if st["reason"] else "")
                + f"). Places at {zoom:.1f}× are blocked until the zoom measurement is repeated "
                "(image-guided-ptz setup --data-dir … --redo-zoom).")

    @classmethod
    def prior(cls, width: int = 800, height: int = 448, *, px_per_s: float = 80.0, hfov_deg: float = 58.0) -> MotionModel:
        f = geo.focal_from_hfov(hfov_deg, width)
        v = math.degrees(math.atan(px_per_s / f))
        return cls({k: AxisFit(v) for k in AXIS_KEYS}, f, width, height, source="prior")

    # ----------------------------------------------------------- prediction
    def fit_for(self, axis: str, direction: int, reversal: bool = False, zoom: float = 1.0) -> AxisFit:
        key = f"{axis}{'+' if direction > 0 else '-'}"
        same = self.axes[key]
        factor = self.speed_factor(zoom, axis)
        if abs(factor - 1.0) < 1e-6:
            if not reversal:
                return same
            if key in self.reversal:
                return self.reversal[key]
        derived = AxisFit(**asdict(same))
        derived.speed_dps = same.speed_dps * factor
        rows = self.intercept_axis.get(axis)
        if rows and zoom > 1.0 + 1e-6:
            # interpolate the intercept in ln(zoom) from the calibrated wide value
            wide_intercept = -same.speed_dps * same.dead_time_s
            intercept = _interp_ln(zoom, [[1.0, wide_intercept], *rows], default=wide_intercept)
            derived.dead_time_s = -intercept / max(derived.speed_dps, 1e-6)
        if reversal:
            backlash = self.backlash_deg(key)
            # add the slack to the (possibly zoom-intercept based) dead time - do not
            # replace it (real camera: replacing it dropped the intercept on every reversal)
            derived.dead_time_s = derived.dead_time_s + backlash / max(derived.speed_dps, 1e-6)
            if key in self.reversal:
                derived.min_effective_ms = self.reversal[key].min_effective_ms
        return derived

    def backlash_deg(self, key: str) -> float:
        same = self.axes[key]
        if key in self.reversal:
            return max(0.0, same.angle(500) - self.reversal[key].angle(500))
        return max(0.0, same.backlash_deg)

    def predict(self, axis: str, direction: int, duration_ms: float, reversal: bool = False, zoom: float = 1.0) -> float:
        """Signed angle in degrees."""
        return (1 if direction > 0 else -1) * self.fit_for(axis, direction, reversal, zoom).angle(duration_ms)

    def focal(self, zoom: float = 1.0) -> float:
        return self.focal_wide_px * zoom

    def px_per_deg(self, zoom: float = 1.0) -> float:
        return self.focal(zoom) * math.pi / 180.0

    def plan(self, axis: str, delta_deg: float, max_pulse_ms: int, reversal: bool = False, zoom: float = 1.0) -> list[int]:
        """Pulse durations (ms, each <= max_pulse_ms) for a signed angle change."""
        if abs(delta_deg) < 1e-9:
            return []
        fit = self.fit_for(axis, 1 if delta_deg > 0 else -1, reversal, zoom)
        total_motion_s = abs(delta_deg) / fit.speed_dps
        per_pulse_motion_cap = max_pulse_ms / 1000.0 + fit.overhead_s - fit.dead_time_s
        n = max(1, math.ceil(total_motion_s / max(per_pulse_motion_cap, 1e-3)))
        each = fit.duration_ms(abs(delta_deg) / n)
        if each < fit.min_effective_ms:
            return []
        return [int(round(min(max_pulse_ms, each)))] * n

    # ---------------------------------------------------------------- yaml
    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "focal_wide_px": self.focal_wide_px,
            "hfov_wide_deg": geo.hfov_deg(self.focal_wide_px, self.width),
            "width": self.width,
            "height": self.height,
            "tilt_offset_deg": self.tilt_offset_deg,
            "axes": {k: asdict(v) for k, v in self.axes.items()},
            "reversal": {k: asdict(v) for k, v in self.reversal.items()},
            "speed_scale": self.speed_scale,
            "speed_scale_axis": self.speed_scale_axis,
            "intercept_axis": self.intercept_axis,
            "zoom": asdict(self.zoom),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MotionModel:
        model = cls(
            axes={k: AxisFit(**v) for k, v in d["axes"].items()},
            focal_wide_px=float(d["focal_wide_px"]),
            width=int(d["width"]),
            height=int(d["height"]),
            tilt_offset_deg=float(d.get("tilt_offset_deg", 0.0)),
            zoom=ZoomFit(**d.get("zoom", {})),
            source=str(d.get("source", "calibration")),
            notes=dict(d.get("notes", {})),
            reversal={k: AxisFit(**v) for k, v in (d.get("reversal") or {}).items()},
            speed_scale=[list(map(float, r)) for r in (d.get("speed_scale") or [[1.0, 1.0]])],
            speed_scale_axis={k: [list(map(float, r)) for r in v] for k, v in (d.get("speed_scale_axis") or {}).items()},
            intercept_axis={k: [list(map(float, r)) for r in v] for k, v in (d.get("intercept_axis") or {}).items()},
        )
        model.take_measured_zoom()  # files of earlier setups hold the lower value
        return model

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(_plain(self.to_dict()), sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> MotionModel:
        return cls.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))


def _interp_ln(zoom: float, rows: list[list[float]], *, default: float) -> float:
    """Piecewise-linear in ln(zoom), flat outside the table."""
    table = sorted((float(z), float(v)) for z, v in rows)
    if not table:
        return default
    lz = math.log(max(zoom, 1e-6))
    xs = [math.log(z) for z, _ in table]
    ys = [v for _, v in table]
    if lz <= xs[0]:
        return ys[0]
    if lz >= xs[-1]:
        return ys[-1]
    return float(np.interp(lz, xs, ys))


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
