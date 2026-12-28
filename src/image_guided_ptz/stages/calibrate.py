"""Stage 2 - automatic calibration (no human).

Order (camera starts at an unknown zoom):
 1. frame fetch statistics
 2. zoom out to the wide stop (scale chain gives the start zoom)
 3. timing: onset delay, stop-to-still, pixel speed (frames grabbed during pulses)
 4. image shift per pulse duration, pan/tilt, both directions, repeated,
    in +d,+d,-d,-d blocks (clean vs reversal pulses -> speed and backlash)
 5. large moves for focal length and the pan axis (absolute tilt)
 6. zoom scale vs zoom-pulse duration from the wide stop (+ pan speed at zoom)
 7. fit the motion model, write calibration.yaml
The session returns to the start view (zoom first) at the end.
"""

from __future__ import annotations

import math
import statistics
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz import limits
from image_guided_ptz.config import DATA_DIR
from image_guided_ptz.control import ZOOM_FIRST_PULSE_MS, _next_zoom_pulse_ms, return_home
from image_guided_ptz.frames.base import Frame
from image_guided_ptz.motion_model import AXIS_KEYS, AxisFit, MotionModel, ZoomFit, fit_axis
from image_guided_ptz.session import Session
from image_guided_ptz.stages.common import Rig, report_dir, save_image, utc_now, write_json
from image_guided_ptz.stages.setup_drive import LookSession, look_wait_s, picture_delay_s
from image_guided_ptz.vision.align import FeatureAligner, brightness_stats

CALIBRATION_FILE = DATA_DIR / "calibration.yaml"
ZOOM_STEP_MAX_LN = math.log(4.0)  # one 1.5 s zoom pulse: SV3C ~1.6x, simulator ~2x


@dataclass
class PulseMeasurement:
    axis: str
    direction: int
    duration_ms: int
    window_s: float
    overhead_s: float
    kind: str  # clean | reversal | first | big
    success: bool
    quality: float
    dx: float | None
    dy: float | None
    scale: float | None
    rotation_deg: float | None
    H: list[list[float]] | None
    end_stop: bool = False
    pan_deg: float | None = None
    tilt_deg: float | None = None
    zoom: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)


class Calibrator:
    def __init__(self, session: Session, out: Path, *, quick: bool = False) -> None:
        self.s = session
        self.out = out
        self.quick = quick
        self.aligner = session.aligner
        self.last_dir: dict[str, int] = {}
        self.measurements: list[PulseMeasurement] = []
        self.expected_px_per_s = 80.0  # prior until timing is measured
        self.timing_speed: dict[str, float] = {}
        self.clean_px: dict[str, list[tuple[float, float]]] = {}
        self.blocked_from: dict[str, int] = {}  # key -> shortest duration that hit an end stop
        self.end_stops: dict[str, bool] = {}
        self.frame: Frame | None = None

    # ----------------------------------------------------------- primitives
    def current(self) -> Frame:
        if self.frame is None:
            self.frame = self.s.settled_frame()
        return self.frame

    def expected_px(self, axis: str, direction: int, window_s: float) -> float | None:
        """Expected same-direction displacement from the clean pulses seen so far."""
        key = f"{axis}{'+' if direction > 0 else '-'}"
        pts = self.clean_px.get(key, [])
        if len(pts) >= 3 and len({round(w, 2) for w, _ in pts}) >= 2:
            try:
                fit = fit_axis([w for w, _ in pts], [a for _, a in pts])
                return fit.speed_dps * (window_s - fit.dead_time_s)
            except ValueError:
                pass
        speed = self.timing_speed.get(axis)
        return None if speed is None else speed * max(0.0, window_s - 0.05)

    def pulse_and_measure(
        self, axis: str, direction: int, duration_ms: int, kind: str | None = None, *, check_stop: bool = True,
        back_off: bool = True,
    ) -> PulseMeasurement:
        before = self.current()
        prev = self.last_dir.get(axis)
        if kind is None:
            kind = "first" if prev is None else ("clean" if prev == direction else "reversal")
        rec = self.s.pulse(duration_ms=duration_ms, note=f"cal:{axis}{direction:+d}:{kind}", **{axis: direction})
        self.last_dir[axis] = direction
        after = self.s.settled_frame()
        self.frame = after
        r = self.aligner.align(before.image, after.image)
        m = PulseMeasurement(
            axis, direction, duration_ms, rec.effective_window_s, rec.overhead_s, kind, r.success, r.quality,
            r.pixel_dx, r.pixel_dy, r.scale, r.rotation_deg, r.homography,
        )
        key = f"{axis}{'+' if direction > 0 else '-'}"
        if axis in ("pan", "tilt") and r.success and kind in ("clean", "big"):
            observed = (-(r.pixel_dx or 0.0) if axis == "pan" else (r.pixel_dy or 0.0)) * direction
            expected = self.expected_px(axis, direction, rec.effective_window_s) if check_stop else None
            m.extra["expected_px"] = expected
            limit = 0.75 if kind == "big" else 0.5  # long pulses vary less: catch partial stop hits
            if expected is not None and limits.over("calibration.end_stop_expected", expected, 20) and limits.under(
                    "calibration.end_stop", observed, limit * expected, strict=True):
                # only same-direction pulses can reveal a stop (reversals lose the slack)
                m.end_stop = True
                self.end_stops[key] = True
                self.blocked_from[key] = min(self.blocked_from.get(key, 10**9), duration_ms)
                self.s.log("end_stop_suspected", axis=axis, direction=direction, duration_ms=duration_ms,
                           observed_px=observed, expected_px=expected)
                self.measurements.append(m)
                if back_off:
                    back = self.pulse_and_measure(axis, -direction, duration_ms, kind="backoff", check_stop=False)
                    back.extra["backoff_after_stop"] = True
                return m
            if observed > 0:
                self.clean_px.setdefault(key, []).append((rec.effective_window_s, observed))
        self.measurements.append(m)
        return m

    def blocked(self, axis: str, direction: int, duration_ms: int = 0) -> bool:
        limit = self.blocked_from.get(f"{axis}{'+' if direction > 0 else '-'}")
        return limit is not None and duration_ms >= limit

    # ----------------------------------------------------------- zoom stop
    def zoom_to_stop(self, direction: int, chunk_ms: int, max_pulses: int = 25) -> dict[str, Any]:
        """Zoom until the scale stops changing; returns the chain of scales. Pulses are
        sized like ``control.zoom_to_stop`` (about 1.4x per step, ``chunk_ms`` at most):
        a 1.5 s step is ~2x, and the next 2x pair at the tele end can fail to match, which
        ends the measured zoom range early (simulator: 2.33x instead of over 3x).

        Zoomed in, the scale between two frames of the *same* view scatters by 1-4 %
        (few, coarse features), so 0.4 % alone may never be reached at the tele stop: the
        loop then ran through all its pulses. There a step also counts as stalled when it
        moved less than ``TELE_STALL_SHARE`` of what the steps before predict for its pulse."""
        chain: list[dict[str, Any]] = []
        stalled = 0
        pulse_ms = min(chunk_ms, ZOOM_FIRST_PULSE_MS)
        for _ in range(max_pulses):
            before = self.current()
            rec = self.s.pulse(zoom=direction, duration_ms=pulse_ms, note="cal:zoom-stop")
            after = self.s.settled_frame()
            self.frame = after
            r = self.aligner.align(before.image, after.image)
            scale = r.scale if r.success else None
            implausible = None
            if scale is not None and not (-0.05 <= direction * math.log(max(scale, 1e-9)) <= ZOOM_STEP_MAX_LN):
                # a zoom pulse cannot zoom the other way or by orders of magnitude: a spurious
                # match on a featureless zoomed view (sim: scale 0.002 at 10x) is no measurement
                implausible, scale = scale, None
            chain.append({"window_s": rec.effective_window_s, "scale": scale, "dx": r.pixel_dx, "dy": r.pixel_dy,
                          "quality": r.quality, "pulse_ms": pulse_ms,
                          **({"implausible_scale": implausible} if implausible else {})})
            pulse_ms = _next_zoom_pulse_ms(scale, rec.effective_window_s or pulse_ms / 1000.0, chunk_ms, pulse_ms)
            if scale is not None and abs(math.log(scale)) < (_tele_stall_ln(chain) if direction > 0 else ZOOM_STALL_LN):
                chain[-1]["stalled"] = True
                stalled += 1
                if stalled >= 2:
                    break
            else:
                stalled = 0
        total_ln = sum(math.log(c["scale"]) for c in chain if c["scale"])
        return {"direction": direction, "pulses": len(chain), "chain": chain, "total_ln_scale": total_ln, "reached_stop": stalled >= 2}

    # -------------------------------------------------------------- timing
    def timing_test(self, axis: str, direction: int, duration_ms: int) -> dict[str, Any]:
        from image_guided_ptz.clock import VirtualClock

        if isinstance(self.s.clock, VirtualClock):
            return {"ok": False, "skipped": "virtual clock (needs real time)", "axis": axis, "direction": direction}
        frames: list[Frame] = []
        stop = threading.Event()
        errors: list[str] = []

        def reader() -> None:
            while not stop.is_set():
                try:
                    frames.append(self.s.frames.read())
                except Exception as exc:  # noqa: BLE001
                    errors.append(type(exc).__name__)

        self.current()
        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        self.s.clock.sleep(0.6)
        rec = self.s.pulse(duration_ms=duration_ms, note=f"cal:timing:{axis}{direction:+d}", **{axis: direction})
        self.last_dir[axis] = direction
        self.s.clock.sleep(2.0)
        stop.set()
        thread.join(timeout=5)
        self.frame = None
        if len(frames) < 5:
            return {"ok": False, "frames": len(frames), "errors": errors}
        ref = frames[0]
        t_move = (rec.t_move_sent + rec.t_move_ack) / 2
        t_stop = (rec.t_stop_sent + rec.t_stop_ack) / 2
        series = []
        ref_f = self.aligner.extract(ref.image)
        for f in frames:
            r = self.aligner.align_features(ref_f, self.aligner.extract(f.image))
            if not r.success:
                continue
            shift = -(r.pixel_dx or 0.0) if axis == "pan" else (r.pixel_dy or 0.0)
            t_obs = (f.t_request + f.t_received) / 2
            series.append((t_obs - t_move, shift * direction, f.fetch_s))
        if len(series) < 5:
            return {"ok": False, "frames": len(frames), "matched": len(series)}
        ts = np.array([p[0] for p in series])
        ss = np.array([p[1] for p in series])
        final = float(np.median(ss[-4:]))
        onset_idx = next((i for i, v in enumerate(ss) if v > 1.5), None)
        still_idx = next((i for i in range(len(ss)) if np.all(np.abs(ss[i:] - final) < 1.0)), None)
        moving = (ss > 0.2 * final) & (ss < 0.8 * final)
        speed = float(np.polyfit(ts[moving], ss[moving], 1)[0]) if moving.sum() >= 3 else None
        window = t_stop - t_move
        return {
            "ok": onset_idx is not None and still_idx is not None,
            "axis": axis,
            "direction": direction,
            "duration_ms": duration_ms,
            "window_s": window,
            "frames": len(frames),
            "matched": len(series),
            "frame_interval_s": float(np.median(np.diff(ts))) if len(ts) > 2 else None,
            "fetch_s_median": float(np.median([p[2] for p in series])),
            "onset_after_move_s": float(ts[onset_idx]) if onset_idx is not None else None,
            "still_after_stop_s": float(ts[still_idx] - window) if still_idx is not None else None,
            "final_shift_px": final,
            "speed_px_s": speed,
            "series": [[round(a, 4), round(b, 2)] for a, b, _ in series],
        }


# ------------------------------------------------------------------ fitting
def estimate_focal_and_tilt(measurements: list[PulseMeasurement], width: int, height: int, prior_focal: float) -> dict[str, Any]:
    hs = []
    for m in measurements:
        if m.success and m.H is not None and m.axis in ("pan", "tilt"):
            shift = math.hypot(m.dx or 0, m.dy or 0)
            if limits.over("calibration.focal_shift", shift, 0.12 * width, strict=True):  # big rotations only: small ones carry no focal information
                hs.append(np.asarray(m.H))
    out: dict[str, Any] = {"n_homographies": len(hs)}
    if len(hs) >= 2:
        f, diag = geo.estimate_focal(hs, width, height)
        out.update({"focal_px": f, "diag": {k: v for k, v in diag.items() if k != "per_homography_error"}})
        # leave-one-out spread as an uncertainty estimate
        if len(hs) >= 3:
            loo = [geo.estimate_focal(hs[:i] + hs[i + 1 :], width, height)[0] for i in range(len(hs))]
            out["focal_loo_std_px"] = float(np.std(loo))
            out["focal_loo"] = loo
        cv_f = []
        for h in hs:
            try:
                f0, f1, ok0, ok1 = cv2.detail.focalsFromHomography(h / h[2, 2])
                if ok0 and ok1:
                    cv_f.append(math.sqrt(f0 * f1))
            except Exception:  # noqa: BLE001
                pass
        out["opencv_focals_from_homography"] = cv_f
    else:
        out["focal_px"] = prior_focal
        out["fallback"] = "prior"
    f = out["focal_px"]
    k = geo.intrinsics(f, width, height)
    tilts = []
    for m in measurements:
        if m.axis == "pan" and m.success and m.H is not None and abs(m.dx or 0) > 0.05 * width:
            r = geo.rotation_from_homography(np.asarray(m.H), k, k)
            if r is None:
                continue
            axis, angle = geo.rotation_axis_angle(r)
            if angle > 1.0:
                tilts.append(geo.tilt_from_pan_axis(axis))
    if tilts:
        out["tilt_offset_deg"] = float(np.median([t for t, _ in tilts]))
        out["tilt_offset_spread_deg"] = float(np.std([t for t, _ in tilts]))
        out["roll_deg"] = float(np.median([r for _, r in tilts]))
        out["n_pan_axes"] = len(tilts)
    else:
        out["tilt_offset_deg"] = 0.0
    return out


def assign_angles(measurements: list[PulseMeasurement], focal: float, tilt0: float, width: int, height: int) -> None:
    """Convert each pan/tilt homography to motor angles (chained tilt)."""
    k = geo.intrinsics(focal, width, height)
    tilt = tilt0
    for m in measurements:
        if m.axis not in ("pan", "tilt") or not m.success or m.H is None:
            continue
        res = geo.pose_from_homography((0.0, tilt), np.asarray(m.H), k, k)
        if res is None:
            continue
        (pan, new_tilt), _roll = res
        m.pan_deg = pan
        m.tilt_deg = new_tilt - tilt
        tilt = new_tilt


def fit_model(measurements: list[PulseMeasurement], focal: float, tilt0: float, width: int, height: int) -> tuple[MotionModel, dict[str, Any]]:
    axes: dict[str, AxisFit] = {}
    reversal: dict[str, AxisFit] = {}
    details: dict[str, Any] = {}
    for key in AXIS_KEYS:
        axis, sign = key[:-1], (1 if key[-1] == "+" else -1)
        clean = [m for m in measurements if m.axis == axis and m.direction == sign and m.kind in ("clean", "big") and not m.end_stop]
        values = [(m.window_s, sign * (m.pan_deg if axis == "pan" else m.tilt_deg)) for m in clean if (m.pan_deg if axis == "pan" else m.tilt_deg) is not None]
        if len(values) < 2:
            details[key] = {"error": "not enough clean pulses", "n": len(values)}
            continue
        fit = fit_axis([v[0] for v in values], [v[1] for v in values])
        fit.overhead_s = float(np.mean([m.overhead_s for m in clean]))
        # backlash: clean minus reversal at equal duration
        losses = []
        for m in measurements:
            if m.axis == axis and m.direction == sign and m.kind == "reversal" and not m.end_stop:
                a = m.pan_deg if axis == "pan" else m.tilt_deg
                if a is None:
                    continue
                pred = fit.speed_dps * (m.window_s - fit.dead_time_s)
                losses.append(pred - sign * a)
        rev_pts = [
            (m.window_s, sign * (m.pan_deg if axis == "pan" else m.tilt_deg))
            for m in measurements
            if m.axis == axis and m.direction == sign and m.kind == "reversal" and not m.end_stop
            and (m.pan_deg if axis == "pan" else m.tilt_deg) is not None
        ]
        rfit = None
        if len(rev_pts) >= 3:
            try:
                rfit = fit_axis([w for w, _ in rev_pts], [a for _, a in rev_pts])
                rfit.overhead_s = float(np.mean([m.overhead_s for m in clean]))
            except ValueError:
                rfit = None
        if rfit is not None:
            fit.backlash_deg = fit.angle(500) - rfit.angle(500)
        else:
            fit.backlash_deg = float(np.median(losses)) if losses else 0.0
        # smallest duration that still moved visibly (> 1 px)
        px_per_deg = focal * math.pi / 180
        moved = sorted(m.duration_ms for m in clean if abs((m.pan_deg if axis == "pan" else m.tilt_deg) or 0) * px_per_deg > 1.0)
        fit.min_effective_ms = int(moved[0]) if moved else 60
        axes[key] = fit
        if rfit is not None:
            rmoved = sorted(int(round((w - fit.overhead_s) * 1000)) for w, a in rev_pts if abs(a) * px_per_deg > 1.0)
            rfit.min_effective_ms = max(60, min(rmoved)) if rmoved else 60
            reversal[key] = rfit
        # repeatability per duration
        rep: dict[str, Any] = {}
        for d in sorted({m.duration_ms for m in clean}):
            vals = [sign * (m.pan_deg if axis == "pan" else m.tilt_deg) for m in clean if m.duration_ms == d and (m.pan_deg if axis == "pan" else m.tilt_deg) is not None]
            if vals:
                rep[str(d)] = {"n": len(vals), "mean_deg": float(np.mean(vals)), "std_deg": float(np.std(vals, ddof=1)) if len(vals) > 1 else None, "mean_px": float(np.mean(vals) * px_per_deg)}
        details[key] = {"fit": asdict(fit), "reversal_fit": asdict(rfit) if rfit else None, "reversal_points": rev_pts,
                        "backlash_samples_deg": losses, "repeatability": rep, "points": values}
    # fill missing axes from the opposite direction (documented in details)
    for key in AXIS_KEYS:
        if key not in axes:
            other = key[:-1] + ("-" if key[-1] == "+" else "+")
            if other in axes:
                axes[key] = AxisFit(**asdict(axes[other]))
                details.setdefault(key, {})["copied_from"] = other
            else:
                axes[key] = AxisFit(speed_dps=math.degrees(math.atan(80.0 / focal)))
                details.setdefault(key, {})["copied_from"] = "prior"
    model = MotionModel(axes, focal, width, height, tilt_offset_deg=tilt0, source="calibration", reversal=reversal)
    return model, details


# a zoom step below this |ln scale| did not move
ZOOM_STALL_LN = 0.004
# at the tele stop: also below this share of the movement expected from the rate of the
# steps before. Scatter at the stop in the simulator: up to 5 % of a 1.5 s pulse; the
# slowest real step still moving towards the stop (SV3C) made 13 %
TELE_STALL_SHARE = 0.1
TELE_STALL_MAX_LN = 0.08  # never more than this, should a wrong match fake a high rate


def _tele_stall_ln(chain: list[dict[str, Any]]) -> float:
    """|ln scale| below which the last step of a zoom-in chain counts as stalled."""
    rates = [math.log(c["scale"]) / c["window_s"] for c in chain[:-1]
             if c.get("scale") and not c.get("stalled") and c["window_s"] > 0]
    if not rates:
        return ZOOM_STALL_LN
    expected = float(np.median(rates)) * chain[-1]["window_s"]
    return min(TELE_STALL_MAX_LN, max(ZOOM_STALL_LN, TELE_STALL_SHARE * expected))


def fit_zoom(chain_in: list[dict[str, Any]], chain_out: list[dict[str, Any]], overhead: float) -> tuple[ZoomFit, dict[str, Any]]:
    def rate(chain: list[dict[str, Any]], sign: int) -> tuple[float, float, list[list[float]]]:
        pts = [(c["window_s"], sign * math.log(c["scale"])) for c in chain if c.get("scale")]
        # steps at the stop only show matching scatter, no zoom speed
        moving = [(c["window_s"], sign * math.log(c["scale"])) for c in chain if c.get("scale") and not c.get("stalled")]
        moving = [p for p in moving if p[1] > 0.01]
        if len(moving) < 2:
            return math.log(10) / 5, 0.0, []
        # all pulses have the same duration: rate = mean(ln change / window), dead time unresolved
        windows = np.array([p[0] for p in moving])
        lns = np.array([p[1] for p in moving])
        r = float(np.median(lns / windows))
        cum = np.cumsum([p[1] for p in pts])
        cumw = np.cumsum([p[0] for p in pts])
        return r, float(np.std(lns / windows)), [[float(a) * 1000, float(math.exp(b))] for a, b in zip(cumw, cum, strict=False)]

    rate_in, sd_in, table_in = rate(chain_in, 1)
    rate_out, sd_out, table_out = rate(chain_out, -1)
    total_in = sum(math.log(c["scale"]) for c in chain_in if c.get("scale"))
    zf = ZoomFit(rate_in=rate_in, rate_out=rate_out, overhead_s=overhead, zoom_max=float(math.exp(total_in)), table=table_in)
    return zf, {"rate_in": rate_in, "rate_in_sd": sd_in, "rate_out": rate_out, "rate_out_sd": sd_out,
                "zoom_range_measured": math.exp(total_in), "table_in": table_in, "table_out": table_out}


def plot_fits(details: dict[str, Any], path: Path) -> None:
    w, h, pad = 900, 520, 60
    img = np.full((h, w, 3), 255, np.uint8)
    colors = {"pan+": (200, 80, 30), "pan-": (30, 160, 200), "tilt+": (40, 160, 40), "tilt-": (160, 40, 160)}
    pts_all = [p for k in AXIS_KEYS for p in details.get(k, {}).get("points", [])]
    if not pts_all:
        return
    xmax = max(p[0] for p in pts_all) * 1.1
    ymax = max(p[1] for p in pts_all) * 1.1

    def xy(x: float, y: float) -> tuple[int, int]:
        return int(pad + x / xmax * (w - 2 * pad)), int(h - pad - y / ymax * (h - 2 * pad))

    cv2.line(img, xy(0, 0), xy(xmax, 0), (0, 0, 0), 1)
    cv2.line(img, xy(0, 0), xy(0, ymax), (0, 0, 0), 1)
    cv2.putText(img, "effective window [s]", (w // 2 - 90, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.putText(img, "angle [deg]", (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    for i, key in enumerate(AXIS_KEYS):
        d = details.get(key, {})
        c = colors[key]
        for x, y in d.get("points", []):
            cv2.circle(img, xy(x, y), 4, c, -1)
        fit = d.get("fit")
        if fit:
            x0 = max(0.0, fit["dead_time_s"])
            cv2.line(img, xy(x0, 0), xy(xmax, fit["speed_dps"] * (xmax - fit["dead_time_s"])), c, 1)
            label = f"{key}: {fit['speed_dps']:.3f} deg/s, dead {fit['dead_time_s'] * 1000:.0f} ms, res {fit['residual_deg']:.3f} deg"
            cv2.putText(img, label, (pad + 10, 30 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    cv2.imwrite(str(path), img)


# -------------------------------------------------------------------- stage
def measure_zoom_range(cal: Calibrator, model: MotionModel) -> tuple[ZoomFit, dict[str, Any]]:
    """Zoom chain in to the tele stop and back out to the wide stop, and the zoom fit.
    Updates ``model.zoom``. Ends at the wide stop."""
    zin = cal.zoom_to_stop(1, 1500, max_pulses=30)
    zout = cal.zoom_to_stop(-1, 1500, max_pulses=35)
    overhead = float(np.mean([m.overhead_s for m in cal.measurements])) if cal.measurements else 0.0
    if not overhead:
        overhead = float(np.mean([v.overhead_s for v in model.axes.values()])) if model.axes else 0.0
    zfit, zdetails = fit_zoom(zin["chain"], zout["chain"], overhead)
    model.zoom = zfit
    zdetails["zoom_range_reached_stop"] = bool(zin["reached_stop"])
    if not zin["reached_stop"]:
        zdetails["zoom_range_measured_is_lower_bound"] = True
    return zfit, {"in": zin, "out": zout, "fit": zdetails}


def measure_zoom(cal: Calibrator, rig: Rig, model: MotionModel, focal_px: float) -> tuple[ZoomFit, dict[str, Any], dict[str, Any]]:
    """The zoom range (``measure_zoom_range``), then pan/tilt speed and the fixed jump
    per pulse at several zooms (``measure_zoom_speeds``). Updates ``model.zoom`` and
    the model's per-axis zoom tables; the returned dict has ``ok`` (every level
    measured). Ends at the wide stop."""
    session = cal.s
    zfit, details = measure_zoom_range(cal, model)
    # pan/tilt at zoom: speed AND the fixed jump per pulse, at several zooms, with two
    # pulse lengths (real camera: one 400 ms length at ~2x gave 0.127 of the wide speed
    # and no jump; the SV3C makes a 0.3-0.4 deg jump plus 15-33 % speed, so zoomed
    # places oscillated with every correction twice too long)
    from image_guided_ptz.stages.zoomcheck import measure_zoom_speeds

    mid_zoom = measure_zoom_speeds(session, model, source=f"calibrate {utc_now()}")
    cal.zoom_to_stop(-1, 1500, max_pulses=15)
    session.zoom_estimate = 1.0
    return zfit, details, mid_zoom


def run_calibration(rig: Rig, *, quick: bool = False, out: Path | None = None, sim: bool = False,
                    save_to: Path | None = CALIBRATION_FILE, zoom_table: bool = True) -> dict[str, Any]:
    out = out or report_dir("calibration", sim=sim)
    aligner = FeatureAligner()
    report: dict[str, Any] = {"stage": "calibration", "started_utc": utc_now(), "rig": rig.info, "quick": quick}
    probe = rig.frames.read()
    width, height = probe.width, probe.height
    state: dict[str, Any] = {"model": MotionModel.prior(width, height)}
    durations = [80, 150, 300, 600, 1000] if quick else [80, 120, 200, 350, 500, 800, 1200, 1600]
    reps = 2 if quick else 3

    with LookSession(rig.driver, rig.frames, name="calibration", clock=rig.clock, aligner=aligner,
                 home_fn=lambda s: return_home(s, state["model"])) as session:
        cal = Calibrator(session, out, quick=quick)
        report["start_brightness"] = brightness_stats(session.start_frame.image)
        cal.frame = session.start_frame

        # 1) frame fetch statistics
        fetch = [rig.frames.read().fetch_s for _ in range(10)]
        report["frame_fetch_s"] = {"median": statistics.median(fetch), "max": max(fetch), "min": min(fetch)}

        # 2) wide stop
        wide = cal.zoom_to_stop(-1, 1500, max_pulses=30)
        report["zoom_to_wide"] = wide
        start_zoom = math.exp(-wide["total_ln_scale"]) if wide["total_ln_scale"] else 1.0
        session.start_zoom_estimate = start_zoom
        session.log("start_zoom", value=start_zoom)  # for a later recovery
        report["start_zoom_estimate"] = start_zoom
        if wide["reached_stop"]:
            # the session knows its zoom now: a return must not dead-reckon the zoom-out pulses
            # that hit the wide stop (a check run: two such pulses were "reversed" into
            # a 3x zoom-in and the return lost the start view)
            session.zoom_estimate = 1.0
            if session.wide_start_frame is None:
                session.wide_start_frame = cal.current()
        save_image(out / "wide_stop_view.jpg", cal.current().image)

        # 3) timing (pixel speed, onset, stop-to-still)
        timing = []
        # tilt goes down first: the SV3C start view sits at the upper tilt stop
        for axis, direction in (("pan", 1), ("pan", -1), ("tilt", -1), ("tilt", 1)):
            timing.append(cal.timing_test(axis, direction, 1000))
        report["timing"] = timing
        ok_t = [t for t in timing if t.get("ok")]
        if ok_t:
            still = max(t["still_after_stop_s"] for t in ok_t)
            # the measured minimum; the settled check (image_guided_ptz.settle) replaces the old +0.3 s margin
            session.settle_s = max(0.3, min(2.5, still))
            speeds = [t["speed_px_s"] for t in ok_t if t.get("speed_px_s")]
            if speeds:
                cal.expected_px_per_s = float(np.median(speeds))
            for axis in ("pan", "tilt"):
                sp = [t["speed_px_s"] for t in ok_t if t.get("axis") == axis and t.get("speed_px_s")]
                if sp:
                    cal.timing_speed[axis] = float(np.median(sp))
        report["settle_s_used"] = session.settle_s
        delay = picture_delay_s(timing)
        session.look_s = look_wait_s(delay, session.settle_s)
        report["picture_delay_s"], report["look_s_used"] = delay, session.look_s

        # 4) shift vs duration in balanced blocks (same, same, reverse, reverse)
        orders = {"pan": (1, 1, -1, -1), "tilt": (-1, -1, 1, 1)}
        skipped: list[dict[str, Any]] = []
        for axis in ("pan", "tilt"):
            for _rep in range(reps):
                for d in durations:
                    if any(cal.blocked(axis, dd, d) for dd in (1, -1)):
                        skipped.append({"axis": axis, "duration_ms": d, "reason": "end stop"})
                        continue
                    for direction in orders[axis]:
                        if cal.blocked(axis, direction, d):
                            break
                        cal.pulse_and_measure(axis, direction, d)
        report["skipped_blocks"] = skipped
        # 5) big moves for focal length / pan axis: away from a known stop first, then exactly
        # as many moves back. In a check run, with the home view at the upper tilt stop,
        # tilt-up was blocked from 80 ms on; the old loop drove down 2 x 2 s, then broke off at
        # the "blocked" up move and left the camera ~25 deg below its start view. A block is
        # learned at the start position, so it does not apply to moves that only undo our own.
        # (Skipping the big moves instead is no option: without them the focal length of the
        # real runs moved from 1238 to 1300 px.)
        big = 2000 if rig.driver.capabilities.max_pulse_ms >= 2000 else rig.driver.capabilities.max_pulse_ms
        report["skipped_big"] = []
        for axis in ("pan", "tilt"):
            away = orders[axis][0]
            if cal.blocked(axis, away, big):
                away = -away
            if cal.blocked(axis, away, big):
                report["skipped_big"].append({"axis": axis, "reason": "end stops in both directions"})
                continue
            done = 0
            for _ in range(2):
                prev = cal.last_dir.get(axis)
                m = cal.pulse_and_measure(axis, away, big, kind="big" if prev == away else "reversal")
                m.extra["big"] = True
                if m.end_stop:  # hit a stop on the way out: already backed off by the same pulse
                    break
                done += 1
            for _ in range(done):
                prev = cal.last_dir.get(axis)
                # back towards the start: at a start view on the stop the last move may touch it;
                # it is flagged (no speed sample) but not backed off - the start view is there
                m = cal.pulse_and_measure(axis, -away, big, kind="big" if prev == -away else "reversal",
                                          back_off=False)
                m.extra["big"] = True

        geom = estimate_focal_and_tilt(cal.measurements, width, height, state["model"].focal_wide_px)
        report["focal"] = geom
        assign_angles(cal.measurements, geom["focal_px"], geom["tilt_offset_deg"], width, height)
        model, details = fit_model(cal.measurements, geom["focal_px"], geom["tilt_offset_deg"], width, height)
        state["model"] = model
        report["axes"] = details

        # 6) zoom from the wide stop - here only for the standalone command; `image-guided-ptz setup`
        # measures zoom later, at a calibration spot away from the home view (a real-camera run:
        # zoomed in at home, a near object swinging in the wind filled the frame and nothing settled)
        if zoom_table:
            zfit, zdetails, mid_zoom = measure_zoom(cal, rig, model, geom["focal_px"])
            report["zoom"] = zdetails
            report["zoom_mid"] = mid_zoom
        else:
            zskip: dict[str, Any] = {"skipped": "measured later at a calibration spot (setup stage 'zoom')"}
            report["zoom"] = zskip
            # provisional zoom speed from the zoom-out of step 2 (if the start view was zoomed):
            # enough for the return to a zoomed start view until the zoom stage measures it properly
            moving = [c for c in wide["chain"] if c.get("scale") and -math.log(c["scale"]) > 0.01]
            if len(moving) >= 2:
                r = float(np.median([-math.log(c["scale"]) / c["window_s"] for c in moving]))
                model.zoom = ZoomFit(rate_in=r, rate_out=r, overhead_s=model.zoom.overhead_s,
                                     zoom_max=max(model.zoom.zoom_max, start_zoom))
                zskip["provisional_rate_from_start_zoom_out"] = r
        model.notes = {
            "start_zoom_estimate": start_zoom,
            "settle_s": session.settle_s,
            **({} if delay is None else {"picture_delay_s": delay}),
            "end_stops_hit": cal.end_stops,
            "blocked_from_ms": cal.blocked_from,
            "calibrated_utc": utc_now(),
        }
        state["model"] = model
        if save_to is not None:
            model.save(save_to)
        model.save(out / "calibration.yaml")
        report["measurements"] = [asdict(m) for m in cal.measurements]
        plot_fits(details, out / "shift_vs_window.png")
        save_image(out / "end_view_before_home.jpg", cal.current().image)

    report["return_home"] = session.home_result
    report["finished_utc"] = utc_now()
    report["summary"] = summarize(report, model)
    write_json(out / "calibration.json", report)
    return report


def summarize(report: dict[str, Any], model: MotionModel) -> dict[str, Any]:
    s: dict[str, Any] = {
        "focal_px": report["focal"].get("focal_px"),
        "focal_loo_std_px": report["focal"].get("focal_loo_std_px"),
        "hfov_deg": geo.hfov_deg(model.focal_wide_px, model.width),
        "tilt_offset_deg": report["focal"].get("tilt_offset_deg"),
        "roll_deg": report["focal"].get("roll_deg"),
        "start_zoom_estimate": report.get("start_zoom_estimate"),
        "settle_s": report.get("settle_s_used"),
        "picture_delay_s": report.get("picture_delay_s"),
        "look_s": report.get("look_s_used"),
        "axes": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in asdict(v).items()} for k, v in model.axes.items()},
        "zoom": ({"rate_in": model.zoom.rate_in, "rate_out": model.zoom.rate_out, "range": model.zoom.zoom_max}
                 if "skipped" not in (report.get("zoom") or {}) else report["zoom"]),
        "timing": [
            {k: t.get(k) for k in ("axis", "direction", "onset_after_move_s", "still_after_stop_s", "speed_px_s", "frame_interval_s")}
            for t in report.get("timing", [])
        ],
        "return_home_ok": (report.get("return_home") or {}).get("ok"),
        "return_home_final": (report.get("return_home") or {}).get("final_check"),
    }
    return s
