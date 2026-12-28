"""Simulated pan/tilt/zoom camera.

A virtual camera renders true rotation views (pinhole, pure rotation) from an
equirectangular panorama, so everything the real pipeline estimates - pixel
shift per pulse, focal length from rotation homographies, pose from matching -
has a known ground truth. Motor effects: fixed or variable speed, start delay,
coast, backlash, end stops, duration jitter, speed noise, frame latency and
pixel noise. Runs in virtual time with :class:`VirtualClock` (fast tests) or in
real time.
"""

from __future__ import annotations

import bisect
import math
import threading
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz.clock import Clock, VirtualClock
from image_guided_ptz.drivers.base import (
    FOCUS_MAX_STEPS,
    Capabilities,
    FocusInfo,
    PulseRecord,
    UnsupportedOperation,
    validate_pulse,
)
from image_guided_ptz.frames.base import Frame


def _table_factor(table: tuple[tuple[float, float], ...], zoom: float) -> float:
    """Speed factor at ``zoom`` from ((zoom, factor), ...): linear in ln(zoom), flat outside."""
    pts = sorted(table)
    lz = math.log(max(zoom, 1e-6))
    xs = [math.log(z) for z, _ in pts]
    if lz <= xs[0]:
        return pts[0][1]
    if lz >= xs[-1]:
        return pts[-1][1]
    for (x0, (_, f0)), (x1, (_, f1)) in zip(zip(xs, pts), zip(xs[1:], pts[1:])):
        if x0 <= lz <= x1:
            return f0 + (f1 - f0) * (lz - x0) / (x1 - x0)
    return pts[-1][1]


# measured on the real SV3C (zoomcheck at a textured spot):
# speed factor per axis and a fixed ~0.35 deg jump per pulse above ~1.5x
SV3C_ZOOM_SPEED: dict[str, object] = {
    "pan_zoom_speed_table": ((1.0, 1.0), (1.77, 0.33), (2.19, 0.166), (3.83, 0.163)),
    "tilt_zoom_speed_table": ((1.0, 1.0), (1.77, 0.275), (2.19, 0.150), (3.83, 0.150)),
    "zoom_pulse_intercept_deg": 0.35,
}


def _default_end_stop_model() -> str:
    import os

    m = os.environ.get("PTZ_SIM_END_STOP", "camera")
    if m not in ("camera", "motor"):
        raise ValueError(f"PTZ_SIM_END_STOP must be 'camera' or 'motor', not {m!r}")
    return m


STREAMS = {"picture": 1, "motor": 2}


def stream(name: str, params_seed: int) -> np.random.Generator:
    """The random numbers of the simulator. ``PTZ_TEST_SEED`` chooses another run of chance for
    all tests at once; 0 (the default) is the one the simulator has always had."""
    import os

    own, test = params_seed + STREAMS[name], int(os.environ.get("PTZ_TEST_SEED") or 0)
    return np.random.default_rng([own, test] if test else own)


@dataclass(frozen=True)
class SimParams:
    width: int = 800
    height: int = 448
    hfov_wide_deg: float = 58.0
    zoom_max: float = 10.0
    zoom_rate: float = math.log(10.0) / 5.0  # d ln(zoom) / dt at full speed
    pan_speed_dps: float = 6.5
    tilt_speed_dps: float = 6.5
    variable_speed: bool = False
    position_feedback: bool = False
    start_delay_s: float = 0.06
    coast_s: float = 0.04
    backlash_pan_deg: float = 0.25
    backlash_tilt_deg: float = 0.15
    latency_s: float = 0.25
    read_time_s: float = 0.08
    rtt_s: float = 0.03
    duration_jitter_s: float = 0.008
    speed_noise: float = 0.01
    pan_limits: tuple[float, float] = (-120.0, 120.0)
    tilt_limits: tuple[float, float] = (-40.0, 8.0)
    start_pan: float = 0.0
    start_tilt: float = -12.0
    start_zoom: float = 1.0
    pixel_noise: float = 2.0
    # motion smear that outlasts the stop (dark scenes, heavy stream compression,
    # other cameras): Gaussian blur of ``blur_sigma`` px while moving, decaying
    # with time constant ``blur_tail_s`` after the body stopped (0 = off)
    blur_tail_s: float = 0.0
    blur_sigma: float = 4.0
    position_noise_deg: float = 0.02
    seed: int = 0
    dt: float = 0.002
    # panorama resolution (degrees per panorama pixel)
    deg_per_px: float = 0.04
    # angular speed ~ zoom**(-exp) per axis (0 = independent of zoom); the SV3C pans
    # ~3x slower when zoomed in, tilt at zoom was not measured in an early real-camera run
    pan_zoom_speed_exp: float = 0.0
    tilt_zoom_speed_exp: float = 0.0
    # fixed extra angle per pan/tilt pulse when zoomed in (real SV3C at 3.6x: ~0.3 deg),
    # delivered as a short burst at the start of the motion
    zoom_pulse_intercept_deg: float = 0.0
    zoom_intercept_min_zoom: float = 1.5
    # tilt's own threshold for that jump (None = ``zoom_intercept_min_zoom``): a
    # hypothetical camera whose tilt is slow just below a later jump. Not the SV3C: its
    # tilt jumped ~0.3 deg at 1.77x and 1.88x (real-camera measurements)
    tilt_zoom_intercept_min_zoom: float | None = None
    # angular speed factor vs zoom as a table ((zoom, factor), ...), piecewise linear in
    # ln(zoom), flat outside; replaces the power law for that axis. The SV3C
    # (real camera): a step between 1.8x and 2.2x, flat above (SV3C_ZOOM_SPEED below)
    pan_zoom_speed_table: tuple[tuple[float, float], ...] | None = None
    tilt_zoom_speed_table: tuple[tuple[float, float], ...] | None = None
    # continuous pan without stops (the panorama then covers the full 360 deg)
    pan_endless: bool = False
    # world longitudes (deg) rendered as a plain grey wall: no features to match
    blind_pan_sector: tuple[float, float] | None = None
    # a near object swinging in the wind (a hanging object, branch): a textured disc of
    # ``radius`` deg at world (lon, lat) that swings sideways by ``amplitude`` deg
    # with ``period`` s: (lon, lat, radius, amplitude, period). Wide it covers a
    # small part of the view; zoomed onto it, it fills the frame (as in a real-camera
    # run).
    swinging_object: tuple[float, float, float, float, float] | None = None
    # where a mechanical end stop acts (not measured on the SV3C):
    # "camera" - the stop limits the camera, the motor turns at most half the slack beyond;
    # "motor"  - the motor is clamped at the limit, the camera stays half the slack short.
    # Both have the same reachable top and the same dead travel on reversal; they differ
    # only by where the number "limit" sits. Default from PTZ_SIM_END_STOP (tests run both).
    end_stop_model: str = field(default_factory=lambda: _default_end_stop_model())
    # elastic give of the tilt end stops (deg; 0 = rigid, the default). A simulator
    # choice, not measured: pressed into a stop the camera sits up to this
    # far past its stop position and springs back with the motor on a reversal - a
    # visible move - before the full gear slack starts. So a take-up pulse can move
    # the image and the next pulse still run in the slack, as in a real setup run
    # (1000 ms tilt-up into the stop, then tilt-down: take-up "engaged", 80 ms moved
    # 0.148 deg instead of ~0.45).
    tilt_stop_give_deg: float = 0.0
    # a patch whose texture changes from frame to frame (leaves or water shimmering):
    # (lon, lat, radius deg, noise sigma in grey levels). A simulator stand-in for the
    # unsteady zoom spot of a real setup run (one keyframe: centre correlation 0.43
    # and 0.30 px shift between still frames, steady spots 0.94-0.99 and <= 0.06 px);
    # what moved there is not known.
    shimmer_region: tuple[float, float, float, float] | None = None
    # a patch that loses its fine texture once zoomed in to at least ``min_zoom``:
    # (lon, lat, radius deg, min_zoom), rendered there strongly blurred, so image
    # matching fails only zoomed in. A stand-in for one keyframe of a real setup run at
    # 3.8x (four take-up pulses unmatched, no pan row); the real cause (focus, haze,
    # motion in the view) is not known.
    zoom_blind_region: tuple[float, float, float, float] | None = None
    # focus (None: always sharp, no focus commands, as in every test before). The lens
    # stands at 0 (one end) .. 1; the scenery is sharp at ``focus_scenery``, a near object
    # (lon, lat, radius deg, lens position) at its own. Off by dx, a part is blurred by
    # ``focus_blur_px`` x zoom x |dx| (a longer focal length has less depth of field).
    # The autofocus always goes for the scenery behind the object, as reported from a real
    # camera. All numbers are simulator choices, not measured.
    focus: str | None = None  # "steps" | "absolute"
    focus_scenery: float = 0.8
    focus_near_object: tuple[float, float, float, float] | None = None
    focus_blur_px: float = 7.5
    focus_travel_s: float = 6.0  # from end to end
    # a camera whose autofocus cannot be switched off: this long after the last focus
    # command it focuses again by itself (None: it can be switched off)
    focus_autofocus_returns_s: float | None = None

    @property
    def focal_wide(self) -> float:
        return geo.focal_from_hfov(self.hfov_wide_deg, self.width)


# ----------------------------------------------------------------- panorama
def make_panorama(
    lon_range: tuple[float, float],
    lat_range: tuple[float, float],
    deg_per_px: float,
    seed: int = 0,
) -> np.ndarray:
    """Procedural, non-repetitive multi-scale scenery (equirectangular)."""
    rng = np.random.default_rng(seed)
    w = int(math.ceil((lon_range[1] - lon_range[0]) / deg_per_px))
    h = int(math.ceil((lat_range[1] - lat_range[0]) / deg_per_px))
    # low-frequency colour field
    base = rng.integers(40, 200, size=(max(2, h // 120), max(2, w // 120), 3)).astype(np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (0, 0), 6)
    scale = 0.04 / deg_per_px  # keep object sizes constant in degrees
    area = w * h
    n_large = int(area / (900 * 900) * 60 / max(scale * scale, 1e-6) * scale * scale) + 30
    for _ in range(n_large):  # buildings / blocks
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        bw, bh = (int(v * scale) for v in rng.integers(40, 220, size=2))
        color = tuple(int(c) for c in rng.integers(30, 230, size=3))
        cv2.rectangle(img, (x, y), (x + bw, y + bh), color, -1)
        for _ in range(int(rng.integers(2, 9))):  # windows
            wx, wy = x + int(rng.integers(0, max(1, bw))), y + int(rng.integers(0, max(1, bh)))
            ws = max(2, int(rng.integers(6, 20) * scale))
            shade = tuple(int(c) for c in rng.integers(0, 255, size=3))
            cv2.rectangle(img, (wx, wy), (wx + ws, wy + ws), shade, -1)
    n_small = int(area / (60 * 60 * scale * scale)) + 200
    for _ in range(n_small):  # foliage-like detail
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = max(1, int(rng.integers(2, 12) * scale))
        color = tuple(int(c) for c in rng.integers(0, 255, size=3))
        if rng.random() < 0.7:
            cv2.circle(img, (x, y), r, color, -1)
        else:
            cv2.line(img, (x, y), (x + int(rng.integers(-30, 30) * scale), y + int(rng.integers(-30, 30) * scale)), color, max(1, int(2 * scale)))
    noise = rng.normal(0, 6, size=(h, w, 1)).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def snow_panorama(panorama: np.ndarray, strength: float, *, seed: int = 11) -> np.ndarray:
    """The same scene in another condition, for tests of maps across conditions: brighter
    and lower in contrast, and a ``strength`` share of the area covered by smooth white
    patches ("snow lying on things"), so texture is replaced, not only re-lit. Patches
    grow with ``strength`` (a larger strength covers everything a smaller one covers).
    A pure brightness/contrast change is not enough: features survive it."""
    if strength <= 0:
        return panorama.copy()
    rng = np.random.default_rng(seed)
    h, w = panorama.shape[:2]
    small = rng.random((max(2, h // 24), max(2, w // 24))).astype(np.float32)
    field = cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 3)
    mask = (field >= np.quantile(field, 1.0 - min(1.0, strength))).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.5)[..., None]
    img = panorama.astype(np.float32)
    mean = float(img.mean())
    img = mean + (img - mean) * (1.0 - 0.6 * strength) + 70.0 * strength
    white = 225.0 + rng.normal(0, 6, size=panorama.shape).astype(np.float32)
    return np.clip(img * (1.0 - mask) + white * mask, 0, 255).astype(np.uint8)


class SimWorld:
    """Panorama + renderer for arbitrary pan/tilt/focal."""

    def __init__(self, params: SimParams, panorama: np.ndarray | None = None) -> None:
        self.params = params
        margin_lon = params.hfov_wide_deg * 0.75 + 5
        vfov = math.degrees(2 * math.atan(params.height / (2 * params.focal_wide)))
        margin_lat = vfov * 0.75 + 5
        if params.pan_endless:
            self.lon_range = (-180.0, 180.0)
        else:
            self.lon_range = (params.pan_limits[0] - margin_lon, params.pan_limits[1] + margin_lon)
        self.lat_range = (
            max(-89.0, params.tilt_limits[0] - margin_lat),
            min(89.0, params.tilt_limits[1] + margin_lat),
        )
        if panorama is None:
            panorama = make_panorama(self.lon_range, self.lat_range, params.deg_per_px, params.seed)
        self.deg_per_px_x = (self.lon_range[1] - self.lon_range[0]) / panorama.shape[1]
        self.deg_per_px_y = (self.lat_range[1] - self.lat_range[0]) / panorama.shape[0]
        if params.blind_pan_sector is not None:
            panorama = panorama.copy()
            a, b = sorted(params.blind_pan_sector)
            x0 = max(0, int((a - self.lon_range[0]) / self.deg_per_px_x))
            x1 = min(panorama.shape[1], int(math.ceil((b - self.lon_range[0]) / self.deg_per_px_x)))
            panorama[:, x0:x1] = 128
        self.panorama = panorama
        self._border = cv2.BORDER_WRAP if params.pan_endless else cv2.BORDER_CONSTANT
        u = np.arange(params.width, dtype=np.float32) - params.width / 2.0 + 0.5
        v = np.arange(params.height, dtype=np.float32) - params.height / 2.0 + 0.5
        self._uu, self._vv = np.meshgrid(u, v)
        self._rng = stream("picture", params.seed)
        self._object_tex = None
        if params.swinging_object is not None:
            r = params.swinging_object[2]
            self._object_dpp = 0.01
            self._object_tex = make_panorama((-r, r), (-r, r), self._object_dpp, params.seed + 7)

    def object_offset(self, t: float) -> float:
        """Sideways swing (deg) of the swinging object at time ``t``."""
        so = self.params.swinging_object
        return 0.0 if so is None else so[3] * math.sin(2 * math.pi * t / so[4])

    def _defocus(self, img: np.ndarray, lon: np.ndarray, lat: np.ndarray, zoom: float, lens: float) -> np.ndarray:
        p = self.params

        def blurred(sharp_at: float) -> np.ndarray:
            sigma = p.focus_blur_px * zoom * abs(lens - sharp_at) * p.width / 800.0
            return cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0.2 else img

        out = blurred(p.focus_scenery)
        near = p.focus_near_object
        if near is not None:
            mask = (lon - near[0]) ** 2 + (lat - near[1]) ** 2 <= near[2] ** 2
            if mask.any():
                out = np.where(mask[..., None], blurred(near[3]), out)
        return out

    def render(self, pan: float, tilt: float, zoom: float, *, noise: bool = True, t: float = 0.0,
               lens: float | None = None) -> np.ndarray:
        f = self.params.focal_wide * zoom
        rays = np.stack([self._uu / f, self._vv / f, np.ones_like(self._uu)], axis=-1)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        world = rays @ geo.rotation_cam_to_world(pan, tilt).T.astype(np.float32)
        lon = np.degrees(np.arctan2(world[..., 0], world[..., 2]))
        lat = np.degrees(np.arcsin(np.clip(-world[..., 1], -1, 1)))
        map_x = ((lon - self.lon_range[0]) / self.deg_per_px_x - 0.5).astype(np.float32)
        map_y = ((self.lat_range[1] - lat) / self.deg_per_px_y - 0.5).astype(np.float32)
        img = cv2.remap(self.panorama, map_x, map_y, cv2.INTER_LINEAR, borderMode=self._border)
        if self._object_tex is not None:
            olon, olat, r = self.params.swinging_object[:3]
            dlon = lon - (olon + self.object_offset(t))
            dlat = lat - olat
            mask = dlon * dlon + dlat * dlat <= r * r
            if mask.any():
                ox = ((dlon + r) / self._object_dpp - 0.5).astype(np.float32)
                oy = ((r - dlat) / self._object_dpp - 0.5).astype(np.float32)
                obj = cv2.remap(self._object_tex, ox, oy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                img[mask] = obj[mask]
        zb = self.params.zoom_blind_region
        if zb is not None and zoom >= zb[3]:
            mask = (lon - zb[0]) ** 2 + (lat - zb[1]) ** 2 <= zb[2] ** 2
            if mask.any():
                img[mask] = cv2.GaussianBlur(img, (0, 0), 12.0)[mask]
        if lens is not None and self.params.focus:
            img = self._defocus(img, lon, lat, zoom, lens)
        sh = self.params.shimmer_region
        if sh is not None and noise:
            mask = (lon - sh[0]) ** 2 + (lat - sh[1]) ** 2 <= sh[2] ** 2
            if mask.any():
                shim = self._rng.normal(0, sh[3], size=(int(mask.sum()), img.shape[2])).astype(np.float32)
                img[mask] = np.clip(img[mask].astype(np.float32) + shim, 0, 255).astype(np.uint8)
        if noise and self.params.pixel_noise > 0:
            n = self._rng.normal(0, self.params.pixel_noise, size=img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
        return img

    def smear(self, img: np.ndarray, sigma: float) -> np.ndarray:
        """The picture as a moving or slowly exposing camera shows it (Gaussian, px)."""
        return cv2.GaussianBlur(img, (0, 0), sigma)


# ------------------------------------------------------------------ physics
@dataclass
class _Segment:
    t_on: float
    t_off: float  # inf until stop received
    v: tuple[float, float, float]  # pan dps, tilt dps, dln(zoom)/s


@dataclass
class _AxisState:
    motor: float
    cam: float
    backlash: float
    limits: tuple[float, float]
    end_stop: str = "camera"
    # elastic give at an end stop (deg, 0 = rigid): see SimParams.tilt_stop_give_deg
    stop_give: float = 0.0

    def move(self, delta: float) -> None:
        half = self.backlash / 2.0
        lo, hi = self.limits
        g = self.stop_give
        if self.end_stop == "motor":
            # the motor is clamped at the limit; the camera trails by up to half the slack
            self.motor = min(max(self.motor + delta, lo - g), hi + g)
            self._follow(half)
            self.cam = min(max(self.cam, lo), hi)
            if g:
                self._spring_back(lo + half, hi - half, half)
            return
        # the end stop limits the camera (the output of the gear); the motor can turn at
        # most half the slack beyond it
        self.motor += delta
        self._follow(half)
        self.cam = min(max(self.cam, lo - g), hi + g)
        if g:
            self._spring_back(lo, hi, half)
        self.motor = min(max(self.motor, self.cam - half), self.cam + half)

    def _follow(self, half: float) -> None:
        if self.motor - self.cam > half:
            self.cam = self.motor - half
        elif self.cam - self.motor > half:
            self.cam = self.motor + half

    def _spring_back(self, c_lo: float, c_hi: float, half: float) -> None:
        """Pressed past its stop position (``c_lo``/``c_hi``) the camera is held against
        the motor and springs back with it; the gear slack starts only behind the stop."""
        if self.cam > c_hi:
            self.cam = min(self.cam, max(c_hi, self.motor - half))
        elif self.cam < c_lo:
            self.cam = max(self.cam, min(c_lo, self.motor + half))


@dataclass
class SimState:
    pan: _AxisState
    tilt: _AxisState
    ln_zoom: float
    t: float
    history_t: list[float] = field(default_factory=list)
    history_pose: list[tuple[float, float, float]] = field(default_factory=list)


class SimCamera:
    """Ground-truth motion model shared by the simulated driver and frame source."""

    def __init__(self, params: SimParams, clock: Clock | None = None, world: SimWorld | None = None) -> None:
        self.params = params
        self.clock = clock or VirtualClock()
        self.world = world or SimWorld(params)
        self._rng = stream("motor", params.seed)
        # backlash: start with the gear centred. Under the "motor" end-stop model a camera
        # closer than half the slack to a limit is a state no motion can produce (the
        # camera stays half the slack short); such a start is placed where an approach
        # into the stop leaves it, or a start view at the stop could never be returned to.
        def axis(start: float, backlash: float, limits: tuple[float, float], give: float = 0.0) -> _AxisState:
            cam = start
            if params.end_stop_model == "motor":
                h = backlash / 2.0
                cam = min(max(start, limits[0] + h), limits[1] - h)
            return _AxisState(cam, cam, backlash, limits, params.end_stop_model, give)

        self.state = SimState(
            pan=axis(params.start_pan, params.backlash_pan_deg,
                     (-math.inf, math.inf) if params.pan_endless else params.pan_limits),
            tilt=axis(params.start_tilt, params.backlash_tilt_deg, params.tilt_limits, params.tilt_stop_give_deg),
            ln_zoom=math.log(max(1.0, params.start_zoom)),
            t=self.clock.now(),
        )
        self._record()
        self.segments: list[_Segment] = []
        self.pulse_log: list[dict] = []
        # real-time use: driver and frame reader may run in different threads
        self.lock = threading.RLock()
        self.lens = params.focus_scenery
        self.autofocus = True
        self.focus_commands = 0
        self._lens_t = self._focus_touched = self.clock.now()

    def lens_now(self) -> float:
        """Lens position after what the autofocus did since the last look."""
        now, p = self.clock.now(), self.params
        since = self._lens_t
        self._lens_t = now
        back = p.focus_autofocus_returns_s
        if not self.autofocus:
            if back is None or now - self._focus_touched < back:
                return self.lens
            since = max(since, self._focus_touched + back)
        way = 2.0 * (now - since) / p.focus_travel_s
        self.lens += max(-way, min(way, p.focus_scenery - self.lens))
        return self.lens

    def move_lens(self, delta: float) -> None:
        self.lens = max(0.0, min(1.0, self.lens_now() + delta))
        self._focus_touched = self.clock.now()
        self.focus_commands += 1

    # pose of the *camera body* (after backlash)
    def true_pose(self) -> tuple[float, float, float]:
        self.advance_to(self.clock.now())
        s = self.state
        return s.pan.cam, s.tilt.cam, math.exp(s.ln_zoom)

    def motor_pose(self) -> tuple[float, float, float]:
        self.advance_to(self.clock.now())
        s = self.state
        return s.pan.motor, s.tilt.motor, math.exp(s.ln_zoom)

    def _velocity(self, t: float) -> tuple[float, float, float]:
        vp = vt = vz = 0.0
        for seg in self.segments:
            if seg.t_on <= t < seg.t_off:
                vp += seg.v[0]
                vt += seg.v[1]
                vz += seg.v[2]
        return vp, vt, vz

    def _next_event(self, t: float) -> float:
        events = [e for seg in self.segments for e in (seg.t_on, seg.t_off) if e > t]
        return min(events) if events else math.inf

    def advance_to(self, t_target: float) -> None:
        with self.lock:
            self._advance_to(t_target)

    def _advance_to(self, t_target: float) -> None:
        s = self.state
        p = self.params
        while s.t < t_target - 1e-12:
            vp, vt, vz = self._velocity(s.t)
            if vp == 0 and vt == 0 and vz == 0:
                s.t = min(t_target, self._next_event(s.t))
                self._record()
                continue
            step = min(p.dt, t_target - s.t, max(1e-6, self._next_event(s.t) - s.t))
            s.pan.move(vp * step)
            s.tilt.move(vt * step)
            s.ln_zoom = min(max(s.ln_zoom + vz * step, 0.0), math.log(p.zoom_max))
            s.t += step
            self._record()
        # drop finished segments
        self.segments = [seg for seg in self.segments if seg.t_off > s.t]

    def _record(self) -> None:
        s = self.state
        s.history_t.append(s.t)
        s.history_pose.append((s.pan.cam, s.tilt.cam, s.ln_zoom))
        if len(s.history_t) > 20000:
            del s.history_t[:10000]
            del s.history_pose[:10000]

    def still_since(self, t: float, eps: float = 1e-3) -> float | None:
        """When the camera body last moved before ``t`` (None: still since the start;
        ``t`` itself: moving at ``t``)."""
        with self.lock:
            self._advance_to(max(t, self.state.t))
            ht, hp = self.state.history_t, self.state.history_pose
            i = bisect.bisect_right(ht, t) - 1
            if i < 0:
                return None
            pan, tilt, zoom = self._pose_at(t)
            ref = (pan, tilt, math.log(zoom))  # the history stores ln(zoom)
            # eps 1e-3 deg (~0.01 px): the coast decays asymptotically, exact equality never comes
            while i >= 0 and all(abs(hp[i][k] - ref[k]) < eps for k in range(3)):
                i -= 1
            if i < 0:
                return None
            return ht[i + 1] if i + 1 < len(ht) and ht[i + 1] <= t else t

    def pose_at(self, t: float) -> tuple[float, float, float]:
        """Camera pose at a past time (for frame latency)."""
        with self.lock:
            return self._pose_at(t)

    def _pose_at(self, t: float) -> tuple[float, float, float]:
        self._advance_to(max(t, self.state.t))
        ht, hp = self.state.history_t, self.state.history_pose
        i = bisect.bisect_right(ht, t)
        if i <= 0:
            pan, tilt, lz = hp[0]
        elif i >= len(ht):
            pan, tilt, lz = hp[-1]
        else:
            t0, t1 = ht[i - 1], ht[i]
            a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
            p0, p1 = hp[i - 1], hp[i]
            pan, tilt, lz = (p0[k] + a * (p1[k] - p0[k]) for k in range(3))
        return pan, tilt, math.exp(lz)

    def start_motion(self, t_receive: float, pan: float, tilt: float, zoom: float, speed: float) -> _Segment:
        p = self.params
        gain = speed if p.variable_speed else 1.0
        noise = 1.0 + float(self._rng.normal(0, p.speed_noise))
        v = (
            math.copysign(p.pan_speed_dps * gain * noise, pan) if pan else 0.0,
            math.copysign(p.tilt_speed_dps * gain * noise, tilt) if tilt else 0.0,
            math.copysign(p.zoom_rate * gain * noise, zoom) if zoom else 0.0,
        )
        jitter = float(self._rng.normal(0, p.duration_jitter_s))
        seg = _Segment(t_on=t_receive + p.start_delay_s + max(-0.02, jitter / 2), t_off=math.inf, v=v)
        with self.lock:
            self._advance_to(self.clock.now())
            if (p.pan_zoom_speed_exp or p.tilt_zoom_speed_exp or p.pan_zoom_speed_table
                    or p.tilt_zoom_speed_table) and (pan or tilt):
                z = math.exp(self.state.ln_zoom)
                fp = _table_factor(p.pan_zoom_speed_table, z) if p.pan_zoom_speed_table else z ** -p.pan_zoom_speed_exp
                ft = _table_factor(p.tilt_zoom_speed_table, z) if p.tilt_zoom_speed_table else z ** -p.tilt_zoom_speed_exp
                v = (v[0] * fp, v[1] * ft, v[2])
                seg.v = v
            # ContinuousMove sets the velocity: a new command ends any coasting motion
            for old in self.segments:
                if old.t_off > seg.t_on:
                    old.t_off = max(old.t_on, seg.t_on)
            self.segments.append(seg)
            z = math.exp(self.state.ln_zoom)
            tilt_min = p.zoom_intercept_min_zoom if p.tilt_zoom_intercept_min_zoom is None else p.tilt_zoom_intercept_min_zoom
            jump_pan = bool(pan) and z >= p.zoom_intercept_min_zoom
            jump_tilt = bool(tilt) and z >= tilt_min
            if p.zoom_pulse_intercept_deg > 0 and (jump_pan or jump_tilt):
                burst_s = 0.05
                vb = p.zoom_pulse_intercept_deg / burst_s
                self.segments.append(_Segment(t_on=seg.t_on, t_off=seg.t_on + burst_s,
                                              v=(math.copysign(vb, pan) if jump_pan else 0.0,
                                                 math.copysign(vb, tilt) if jump_tilt else 0.0, 0.0)))
        return seg

    def stop_motion(self, seg: _Segment | None, t_receive: float) -> None:
        with self.lock:
            self._advance_to(self.clock.now())
            jitter = float(self._rng.normal(0, self.params.duration_jitter_s))
            for s in self.segments:
                if s.t_off == math.inf and (seg is None or s is seg):
                    s.t_off = max(s.t_on, t_receive + self.params.coast_s + jitter / 2)


class SimulatedDriver:
    """PtzDriver backed by :class:`SimCamera`."""

    name = "simulated"

    def __init__(self, camera: SimCamera, *, max_pulse_ms: int = 2000, speed: float = 1.0) -> None:
        self.camera = camera
        self.clock = camera.clock
        self.max_pulse_ms = max_pulse_ms
        self.speed = speed
        self.fail_next_stop = 0  # test hook: number of stop calls that raise

    @property
    def capabilities(self) -> Capabilities:
        p = self.camera.params
        return Capabilities(
            variable_speed=p.variable_speed,
            position_feedback=p.position_feedback,
            absolute_move=p.position_feedback,
            zoom=True,
            max_pulse_ms=self.max_pulse_ms,
        )

    def pulse(
        self,
        pan: float = 0.0,
        tilt: float = 0.0,
        zoom: float = 0.0,
        duration_ms: int = 200,
        speed: float | None = None,
        **_ignored: object,
    ) -> PulseRecord:
        pan, tilt, zoom, duration_ms = validate_pulse(pan, tilt, zoom, duration_ms, self.max_pulse_ms)
        p = self.camera.params
        v = self.speed if speed is None else max(0.01, min(1.0, float(speed)))
        if p.variable_speed:
            magnitude = max(abs(pan), abs(tilt), abs(zoom))
            v = v * magnitude
        t_move_sent = self.clock.now()
        seg = None
        try:
            seg = self.camera.start_motion(t_move_sent + p.rtt_s / 2, pan, tilt, zoom, v)
            self.clock.sleep(p.rtt_s)
            t_move_ack = self.clock.now()
            self.clock.sleep(duration_ms / 1000.0)
        finally:
            t_stop_sent = self.clock.now()
            attempts = 0
            while True:
                attempts += 1
                if self.fail_next_stop > 0:
                    self.fail_next_stop -= 1
                    if attempts < 3:
                        continue
                break
            self.camera.stop_motion(seg, t_stop_sent + p.rtt_s / 2)
            self.clock.sleep(p.rtt_s)
            t_stop_ack = self.clock.now()
        record = PulseRecord(
            pan, tilt, zoom, duration_ms, v, t_move_sent, t_move_ack, t_stop_sent, t_stop_ack,
            stop_attempts=attempts,
        )
        self.camera.pulse_log.append(record.to_dict())
        return record

    def stop(self) -> None:
        self.camera.stop_motion(None, self.clock.now())

    def get_position(self) -> tuple[float, float, float]:
        if not self.camera.params.position_feedback:
            raise UnsupportedOperation("simulated camera without position feedback")
        pan, tilt, zoom = self.camera.motor_pose()
        n = self.camera.params.position_noise_deg
        rng = self.camera._rng
        return pan + float(rng.normal(0, n)), tilt + float(rng.normal(0, n)), zoom

    def focus_info(self) -> FocusInfo | None:
        kind = self.camera.params.focus
        return FocusInfo(kind) if kind else None

    def focus_step(self, steps: float) -> None:
        steps = max(-FOCUS_MAX_STEPS, min(FOCUS_MAX_STEPS, float(steps)))
        p = self.camera.params
        seconds = abs(steps) * 0.2
        self.clock.sleep(p.rtt_s + seconds)
        # like the motors: the time a move lasts is not exact
        real = max(0.0, seconds + float(self.camera._rng.normal(0, p.duration_jitter_s)))
        self.camera.move_lens(math.copysign(real / p.focus_travel_s, steps))
        self.clock.sleep(p.rtt_s)

    def focus_to(self, position: float) -> bool:
        if self.camera.params.focus != "absolute":
            raise UnsupportedOperation("simulated camera without absolute focus")
        delta = max(0.0, min(1.0, float(position))) - self.camera.lens_now()
        self.camera.move_lens(delta)
        self.clock.sleep(self.camera.params.rtt_s + abs(delta) * self.camera.params.focus_travel_s)
        return True

    def set_autofocus(self, on: bool) -> bool:
        cam = self.camera
        cam.lens_now()
        cam.autofocus = on
        cam._focus_touched = self.clock.now()
        self.clock.sleep(cam.params.rtt_s)
        return on or cam.params.focus_autofocus_returns_s is None

    def goto_position(self, pan: float, tilt: float, zoom: float | None = None) -> None:
        p = self.camera.params
        if not p.position_feedback:
            raise UnsupportedOperation("simulated camera without absolute move")
        cur_pan, cur_tilt, cur_zoom = self.camera.motor_pose()
        targets = [
            (pan - cur_pan, p.pan_speed_dps, 0),
            (tilt - cur_tilt, p.tilt_speed_dps, 1),
        ]
        if zoom is not None:
            targets.append((math.log(max(1.0, zoom)) - math.log(cur_zoom), p.zoom_rate, 2))
        t0 = self.clock.now()
        longest = 0.0
        for delta, speed, axis in targets:
            if abs(delta) < 1e-6:
                continue
            duration = abs(delta) / speed
            v = [0.0, 0.0, 0.0]
            v[axis] = math.copysign(speed, delta)
            # absolute moves are closed-loop on the motor encoder: no start delay/coast error
            self.camera.advance_to(t0)
            self.camera.segments.append(_Segment(t0, t0 + duration, (v[0], v[1], v[2])))
            longest = max(longest, duration)
        self.clock.sleep(longest + 0.05)
        self.camera.advance_to(self.clock.now())

    def close(self) -> None:
        self.stop()


class SimulatedFrameSource:
    name = "simulated"

    def __init__(self, camera: SimCamera) -> None:
        self.camera = camera
        self.clock = camera.clock
        self._seq = 0

    def read(self) -> Frame:
        p = self.camera.params
        t_request = self.clock.now()
        self.clock.sleep(p.read_time_s)
        t_received = self.clock.now()
        t_img = t_received - p.latency_s
        pan, tilt, zoom = self.camera.pose_at(t_img)
        self._seq += 1
        lens = self.camera.lens_now() if p.focus else None
        img = self.camera.world.render(pan, tilt, zoom, t=t_img, lens=lens)
        if p.blur_tail_s > 0:
            since = self.camera.still_since(t_img)
            if since is not None:
                sigma = p.blur_sigma * math.exp(-(t_img - since) / p.blur_tail_s)
                if sigma > 0.3:
                    img = self.camera.world.smear(img, sigma)
        return Frame(img, t_request, t_received, self._seq, self.name)

    def close(self) -> None:
        pass


def make_sim(
    params: SimParams | None = None,
    *,
    clock: Clock | None = None,
    world: SimWorld | None = None,
    max_pulse_ms: int = 2000,
) -> tuple[SimCamera, SimulatedDriver, SimulatedFrameSource]:
    params = params or SimParams()
    cam = SimCamera(params, clock or VirtualClock(), world)
    return cam, SimulatedDriver(cam, max_pulse_ms=max_pulse_ms), SimulatedFrameSource(cam)


def small_test_params(**overrides: object) -> SimParams:
    """Fast settings for unit tests (small frames, coarse panorama)."""
    base = SimParams(
        width=400,
        height=224,
        deg_per_px=0.08,
        pan_limits=(-60.0, 60.0),
        tilt_limits=(-30.0, 6.0),
        start_tilt=-8.0,
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def real_like_params(**overrides: object) -> SimParams:
    """Small, fast simulator tuned to the SV3C behaviour measured on a real camera:
    long coast after stop (~0.25 s), large gear slack (reversals lose ~50 px pan /
    ~90 px tilt at the start-view zoom), ~8 % pulse-to-pulse speed noise."""
    base = small_test_params()
    values = {
        "coast_s": 0.25,
        "start_delay_s": 0.03,
        "backlash_pan_deg": 1.8,
        "backlash_tilt_deg": 3.0,
        "speed_noise": 0.08,
    }
    values.update(overrides)
    return replace(base, **values)  # type: ignore[arg-type]
