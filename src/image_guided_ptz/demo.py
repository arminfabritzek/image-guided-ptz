"""``image-guided-ptz demo``: try the package without a camera.

Builds a small simulated setup (map, calibration, home view) in a few seconds and
serves the places web page on it, or creates and visits one place (``--once``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2

if TYPE_CHECKING:
    from image_guided_ptz.drivers.simulated import SimParams
    from image_guided_ptz.motion_model import MotionModel
    from image_guided_ptz.stages.common import Rig


def sim_params() -> SimParams:
    from image_guided_ptz.drivers.simulated import real_like_params

    return real_like_params(seed=5, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)


def true_model(params: SimParams) -> MotionModel:
    from image_guided_ptz.motion_model import AXIS_KEYS, AxisFit, MotionModel

    model = MotionModel.prior(params.width, params.height, hfov_deg=params.hfov_wide_deg)
    dead = params.start_delay_s - params.coast_s
    for key in AXIS_KEYS:
        backlash = params.backlash_pan_deg if key.startswith("pan") else params.backlash_tilt_deg
        speed = params.pan_speed_dps if key.startswith("pan") else params.tilt_speed_dps
        model.axes[key] = AxisFit(speed_dps=speed, dead_time_s=dead, overhead_s=params.rtt_s, backlash_deg=backlash)
    model.tilt_offset_deg = params.start_tilt
    model.source = "simulator truth"
    return model


def sim_rig() -> Rig:
    from image_guided_ptz.clock import VirtualClock
    from image_guided_ptz.drivers.simulated import SimCamera, SimulatedDriver, SimulatedFrameSource
    from image_guided_ptz.stages.common import Rig

    cam = SimCamera(sim_params(), VirtualClock())
    return Rig(SimulatedDriver(cam, max_pulse_ms=2000), SimulatedFrameSource(cam), cam.clock, "sim", cam)


def build(data: Path) -> None:
    from image_guided_ptz.mapping import KeyframeMap
    from image_guided_ptz.stages.mapping import run_mapping

    if (data / "map" / "map.json").exists():
        return
    data.mkdir(parents=True, exist_ok=True)
    model = true_model(sim_params())
    run_mapping(sim_rig(), model=model, out=data / "map_report", map_dir=data / "map", pan_half_span_deg=40,
                tilt_span_deg=20)
    model.save(data / "calibration.yaml")
    m = KeyframeMap.load(data / "map")
    kf = min(m.keyframes, key=lambda k: abs(k.pan) + abs(k.tilt + 8.0))
    (data / "views").mkdir(exist_ok=True)
    cv2.imwrite(str(data / "views" / "home.jpg"), m.image(kf))
    (data / "home.json").write_text(json.dumps({"views": {"home": {
        "reference": "views/home.jpg", "wide_pose": [kf.pan, kf.tilt], "start_zoom": 1.0, "map_dir": "map"}},
        "default": "home"}, indent=2))


def visit_once(data: Path) -> dict[str, Any]:
    """Create the place "Gate" (unless it is there) and visit it; the visit's result."""
    from image_guided_ptz.api import PlaceController

    cam = PlaceController(data, rig=sim_rig())
    try:
        if not any(p["name"] == "Gate" for p in cam.list_places()):
            cam.add_place_from_overview("Gate", (400, 120, 520, 187), interval_min=60)
        return cam.go_to("Gate")
    finally:
        cam.close()


def run_demo(data: Path, *, port: int = 8766, once: bool = False) -> int:
    import image_guided_ptz.session as session_mod

    # simulated sessions must not become data/sessions/LATEST (the crash recovery of the real camera)
    session_mod.SESSIONS_DIR = data / "sessions"
    print(f"simulated camera, files in {data}", flush=True)
    build(data)
    if once:
        res = visit_once(data)
        final = res.get("final") or {}
        residual = final.get("residual_fov")
        print(f"visit to Gate: {'hit' if res.get('hit') else 'missed'}"
              + (f", {100 * residual:.2f} % of the image width off" if residual is not None else ""))
        return 0 if res.get("hit") else 1
    from image_guided_ptz.api import PlaceController
    from image_guided_ptz.web import serve

    return serve(PlaceController(data, rig=sim_rig()), "127.0.0.1", port)
