"""Try the places web page without a camera: build a small simulated setup
directory (map, calibration, home view) and serve it.

    python examples/sim_places_demo.py --data-dir data/sim_places --port 8766
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2


def sim_params():
    from image_guided_ptz.drivers.simulated import real_like_params

    return real_like_params(seed=5, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)


def true_model(params):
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


def sim_rig():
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/sim_places")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    data = Path(args.data_dir)
    import image_guided_ptz.session as session_mod

    # simulated sessions must not become data/sessions/LATEST (the crash recovery of the real camera)
    session_mod.SESSIONS_DIR = data / "sessions"
    build(data)
    from image_guided_ptz.api import PlaceController
    from image_guided_ptz.web import serve

    return serve(PlaceController(data, rig=sim_rig()), "127.0.0.1", args.port)


if __name__ == "__main__":
    raise SystemExit(main())
