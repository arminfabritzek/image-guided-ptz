"""Render the README demo animation from the simulator (no camera, no real images).

Builds a small simulated setup (procedural scene), creates one zoomed place,
drives home and records the visit to that place. Every recorded frame shows the
whole simulated scene with the camera's field of view on top and the camera
image below. Needs Pillow (``pip install pillow``), which is not a dependency.

    python tools/make_demo_gif.py --out docs/assets/demo.gif
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAPTIONS = (  # (substring of the pulse note, caption)
    ("zoom", "zoom in, measured in the image"),
    ("align", "fine alignment on the reference image"),
    ("goto", "coarse move on the keyframe map"),
)


def _demo_module():
    spec = importlib.util.spec_from_file_location("sim_places_demo", ROOT / "examples" / "sim_places_demo.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class Recorder:
    """Frame source wrapper: keeps every frame with the true pose and the phase."""

    def __init__(self, inner, camera) -> None:
        self.inner, self.camera = inner, camera
        self.name = inner.name
        self.on = False
        self.phase = "localize on the map"
        self.frames: list[tuple[np.ndarray, tuple[float, float, float], str]] = []

    def read(self):
        f = self.inner.read()
        if self.on:
            self.frames.append((f.image, self.camera.pose_at(f.t_received), self.phase))
        return f

    def close(self) -> None:
        self.inner.close()


def compose(world, pose: tuple[float, float, float], caption: str, place: tuple[float, float, float],
            hfov: float, width: int, crop: tuple[float, float, float, float]) -> np.ndarray:
    """Scene overview (cropped to ``crop`` = lon0, lon1, lat0, lat1) with the field of
    view (green) and the place (yellow) on top, the camera image below."""
    lon0, lon1, lat0, lat1 = crop
    pano = world.panorama
    px0 = int((lon0 - world.lon_range[0]) / world.deg_per_px_x)
    px1 = int((lon1 - world.lon_range[0]) / world.deg_per_px_x)
    py0 = int((world.lat_range[1] - lat1) / world.deg_per_px_y)
    py1 = int((world.lat_range[1] - lat0) / world.deg_per_px_y)
    part = pano[max(0, py0):py1, max(0, px0):px1]
    top = cv2.resize(part, (width, int(round(part.shape[0] * width / part.shape[1]))), interpolation=cv2.INTER_AREA)
    top = cv2.GaussianBlur((top * 0.55).astype(np.uint8), (0, 0), 1.2)
    image = world.render(*pose, noise=False)
    aspect = image.shape[0] / image.shape[1]

    def box(pan: float, tilt: float, zoom: float, color: tuple[int, int, int], thick: int) -> None:
        w_deg = 2 * math.degrees(math.atan(math.tan(math.radians(hfov / 2)) / zoom))
        h_deg = w_deg * aspect
        x0 = (pan - w_deg / 2 / max(0.2, math.cos(math.radians(tilt))) - lon0) / (lon1 - lon0) * top.shape[1]
        x1 = (pan + w_deg / 2 / max(0.2, math.cos(math.radians(tilt))) - lon0) / (lon1 - lon0) * top.shape[1]
        y0 = (lat1 - (tilt + h_deg / 2)) / (lat1 - lat0) * top.shape[0]
        y1 = (lat1 - (tilt - h_deg / 2)) / (lat1 - lat0) * top.shape[0]
        cv2.rectangle(top, (int(x0), int(y0)), (int(x1), int(y1)), color, thick, cv2.LINE_AA)

    box(*place, (0, 215, 255), 1)
    box(*pose, (80, 230, 80), 2)
    cam = cv2.resize(image, (width, int(round(width * aspect))), interpolation=cv2.INTER_AREA)
    cx, cy = cam.shape[1] // 2, cam.shape[0] // 2
    cv2.drawMarker(cam, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
    bar = np.full((26, width, 3), 32, np.uint8)
    cv2.putText(bar, f"{caption}   zoom {pose[2]:.1f}x", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1,
                cv2.LINE_AA)
    return np.vstack([top, bar, cam])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/assets/demo.gif")
    ap.add_argument("--width", type=int, default=440)
    ap.add_argument("--max-frames", type=int, default=90)
    ap.add_argument("--substeps", type=int, default=4)
    args = ap.parse_args()
    from PIL import Image

    import image_guided_ptz.session as session_mod
    from image_guided_ptz.api import PlaceController
    from image_guided_ptz.session import Session

    demo = _demo_module()
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "sim_setup"
        session_mod.SESSIONS_DIR = Path(tmp) / "sessions"
        demo.build(data)
        rig = demo.sim_rig()
        rec = Recorder(rig.frames, rig.sim_camera)
        rig.frames = rec
        original_pulse = Session.pulse

        def pulse(self, *a, **kw):
            note = str(kw.get("note") or "")
            for key, caption in CAPTIONS:
                if key in note:
                    rec.phase = caption
                    break
            return original_pulse(self, *a, **kw)

        Session.pulse = pulse  # type: ignore[method-assign]
        ctl = PlaceController(data, rig=rig)
        kf = min(ctl.runner.m.keyframes, key=lambda k: abs(k.pan - 22.0) + abs(k.tilt + 12.0))
        ctl.add_place_at_pose("Demo", kf.pan, kf.tilt, 2.5, interval_min=None, dwell_s=0.0)
        ctl.go_home()
        place = ctl.list_places()[0]
        rec.on = True
        res = ctl.go_to("Demo")
        rec.on = False
        ctl.close()
        world = rig.sim_camera.world
        hfov = rig.sim_camera.params.hfov_wide_deg
        # place drawn at its true pose: map pose + the map origin's true offset
        frames = rec.frames
        print(f"place pan={place['pan']:.1f} tilt={place['tilt']:.1f} zoom={place['zoom']:.2f} error={res.get('error')} hit={res.get('hit')} seconds={res.get('seconds'):.0f} frames={len(frames)}")
        # smooth playback: poses between two recorded frames are interpolated (zoom in log)
        poses: list[tuple[tuple[float, float, float], str]] = []
        for (_, a, _), (_, b, phase) in zip(frames, frames[1:]):
            for i in range(args.substeps):
                f = i / args.substeps
                poses.append(((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]),
                               math.exp(math.log(a[2]) + f * (math.log(b[2]) - math.log(a[2])))), phase))
        poses.append((frames[-1][1], frames[-1][2]))
        step = max(1, math.ceil(len(poses) / args.max_frames))
        poses = poses[::step]
        target = (place["pan"], place["tilt"], place["zoom"])
        crop = (-80.0, 80.0, -45.0, 20.0)
        out = [compose(world, pose, phase, target, hfov, args.width, crop) for pose, phase in poses]
        final = (res.get("final") or {}).get("residual_fov") or 0.0
        out += [compose(world, poses[-1][0], f"arrived: residual {100 * final:.2f} % of the image width", target, hfov,
                        args.width, crop)] * 12
    imgs = [Image.fromarray(cv2.cvtColor(o, cv2.COLOR_BGR2RGB)).convert("P", palette=Image.ADAPTIVE, colors=64)
            for o in out]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=120, loop=0, optimize=True)
    print(f"{path}: {path.stat().st_size} bytes, {len(imgs)} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
