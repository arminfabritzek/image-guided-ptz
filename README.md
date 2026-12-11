# image-guided-ptz

Send a cheap PTZ camera to named places and patrol them, steered only by what the camera sees.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![Tests (macOS)](https://github.com/arminfabritzek/image-guided-ptz/actions/workflows/tests-macos.yml/badge.svg?branch=main)](https://github.com/arminfabritzek/image-guided-ptz/actions/workflows/tests-macos.yml)

https://github.com/user-attachments/assets/0e5b01ca-880e-492d-8409-ea02990853b5

- **Made for cameras that do not know where they are.** Many low-cost PTZ cameras only do
  "move" and "stop": no position readout, no absolute move, presets you cannot trust. This
  package drives them with short timed pulses and never needs a position from the camera.
- **The image is the position sensor.** A one-time setup builds a panorama map of keyframes.
  Every move is localized on that map and corrected in the image until the view matches.
- **Places and a patrol on top.** Name a view (draw a rectangle or save the current view), then
  visit it on demand or on a schedule, from the command line, a local web page or Python.

## What's next

- **Same results on Linux**: tests pass on macOS only so far; Linux arm64 and x86_64 come next.
- **Target following**: an application with its own object detector sends one box per frame,
  and the camera moves and zooms to keep it centred.
- **Safer recovery**: fix a division by zero seen once while moving to a keyframe, and add a bounded
  "tilt up until the map matches" fallback for going home.
- **Smaller zoom steps** when zooming out, so every image pair stays easy to align.
- **Maps that grow with the seasons**, so the camera finds its way through leaves, snow and light.

## Quick start

Works with cameras that speak the ONVIF PTZ protocol (`ContinuousMove` and `Stop` are enough).

```bash
git clone https://github.com/arminfabritzek/image-guided-ptz && cd image-guided-ptz
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'
cp .env.example .env                          # camera address, port, user, password
.venv/bin/image-guided-ptz setup --data-dir ~/ptz-data/cam1           # about 40-80 min, daylight
.venv/bin/image-guided-ptz places --data-dir ~/ptz-data/cam1 serve    # http://127.0.0.1:8765
```

No camera at hand? `.venv/bin/pytest` runs everything against the simulator, and
`.venv/bin/python examples/sim_places_demo.py` serves the web page on a simulated setup.

From Python:

```python
from image_guided_ptz.api import PlaceController

cam = PlaceController("~/ptz-data/cam1")
cam.add_listener(lambda ev: print(ev["place"], ev["hit"]))   # after every visit
cam.go_to("Gate")                                           # blocks until the visit is done
cam.start_patrol(); ...; cam.stop_patrol(); cam.close()
```

## How it works

```mermaid
flowchart LR
    S["setup<br/>calibrate pulses, range,<br/>keyframe map, home, zoom"] --> M[("keyframe map<br/>+ motion model")]
    P["places<br/>pose, zoom,<br/>reference images"] --> V
    T["patrol<br/>interval, time window,<br/>dwell time"] --> V
    M --> V["visit"]
    V --> L["localize<br/>frame vs map"] --> C["coarse move<br/>timed pulses"] --> A["align<br/>wide reference"] --> Z["zoom<br/>measured in image"] --> F["final check<br/>+ saved frame"]
```

![A simulated visit: coarse move on the map, fine alignment, zoom measured in the image](docs/assets/demo.gif)

<sub>Simulator, not a real camera: the top shows the whole scene with the camera's view (green) and the
place (yellow); the bottom is the camera image. Rendered by `tools/make_demo_gif.py`.</sub>

Details: [docs/how-it-works.md](docs/how-it-works.md).

## Features

- **One setup command**, resumable in chunks: bring-up, pulse calibration, mechanical range,
  keyframe map from scratch, home view, zoom table, self-check, return home.
- **Visual localization**: SIFT features (ORB/AKAZE available), pose graph, global
  relocalization from any view of the map.
- **Places**: create from a rectangle on the overview, from a camera image or from the current
  view; each place keeps a wide and a zoomed reference image.
- **Patrol**: per-place interval, optional time window and dwell time; goes home when nothing is due.
- **Interfaces**: CLI (`image-guided-ptz`), a local web page (stdlib only, no password, binds to
  127.0.0.1), and a Python API with visit events that carry the frame as a numpy image.
- **Safety first**: every pulse is at most 2 s with a stop in `finally`; a settled check after each
  pulse; motion we did not command aborts the session; end stops are found in the image; darkness
  stops the camera; every session returns to where it started. Credentials are never logged.
- **Simulator**: procedural scene, virtual clock, gear slack, coast, end stops, speed noise and
  zoom-dependent speed; all tests run against it (two end-stop models).

## Known limits

- **Tested on one camera model** (SV3C, 10x zoom) at one site. Other cameras are untested.
- **Daylight only.** Matching fails below a mean brightness of about 40; sessions stop at 25.
- **Weather.** Heavy rain or snow can make the final zoom check fail (one miss in five visits
  during snowfall).
- **Zoomed places are slower and less certain.** Wide places took about 40 s per visit,
  zoomed places (2-3x) 55-90 s. Zoom relies on the zoom table measured during setup.
- **Large zoom steps are marginal.** Aligning two images about 2x apart in zoom works only
  just: in the simulator it needs a second capture even on a Mac (match quality 0.62), and on
  x86_64 it fails. Smaller zoom steps are on the [roadmap](docs/roadmap.md).
- **Tests are verified on macOS arm64 only.** The simulator pipeline is sensitive to tiny
  rounding differences; on Linux (arm64 and x86_64) a few setup and zoom tests fail. Real-camera
  runs so far were driven from a Mac; Linux (e.g. a Raspberry Pi) is untested.
- **Setup takes 40-80 minutes** of camera time; the zoom part measures one level per chunk.
- **The map is not updated yet.** It survived one night and a change of light, not seasons.
  Repetitive structure (railings, fences) can misplace single keyframes.
- **Small things:** the web page is in German; without `IMAGE_GUIDED_PTZ_HOME` the `data/` and
  `.env` paths are resolved inside the source tree; not on PyPI yet.

## Documentation

- [docs/how-it-works.md](docs/how-it-works.md): motion, vision, setup stages, places, safety
- [docs/decisions.md](docs/decisions.md): decisions made while moving the code into this package
- [docs/roadmap.md](docs/roadmap.md): Linux, maps across seasons, target following, faster setup and more

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Parts originate from
[WatchMyBirds](https://github.com/arminfabritzek/WatchMyBirds) by the same author.
Not affiliated with ONVIF, Inc.
