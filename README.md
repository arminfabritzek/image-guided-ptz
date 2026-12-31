# image-guided-ptz

Send a cheap PTZ camera to named places and patrol them, steered only by what the camera sees.

[![PyPI](https://img.shields.io/pypi/v/image-guided-ptz.svg)](https://pypi.org/project/image-guided-ptz/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/arminfabritzek/image-guided-ptz/blob/main/LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://github.com/arminfabritzek/image-guided-ptz/blob/main/pyproject.toml)
[![Tests on Linux](https://github.com/arminfabritzek/image-guided-ptz/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/arminfabritzek/image-guided-ptz/actions/workflows/ci.yml)

Demo video (on PyPI, open the link):

https://github.com/user-attachments/assets/0e5b01ca-880e-492d-8409-ea02990853b5

- **Made for cameras that do not know where they are.** Many low-cost PTZ cameras only do
  "move" and "stop": no position readout, no absolute move, presets you cannot trust. This
  package drives them with short timed pulses and never needs a position from the camera.
- **The image is the position sensor.** A one-time setup builds a panorama map of keyframes.
  Every move is localized on that map and corrected in the image until the view matches.
- **Places and a patrol on top.** Name a view (draw a rectangle or save the current view), then
  visit it on demand or on a schedule, from the command line, a local web page or Python.
- **Target following (experimental).** An application with its own object detector sends one box per frame;
  the camera zooms in, leaves a target near the middle alone, and goes home when the target is gone.

## What's next

- **Following proven with real animals and people.**
- **Smaller zoom steps for visits and the setup** (creating a place already uses them).

## Quick start

```bash
pip install image-guided-ptz        # Python 3.12 or newer, macOS or Linux
```

**Without a camera**, on a simulated one:

```bash
image-guided-ptz demo --once        # builds a small map, creates a place and visits it (seconds)
image-guided-ptz demo               # the web page on the same simulated camera, http://127.0.0.1:8766
```

**With your camera.** It has to speak the ONVIF PTZ protocol (`ContinuousMove` and `Stop` are enough).
The package reads its settings from a file named `.env` in its data folder. This command creates the
folder and shows it:

```bash
image-guided-ptz paths --create
```

Write the file `.env` there:

```
PTZ_HOST=192.0.2.10
PTZ_ONVIF_PORT=8080
PTZ_USER=...
PTZ_PASSWORD=...
```

Point the camera at the view it should come back to, then:

```bash
image-guided-ptz setup --data-dir ~/ptz-data/cam1           # about 40-80 min, daylight
image-guided-ptz places --data-dir ~/ptz-data/cam1 serve    # http://127.0.0.1:8765
```

From Python:

```python
from image_guided_ptz.api import PlaceController

cam = PlaceController("~/ptz-data/cam1")
cam.add_listener(lambda ev: print(ev["place"], ev["hit"]))   # after every visit
cam.go_to("Gate")                                           # blocks until the visit is done
cam.start_patrol(); ...; cam.stop_patrol(); cam.close()

# a direction instead of a place, fast: the caller knows where the still camera looks
pose = cam.current_pose(measure=True)["measured"]            # near=(pan, tilt) makes this fast
res = cam.go_to_pose(20.0, -10.0, start=(pose["pan"], pose["tilt"]))
if not res["ok"]:
    ...                                          # not confirmed: use a careful drive
cam.go_to("Gate", start=(pose["pan"], pose["tilt"]))         # the same for a place at the widest view

# following: one call per analysed frame of your own detector
ans = cam.follow((x0, y0, x1, y1), frame.shape, target_size=0.01)  # box in pixels
cam.no_target()                                  # a frame without the target
```

Following starts on the first box, takes over a running patrol or `go_to` visit, ends
after 10 s without a box and returns home (`follow_started`, `target_given_up`, `target_lost`,
`follow_ended` events). The package never knows what the target is.

## How it works

![Setup builds a keyframe map and a motion model. A visit uses them with the saved places: localize, coarse move, align, zoom, final check](https://raw.githubusercontent.com/arminfabritzek/image-guided-ptz/main/docs/assets/how-it-works.png)

![A simulated visit: coarse move on the map, fine alignment, zoom measured in the image](https://raw.githubusercontent.com/arminfabritzek/image-guided-ptz/main/docs/assets/demo.gif)

<sub>Simulator, not a real camera: the top shows the whole scene with the camera's view (green) and the
place (yellow); the bottom is the camera image. Rendered by `tools/make_demo_gif.py`.</sub>

Details: [docs/how-it-works.md](https://github.com/arminfabritzek/image-guided-ptz/blob/main/docs/how-it-works.md).

## Features

- **One setup command**, resumable in chunks: bring-up, pulse calibration, mechanical range,
  keyframe map from scratch, home view, zoom table, self-check, return home.
- **Visual localization**: SIFT features (ORB available), pose graph, global
  relocalization from any view of the map.
- **Places**: create from a rectangle on the overview, from a camera image or from the current
  view; each place keeps a wide and a zoomed reference image.
- **Patrol**: per-place interval, optional time window and dwell time; goes home when nothing is due.
- **Maps that improve themselves** (experimental, off by default): ordinary drives add views in another light or
  weather, and each can be taken back. The gain is small:
  [docs/map-learning.md](https://github.com/arminfabritzek/image-guided-ptz/blob/main/docs/map-learning.md).
- **A focus of its own for a place** (experimental), for cameras whose autofocus goes for the background. Going back to
  0.3.0 loses it as soon as 0.3.0 saves a place: copy the data folder first.
- **Fast drive**: when the caller knows where the camera looks, the whole way is planned at once and
  checked with one look at the end; the careful drive takes over if the picture does not confirm it.
- **Interfaces**: CLI (`image-guided-ptz`), a local web page (stdlib only, no password, binds to
  127.0.0.1), and a Python API with visit events that carry the frame as a numpy image.
- **Safety first**: every pulse is at most 2 s with a stop in `finally`; a settled check after each
  pulse; motion we did not command aborts the session; end stops are found in the image; darkness
  stops the camera; every session returns to where it started. Credentials are never logged.
- **No move on a single localization**: a move needs two frames that agree; long moves go in
  parts with a new localization between; going home tilts up in small steps when the map does
  not match.
- **Simulator**: procedural scene, virtual clock, gear slack, coast, end stops, speed noise and
  zoom-dependent speed; all tests run against it (two end-stop models).

## Known limits

- **Daylight only.** In the dark the camera cannot find its way.
- **Tested with one camera model** (SV3C, 10x zoom), and not with a camera on a Raspberry Pi.
- **The view needs detail.** At a plain wall or in heavy snow the camera may stop short of a place.
- **Zoomed places are slower and less certain**, above all beyond about 4x.
- **After a large change of the view**, such as autumn to snow, run the setup again.

## Development

```bash
git clone https://github.com/arminfabritzek/image-guided-ptz && cd image-guided-ptz
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -n 4               # everything runs against the simulator
```

Failed tests per platform, with the two end-stop models of the simulator:

| Platform | camera | motor |
|---|---|---|
| macOS arm64 | 0 | 0 |
| Linux arm64 (container) | 0 | 0 |
| Linux x86_64 (Ryzen desktop) | 0 | 0 |

A source checkout keeps `data/`, `reports/` and `.env` inside the checkout (`.env.example` is a template).

## Documentation

- [docs/how-it-works.md](https://github.com/arminfabritzek/image-guided-ptz/blob/main/docs/how-it-works.md): motion, vision, setup stages, places, safety, files
- [docs/map-learning.md](https://github.com/arminfabritzek/image-guided-ptz/blob/main/docs/map-learning.md): maps that improve themselves, API and rules
- [docs/decisions.md](https://github.com/arminfabritzek/image-guided-ptz/blob/main/docs/decisions.md): decisions and the measurements behind them
- [docs/roadmap.md](https://github.com/arminfabritzek/image-guided-ptz/blob/main/docs/roadmap.md): what is still open, faster setup and more
- [CHANGELOG.md](https://github.com/arminfabritzek/image-guided-ptz/blob/main/CHANGELOG.md): what changed in each version

## License

Apache-2.0, see [LICENSE](https://github.com/arminfabritzek/image-guided-ptz/blob/main/LICENSE) and [NOTICE](https://github.com/arminfabritzek/image-guided-ptz/blob/main/NOTICE). Parts originate from
[WatchMyBirds](https://github.com/arminfabritzek/WatchMyBirds) by the same author.
Not affiliated with ONVIF, Inc.
