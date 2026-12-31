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
- **Target following.** An application with its own object detector sends one box per frame;
  the camera zooms in, leaves a target near the middle alone, and goes home when the target is gone.

## What's next

- **Numbers from a real camera for the calmer following of 0.5.0**, with real animals or people, and the rest of 0.4.0 there:
  much of it ran only on the simulator and on recorded pictures (see Known limits).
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
- **Maps that improve themselves** (off by default): ordinary drives and visits add views in another light or
  weather, and every one of them can be taken back. The gain is small (about 2 more of 100 recorded pictures were
  found), and it does not bridge the step from autumn to snow. New, not yet tested on a running camera:
  [docs/map-learning.md](https://github.com/arminfabritzek/image-guided-ptz/blob/main/docs/map-learning.md).
- **A focus of its own for a place**, for cameras whose autofocus goes for the background (new, so far
  only tested on the simulator).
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

- **Tested on one camera model** (SV3C, 10x zoom) at one site. Other cameras are untested.
- **Not everything ran on the real camera.** 0.3.0 was tested there on 26 December 2026,
  with wide views only: fast drives, stopping, the way home and one patrol round. An earlier state of 0.4.0 ran
  there on 27 December: following with the map, places, patrol and Stop passed. The code of 0.4.0 ran there on
  28 December: the zoom measurement of the setup was repeated (complete up to 3.7x, 21 minutes), five of five visits to
  zoomed places (1.6x to 2.6x) hit within 1.2 % of the picture width, Stop while driving and while zooming, and the
  way home. Only in the simulator so far:
  finding the end of the zoom range, the second try after a wrong zoom, refusing a place that drifted
  away or cannot show its spot, not steering on a wrong match after the zoom, maps all the way round, and
  gear slack at the start of a session. The final rule for the start view was checked on recorded maps.
  The calmer following of 0.5.0 ran there on 30 December with a thing that stands still and a jumping box (60 s before
  and after the change, see the changelog), and on 31 December with simulated targets that sit, walk and leave: a box on a
  stored path in the real picture (docs/decisions.md, "On a real camera"). No real animal or person was followed yet.
  New in 0.4.0 and not checked one by one on a real camera:
  - following with a known start (`start=`) and with `lead=True`;
  - the fast way home after following;
  - the second look, with one more short pulse, before an end stop is reported;
  - refusing zoom matches that contradict the pulse, and more than one extra zoom level in the setup (one ran);
  - repeating a zoom level, or an extra row, that ended in an end stop;
  - leaving out zoom-stage pulses that an end stop cut short;
  - the report of a torn map at the end of the setup;
  - a focus of its own for a place, including how a camera reports its lens and its autofocus;
  - map learning, which was checked with recorded pictures of real cameras, but never on a running one.
- **Daylight only.** Matching fails below a mean brightness of about 40; sessions stop at 25.
- **Weather.** Heavy rain or snow can make the final zoom check fail (one miss in five visits
  during snowfall).
- **Zoomed places are slower and less certain.** Wide places took about 40 s per visit,
  zoomed places (2-3x) 55-90 s, on 28 December 65-139 s (1.6-2.6x). Zoom relies on the zoom table measured during setup.
  Above about 4x, saving a place can be refused (in the simulator about one in fourteen at 5.7x); a second
  or third try usually works. About 1 in 100 places saved there kept a zoom that was 10-40 % wrong.
- **Needs OpenCV 5.1 or newer** (`opencv-python-headless>=5.1,<6`); the tests are not run with OpenCV 4.
- **Simulator tests pass on macOS arm64, Linux arm64 and Linux x86_64.** The badge above stands for Linux;
  every pull request is tested on macOS as well when GitHub has a Mac free, in [its own workflow](https://github.com/arminfabritzek/image-guided-ptz/actions/workflows/macos.yml). Failed tests in 0.4.0, by
  end-stop model (OpenCV 5.1.0; complete runs before the last repair, which changed two test files and no code):

  | Platform | camera | motor |
  |---|---|---|
  | macOS arm64 | 0 | 0 |
  | Linux arm64 (container) | 0 | 0 |
  | Linux x86_64 (Ryzen desktop) | 0 | 0 |

  Rounding differs between processors, and the simulator turns that into slightly different runs. With
  other image noise (0.3.0), 1 of 32 simulated setups on x86_64 ended without the 3.8x row of the zoom table; the
  setup says so and `--redo-zoom` repeats the measurement. Real-camera setups so far were driven from a
  Mac, drives and patrols also from Linux x86_64. A Raspberry Pi with a real camera is untested.
- **Plain views.** A plain wall gives no localization; the camera then does not move on a guess
  and may stop short of a target there.
- **A map can be bent without anybody being told.** In a map of the real camera two neighbouring parts were joined
  about 10 deg wrong. The first move across that zone ended up to 18 deg off; the picture then corrected it, and
  every drive arrived. A new setup may help. The end of the setup names it; it is not repaired.
- **Corrections at about 4x zoom can take longer** on a camera that does not turn slower when zoomed in: its tilt speed
  is measured only roughly there. Seen in the simulator only.
- **Setup takes 40-80 minutes** of camera time; the zoom part measures one level per chunk.
- **`fill_gaps` can start towards the next gap from an old position** when its last step moved the camera. It may then
  lose the position or measure its drives wrong; in the simulator it always came home. Only with learning switched on.
- **After following, the way home can end slightly zoomed in** (up to about 1.05x), when the zoom was estimated that low.
- **Going back to 0.3.0 loses the focus of the places** as soon as 0.3.0 saves a place. Keep a copy of the data folder.
- **The map stays as the setup made it, unless you switch learning on.** It survived one night and a change of
  light, not seasons. Learning adds little and does not bridge the step from autumn to snow: then make a new setup.
  Repetitive structure (railings, fences) can misplace single keyframes.

## Development

```bash
git clone https://github.com/arminfabritzek/image-guided-ptz && cd image-guided-ptz
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -n 4               # everything runs against the simulator
```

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
