# How it works

image-guided-ptz steers PTZ cameras whose only usable motion command is
"move continuously, then stop": the speed parameter may be ignored, there is no
position readout, `AbsoluteMove` may be missing, `RelativeMove` may run to the
end stop and presets may be unreliable. It works with cameras that speak the
ONVIF PTZ protocol (`ContinuousMove` and `Stop`) and with the built-in simulator.

## Motion: timed pulses

Every move is `ContinuousMove` + sleep + `Stop`, at most 2 s, wrapped in
`try/finally` with a stop (3 retries) and signal handlers. A per-axis motion
model (speed, dead time, gear slack for reversals, zoom-dependent speed and a
fixed extra step per pulse when zoomed in) turns an angle into a pulse length.
After every pulse a settled check waits until two frames agree, judged on the
stable majority of the image so a swinging object does not block it.

## Position: vision

- Classic features (SIFT by default; ORB available) and homographies
  under a pure-rotation pinhole model.
- A keyframe map at the widest zoom with a pose graph gives map coordinates:
  pan relative to the start view, tilt as elevation.
- Global relocalization matches a frame against all keyframes; local
  localization uses a prior pose.

## Setup: one command

```bash
image-guided-ptz setup --data-dir ~/ptz-data/cam1
```

The setup takes the camera's start direction as the home view, so point the
camera at the view you want to come back to before the first run. Stages, in
order (an interrupted run continues at the next call; a failed stage is
retried once after the camera was brought back):

| Stage | What it does |
|---|---|
| bring-up | connect, frames, one pulse per axis and direction, capabilities |
| calibrate | timing, motion model per axis and direction, gear slack, focal length |
| range | mechanical pan/tilt limits found in the image |
| map | keyframe map from scratch over the reachable range |
| home | home view: start direction, upper tilt stop, widest zoom |
| zoom | zoom range and pan/tilt speed at several zoom levels, at a calm spot away from home |
| localization | leave-one-out relocalization on the map |
| self-check | visual goto to several targets, relocalization from a random pose |
| return home | back to the home view |

Useful options: `--max-seconds` (pause before a stage that would not fit),
`--new-home` (the current view becomes home), `--redo-zoom` (repeat only the
zoom stage), `--skip-zoom` (leave the zoom stage out: map and wide places are ready
earlier, zoomed places stay blocked until `--redo-zoom`, exit code 5). `image-guided-ptz set-home --data-dir D` changes the home view
later. Exit codes: 0 PASS, 2 FAIL, 3 paused, 4 not at the home view,
5 zoom table incomplete.

## Places

A place is a map pose, a measured zoom, a reference image at that zoom and one
at the widest zoom, plus an optional dwell time, interval and time window.
Places live next to the map in the data directory (`places.json`, `places/`,
`visits/`, `patrol_state.json`).

```bash
D=~/ptz-data/cam1
image-guided-ptz places --data-dir $D serve                       # web page, http://127.0.0.1:8765
image-guided-ptz places --data-dir $D add --name Gate --overview-rect 1180 160 1300 228 --interval-min 60
image-guided-ptz places --data-dir $D add --name Here --here --interval-min 0   # current view, on demand only
image-guided-ptz places --data-dir $D visit --name Gate
image-guided-ptz places --data-dir $D home
image-guided-ptz places --data-dir $D patrol --max-seconds 480
image-guided-ptz places --data-dir $D summary
```

Creating from a rectangle: the centre becomes the direction, the rectangle's
size the zoom (the whole rectangle stays in the image). The reference may be up
to about 13 % wider than asked but at most 3 % tighter; a rectangle that asks
for less zoom than that becomes a wide place at 1.00x, and the CLI and web page
say so.

A visit: zoom out if the view is not wide, global localization, coarse legs at
the widest zoom, alignment against the place's wide reference, closed-loop zoom
(measured in the image after every pulse), a short alignment against the zoomed
reference, a final check and one saved frame. A visit is a **hit** when the
target lies in the central half of the image and is aligned (residual at most
3 % of the image width, zoom within 10 %).

## Patrol

The patrol visits places by their schedule (interval, optional time window,
dwell time). When nothing is due the camera waits at home. It stops after three
failed visits in a row or when the light gets too low, and it can be stopped
and resumed at any time. Ctrl-C stops the camera and drives home; a second
Ctrl-C stops that too.

## Python API

```python
from image_guided_ptz.api import Busy, PlaceController

cam = PlaceController("~/ptz-data/cam1")
cam.add_listener(lambda ev: print(ev["place"], ev["hit"], ev["frame"]))  # ev["frame_image"]: numpy BGR
cam.list_places(); cam.go_to("Gate"); cam.go_home(); cam.current_pose()
cam.start_patrol(); ...; cam.stop_patrol(); cam.close()
```

Only one camera action runs at a time; a second one raises `Busy`.

### Fast drive

A visit stops, waits and matches after every pulse. When the caller already knows where
the still camera looks, `go_to_pose(pan, tilt, start=(pan, tilt))` is much shorter:

1. The whole way is planned before the first pulse and cut to the area the map covers,
   with 10 % reserve for a drive that runs too far.
2. The pulses follow each other without waiting, pan first, then tilt. Each one keeps
   the driver's length limit and ends with its own stop, so a lost connection never
   leaves more than one pulse running.
3. One look at the end, searched only near the expected pose, and at most one correction.
4. `ok` is true only if the picture shows a pose within 2 degrees of the target.

How far the camera really turns compared with the motion model is learned per direction
from every longer move and kept in `drive_gain.json` in the setup folder.
`drive_progress()` tells during the drive where the camera should be by calculation.
`go_home(start=...)` uses the same drive and then one alignment on the home picture; if
that is not within the return tolerance, the careful return follows. It rests nearly as exactly as the careful one,
about half a degree on 400 px pictures (`residual_deg`). All other actions
now look near the last known pose first and search the whole map only if that fails;
`expect_pose(pan, tilt)` gives them that hint.

### Following

One call to `follow()` per analysed frame; it never blocks. What the caller knows makes it better:

- `age_s`: how old the picture is by now (stream delay plus detection). Boxes from before the camera stood
  still are then left out exactly.
- `start=(pan, tilt, zoom)`: where the camera looks when following starts. Only if you are sure: following
  sizes its pulses by the zoom and does not check it. After somebody else moved the camera call
  `forget_pose()` instead.

How it steers, box by box:

1. If the target is too small and its whole box would stay inside the picture after zooming in, it zooms in. The
   target need not be centred for that. A target that moves needs more room, by how fast it went lately.
2. Else, if the centre of the box is outside the calm zone (0.2 of the picture per axis), it turns until the box is
   within 0.04 of the centre. Inside the calm zone it does nothing.
3. After every pulse it measures in the picture how far the camera turned, and sizes the next one by that.

With several boxes in one frame pass the one that `nearest_box()` names, not the one with the best score.

`FollowConfig(lead=True)` aims ahead of a target that moves steadily. It is off: targets that hop, as small animals
mostly do, then have the wanted size less often (docs/decisions.md, "following moving targets").

With an incomplete zoom table following zooms in only as far as was measured; `follow_started` then has `zoom_max`
and `zoom_limited` (the reason).

Events: `follow_started`, `target_given_up` (following is over and the camera now drives home: nothing seen for
`lost_timeout_s`, but also after `stop_following()` or an error, see `reason`),
`target_lost` (it is home, with the result of the way back) and `follow_ended`.

### A focus of its own for a place

`find_focus(place, rect)` drives to the place, moves the focus once from near to far and stores the position
at which `rect` (fractions of the picture) is sharpest. Every later visit checks the view first, with the
autofocus on, then sets that focus; `ev["focus"]` tells the sharpness before and after. The autofocus is
switched back on before the camera drives anywhere else, and before `current_pose(measure=True)` looks at the
scenery. `focus_held_or_owed` is true until the camera has confirmed that; do not learn from pictures meanwhile.
A camera that accepts "autofocus on" three times in a row without ever reporting it is believed from then on: the
event `autofocus_unconfirmed` (with `commands`) comes once. Requests that fail do not count. Listen with
`cam.add_listener(fn, events=("autofocus_unconfirmed",))`.

Some cameras focus again by themselves although the autofocus is off. So while a patrol stays at the place
the sharpness of `rect` is watched; if it stays clearly lower for a while, the stored focus is set again, at
most once in 15 minutes per place. If most visits of a day need that, the focus of this place is no longer
set and the place shows a note.

### Automatic map improvement

A map is made in one season and one light. With `set_map_learning(True)` it adds further
views by itself; the setup's own pictures always come first and are never changed. API and
results: [map-learning.md](map-learning.md).

1. **A look is considered** when the setup map knows the view clearly worse than usual, or
   not at all. The setup map must confirm its position: one strong match, two different
   views that agree, or one measured step from a picture it located in the last half hour;
   and the calculated movement has to agree. The matching points must lie over at least half
   of the picture's width, so that one large object that was moved cannot tell a wrong
   direction. Never through a view that was itself learned.
   Dark, washed-out, blurred and moving pictures are refused.
2. **It waits.** One picture alone never changes the map.
3. **A second look at least ten minutes later**, located without it and turned a little, must
   show the same scene at the same position. The setup map has to locate both looks
   itself, or one of them by a strong match. Only points that moved along with the scene are
   kept: not an animal that has gone, not drops on the lens, not burnt-in text.
4. **It answers only where the setup map is silent**, or says the same more exactly, and only
   near the calculated position. One that contradicts a strong match of the setup map is
   taken out again.

Places and the home view get further reference pictures in the same way. Spots the camera
reaches but cannot locate are listed (`map_areas()`): `gap`, or `not_locatable`, plain ground
that stays marked. `fill_gaps()` closes gaps right beside the known part of the map; one
further out needs a new setup.

While the lens is held at the focus of a place, or the autofocus is not confirmed to be back, nothing is learned
and `fill_gaps()` refuses; learned views are still used. What a drive from a learned view says about the camera's
speed is not kept, because the view may be taken back.

## Safety

- Credentials only from a gitignored `.env`; never printed, logged or written
  to reports. They are only sent to the configured host, even if the camera
  advertises other addresses.
- Dangerous ONVIF operations (RelativeMove, AbsoluteMove, presets, home
  position, focus/imaging) are not in the client; a test checks this. Focus
  commands are in a separate client that is created only for a place with a
  focus of its own.
- Every session: stationarity check, start frame on disk, a journal of every
  pulse (written before it is sent) and a visual return to the start view at
  the end. `image-guided-ptz return-home` recovers after a crash.
- An external-motion guard compares a fresh frame with the last settled frame
  before each pulse; motion we did not command aborts the session.
- End stops are detected in the image and backed off. Darkness (mean grey
  below 25) is a hard stop.

## Files and paths

One folder holds the camera settings (`.env`), session journals (`data/sessions/`) and reports
(`reports/`). `image-guided-ptz paths` shows it. The first rule that fits decides:

1. `IMAGE_GUIDED_PTZ_HOME`, if it is set.
2. A source checkout uses the checkout itself.
3. An installed package uses the data folder of the user: `~/.local/share/image-guided-ptz` on Linux
   (or below `XDG_DATA_HOME`), `~/Library/Application Support/image-guided-ptz` on macOS.

Before 0.3.0 an installed package without the variable wrote into its Python environment
(`lib/python3.12/data`). Such files are still used, with a warning, until the folder of rule 3 exists.
If another folder is in use while files are still there, a warning and `image-guided-ptz paths` name both.
To move, stop the program and move `data/`, `reports/` and `.env` there.

- `.env`: `PTZ_HOST`, `PTZ_ONVIF_PORT`, `PTZ_USER`, `PTZ_PASSWORD`, optional `PTZ_RTSP_URL` without
  credentials. The same names work as environment variables.
- The map, calibration and places of a setup live in the folder given with `--data-dir`.

## Diagnostic commands

The lower-level stages stay available for measuring a new camera:
`bringup`, `calibrate`, `range`, `map`, `localize`, `goto`, `benchmark`,
`zoomcheck`, `paramcheck`, `restore`, `define-view`, `settle-report`. Add
`--sim` before the command to run against the simulator, e.g.
`image-guided-ptz --sim benchmark --trials 4`.

## Simulator

`SimulatedDriver` renders a procedural panorama with a virtual clock, coast,
gear slack, end stops, speed noise and optional zoom-dependent speed per axis.
Two end-stop models are tested: `PTZ_SIM_END_STOP=camera` (default) and
`PTZ_SIM_END_STOP=motor`.
