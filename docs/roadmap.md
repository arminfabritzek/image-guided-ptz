# Roadmap

v0.1 is a migration: the code moved out of a private test bench into this
package with its behaviour unchanged. Everything below is planned, **not built**.

## First: same results on Linux

**Required before integrating the package into any application that runs on
Linux, WatchMyBirds included.**

The simulator suites pass on macOS arm64 only. On Linux, rounding differences in
the math libraries lead to slightly different maps (one keyframe more or less)
and a few setup and zoom tests fail. Find where the pipeline turns such small
differences into different decisions and make those decisions robust.

Done when: all simulator suites, under both end-stop models, are green on
Linux arm64 (e.g. a Raspberry Pi) and on Linux x86_64, and the Linux CI jobs
run on every push again and stop being information-only.

## Target following

The caller (for example an application with its own object detector) sends one
box per frame and a target size; the package moves and zooms the camera so the
box stays centred at that size.

- `follow(box, frame_shape, target_size)`: one call per analysed frame.
  `box` is `(x0, y0, x1, y1)` in pixels of a frame of `frame_shape`;
  `target_size` is the wanted box size as a fraction of the frame.
- `no_target()`: the caller saw nothing in this frame.
- Event "target lost, back home": after a timeout without a box the camera
  returns to the home view and the listener gets an event.
- The package must not know what is being followed. The caller decides what a
  target is; the package only sees boxes.

## Extending or holding a visit

A caller can ask to extend the current visit (stay longer at the place) or to
hold it until released, for example while something interesting is in view.

## Priority rule: only one job controls the camera

- Following interrupts the patrol. When following ends, the patrol resumes.
- At any time exactly one job owns the camera; the others wait or are refused
  with a clear "busy" answer.

## Faster setup

Measure more than one zoom level per time chunk, so the zoom part of the
setup no longer needs one chunk per level.

## Finer measuring where values change strongly

Some cameras change their pan/tilt speed in a step between two zoom levels.
Add measuring points where neighbouring levels differ strongly, so the zoom
table does not interpolate across a step.

## Fixed focus per place

Store a focus value per place and set it on arrival, for cameras where the
autofocus hunts at a zoomed place.

## Map and references that grow with the seasons

Keyframe map and place reference images that are refreshed or extended over
time (light, leaves, snow), so relocalization keeps working across seasons.

## Smaller zoom steps when zooming out

The first zoom-out of a session measures the start zoom from a chain of image
pairs. One pulse can change the zoom by about 2x, and two images that far apart
align only just: in the simulator the step needs a second capture on arm64
(match quality 0.62) and fails on x86_64. Shorter zoom pulses (or a smaller
first step) would keep each pair well inside what feature matching handles.
This changes camera behaviour, so it has to be tested on the real camera
before it lands.

## Bug: division by zero while moving to a keyframe

In a real-camera run, `goto_pose` stopped with `ZeroDivisionError: float division by
zero` while moving to a keyframe that looks steeply down at a low-texture area near
the lower edge of the map. The camera stayed zoomed in at a wrong view, and the
following moves and visits failed until it was sent home. The traceback was not
recorded. Reproduce it from the run log (start pose, target keyframe, map) in the
simulator, find the division, and fix it so the move ends with a clear failure
instead of an exception.

## Fallback for going home: tilt up until the map matches

Going home zooms out and localizes globally; when that fails it gives up. In the
same real-camera session the camera got lost at views of almost no texture near or
below the map's lower edge, and once going home failed with every map. Three times
it came back by zooming out fully and tilting up in short pulses until the map
localized again (two to six pulses), then going home as usual. Add this as a bounded
fallback for going home (limited number of pulses, the tilt direction from the last
known pose, stop in `finally`), test it in the simulator first, then on the real
camera.

## Smaller open points from the migration

- Default data location: without `IMAGE_GUIDED_PTZ_HOME`, `data/`, `reports/`
  and `.env` are resolved relative to the source tree (as in the test bench).
  An installed (non-editable) package should get a better default.
- The web page and some messages are in German. An English page (or a
  language switch) is open.
