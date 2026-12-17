# Roadmap

v0.1 was a migration: the code moved out of a private test bench into this
package with its behaviour unchanged. v0.2 adds target following, safer motion (no
move on a single localization, long moves in parts, a bounded tilt-up search on the
way home) and OpenCV 5.1. Sections marked "Built" describe what v0.2 contains;
everything else below is planned, **not built**.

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

Measured with OpenCV 5.1.0 (Python 3.12, numpy 2.5.5, opencv-python-headless
5.1.0.95 everywhere; failed tests, end-stop model camera / motor; the two tests marked
as known failures in docs/decisions.md, "OpenCV 5", fail as expected everywhere and
are not counted):

| Platform | camera | motor |
|---|---|---|
| macOS arm64 | 0 | 0 |
| Linux arm64 (container) | 0 | 1 |
| Linux x86_64 (Ryzen desktop) | 3 | 7 |

Order:

1. ARM Linux green: one setup (motor model) ends with an incomplete zoom table
   (levels from 1.8x missing). Then turn the ARM jobs back on per push.
2. x86 Linux green, together with the 2x zoom step, which needs the real camera:
   - Creating a place at the map edge with 3x (two tests, both models): the first
     zoom step (about 2.5x) matches nothing, 0.92 (ln) of the zoom stays unmeasured,
     so the place is refused instead of saved at a wrong zoom.
   - Incomplete zoom tables (levels from 1.8x missing): camera one setup test, motor
     four setup tests (one of them in `test_setup_zoom_spots`).
   - Motor: the tilt speed at 3x measures 0.22 where the test expects 0.15 +- 35 %.

Cause, as far as measured: the simulator renders with float32 trigonometry and OpenCV
is not bit-exact across platforms, so the features differ slightly; that tips decisions
that sit close to a limit. None of these is a crash. The suites print pass/fail only,
no further numbers.

## Target following: next steps

A first version is built (docs/decisions.md, "Target following in the package"):
`follow(box, frame_shape, target_size)`, `no_target()`, the events "target lost"
(after the timeout the camera goes home) and "follow ended", `hold_visit()` /
`release_visit()`, and the priority rule (following takes the patrol over at once,
also on the way to a place; the patrol goes on afterwards; one job owns the camera).
Tested on the simulator only. Open:

- A real-camera test (box from a real detector, frame latency, coast).
- Search after a loss: a few short pulses along the last target motion and one
  zoom-out before the timeout, or hold still as now.
- Going home after a loss uses the map-based return, which takes longer than a camera
  preset; measure it on the real camera.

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

## Map and references that grow with the seasons (v0.3)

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

Built after the OpenCV 5.1 decision (docs/decisions.md, "smaller zoom steps when
zooming out"); the real-camera run is part of the first daylight camera test. The
proposal as it was:

- What: `zoom_to_stop` sends fixed 1.5 s zoom pulses. Size each pulse from the
  calibrated zoom rate so that one step changes the zoom by at most about 1.4x
  (|ln| <= 0.35), with the 1.5 s pulse as the upper limit; the end-of-zoom rule
  (two steps below 0.4 %) stays.
- Why: every image pair of the chain then stays well inside what feature
  matching handles, the start zoom no longer depends on a marginal match, and
  the x86_64 Linux failures that come from this step should go away without
  touching any threshold.
- Size: small in code (one function, about 20 lines, plus a simulator test that
  checks the step size), but it changes real camera behaviour: about twice as
  many zoom pulses on the first zoom-out (roughly 10-20 s more per session
  that starts zoomed in). Needs one real-camera run before it lands.

## Fallback for going home: tilt up until the map matches

Going home zooms out and localizes globally; when that fails it gives up. In a
real-camera session the camera got lost at views of almost no texture near or
below the map's lower edge, and once going home failed with every map. Three times
it came back by zooming out fully and tilting up in short pulses until the map
localized again (two to six pulses), then going home as usual.

Built after the first daylight camera test (docs/decisions.md, "going home: two
frames must agree, then tilt up"), together with the rule that two frames must agree;
the real-camera runs are in that section. The proposal as it was:

- What: in the map-based return (`restore_from_home_file`, used by the places'
  "go home" and the patrol), when global relocalization at the wide stop fails:
  up to six tilt pulses of about a third of the image height each, direction from
  the last known pose (up when it was in the lower half of the map or unknown),
  localize after each settled pulse, and continue the normal return as soon as
  one localizes. Every pulse goes through the session (bounded, stop in
  `finally`); a cancel stops it like any other pulse. If all pulses fail, the
  result says so and the camera stays where it is (no further search).
- Why: it is the manual recovery that worked three times out of three on the
  real camera, and the case it covers (lost below the map) is where the camera
  ends up after a failed move to a low-texture view.
- Size: medium, about 60-100 lines in `stages/restore.py` plus a simulator test
  that starts below the map's lower edge on a plain area (the simulator already
  has plain sectors). Behaviour changes only where the return fails today.
  Then one real-camera test.

Suggested order: the fallback first (it acts only where going home fails today,
so the risk is low), then the smaller zoom steps together with the x86_64 work.

## Decided: one inlier minimum for localization (15 or 25)

`localize()` accepts a pose from 15 inliers (its default `min_inliers`); the setup
(`RELOC_MIN_INLIERS`) and map extension (`MIN_LOC_INLIERS`) ask for 25. With OpenCV
5.1 a map-extension test showed what 15 allows: a view that shared only a 4 deg strip
with the map localized with exactly 15 inliers at a pose 3 deg off (and zoom 1.24
instead of 1.0). Raising the default to 25 would change the package's behaviour on
the real camera: a real place visit in snow already failed with 15 matching points,
so 25 could turn more visits in poor light or snow into misses. Decided after the
first daylight camera test: stays at 15, see docs/decisions.md ("the inlier minimum
stays at 15").

## Noted after the first daylight camera test (not started)

- Zoom steps of at most about 1.4x also for visits and the setup's zoom levels (now
  only when creating a place); the follow takeover and zoom-speed tests depend on the
  current steps and would need a look.
- A place is saved from a single localization of the aligned view (`create`, "current
  view"); no move depends on it, but the stored pose would profit from two agreeing
  frames too.
- Paired frames across seasons: drive pose to pose in short moves; plain views (a
  plain wall) give no localization and once faked an end stop through gear take-up
  after a reversal; such poses are better skipped from the map's texture.
- Map extension and the setup self-check still compute pan moves with `wrap_deg`
  (short way round); they move within one map region, but `goto.pan_delta` would be
  the safe choice there too.
- `goto.pan_delta` treats a map that spans 360 deg (with half an image each side) as
  endless pan. A camera with stops and more than about 320 deg of pan would still get
  the short way round into its stop; the range stage measures `pan_endless`, the map
  could carry it.
- Single localizations that still lead to a move: the setup self-check
  (`setup.py`, random poses) and map extension (the map is built there; a wrong match
  is caught by the keyframe check), and the return home of the `goto` command
  (`map_return_home`: one localization, then a goto). Places, follow start and views
  store or size from a single localization but do not move on it.
- Camera test of a pan move over 180 deg in parts: the legs through views with
  enough texture were confirmed by two frames; after a later leg three frames with
  26-35 inliers lay 4-14 deg off and disagreed, so the move stopped short of a target
  with little image content, as intended. On a camera whose pan range is not much
  wider than 180 deg, such a move starts or ends near a pan end; where those ends show
  little image content, the map gives no position there.
- The end-stop check of a move compares the image shift with the prediction; right
  after a direction reversal (gear take-up) and at plain views it can report a false
  end stop. It stops safely, but a second check before calling it an end stop would
  avoid aborts.

## Smaller open points from the migration

- Default data location: without `IMAGE_GUIDED_PTZ_HOME`, `data/`, `reports/`
  and `.env` are resolved relative to the source tree (as in the test bench).
  An installed (non-editable) package should get a better default.
- The web page and some messages are in German. An English page (or a
  language switch) is open.
