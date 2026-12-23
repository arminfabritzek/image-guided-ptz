# Roadmap

What is planned, and what earlier plans led to. Sections marked "Built" are in the package; everything
else is **not built**. What changed in each version is in the changelog.

## Same results on Linux (done in 0.3.0)

Measured for 0.3.0 with OpenCV 5.1.0 (Python 3.12, numpy 2.5.5, opencv-python-headless 5.1.0.95
everywhere; failed tests, end-stop model camera / motor; tests marked as known failures in
docs/decisions.md, "OpenCV 5", fail as expected and are not counted):

| Platform | camera | motor |
|---|---|---|
| macOS arm64 | 0 | 0 |
| Linux arm64 (container) | 0 | 0 |
| Linux x86_64 (Ryzen desktop) | 0 | 0 |

Until 0.2.1 one setup test failed on x86_64 with an empty zoom table. The cause was not the platform:
the tele stop was recognised only by luck (docs/decisions.md, "0.3.0: the tele stop"). The Linux jobs
now run on every push to the public repository.

Still open: rounding differs between processors and even with the number of threads, so a green run
covers one course of events. With 32 different image noises per version, 2 simulated setups on x86_64
ended with an incomplete zoom table before the fix and 1 after it. That one lacked only the row at
3.8x: no short pulse could be matched there and the small scene had no further measuring spot.

## Target following: next steps

A first version is built (docs/decisions.md, "Target following in the package"):
`follow(box, frame_shape, target_size)`, `no_target()`, the events "target lost"
(after the timeout the camera goes home) and "follow ended", `hold_visit()` /
`release_visit()`, and the priority rule (following takes the patrol over at once,
also on the way to a place; the patrol goes on afterwards; one job owns the camera).
It ran on the real camera in the first daylight test, which led to the safer way home
(docs/decisions.md, "going home: two frames must agree, then tilt up"). Open:

- Numbers from the real camera: how well it keeps the target centred with a real detector,
  with frame latency and coast.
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

## Map and references that improve by themselves (0.4.0)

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
