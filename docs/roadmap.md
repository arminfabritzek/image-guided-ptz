# Roadmap

What is planned, and what earlier plans led to. Sections marked "Built" are in the package; everything
else is **not built**. What changed in each version is in the changelog.

## Same results on Linux (done in 0.3.0)

Measured for 0.3.0 and again for 0.4.0 (Linux arm64 on an earlier state of it), with the same result, with
OpenCV 5.1.0 (Python 3.12, numpy 2.5.5, opencv-python-headless 5.1.0.95 everywhere; failed tests, end-stop model camera / motor; tests marked as known failures in
docs/decisions.md, "OpenCV 5", fail as expected and are not counted):

| Platform | camera | motor |
|---|---|---|
| macOS arm64 | 0 | 0 |
| Linux arm64 (container) | 0 | 0 |
| Linux x86_64 (Ryzen desktop) | 0 | 0 |

Until 0.2.1 one setup test failed on x86_64 with an empty zoom table. The cause was not the platform:
the tele stop was recognised only by luck (docs/decisions.md, "0.3.0: the tele stop"). The Linux jobs
now run on every pull request and on `main`.

Still open: rounding differs between processors and even with the number of threads, so a green run
covers one course of events. With 32 different image noises per version, 2 simulated setups on x86_64
ended with an incomplete zoom table before the fix and 1 after it. That one lacked only the row at
3.8x: no short pulse could be matched there and the small scene had no further measuring spot. In the campaign of
0.4.0 (docs/campaign/0.4.0.md) the table was full in 50 and 48 of 50 setups (end-stop model camera and motor) and in 17
and 16 of 17 on another processor or number of threads; 0.3.0 had 50, 49, 17 and 17 (docs/decisions.md, "the campaign
next to the released 0.3.0"). 0.5.0 (docs/campaign/0.5.0.md) has the numbers of 0.4.0.

## Target following: next steps

A first version is built (docs/decisions.md, "Target following in the package"):
`follow(box, frame_shape, target_size)`, `no_target()`, the events "target lost"
(after the timeout the camera goes home) and "follow ended", `hold_visit()` /
`release_visit()`, and the priority rule (following takes the patrol over at once,
also on the way to a place; the patrol goes on afterwards; one job owns the camera).
It ran on the real camera in the first daylight test, which led to the safer way home
(docs/decisions.md, "going home: two frames must agree, then tilt up"). Following with the map passed on a real camera
with a state of 0.4.0 (`97ba99f`, December 2026). Open:

- Numbers from the real camera: how well it keeps the target centred with a real detector,
  with frame latency and coast.
- Leading a moving target, the known start and the faster way home are built
  (docs/decisions.md, "After 0.3.0: following moving targets") and need such numbers, too.
- Not built: a search after a loss. Measured there; it brought nothing. Following only zooms out once.
- The calm zone, the learned turn and the early zoom (docs/decisions.md, "After 0.4.0: following keeps the camera calm")
  were made after a recording of a real camera. They ran there with a thing that stands still and a jumping box, and with
  simulated targets that sit, walk and leave; real animals or people are open.

## Finer measuring where the speed jumps, a focus per place

Built after 0.3.0 (docs/decisions.md, "After 0.3.0"). The zoom measurement passed on a real camera (docs/decisions.md,
"0.4.0: what ran on a real camera"). The focus per place was tested on the simulator only; a real camera has to
confirm it.

## Faster setup

The setup already measures several zoom levels per time part. Planning the parts by the measured time of the
levels was tried and saved nothing (docs/decisions.md, "more zoom rows where the speed jumps"). 0.4.0 shortens the waits
and the searches (docs/decisions.md, "a shorter setup"). On a real camera the zoom measurement took 21 instead of 37 minutes; the other
stages ran on the simulator only. What is left is the number
of pulses: about 45 for each zoom level.

## Map and references that improve by themselves (0.4.0)

Built in 0.4.0 (docs/map-learning.md; docs/decisions.md, "After 0.3.0: automatic map improvement").
Checked with recorded pictures and the simulator, not yet on a running camera. Open:

- A run on a real camera over several weeks.
- A place or home view covered by snow overnight, so that its picture no longer matches at
  all, gets no new reference by itself; it has to be saved again.
- A map from autumn still locates only few views after a night of snow. Learned views may not
  help to place further ones, so a real change of season needs a new or extended setup.

## Smaller zoom steps when zooming out (built)

How it was: the first zoom-out of a session measured the start zoom from a chain of image
pairs. One pulse could change the zoom by about 2x, and two images that far apart
align only just: in the simulator the step needed a second capture on arm64
(match quality 0.62) and failed on x86_64. Shorter zoom pulses keep each pair well inside what feature matching
handles. 0.4.0 zooms out in one series again where nobody needs the exact start zoom (docs/decisions.md, "fewer waits
on the way").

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

## Fallback for going home: tilt up until the map matches (built)

How it was: going home zoomed out and localized globally; when that failed it gave up. In a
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
- Single localizations that still lead to a move: map extension (the map is built there; a wrong match
  is caught by the keyframe check), and the return home of the `goto` command
  (`map_return_home`: one localization, then a goto; the setup falls back on it). The setup self-check takes two
  agreeing frames since 0.4.0. Places, follow start and views
  store or size from a single localization but do not move on it.
- Camera test of a pan move over 180 deg in parts: the legs through views with
  enough texture were confirmed by two frames; after a later leg three frames with
  26-35 inliers lay 4-14 deg off and disagreed, so the move stopped short of a target
  with little image content, as intended. On a camera whose pan range is not much
  wider than 180 deg, such a move starts or ends near a pan end; where those ends show
  little image content, the map gives no position there.
