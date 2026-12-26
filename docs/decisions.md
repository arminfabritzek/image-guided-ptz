# Decisions

Decisions made while moving the code from a private test bench into this
package (v0.1). The rule for v0.1: behaviour unchanged, except one small fix.

## What came over

- The whole package (all stages, places, API, web page, CLI) and its simulator
  tests. The setup lazily uses nearly every stage, and the lower-level stages
  stay useful as diagnostics for a new camera, so nothing was pruned except one
  unused diagnostic module.
- Not copied: measurement data, reports, images, run journals, calibration and
  places files, internal notes, helper scripts with machine-specific paths.
  The git history starts fresh.

## Renames

- Package of the test bench -> `image_guided_ptz`, command `ptz-bench` ->
  `image-guided-ptz`. The Python API keeps its names (`PlaceController`).
- No "ONVIF" in the package name; the docs say "works with cameras that speak
  the ONVIF PTZ protocol".

## Comments and test data

- Comments, docstrings and example strings were rewritten to drop references to
  specific test runs, dates, places and people. The technical reasons stay.
  Checked mechanically: the syntax tree of every file, docstrings removed, is
  identical to the test bench except for the items below.
- Test changes are names only, no assertion changed: example place names
  (and the slugs derived from them), test and helper names that named a
  specific scene object, a CLI help example date, a documentation-range IP
  address (`192.0.2.1`) instead of a private one in a test whose result does
  not depend on the address, and a marker comment on clearly fake credentials
  so the privacy check accepts them.

## Paths

- `data/`, `reports/` and `.env` are resolved relative to the source tree,
  as in the test bench; this fits an editable install. The new environment
  variable `IMAGE_GUIDED_PTZ_HOME` moves all three elsewhere. For an installed
  package see "0.3.0: data folder of an installed package".
- The setup records the git commit of the source tree, not of
  `IMAGE_GUIDED_PTZ_HOME`.

## Dependencies

- OpenCV 5.1 or newer 5.x (`opencv-python-headless>=5.1,<6`). The one application
  that uses the package (WatchMyBirds) runs 5.1; testing a second major version
  nobody uses cost a second set of results on three platforms, and green with 4.14
  did not mean green with 5.1 (see "OpenCV 5" below). The suites run with 5.1 only, on
  macOS arm64 (required), Linux arm64 and Linux x86_64. The GitHub workflows install
  5.1.0.95 exactly, so a new 5.x release cannot change a result unnoticed. OpenCV 5 has
  no AKAZE in the main package; `method="akaze"` gives a clear error.
- `pytest` moved from the runtime dependencies into the `dev` extra.

## The one fix: a zoom rounded to 1.00x is reported

Creating a place lets the reference be up to about 13 % wider than requested
(`CREATE_ZOOM_UNDER_LN = 0.12`) and at most 3 % tighter. A rectangle that asks
for, say, 1.09x therefore ends as a wide place at 1.00x without a single zoom
pulse. That stays as it was; what is new:

- The create report carries `zoom_note`, a short warning with the
  requested and the actual zoom, also listed in `warnings`.
- `PlaceController.list_places()` adds `zoom_note` per place (computed from the
  stored request, so older places get it too).
- The CLI prints the place's actual zoom (`zoom.place`) and each warning on
  stderr; the web page shows the zoom with two decimals and the warning under
  the place.

## Privacy check

`tools/privacy_check.py` (stdlib only) runs as a git pre-commit hook
(`git config core.hooksPath .githooks`) and in CI over all tracked files and
the whole history. It rejects images and video (except reviewed README assets
in `docs/assets/`), `.env` files, files over 1 MB, credential- and token-like
strings, private IP addresses and home-directory paths.

## Tests: every test starts with the same simulator noise

The simulator world shared by many tests (`small_world`, created once per test
run for speed) owns the generator for pixel noise, and every rendered frame
draws from it. One test runs on the real clock, so how many frames it renders
depends on machine load. Every later test that used the shared world therefore
saw different noise from run to run, and at least one of them
(`test_return_home_uses_dead_reckoning_without_overlap`) passes or fails
depending on the noise: with the generator advanced by different amounts it
failed in 3 of 12 cases.

Fix, in `tests/conftest.py` only: before each test that uses the shared world,
the noise generator is reset to its seed. A test now sees the same noise
whether it runs alone or inside the whole suite, on a quiet or a busy machine.
No threshold, assertion or simulator parameter changed.

## Tests: the same verdict on every computer

The suite looked at drawn pictures with real matching. The last digits of its numbers differ between
processors and math libraries, and hundreds of decisions in one run lay within 0.1 % of a limit. So the
same commit passed on macOS and failed on Linux, and on GitHub it depended on which machine was free.
Nothing was wrong with those machines: a rate was tested as if it had to hold every time. The noise was
fixed as well, so the tests had been green for one kind of chance; with other seeds up to 14 more failed.

Since 0.3.0 there are three layers (`tests/README.md`):
- **The gate:** every decision of the package on an exact stand-in for the picture functions; the picture functions themselves in small steps with wide tolerance; faults that happened, replayed
  from their recorded matches. On GitHub two kinds of processor, and an imitated older one, must also send
  the camera exactly the same pulses.
- **A few complete easy runs** with real matching. They ask only what must always hold.
- **The campaign** counts how often it works, before a release and not on GitHub.

What the gate cannot show: whether real matching got worse. Only the campaign sees that, and only a real
camera sees what the simulator does not draw. The rules for changes are in `AGENTS.md`.

`ci.yml` decides about a pull request, and runs again on `main`: Linux arm64, Linux x86_64 and the imitated older x86_64, compared with each
other. Its last job, `check`, is green only if all others are. `macos.yml` runs the same tests, for pull requests
and by hand, on macOS arm64 and one Linux x86_64 machine and compares those two. It
has no badge: GitHub often has no Mac free (the first trial: one of three Mac jobs got no runner in 15
minutes), which says nothing about the package but would show red. The last job then says "No runner, nothing proven". Both
start by themselves only in the public repository; elsewhere by hand, because machine minutes cost there.

No single run with real matching decides in a workflow, except the few easy ones in `tests/runs/`, whose seed
is fixed and which ask only what must always hold. The release visits the demo place three times
(`tools/demo_visits.py`): an honest miss or refusal is allowed, one hit is enough, "hit" beside the place or a
crash stops it. How often the demo hits is judged by the campaign.

## After v0.1: return tolerance follows the smallest step

The first bug fix beyond the migration, found in real use. A return to the start or
home view counted as done only within a fixed 8 px. In a real-camera setup the start
view was slightly zoomed (about 1.3x), where the shortest tilt pulse moves the image by
about 19-20 px; the range stage ended its return 8.4-13.2 px from the start view in four
of four runs and failed each time, so the rest of the setup could not run.

Now the threshold is per axis: just above one smallest step (1.1 x `quantum_px` of the
last alignment, which comes from the calibrated motion model), at least 8 px and at most
25 px (`AlignConfig.home_tolerance_max_px`), so a coarse camera still cannot accept a
clearly wrong view. The setup's own home checks (zoom stage, self-check, final return)
use the same rule. `return_home` reports `tolerance_px` per axis.
A follow-up applied the same rule to the places' own "go home" (`PlaceRunner.go_home`),
which had kept a fixed 8 px.

Test: `test_return_home_accepts_a_residual_below_one_smallest_step` reproduces the real
case in the simulator (zoomed start view, gear slack calibrated 30 % low): the old code
ends 8.3 and 8.8 px from the start view and fails; no simulator parameter was changed,
the test only uses existing settings.

## After v0.1: a place zoom is never below 1.0x

Second bug fix beyond the migration, found while rendering the README demo. A place
created 4 degrees inside the outermost keyframe with 3x zoom was saved with zoom 0.31x:
the place's zoom was taken from the scale of one image match (wide reference against the
zoomed reference), that match returned a wrong scale, and nothing compared it with the
2.93x the closed-loop zoom had actually reached.

Now the measured scale must agree with the reached zoom within 10 % (`CREATE_ZOOM_AGREE_LN`)
and must not be below 1.0x; otherwise the creation fails with a message naming both values,
the camera zooms out and nothing is saved. Saving a place below 1.0x is refused in any case.
Test: `test_a_place_at_the_map_edge_is_never_saved_below_the_wide_stop` repeats the demo
case; the old code saves the place at 0.31x.

## After v0.1: the patrol web test no longer depends on the time of day

`test_web_page_create_goto_patrol_stop` gives a place the window 06:00-18:00 and then
expects a patrol to make one visit before it is stopped. The patrol checks windows
against the computer's local wall clock, so between 18:00 and 06:00 no place was due,
the patrol waited at home until its time budget ran out, and the test failed with
"time budget" instead of "stopped". This came over unchanged from the test bench.

The test now pins the patrol's local time to noon (`Patrol.local`), inside the window
it sets. Every assertion is unchanged; no code or threshold changed. The test passes
with the machine's time zone set to evening, night and morning.

## After v0.1: a match that collapses onto one spot is no alignment

A real-camera goto ended with `ZeroDivisionError: float division by zero` while moving
to a keyframe that looked at an area of almost no texture; the camera stayed at a wrong
view. No traceback was recorded. The session journal shows the fine alignment running,
with several maximal (2 s) pulses in changing directions just before the error.

A mechanism that produces exactly this exception was found and fixed. Many features of a
textured reference can match the few keypoints of an almost plain view. RANSAC then
fits a transform that maps the whole reference onto one spot: many "inliers", scale 0
(or nearly 0). The aligner reported that as a success. In the visual alignment a scale
near 0 means a focal length near 0, so the angles came out huge and the pulses were
clipped to their 2 s maximum; at exactly 0 the conversion from pixels to angles divided
by zero. In the simulator, a plain view with one small object collapsed this way for
about a quarter of the object positions tried, and gave scales between 0.001 and 0.25
for many others; even two textured views 4x apart in zoom collapsed once.

The fix has two parts:

- The aligner rejects a collapsed transform: its inliers must land on at least four
  distinct points of the current image (the minimum a homography needs) and its scale
  must be at least 0.02 (1:50, beyond any zoom ratio between two views of the cameras
  this package drives). The result says "transform collapses the reference onto N
  distinct point(s)".
- The visual alignment does not steer on a match that implies a zoom below half the
  wide stop (only checked where the reference's focal length is known). Such a match
  counts as lost, like a failed match, so the callers' existing recovery runs (goto
  relocalizes globally and tries once more, then fails cleanly).

Tests: `test_a_match_onto_one_spot_of_a_low_texture_view_is_not_a_success` (the aligner
on a simulator view against a plain view with one small object, three positions),
`test_goto_into_a_low_texture_view_ends_with_a_clear_failure` (a goto whose fine
alignment sees such a view: before the fix it raised the same `ZeroDivisionError`, now
it ends with `ok: false`, status "lost" and no fine-alignment pulse) and
`test_visual_align_does_not_steer_on_a_match_wider_than_the_wide_stop` (a match with
scale 0.2: before the fix 13 pulses, now none). No existing threshold or simulator
parameter changed.

One existing test changed, because the fix removed the cause it was written around.
`test_a_place_at_the_map_edge_is_never_saved_below_the_wide_stop` (see "a place zoom is
never below 1.0x" above) expected the creation to fail with "zoom check failed": its final
match said 0.31x while the camera had reached 2.93x. That match was a collapsed one (9
inliers on 2 distinct points); the aligner now rejects it, the existing rule for a
missing final match keeps the zoom the closed loop measured, and the place is saved at
2.93x (the simulated camera is at 2.94x). The test now asserts that: saved, never below
1.0x, within 10 % of the camera's true zoom. The guard itself (a final scale that
disagrees with the reached zoom fails the creation, zooms out and saves nothing) keeps
its own test, `test_the_zoom_check_refuses_a_scale_that_disagrees_with_the_reached_zoom`,
which injects the old 0.31x into that one match.

## Target following in the package

Design note for the first version of target following (roadmap "Target following",
"Extending or holding a visit", "Priority rule"). The motion behaviour starts from the
follow mode of WatchMyBirds (same author), which drives the same kind of camera today.

### API

- `PlaceController.follow(box, frame_shape, target_size)`: one call per analysed frame.
  `box` is `(x0, y0, x1, y1)` in pixels of a frame of `frame_shape` (height, width[,
  channels]); `target_size` is the wanted box **area** as a fraction of the frame area
  (the meaning WatchMyBirds' `follow_zoom_target_pct` has; it passes 0.18). The call
  never blocks: it stores the latest box and returns whether it was accepted
  ("following", "patrol", "visit" or refused with "busy").
- `no_target()`: the caller analysed a frame and saw nothing. The lost timeout keeps
  running from the last box.
- Events through `add_listener(fn, events=(...))`: "follow_started", "target_lost"
  (no usable box for the timeout; the camera went home, the event carries the result of
  the return) and "follow_ended" (stopped, or an error). Listeners added without
  `events` get visit events only, as before.
- `stop_following()`: end following now; the camera goes home.
- `hold_visit(seconds)` extends the patrol's current dwell by that many seconds from now,
  `hold_visit()` holds it until `release_visit()`. Every dwell is capped at
  `PatrolConfig.max_hold_s` (600 s), so a forgotten hold cannot stop the patrol.
- The package never sees what it follows: the caller selects one box (its class, its
  confidence threshold) and decides the target size.

### Who owns the camera

Exactly one job drives the camera at a time; the existing controller lock stays the
single owner.

- Camera free: `follow()` starts a follow thread that takes the lock.
- Patrol running: the patrol hands the camera to following within about a second
  while it waits at home or dwells at a place (a long dwell does not delay it), and
  also on the way to a place: the visit's session checks before every pulse and stops
  the camera where it is (see "Taking a visit over on its way" below). After following
  (target lost, camera home) the patrol goes on with its schedule.
- A visit started with `go_to` is taken over too (see "A visit started with go_to"
  below). Any other action (creating a place, going home, a pose measurement):
  `follow()` is refused with "busy".
- While following, every other action gets `Busy`, as before.

### Taking a visit over on its way

The first version let a visit drive, align and zoom to its place before following
could take the camera (its dwell was already interruptible). On a real patrol a
target seen on the way should not wait for that, so following now takes a visit over
at the next pulse:

- Signal: a separate `Preempted` from the session (not the stop request): a stop
  request is checked first and still ends the patrol; `Preempted` is a
  `BaseException`, so no `except Exception` on the way mistakes it for a failed step.
- The session stops the camera and skips its return (the failed-visit zoom-out): the
  camera stays where the target was seen.
- Start state of the follower: the zoom the visit measured last (the zoom loop now
  stores its measurement after every step, not only at its end) and the place's tilt.
  If the zoom is unknown, the follower zooms out to the wide stop first, so its first
  pulses cannot overshoot by the zoom factor.
- Book-keeping: a taken-over visit is logged with `preempted` but does not count as a
  visit, a failure or a miss (statistics skip it), and visit listeners do not get it.
  The place becomes due again at once.
- Limits: the target must show in two frames within the start window (one spurious
  box does not cost a visit), and at most two approaches to a place in a row are
  taken over; the third runs to the end (its dwell still hands over), and a full
  visit of the place resets the count, so a patrol that runs all day keeps taking
  approaches over. A detector that fires on every approach cannot keep a place
  unvisited.
- A visit started with `go_to` was not interrupted at first; it is now (next section).

### A visit started with go_to

`go_to` used to hold the camera to the end of its visit, and `follow()` answered
"busy" meanwhile. The owner's decision: a target matters more than the visit that is
running, whoever started it; the package should not keep a detected target waiting
until a visit has ended (the plan was always "target seen: stay and follow"). So
`go_to` now runs its visit with the same takeover check as a patrol approach:

- The target must show in two frames within the start window (`PATROL_TAKEOVER_MIN_BOXES`),
  then the session stops the camera at its next pulse; `follow()` answers "visit"
  while this is pending and "following" afterwards.
- Following runs inside `go_to` (the camera stays with one owner, no gap in which
  another action could take it); after "target lost" or a stop it goes home, and
  `go_to` returns the visit result with `preempted` and `follow` (how following
  ended, with `home`). No "visit" event is sent for the taken-over visit, as in a
  patrol.
- There is no limit on takeovers here: `go_to` is one visit, and nothing is due again
  afterwards.
- A simulator test drives `go_to` to a place, shows a target after the third pulse
  and checks the "visit" answer, following within 3 s of the target, no visit event,
  the return home and an idle camera afterwards. Without the change it fails with
  "camera busy (visiting ...)".
- A safety stop while following ends following without the drive home (the camera
  stays stopped where it is, as everywhere after a safety stop) and `go_to` raises it.
  At first the listeners then got "follow_started" and nothing more, because only the
  thread that follows alone sent an end event. Now following itself sends
  "follow_ended" with `reason` "safety" and the error before the stop goes on up - in
  `go_to`, in a patrol and alone, exactly once per run (a stop request: "interrupted";
  a stop on the way home: the end event carries `home_error`). Following alone used to
  report a safety stop as `reason` "error"; it is "safety" now. A simulator test makes
  following raise a safety stop inside a taken-over `go_to` visit and checks the end
  event, its reason, that the camera is not driven home and that it is free afterwards.

### Motion behaviour, and what changed against the source

Kept from the source:

- Continuous correction from every usable box: pan/tilt towards the centre, zoom
  towards the target size only once the box is centred.
- A dead zone of 0.04 of the frame per axis (the source's `deadband` default).
- A zoom dead zone: |ln(box area / target area)| <= 0.28, about the source's
  0.05 band around 0.18 (0.13-0.23).
- The lost timeout of 10 s, then back to the home view.
- Never zoom in while the current zoom is unknown (the source locks zoom-in after manual
  moves until it is back at the overview).

Changed, and why:

- Pulse lengths come from the calibrated motion model (speed, dead time, gear slack
  on reversals, speed at zoom), the same model every other move of the package uses,
  instead of the source's fixed "frame fractions per second" rates and fixed zoom pulse
  (750 ms). A pulse is skipped when even the shortest one would overshoot by more than
  the error (no jitter at high zoom). Pulses are capped at 1 s while following.
- Pulses are sent as bounded pulses with a stop in `finally` (the package's driver rule),
  pan then tilt, and the follower sends a stop when it ends for any reason. After an
  error while following the camera goes home as after a loss ("follow ended", reason
  "error"); after a safety stop it stays where it is.
- Boxes that arrive sooner than 0.8 s after a pulse ended are not used (coast and frame
  latency). The source measured its 0.8 s command cooldown from the start of a command
  and could steer on frames taken during the move.
- The zoom is measured in the image after every zoom pulse (scale of the background
  between two frames), as the package does elsewhere, instead of an open-loop zoom
  budget. The start zoom comes from the last known pose of the places runner (a visit or
  home), else from one localization on the map if it shows a wide view; otherwise it
  is unknown and the follower does not zoom in. Zoom never goes below the wide stop or
  above the zoom the setup measured (`zoom_max`).
- End stops are found in the image: when two pulses in a row on one axis did not move
  the background (not the box: a moving target must not look like a stall), the
  follower stops driving that way until it has to drive the other way. Both end-stop
  models of the simulator are tested.
- Going home after a lost target uses the package's map-based return (it measures where
  the camera is) instead of a camera preset, which cheap cameras do not keep reliably.
  It is slower; boxes that arrive while going home are not used.
- Not taken over (yet): the source's predictive search after a loss (a few short pulses
  along the last estimated target motion and one zoom-out before the timeout). The
  package holds still until the timeout. This is open-loop motion on a guess; whether
  the package should do it is open (docs/roadmap.md).

### Tests

`tests/gate/test_follow.py`, all on the simulator with the virtual clock: a moving box is
centred; the camera zooms towards the target size and its zoom estimate matches the
simulated camera; a centred box with detector jitter sends no pulse; after the target is
gone nothing is sent and following ends one timeout later; a target below the lowest
tilt finds the end stop and is not pushed into it (both end-stop models); an error in
the box source still leaves the camera stopped; following interrupts a patrol while it
dwells, the camera goes home and the patrol visits the next place; a dwell is extended
or held (and capped); `follow()` is refused while another action owns the camera,
starts when the camera is free, and ends with "target lost" and a successful return
home; a visit is taken over on its way (pan leg and zoom; the follower starts with the
zoom the visit measured) and the place is visited afterwards; one spurious box takes
nothing over; a detector that fires on every approach still lets the place be visited
on the third; a stop pressed right after a takeover still ends the patrol at home.
The visit tests trigger the target from a hook on the driver's pulses (after the n-th
pulse of a visit). The target's box in these tests is computed from the simulated camera's true
pose; nothing in the simulator was changed. The hold test compares times of the
virtual clock with a margin of 1e-6 s: the clock sums float steps, and on x86_64 the
capped hold measured 59.99999999999997 s for 60 s. The package's behaviour is the
same on every platform; only the comparison was too exact.

## After v0.1: the start view is judged per full overlap, against its own map

The setup accepts the start direction as the home view only when its view has enough
stable features. It read the median inliers of the nearest top-row keyframe with its
neighbours and asked for at least 50. That number mixes two things: the texture of the
view and how far the neighbour keyframes happen to overlap it. In the simulator the
start views of the textured test worlds gave 45-85 raw inliers, depending on which
neighbours the map had formed (4 of 12 runs over both worlds, OpenCV 4.14 and 5.1,
fell below 50), while their texture was the same. A real camera gives about 5x the
simulator's counts (real home views 241 and 434), so no fixed number fits both.

The check now reads every neighbour edge per full overlap (inliers divided by the
share of the image the two poses have in common; neighbours overlapping less than
15 % are left out) and compares the start view's median with the same median over
the whole map. It is usable from 0.6 of the map's median on, and never below 50 per
full overlap. When no neighbour overlaps enough, the raw count decides as before.
The near-wall check and the offset check are unchanged. (Since 0.3.0 only the three closest neighbours
count, see "0.3.0: the start view is judged by its closest neighbours".)

The limit was not lowered to make the textured worlds pass; it is a different
measure. Evidence:

| Case | per full overlap / map median |
|---|---|
| simulator, start views of the two textured setup worlds (4.14 and 5.1, both end-stop models) | 0.67-1.05 |
| simulator, a flat grey sector 32 deg wide on the start direction (4.14 and 5.1, both models) | 0.34-0.44 |
| simulator, the same sector 28 deg wide (camera / motor model, 4.14 and 5.1) | 0.46-0.52 / 0.57-0.64 |
| simulator, the same sector 16 deg wide (most of the image textured) | 0.86 |
| two real camera maps, the home view | 0.89 and 0.98 |
| two real camera maps, cables in front of a white wall, a wall in glare | 0.07-0.36 |
| two real camera maps, distant trees and the sky in backlight | 0.61-0.75 |

A 28 deg sector (about half the image) sits at the limit and is not a test case; with
the motor model on 4.14 it passes at 0.64. A new test builds a setup with the 32 deg
sector on the start direction and expects the start view to be refused with the
density in its reason; a second test
checks the three cases of the rule on a fake map. On the real maps the new rule would
refuse some top-row views the raw count accepted (the cable and wall views); none of
them is a useful home. Known limit: the check reads the nearest top-row keyframe, so a
flat sector that this keyframe only half covers can still pass (a 40 deg sector on 5.1
picked a keyframe 11 deg to the side and read 0.94). From about 36 deg on, the start
frame of the simulator often cannot be localized at all and the setup fails before
the home stage.

## OpenCV 5

An application that uses this package pins `opencv-python-headless` 5.1, so the
package was first opened to `>=4.10,<6` and then set to `>=5.1,<6` (see
"Dependencies"). The simulator suites were run with 5.1.0 on macOS
arm64, Linux arm64 and Linux x86_64 (same numpy, same Python). OpenCV 5 computes
features and matches a little differently; that showed three weak spots of the package
that 4.x had hidden by chance, and a few decisions near a limit:

- **A rotated match counted as a zoom measurement.** Creating a place at the edge of
  the map, the first zoom step (to 2.7x) matched the wide view at scale 1.43, rotated
  by 64 deg, with 13 inliers. The zoom loop took it, zoomed on to the 10x stop and
  saved the place at 2.87x. A zoom step scales the image about its centre and never
  rotates it, so every place that reads a two-frame match as a zoom (zoom loop,
  zoom-to-stop chain, final zoom check of a new place, start zoom of a visit, zoom
  stage of the setup, following) now ignores matches rotated by more than 10 deg
  (`zoom_match_ok`, `ZOOM_MAX_ROTATION_DEG`). With 5.1 the place is now saved at
  3.10x (camera: 3.11x).
- **A place could be saved at a zoom nobody measured.** When the final check finds no
  match, the zoom loop may now hold at most 0.25 (ln) of open-loop zoom since its last
  step measured against the wide view; otherwise creating the place fails and nothing
  is saved. A step measured only against the frame before ("chain") does not count as
  measured: it gives the change, not the zoom. With 5.1 on x86 the first step to about
  2.5x matched nothing, three chain steps followed, and the place was saved at 3.03x
  with the camera at 3.61x; now it is refused there (see below).
- **The settle check took a smeared frame.** Early in a blur tail two frames can be
  smeared alike: all cells agree on "no motion" while the sharpness is 3-4 against 45
  settled. Over 12 simulator worlds (one pulse each) this happened in worlds 1 and 10
  with OpenCV 4 and in 1 and 12 with OpenCV 5; the test's own world failed with 5 only.
  The cell vote is not the fault
  (16 of 16 agreed), so it stays as it is; this also leaves the stillness check at the
  start of a session and the motion guard unchanged. Instead, after a pan or tilt
  move a frame much less sharp than the settled frame before the move (below half,
  `SMEAR_SUSPECT_RATIO`) needs a second still pair in a row before it counts as
  settled. A view that is just less textured costs one more read (and, if the second
  pair does not come within the cap, a "not settled"; to watch in the camera test).
  After a zoom step (any pulse since the last settled frame) the rule is off: zooming changes the sharpness of the view itself (in a first try
  it also judged zoom steps, and the zoom stage of a setup world lost levels). The blur-tail test now runs four worlds; without the
  rule 3 of them fail with OpenCV 4 and all 4 with OpenCV 5.
- AKAZE: the test for AKAZE is skipped when OpenCV has no AKAZE (a new test checks the
  clear error instead).
- The web page test expected the created place below 2.1x. The drawn rect asks for
  2.05x; creating stops between 12 % wider and 3 % tighter than asked
  (`CREATE_ZOOM_UNDER_LN`, `CREATE_ZOOM_OVER_LN`) and saves the zoom its final check
  measured. 5.1 reached 2.108x and measured 2.109x. The test now checks the reached
  zoom against that band (taken from the job's result) and the saved zoom against the
  reached one within 1 %, instead of a round 2.1x.
- A test that injects a wrong final zoom check (0.31x) now injects it unrotated: with
  5.1 the real match there can fail, and a failed or rotated match is not read as a
  zoom, so the injected value never reached the check it tests.

Still red with 5.1, and what was done:

- The first zoom-out from 3x: the first 1.5 s step is a 2.1x change; with 4.x it
  matched with 8 inliers (the minimum), with 5.1 there are 10 ratio-test matches (the
  minimum is 12), so the start zoom stays unknown. This is the roadmap's "smaller zoom
  steps when zooming out" and needs the real camera. **Marked as a known failure**
  (`xfail(strict=True)`; red on all three platforms with both end-stop models).
  Since built: see "smaller zoom steps when zooming out" below; the mark is gone.
- The bring-up's return to a zoomed start view ends 1.17 deg off in tilt (test limit
  1 deg; the test notes this return as open: the last correction at zoom uses the
  prior model). **Marked as a known failure** the same way; the 1 deg limit stays.
  Strict means: when either test passes, the suite fails, and the mark is removed.
  The marks hide no new failure of the same test only in this sense: a mark accepts
  any failure of its test, so the reason is checked again when the zoom-out work is
  done. They are the only marked tests.
- A map-extension test expected a view "far below" the original single map row not to
  localize in the original map. The view sat at tilt -38 and still overlapped the row
  (centre -8, image 34.5 deg high) by about 4 deg; with 5.1 the original map matched
  that strip with 15 inliers (`localize`'s minimum) at a pose 3 deg off. The test's
  premise was wrong, not the package: the view now sits 1 deg below the row's lower
  edge (computed from the map), and the test passes on 5.1. That `localize` accepts
  15 inliers while setup and map extension ask 25 is an open point in the roadmap.
- The home view in the setup worlds: fixed by the density check above ("the start view
  is judged per full overlap").
- x86 only: creating a place at the map edge with 3x: the first zoom step (about 2.5x)
  matches nothing, so the zoom is not known and the place is refused (two tests: the
  map-edge test, and the rotated-match test, which never gets to its rotated match).
  Like the first zoom-out, a smaller first zoom step is the camera-side answer.

Measured with the package at "Zoom loop: a guessed step stays a guess" (Python 3.12,
numpy 2.5.5; failed tests + errors, end-stop model camera / motor):

| Platform | OpenCV 4.14 | OpenCV 5.1 |
|---|---|---|
| macOS arm64 | 0 / 0 | 5+5 / 3 |
| Linux arm64 (container) | 0+5 / 0 | 3 / 4 |
| Linux x86_64 (Ryzen) | 8 / 3+5 | 6 / 8+5 |

The "+5" are the five tests of `test_setup_zoom_spots`, which share one setup that
stops at the home stage. With the start-view density check (section "the start view
is judged per full overlap") macOS with 5.1 is at 3 / 3: the first zoom-out, the
bring-up's return to a zoomed start view and the map-extension view; Linux not rerun.
With those handled as above and OpenCV 5.1 required, the current numbers (macOS 0 / 0,
Linux arm64 0 / 1, Linux x86_64 3 / 7) are in the roadmap ("same results on Linux"). With 5.1 the reds are the items above, the home view, and
zoom-table levels near their limit (a setup that ends "zoom incomplete").

## After v0.1: smaller zoom steps when zooming out

`zoom_to_stop` sent fixed 1.5 s zoom pulses. One pulse changes the zoom by about 1.7x on
the real camera (calibrated zoom-out rate 0.36 ln/s) and about 2x in the simulator; two
images that far apart match only just, and with OpenCV 5.1 the first step from 3x gave
10 ratio-test matches (minimum 12), so the start zoom stayed unknown on every platform.

Now the first pulse is 600 ms, and each next pulse is sized from the zoom rate the step
before measured, so that one step changes the zoom by about 1.4x (`ZOOM_STEP_TARGET_LN`
0.35; at least 300 ms, at most the old 1.5 s). At the stop the image no longer changes,
the measured rate is zero and the pulse goes back to 1.5 s, so the end-of-zoom rule (two
steps below 0.4 %) still sees full pulses. No threshold changed.

The setup's zoom range measurement (`Calibrator.zoom_to_stop`: in to the tele stop, out
to the wide stop) had the same fixed 1.5 s pulses and now sizes them the same way. Its
fit (`fit_zoom`) already takes the median of ln change per second and a table over the
cumulative window, so it does not need equal pulses. Found because
`test_a_swinging_object_at_home_does_not_block_the_setup` (motor end stop) turned red
with the first change alone: the simulator noise moved, the second 2x step into the tele
range matched nothing, and the measured range ended at 2.33x (test: at least 3x). With
both changes it passes again; the test is unchanged. On the real camera this changes
the zoom measurement of a new setup (more, shorter zoom pulses); not run on the camera
yet.

Tests:
- `test_first_zoom_out_records_the_start_zoom` passed with the change; as a strict
  known failure it then failed the suite, so the mark is removed. It now also checks
  the step size (every step at most |ln| 0.42, the last pulse at the stop is 1.5 s).
- The bring-up test (1.17 deg tilt on the return to a zoomed start view) stays a
  strict known failure: still red, its cause is the last correction at zoom, not the
  zoom-out.
- `test_a_small_zoom_inside_the_creation_tolerance_is_reported` turned red: a place
  asked at 1.09x stays at the wide stop, and the final check matched two frames at the
  wide stop with scale 0.99996, which the rule "never below 1.0x" refused. That is
  noise of a match at the same zoom, not a zoom below the stop (the rule was written for
  a wrong 0.31x match). A scale from 0.99 up to 1.0 now counts as the wide stop (1.0x,
  `WIDE_STOP_NOISE_SCALE`); below 0.99 the creation still fails, and a place is still
  never saved below 1.0x. The test itself is unchanged.

Real camera: measured in the first daylight camera test (results in the roadmap).

## After v0.1: every localization is logged with its inliers

For the open point "one inlier minimum for localization (15 or 25)" (roadmap): logging
only, no behaviour changes.
- `LocalizationResult.max_inliers`: the most inliers of any keyframe match, also below
  `min_inliers` (so a failed localization shows how close it was).
- A visit writes one `localize` line into the session journal for every localization
  (start, and start after zooming out), and following one for its start localization.
- After the wide alignment the camera looks at the place's wide reference, a known pose.
  The visit localizes that view once more with a low minimum (8) and logs inliers, pose
  and the error in degrees against the place's pose (`loc_check` in the visit result).
  This costs one feature match, no camera motion.
- Test: `test_a_visit_logs_the_inliers_of_every_localization`.

## After v0.1: going home: two frames must agree, then tilt up

The first daylight camera test with target following found two ways the map-based
return (`restore_from_home_file`, used by "go home", the patrol and following) went
wrong. Both times following had ended looking down close to the camera:
- With a person and a dog close in front of the camera, one wide frame localized with
  43 inliers at a pose 18 deg off (tilt +6 instead of about -12); the return drove
  further down and was lost. Many inliers did not protect against a wrong pose.
- Without anyone in view, the camera looked at a plain green screen; frame by frame
  the localization got 12-21 inliers, around the minimum of 15. The return takes one
  frame and gave up when that frame was weak (three times); after a manual tilt up
  the same return found home within 3 px.

Now:
- The wide view counts as localized when two of up to three fresh frames give poses
  within 2 deg of each other, each with at least 15 inliers (`stable_localization`,
  `LOC_FRAMES` 3, `LOC_AGREE_DEG` 2). It stops early when the frames left cannot make
  a pair. A single wrong frame is no longer enough to drive.
- When no two frames agree: up to six tilt pulses up of a third of the image height
  (`tilt_up_search`), each through the session (`move_by` with end-stop detection),
  the same check after each, and the normal return as soon as it agrees; it stops at
  the upper end stop. If nothing agrees the result says so and the camera stays.
  Up, because a home view lies near the top of the map and a lost camera below it
  (it followed a target down, or a move ended at a plain view).
- Costs one or two extra frame captures per return.

Tests (`tests/gate/test_restore_search.py`; red on the old code, green now, both end-stop
models): the camera starts below the map's upper row on a plain area (the simulator's
blurred region) where the old return gives up; with the search it tilts up twice and
reaches home within 1 deg (at the first step three frames localized with 24-29 inliers
and did not agree). Without the search pulses it stays where it is. A fake sequence of
localizations checks the rule itself: one frame with 43 inliers and no partner is
refused, two agreeing frames are accepted.

## After v0.1: a residual of exactly 0 px is within the return tolerance

`within_return_tolerance` read a missing residual as 99 px with `value or 99`, so a
residual of exactly 0.0 px was taken as missing and the return as failed. A dry run of
the home camera test hit it in the simulator (final check dx 0.27, dy 0.0 px, reported
as not home). Now only a missing value (None) fails. Test:
`test_a_return_that_ends_exactly_on_the_reference_counts_as_within_tolerance`.

## After v0.1: no move on a single localization; long moves in parts

In the first daylight camera test a goto of about 120 deg pan (driving to old map
poses) ended its first leg at a plain view; one frame localized there at a wrong pose
and the goto drove a second long pan on it, into the left end stop (the end-stop
detection caught it and backed off). The home path's test the same day showed that
single wide frames of one still view localize 3-7 deg apart even with 15-80 inliers,
so neither a single frame nor a higher inlier minimum is a guard.

Now, everywhere a localization sets off a move:
- the localization needs two of up to three fresh frames of the still view within
  2 deg (`goto.stable_localization`, moved there from the home path, which uses it
  too): at the start of a goto without a known pose, after every goto leg, after a
  lost visual alignment, and at the start of a place visit (`_wide_start`);
- one goto leg moves at most 1.5 image widths in pan and 1.5 image heights in tilt
  (`LEG_MAX_FOV`, same direction); a longer move goes in parts with a confirmed
  localization after each, and a cut leg never ends the coarse phase;
- a leg that met an end stop ends the coarse phase (no further leg on top of it);
- when no two frames agree, nothing moves on that localization (the goto ends with
  its error; the home path still has its tilt search).
Costs one or two frame captures per localization.

Tests (`tests/gate/test_goto_confirm.py`): the first localization after a long move claims
the camera is 100 deg short; on the old code the goto drives into the simulator's end
stop (red), now the next two frames outvote it and the goto ends on the target (green).
A 40 deg move with legs capped at half an image width goes in parts, each with two
agreeing frames; frames that do not agree at the start end the goto before any pulse.
`tests/gate/test_restore_search.py` now patches `localize` in `goto` (where the check lives),
same expectations.

Two knock-on changes. The extra frame a confirmation reads shifts the simulator's
per-frame noise, and three tests then failed. Two of them also fail on Linux x86 and
were close to the edge before; the third showed a real gap:
- Creating a place zooms in steps of at most about 1.4x (`zoom_closed_loop(...,
  max_step_ln=ZOOM_STEP_TARGET_LN)`, as when zooming out). A first step of 2.5x
  often matched neither the wide view nor the frame before, the zoom went open loop
  and the place was refused or saved at a wrong zoom (the x86 note in
  `zoom_closed_loop`). Only for creating, where the measured zoom is stored; visits and
  the setup's zoom levels measure again every time and keep their steps (tried: the
  follow takeover and zoom-speed tests depend on those).
- On the way out `zoom_to_stop` now follows the zoom estimate step by step from a
  known start (the visit's confirmed start localization gives it), so a job that takes
  the camera over mid zoom-out gets the zoom instead of "unknown" (an unmeasured step
  makes it unknown again). Seen in `test_following_takes_a_visit_over_on_its_way...`,
  where the takeover now falls into the zoom-out. The end of `zoom_to_stop` no longer
  applies the chain's scale a second time to a zoom-out that runs out of pulses before
  the stop (`test_a_zoom_out_that_stops_short_of_the_stop_counts_its_steps_once`, red
  before: 1.13x instead of 1.84x).

## After v0.1: the inlier minimum stays at 15; agreement is the guard

The roadmap left open whether `localize()` should ask for 25 inliers instead of 15.
The first daylight camera test logged every localization (visits, home paths,
following, setup) on one real camera, overcast, no snow:
- Several frames of one still view (the home path's frames, goto legs): a frame
  disagreed with the others by more than 2 deg in 11 of 20 cases at 15-24 inliers,
  9 of 14 at 25-39, 9 of 40 at 40-99, and 0 of 106 at 100 or more.
- A localization right after aligning on a place (known pose): more than 2 deg off in
  2 of 5 at 15-24 inliers (one 30 deg), 2 of 2 at 25-39, 2 of 6 at 40-99 (one place
  whose stored pose looks biased), 0 of 18 at 100 or more.
- 21 localizations with 15-24 inliers were accepted and would be dropped with 25;
  not all of them were right (see the first two points).
25 would cut useful localizations and still accept wrong ones (25-39 is no better than
15-24). What protects is agreement: no move on a single localization (section "no
move on a single localization"). The minimum stays at 15; setup and map extension
keep their 25 (they build the map and work at good views). Numbers from an
evaluation of the test's logs (not in the repository); a small sample from one camera, one day.

## After v0.1: a pan move over 180 deg goes through the map, not the short way round

goto computed every pan move with `wrap_deg`, the short way round. Map pans run on
without a wrap (the real map: -154 to +54 deg; a camera with 216 deg of pan, not
endless), so a move of more than 180 deg went the other way, into the end stop. Seen
in the setup's zoom stage on Linux ARM: from the first measuring spot at +104 deg to
the next at -103 deg the goto drove +153 deg into the stop near +148, three times
(the level at 3.8x then had no spot; `test_a_level_that_fails_at_a_spot_is_measured_at_the_next`).
Now `goto.pan_delta` takes the short way round only when that way stays inside the
map's pan extent (half an image width beyond the outer keyframes), or when the map
goes all the way round (endless pan); otherwise the direct way. Tests:
`test_a_move_over_180_deg_takes_the_way_through_the_map_not_the_short_way_round`,
`test_an_endless_map_still_takes_the_short_way_round`. Other wraps in map extension
and the setup self-check move within one map region; noted in the roadmap.

## 0.2.1: bug fixes only

Found while planning the use of the public API inside another application. No new
features; each fix has its own test.
- `go_home` could end the calling program: a missing `home.json` or an unknown view raised
  `SystemExit`. It is now `HomeViewError` (a `RuntimeError`); the command line keeps its
  message and exit code.
- `current_pose` was described with fields it does not return. The description is
  corrected, the return value is unchanged.
- The warning about a distorted map used a fixed pan of -100 deg from one camera. It now
  comes from the map: it appears when views the map itself lists as misplaced lie within one
  image width of the target.
- README and roadmap gave different numbers for Linux. Both now carry the same measured
  table, and a test compares them.

The full suites ran on the commit with all code fixes and on 0.2.0 before them: the
number of failures is the same on every platform.

## After 0.2.1: fast drive and near search

Why: on a small network storage device (4 slow cores) a drive over 60 degrees took 106 s,
of which the motors ran 11.5 s. 60 s went into searching the whole map (15 s per frame,
two frames each time), 24 s into waiting for still pictures.

Measured on the real camera before building:
- One command with pan and tilt together does not move it in any direction, and it halts
  a running pan. So the axes run one after the other.
- It ignores the command's timeout and does not stop when the connection is lost or the
  sending process dies. So the 2 s limit per pulse stays, and long ways are chains of
  pulses, each with its own stop. The gap between two pulses is about 0.03 s.
- The picture is still 0.4-0.7 s after a stop; the wait of a session is 1.6 s or more.
- Moves are 5-15 % shorter than the motion model says, steadily per direction.

Decisions:
- Start delay, coast and gear slack count once per chain: the camera is still turning
  when the next pulse begins. Counting them per pulse gave 5-8 degrees too little on a
  35 degree way in the simulator.
- The near search stops at the first keyframe with 100 inliers. A near search has no
  better match beside a wrong one, so a weaker result needs a second agreeing frame (fast
  drive) or the whole map (everything else).
- Home: nine corrections were counted on a real camera for one return. Two alignments ran
  one after the other (a keyframe within 2 px, then the home picture within 6 px), both
  against a tilt error of about 7 px, half of the smallest tilt step (14.5 px). Backing off and
  coming again took 7 of the 9 pulses and ended at 5.9 px instead of 7.2 px. The fast return aligns
  once, on the home picture, and does not back off; the return tolerance is unchanged.
  The first version allowed no correction on the way: on the real camera a return over
  79 degrees ended 6.3 degrees short, more than the alignment handles, and the careful
  return took over (86 s). One correction is now allowed when the end is that far off.
- A correction leaves an axis alone that is within 1 degree. On the real camera a drive
  was 1.8 degrees off and within the tolerance; asking for 1.0 degree of tilt moved 3.4,
  the end was 2.5 degrees off and the careful drive took over.
- The alignment of a fast return tries for 6 px twice and then accepts the return
  tolerance (one smallest step). On the real camera commands took up to 0.3 s instead of
  0.03 s for a while, small steps became too long, the view swung around the goal and the
  careful return took over (67 s for 23 degrees). The simulator does not show this, so
  the test replays the pattern.
- A fast drive is corrected only if it ends more than 2 degrees off, then twice at most;
  the caller chooses what still counts as arrived (`tolerance_deg`). Before, an end 2.6
  degrees off started the careful drive, which spent 50 s on steps larger than the error.
  Aligning on a drawn spot and on the home picture now ends once the error is within one
  smallest step.
- `current_pose(near=, near_only=True)`: a weak match nearby is enough when a second look
  confirms it. Before, each look searched the whole map again: up to 55 s on a NAS.
- Visits use the fast drive too, but only for places at the widest view and only from a
  known start (`go_to(start=)`, `run_patrol(start=)`). The end is the one of a fast
  return: one alignment on the place's picture, and the usual hit check decides. No hit:
  the careful visit follows. Zoomed places always take the careful way, because their
  zoom steps start from an exact wide view.
- `drive_progress()` follows careful drives as well, from the first located view on. It
  adds the motion model's angle for every pulse and starts again from every located view.
  An application can so show the drive that saves a drawn place (77 s on a NAS).
- A patrol keeps the last direction that a picture confirmed. Before it drives from there
  it takes one look nearby: somebody may have moved the camera during a long wait.

## 0.3.0: the tele stop

On Linux x86_64 the setup test ended with no zoom level measured. The chain of events:
- The zoom range is measured by zooming in until two steps change the image scale by less than 0.4 %.
  At the tele end few, coarse features are left, and the scale between two frames of the *same* view
  scattered by 1-4 %. Two such steps in a row under 0.4 % came by luck; in the failing run they never
  came, and 23 of 27 pulses pushed against the stop.
- The zoom speed was the median over all steps that grew by more than 1 %. Most of them were scatter,
  so it came out as 0.026 instead of about 0.6 per second.
- Every later zoom pulse was therefore far too long, went past what can be matched, and no level could
  be measured at any spot.

Now a step at the tele end also counts as "did not move" when it is below 10 % of what the steps before
predict for its pulse (8 % scale change at most), and such steps no longer count as zoom speed. The
0.4 % rule, all acceptance limits of the setup and the wide stop are unchanged. In two recorded
real-camera setups the scatter at the stop was 0.03 % and the slowest step that still moved made 13 % of
the usual speed, so the result there is the same.

Tests: `test_the_tele_stop_is_found_although_the_measured_scale_scatters` (red before, on every
platform) and `test_a_slowing_zoom_is_not_taken_for_the_tele_stop` (the two real chains).

## 0.3.0: data folder of an installed package

An installed package used to put `data/`, `reports/` and `.env` two folders above itself, inside the
Python environment, where the next environment loses them. The rules are now in docs/how-it-works.md,
"Files and paths". Files are never moved automatically: they may be in use, and a wrong guess would be
worse than a warning. The setup records the package version instead of a git commit when it does not run
from a checkout; git would have named whatever repository surrounds the environment.

## 0.3.0: English only

Messages, the setup report and the web page were partly German. They are English now, without a language
switch. Texts stored by an earlier setup (for example the reason for an incomplete zoom table) stay as
they were written.

## 0.3.0: look near the last direction first, also zoomed in or lost

A visit that starts zoomed in searches near the last known direction, zooms out, and searches there again
before it takes the whole map. Going home from a lost view does the same on its steps up. In the simulator
(a map 220 deg wide) a zoomed-in start needs 0 instead of 4 whole-map searches with a right direction and 2
with a wrong one; the way home from a lost view 4 to 5 instead of 5 to 6.

The direction can be wrong (somebody moved the camera), and a similar-looking spot may match there:

- Below 100 matching points a match near the direction decides nothing; the whole map is asked. This is the
  limit the other near searches use. A look-alike above it would still be believed, as before.
- On the way up every second step searches the whole map. With near searches only, a camera that can look
  above its map tilted past it and stayed lost.
- A wrong direction at the widest zoom costs one zoom-out (about 7 s) before the whole map is searched.

Tests: `tests/gate/test_wide_start.py`.

## 0.3.0: a visit at a wrong zoom tries once more

The first zoom step of a visit is up to 2 s long. When its picture matches neither the wide view nor the
picture before, its zoom is a guess, and the visit can end well centred at a wrong zoom (simulator: 6.5x for
a place at 4.8x). The fallback for a lost view now also covers this, with steps of at most 1.4x. Such a
visit counted as missed before, so no successful visit changes. Small steps on every visit would avoid the
second try, but they change every visit on a real camera and stay on the roadmap until tested there.

Test: `test_a_visit_that_ends_at_a_wrong_zoom_tries_once_more`.

## 0.3.0: gear slack in the bring-up

The bring-up sends one 300 ms pulse per direction. The reversal pulse first takes up the gear slack, and
with 3.5 deg of slack, or a slow axis, one pulse is not enough: a working axis was reported as dead and the
setup ended. Now the bring-up repeats the same direction, three pulses at most, and so does the retry after
an end stop. In the simulator (slack 3 to 4 deg, 4 to 6.5 deg/s, 150 bring-ups) 115 ended with "does not
move" before and none now. An axis that cannot move is still reported, after three pulses.

## 0.3.0: a place that drifts while it is saved

After the zoom a new place is centred once more against the wide view. At 5x and more this match is often
missing or wrong. A wrong one drove the camera up to 12 deg away, then the match was lost, and the place was
saved there as a success. A place is now refused when centring ends "lost" after at least one pulse. "Lost"
without a pulse stays allowed: it is the usual end at high zoom, and the camera still stands on the spot.

Over 8 worlds and 16 places each, with two zoom timings, 13 of 249 saved places were more than 5 deg off
before and none after. The price: of 23 places that ended this way, 4 stood within 1.2 deg by chance and
are now refused too. The message says so and saving again usually works.

A second case: a spot above the upper tilt stop is visible in the wide view, but the camera cannot centre
on it. At 5x such a place was saved without the spot in the picture. It is refused when the spot's centre
would be outside the zoomed picture. Wide places and moderate zooms are saved as before.

Tests: `test_a_spot_beyond_the_end_stop_is_only_saved_if_the_picture_shows_it`,
`test_a_saved_place_is_where_it_was_asked_for` and
`test_losing_the_spot_while_centring_refuses_the_place_only_if_the_camera_moved`.

## 0.3.0: the bring-up missed its way back

The last zoom pulse of the bring-up ends just off the wide stop (simulator: 1.02 to 1.06x). When the return
to the start view then fails, calibrate started from there and failed twice: no zoom pulse is small enough
to get back to such a view. The setup now zooms to the wide stop after a missed return. The start view for
the home is not affected, it is found on the map. Test:
`test_a_missed_return_of_the_bringup_leaves_the_camera_at_the_wide_stop`.

## 0.3.0: the start view is judged by its closest neighbours

On a real camera the setup refused a good start view after 45 minutes. The three views beside it matched
with 953, 613 and 531 inliers per full overlap. Four distant views matched as well, with 241 to 286, and
pulled the median down to 286 (limit 325). Neighbours that do not match are not counted, so extra weak
matches made the view look worse. On an older map of the same place only one distant view had matched, and
the same view passed.

The density check now uses the three matched neighbours with the largest overlap, the near-wall check the
closest five (see "0.3.0: something moves in front of the start view"). The
limits, the map's median, the anchors and the zoom spots are unchanged. On four recorded maps all four start
views pass (before: three), and four views with very few matches are still refused. In 48 simulated setups
no bad view was newly accepted: with a grey sector 3 of 24 pass (before: 5), without one 23 of 24 (before:
24). The one refused there reads 0.58, just below the limit of 0.6. `set-home` uses such a view all the same,
and the message says so. Test: `test_weak_matches_from_far_neighbours_do_not_spoil_the_start_view`.

## 0.3.0: something moves in front of the start view

An object that swings in front of the start view bends the match with single neighbours, because some of its
points lie within the tolerance of the match. In the simulator 21 of 644 matches near such an object read 0.14
to 0.18 (limit 0.10), without the object 1 of 585. With the median of three neighbours, two bent matches were
enough to refuse the view as a near wall: 5 of 669 views near the object. With five it was 1. The limit is
unchanged. On
recorded maps of a real camera five neighbours refuse slightly more views than three (19 instead of 16 in the
top row), and all four start views still pass.
Test: `test_something_moving_in_front_of_the_start_view_is_no_near_wall`.

## 0.3.0: a map all the way round

A camera with about 300 deg of pan or more sees the same scene in its first and its last view. When these two
matched, the map took the short way between them, for example -59 deg instead of 301, and the fit of all
views squeezed the whole map by up to 59 deg. The setup still ended as a success. Whether the two views match
depends on image noise. The match now counts with the full turn that the pans on the map imply.
Test: `test_a_match_of_the_first_and_the_last_view_all_the_way_round_keeps_the_map`.

## 0.3.0: centring after the zoom only on a match that fits the zoom

The zoom loop has just measured the zoom when a new place is centred again. The match used for it could still
be a wrong one: 8 to 10 pairs, rotated by 60 to 110 deg, at 0.2x to 0.9x instead of 4.8x. The camera drove up
to 14 deg on it. A match that is rotated by more than 10 deg, or whose scale differs from the measured zoom by
more than 0.25 (ln), now counts as lost before any pulse. "Lost" without a pulse was allowed before. The final
zoom check is unchanged and can still refuse a well centred place when it gets a wrong match itself.
Test: `test_centring_after_the_zoom_does_not_steer_on_a_wrong_match`.

## 0.3.0: gear slack at the start of a session

A session does not know in which direction the gears were pressed last. When its first pulse on an axis took up
the slack, the picture hardly moved and this counted as an end stop. In a map chunk that was the lower tilt
stop: all rows below were left out, and the map had 9 views instead of 32. Then only one view is left for the
zoom table, just beyond the required distance from the home view, or none. The first pulse on an axis alone
no longer proves an end stop; the missing part is driven again and that pulse decides. At a real stop the camera
therefore pushes once more than before. Test:
`test_the_first_pulse_of_a_session_in_the_gear_slack_is_no_end_stop`.

## 0.3.0: endless pan only after more than one full turn

The range stage called the pan endless as soon as the first view matched again after 300 deg. A chance match
with 8 to 9 pairs did that, and so did a true match: a camera with 350 deg between its stops sees its first view
from the other end. The other stop was then never measured. Now the sweep goes on until the camera has done what
one with stops cannot: two looks at the first view (25 pairs or more, as for two views of the map) give the same
full turn within 2 deg, and the picture is 10 deg past the first view, so 370 deg were turned.

When the first view is never matched again, only the odometry is left. Its scale is the calibrated focal length.
Ten measurements of the pan range of one real camera were 212.6 to 220.8 deg (3.8 % apart), its focal lengths up
to 3.6 % apart. A limit 3 % above 360 deg would therefore be too close for a camera with 355 deg between its stops.
It is 8 %, 389 deg, still below the travel cap of 400. The first view gives the scale itself, so the usual case
needs no such margin.

The cap counts what the picture shows. It also counted the calculated way, and the real camera turned only 0.87 to
0.98 of that: an endless camera would have ended at about 350 deg with "unknown". By calculation 25 % more are
allowed now. A camera with stops more than 370 deg apart is still called endless.

In 112 simulated runs (16 worlds; drawn pictures) the old rule called all 64 cameras with 340 to 355 deg between
their stops endless, and 48 of them did not get home. Now all 64 have both stops and the 48 endless ones are found.
Test: `tests/gate/test_range_endless.py`.

## 0.3.0: the last look at a new place, up to three times

At about 5x most looks at a new place match nothing in the wide view, and a few match wrongly. One wrong match in
the final zoom check refused a well placed spot. Now up to three settled pictures are compared:

- A look that fits the reached zoom (ln 0.10, as before) is the measurement, and its picture is saved.
- One that does not fit counts as no match and the camera looks again.
- Two that do not fit but agree with each other (ln 0.10) speak against the reached zoom: refused.
- No measurement at all: saved only when the zoom was measured on the way (`unmeasured_ln`, limit unchanged).

"Two of three looks agree" alone was not enough: in 1 of 117 places the same wrong match came twice. 1200 places
created in the simulator before and after (four sets, three worlds, macOS and Linux, same picture noise): refused 29,
now 8; right 1162, now 1183; saved at a wrong zoom 9 and 9, the same ones. In those nine no
look matched. The zoom loop itself had taken a wrong match with the wide view, for example 3.5x and then 2.9x while
zooming in: it accepts any scale between half and twice the expected one. The next section repairs a part of that.
Tests: `tests/gate/test_final_zoom.py`, `test_the_zoom_check_refuses_a_scale_that_disagrees_with_the_reached_zoom`.

## 0.3.0: a zoom match against the direction of the pulse is no measurement

A pulse cannot zoom the other way. A match that says so by more than ln 0.05, the scatter of a scale, no longer
counts in the zoom loop. The frame before measures the step then, or the model. After a guess the zoom before is not
known, so the match with the wide view is not held against it. 480 places created before and after (two simulated
worlds, Linux, same picture noise): saved at a wrong zoom 6, now 3; refused 5 and 5; right 469, now 472.
Test: `test_the_zoom_loop_ignores_a_match_that_zooms_the_other_way`.

Open: the other three. Their wrong step has the right direction. In two it is only ln 0.14 and 0.17 off the
calculated one, and true steps are up to 0.19 off (99 of 100), so no limit separates them. In the third, zooming
out, it is 0.55 off. A narrower band than half to twice would catch that one, but how far true steps of real
cameras scatter has to be measured first: without a picture their zoom is 15 to 35 % off.

## 0.3.0: a weak match never proves an end stop in the range stage

The range stage took any match as the way moved. One wrong match with 9 pairs that stood still read as an end stop,
49 or 38 deg instead of 60, reported as measured. A step now needs 25 pairs, as a pair of map views does.
Weaker matches are not all wrong: 2 of 668 steps of a real camera were true with 9 and 16 pairs, both just before
the stop, which would probably have been lost without them. So a weaker match counts when it puts the camera within
half a step of where the pulse should have taken it. A stop takes more than that away, so it cannot be one.
Where every match is weak the ends are reported as "blind" and endless pan as "unknown", after a few pulses.
Test: `tests/gate/test_range_steps.py`.

## 0.3.0: short pulses at zoom are compared with each other

The speed at zoom is the slope of a line through short and long pulses. Long ones had to agree within their
direction, short ones not: one wrong match gave 1.7 instead of 3.25 deg/s, marked valid. A short pulse of less than
half or more than twice the median of all short ones of the axis is now left out. On a real camera they were 0.75 to
1.12 of the median (32 pulses). A wrong one inside that band stays and moves the speed by up to about 11 %, on top of the 6 % that pan reads low at tilt -20.
Open for 0.4.0: a pulse is measured without its direction, so a match that says "the other way" counts as a move forward.
Test: `tests/gate/test_zoom_short_pulses.py`.

Open for 0.4.0, found with seeds 0 to 99; each is reported honestly or corrected by a later picture:
- while the zoom speed is measured, the camera drifts from level to level (seed 58: from 2.5 to 1.1 deg below the
  upper stop), so the margin of 3 deg to a stop is used up. The level then fails and the next spot measures it;
- a single zoom spot 2 deg above the lower stop ends in "zoom incomplete" (seed 78): the map's range stops above
  the real stop, so the setup does not know how near it is;
- a first pulse that starts in the gear slack and is longer than about twice the slack is never suspect. The move
  is then believed to be longer by up to the whole slack (3 deg in the simulator: 6 of 9 deg went, 9 believed),
  until the next picture is found on the map. The picture already shows the shorter way, but `move_by` does not
  use it.

Open: the `zoomcheck` command makes one long pulse per direction and cannot notice a wrong match on it (1.06 instead
of 0.36 in the simulator). `long_confirmed` says so per axis. With `update_calibration` the result is still
written, also when it is not `valid`. The setup measures three rounds and is not affected.

## 0.3.0: what a move teaches the fast drive when gear slack is in it

The fast drive learns how far the camera goes compared with its calibration, and keeps that in a file. A move that
starts with gear slack falls short by up to 3 deg. Measured with the campaign case `drives`, seeds 0 to 99, one
end-stop model, and a camera 30 % slower than its calibration (how often both fast drives arrive):
- the shortfall is taken for slowness: 86. But a camera that is right was then taken for 13 % slow;
- a first move teaches nothing: 67, because the second move is planned as wrong as the first;
- the measured slack is the limit (now): a shortfall that it explains teaches nothing, only the rest counts: 85. That
  is not more often than the first version; the gain is that a right camera is no longer taught wrong.
A camera 30 % slower lies exactly on the limit of what is believed (0.7), so chance decides there.

A second reviewer found the same fault by another way: the fast drive knew only its own moves. After a careful way
home it had the last direction wrong, planned without the slack, fell 3 deg short and kept a factor of 0.70 for a
camera exactly like its calibration. Now the directions of careful drives, corrections and following are noted,
and the slack counts as possible after each of them, after a start, and when `expect_pose` or a start more than 2 deg
from the last known direction says that somebody else moved the camera. Without a measured slack only a move with
engaged gears teaches.
Tests: `tests/gate/test_fast_drive.py`, `test_the_first_move_...` to `test_gears_count_as_engaged_...`.

Open for 0.4.0, found in the same review; the picture at the end corrects each of them:
- in the simulator a new command ends the coasting of the axis before. A pan move with a tilt move right behind it
  is 1.2 deg short, and 13 deg teach a factor of 0.91. To be looked at on a real camera first;
- somebody turning the camera back by less than 2 deg is not noticed, and its slack can still be taken for slowness;
- the factor is applied after the slack is taken off, so a reversal of a slow camera falls up to 0.9 deg short;
- a way home that fails before the camera is located does not report its directions.

## 0.3.0: following measures a large zoom step too

After a zoom pulse the follower takes the zoom from the picture, but only for a scale between 0.5 and 2.
A pulse of 1 s can more than double the picture. The measured value was then thrown away and the
calculated zoom kept: 2.16 instead of 2.80 in one run. Now the scale must lie between half and twice of
what the pulse should do, in the right direction. Found by a gate test at seed 63.

## Open: small faults the new tests found

Each but the last has a test marked as a known failure (`xfail`, strict: it turns red as soon as the fault is gone).
None of them ends in "arrived" at a wrong place.
- `geometry.pose_after_rotation` takes the roll from a sine alone. It comes out too small when the camera
  looks down (at -40 deg about a quarter), and a match turned by 178 deg reads as 2 deg. The limit of 8 deg
  was found with these numbers. On four recorded maps of a real camera the exact roll would have refused
  good matches at tilts from -24 to -43 deg, some with more than 800 inliers. So the repair needs a new
  limit and a measurement first.
- Aligning to a picture at least twice as wide as the camera's own loses every match.
- The range stage ends with `NotSettled` where a few columns of scenery stand beside a plain wall: too much
  for "plain", too little to measure a shift on. Seen on the stand-in in a window of about 0.5 deg, not with
  real pictures; it has no test. Taking such a view for blind would let the stage go on, but also when
  wind or somebody else moves the camera, and then it must end.

## Open: a whole map can lie a few degrees beside the true direction

Found by the campaign (`drives`, seed 77). The map of six views lay 3.6 deg beside the directions of the
simulator, all views by about the same amount. In 150 simulated maps of this kind the worst view was more than
1 deg off in 28 and more than 2 deg in 5, at most 4.1. The version before builds the same maps. Drives and places
follow the map and end where it shows them, so a click on the map is not affected. Wrong are the numbers for pan
and tilt, and what is calculated from them near an end stop. To be looked at for 0.4.0: which of the first
moves of the map session loses these degrees.

## Open: a map can have a break that nobody is told about

Found on a real camera on 26 December 2026, in a map made two days before. Every drive across one zone about
15 deg wide ended its first move about 8 deg off in tilt (unless it ended at the upper end stop) and up to 18 deg
short in pan. Drives on either side of it did not. The map itself shows the cause: two neighbouring views there
match with 193 points, but the map holds them 9.9 deg apart from what the picture says, another pair 19.8 deg. The
pairs were rejected ("disagrees with the localized poses") and nothing more came of it.
Drives still arrive, because the picture at the end corrects them: 28 of 28 clicks that day, 27 of them checked on
the pictures against the whole map, 0.0 to 2.8 deg from the clicked spot. They need one correction more.
The break also teaches the fast drive: moves across it look 27 % slow, the others 19 % (medians). The factor
went up and down between 0.74 and 0.97. Giving short moves less weight was tried on the recorded moves of three days:
the mean error of the long ones falls from 7.7 to about 7.1 %. That does not repair the cause, so the rule stays.
For 0.4.0: name such a break when the map is made, and measure those views again or solve the map with the
rejected pairs in it.

## Open: tilt speed at 4x is uncertain on a camera that does not slow down at zoom

Found by a gate test at one seed in ten, and first taken for a fault of the test; a second reviewer showed that it
is real. The setup shortens the long pulse until the picture shifts by less than 40 % of its height. Near 4x, for a
camera as fast as at the widest view, 80 and 200 ms are left. With 8 % scatter the speed from these two is wrong
by up to 47 % (200 seeds), and the fixed part of a pulse is wrong the other way. Pulses of the measured lengths are
still right within 15 %, 400 ms within 20 %, 800 ms within 30 %. Corrections use such lengths: a reversal takes up the
gear slack first. With a bad table a zoomed view needs 4 to 6 corrections instead of 2 to 3 and ends up to 22 px off;
a visit allows 24. All 7 tables tried still ended aligned. Up to 2.6x, and in pan, the speed is right within 24 %.
The SV3C slows down at zoom and should be less affected; that was not measured.
For 0.4.0: a longer pulse split into parts with a look between, or a speed held near that of the level below.
`test_zoom_speed.py` keeps the fault as a known failure.

## Open: a half-covered start view is not always recognised

The setup rejects a start view with too few features (density below 0.6 of the map). In the simulator, with
a featureless sector over more than half of the start view, it still accepts 2 of 12 worlds with the
end-stop model `camera` and 1 of 12 with `motor`. The limit stays as it is: normal start views begin at
0.58, and a new rule needs pictures of real cameras.
