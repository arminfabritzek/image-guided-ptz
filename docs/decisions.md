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
Still open in 0.4.0: a pulse is measured without its direction, so a match that says "the other way" counts as a move forward.
Test: `tests/gate/test_zoom_short_pulses.py`.

Found with seeds 0 to 99; each is reported honestly or corrected by a later picture. Where they stand in 0.4.0:
- while the zoom speed is measured, the camera drifts from level to level (seed 58: from 2.5 to 1.1 deg below the
  upper stop), so the margin of 3 deg to a stop is used up. Mostly closed: the level is repeated once per spot, further
  from the stop ("a zoom level that crept into a stop is measured again"). If that fails too, the next spot measures it;
- a single zoom spot 2 deg above the lower stop ends in "zoom incomplete" (seed 78): the map's range stops above
  the real stop, so the setup does not know how near it is. Still open: the repeat after a stop helps only where
  the range stage found the stop;
- open: a first pulse that starts in the gear slack and is longer than about twice the slack is never suspect. The move
  is then believed to be longer by up to the whole slack (3 deg in the simulator: 6 of 9 deg went, 9 believed),
  until the next picture is found on the map. The picture already shows the shorter way, but `move_by` does not
  use it.

Still open in 0.4.0: the `zoomcheck` command makes one long pulse per direction and cannot notice a wrong match on it (1.06 instead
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

Found in the same review and still open in 0.4.0; the picture at the end corrects each of them:
- in the simulator a new command ends the coasting of the axis before. A pan move with a tilt move right behind it
  is 1.2 deg short, and 13 deg teach a factor of 0.91. Since 0.4.0 the corrections and the fine way home wait 0.3 s between
  the axes ("the way home no longer swings around its goal"); the fast drive itself does not. To be measured on a real
  camera first;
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
and tilt, and what is calculated from them near an end stop. 0.4.0 changes nothing here: in its campaign the worst view
of a map was again up to 4.1 deg off, and 84 of 100 maps of `drives` were within 1 deg at every view, exactly as with
0.3.0. Still to be looked at: which of the first moves of the map session loses these degrees.

## Open: a view confirmed from far aside stays thin

A learned view keeps only the points that the confirming look shows again. A look from far aside shows only part of
the picture, so only that part is kept, for good: in the simulator a look 16 deg aside left 136 of 358 points (seed 53).
The view is right and is used, but it helps less: 135 matching points on the next visit instead of 160 to 190.
A later look from nearby does not fill it up. The test of the drives now takes the confirming look beside the
waiting picture; its limit stays. Not decided in 0.4.0: wait for a nearer look, or add points later.

## Open: the way out rules out only a zoom from the map that is far too low

When no picture tells the start zoom, the zoom the map gave is logged as the start zoom. The series of zoom pulses is
calculated from it, so a zoom that is far too low (about half or less) ends short of the stop and is dropped. One that
is less wrong is logged (2.5 at a true 4.0), and one that is too high as well, because the camera then simply stands at
the stop. The way home still ends near the true zoom, as it aligns with the start picture: from 2.5 at 4.30, from the
right 4.0 at 3.69, both within what the shortest zoom pulse coasts. Without any start zoom it stays at the wide stop
and says that it could not verify the return.

## Open: tilt speed at 4x is uncertain on a camera that does not slow down at zoom

Found by a gate test at one seed in ten, and first taken for a fault of the test; a second reviewer showed that it
is real. The setup shortens the long pulse until the picture shifts by less than 40 % of its height. Near 4x, for a
camera as fast as at the widest view, 80 and 200 ms are left. With 8 % scatter the speed from these two is wrong
by up to 47 % (200 seeds), and the fixed part of a pulse is wrong the other way. Pulses of the measured lengths are
still right within 15 %, 400 ms within 20 %, 800 ms within 30 %. Corrections use such lengths: a reversal takes up the
gear slack first. With a bad table a zoomed view needs 4 to 6 corrections instead of 2 to 3 and ends up to 22 px off;
a visit allows 24. All 7 tables tried still ended aligned. Up to 2.6x, and in pan, the speed is right within 24 %.
The SV3C slows down at zoom and should be less affected; that was not measured.
Not repaired in 0.4.0. What could help: a longer pulse split into parts with a look between, or a speed held near that
of the level below.
`test_zoom_speed.py` keeps the fault as a known failure.

## Open: a half-covered start view is not always recognised

The setup rejects a start view with too few features (density below 0.6 of the map). In the simulator, with
a featureless sector over more than half of the start view, it still accepts 2 of 12 worlds with the
end-stop model `camera` and 1 of 12 with `motor`. The limit stays as it is: normal start views begin at
0.58, and a new rule needs pictures of real cameras. Counted again for 0.4.0 (12 worlds, seeds 1 to 12):
1 with `camera` and 2 with `motor`, at 0.61 to 0.68. Still open.

## 0.4.0: a patrol that ended badly returns 2

`image-guided-ptz places patrol` returned 0 for every end but Ctrl-C, also when the camera was not at home: 0.3.0 had
turned the error of a patrol that finds it too dark for the way home into a report, and a script that looks only at the
exit code no longer noticed. Now it returns 2, as `places home` and `places visit` do, when
- the patrol did not end at home: too dark for the way, a safety stop, or a way home that no picture confirmed;
- too many visits in a row failed, also if the camera got home.

An ordinary end stays 0, also with a missed place in it or when dusk ended the patrol and the camera got home. Ctrl-C
stays 130, whatever the way home did. Test: `tests/gate/test_places_cli.py`.

## After 0.3.0: a wrong zoom match against the direction of the pulse

A zoom step is measured against the picture before and against the wide view. After a zoom-in the match with
the wide view was once believed although it said the camera had zoomed out (x86_64, one of 144 simulated
setups: a false match). The zoom loop then worked with a wrong zoom and the level at 3.8x was lost. A match
that contradicts the direction of the pulse by more than 5 % is ignored now. (0.3.0 got the same repair before
its release, see "a zoom match against the direction of the pulse is no measurement".)

This makes a wrong zoom rarer, not impossible: of 72 more simulated setups 2 still saved a close-up with a wrong
zoom. Close-ups at 5x stay unreliable on both processors: about three of four visits hit on x86_64 (54 of 71
before, 53 of 70 after) and 14 of 24 on arm64 (before). At 3.5x and below it is nine of ten or more on x86_64.

## After 0.3.0: long and short zoom pulses, by their real length

The setup measures the pan/tilt speed at a zoom level from a line through short (80 ms) and long pulses. Where
a camera does not slow down at zoom, the long pulse is halved down to 200 ms so that the picture still
matches. A simulated network camera on Linux x86_64 at three times the speed never got its Stop earlier than
145 ms (camera time) after the move, so its 80 ms pulses lasted 145 ms, the 200 ms pulses 205 ms, and less
than 0.1 s between them is no line. The level failed every time, also when measured again:

| Setups that measured every level | before | after |
|---|---|---|
| x86_64, 3 times the speed | 0 of 6 | 8 of 8 |
| x86_64, normal speed | 4 of 4 | not repeated |

At normal speed the 80 ms pulses last 81 ms, so a station is not affected by the processor. A connection that
needs more than about 80 ms from move to Stop would have been. The long pulse now stays 120 ms longer than the
short ones really were. The limit of 0.1 s for a line is unchanged.

## After 0.3.0: a second look before an end stop is reported

A pulse that hardly moves the picture was an end stop. Right after a change of direction it can be the play in
the gears, and in front of a plain wall a false match. Now a second picture of the same view is compared, then
one more short pulse goes the same way; only if the camera stands still again is it an end stop. An unmatched
picture counts as standing still.

168 free moves and about 20 real stops per row, 12 image noises, simulator:

| End-stop model, camera | false stops before | after | real stops missed | time against the stop |
|---|---|---|---|---|
| camera, usual gear play | 0 | 0 | 0 | 1.8 -> 2.1 s |
| camera, play x1.6 | 2 | 0 | 0 | 2.0 -> 2.2 s |
| camera, play x2.2 | 6 | 0 | 0 | 2.1 -> 2.1 s |
| motor, play x1.6 | 2 | 0 | 0 | 1.9 -> 2.0 s |
| motor, play x2.2 | 6 | 0 | 0 | 1.9 -> 2.0 s |
| motor, plain wall | 1 | 0 | 0 | 1.8 -> 2.0 s |

Wind moves the picture, too. Looking steeply down, where a pan hardly moves it, the first version of this check
took jitter for a camera that is free and pushed up to 7.0 s into the stop instead of 2.0 s. So:

- the picture counts as moved only if two frames (three after the short pulse) say so, by at least 10 px and
  half of what is expected;
- the short pulse is as long as its 30 px need at this tilt, at most 0.8 s;
- where even that would not show (a pan at 75 degrees down in the simulator) there is no extra pulse and the
  first impression stands, as in 0.3.0;
- two pulses in a row that seemed still and were cleared are a stop all the same. A camera that sways at its stop
  passes every check: with 16 px of sway and 2.2 times the usual gear play it pushed for up to 14.5 s, now 5.9 s,
  with as many false stops as before (2 in 224 moves). A pulse that shows its motion at once starts the count again.

60 pans into the stop per row, simulator, longest time against it:

| Tilt, jitter of the match | 0.3.0 | now |
|---|---|---|
| -8 deg, 3 px | 2.0 s | 2.5 s |
| -8 deg, 6 px | 2.0 s | 2.5 s |
| -60 deg, 3 and 6 px | 2.0 s | 2.8 s |
| -75 deg, 6 px | 2.0 s | 2.0 s |

This also repairs a known failure of the simulator tests ("OpenCV 5"): the bring-up's return to a zoomed start
view ended 1.17 deg off in tilt, because a pulse eaten by the gear play was taken for an end stop. Over 24 image
noises it ended within the test's 1 deg in 9 runs before and in 24 now; the test counts again.

The price is one more pulse of a few tenths of a second into a real stop. Alternative: compare the second
picture only; that does not help with gear play.

## After 0.3.0: a focus of its own for a place

Why: zoomed onto a near object, the autofocus often goes for the scenery behind it.

- The focus rectangle is separate from the rectangle of the place: the place is what should be in the picture,
  the focus rectangle what has to be sharp.
- One sweep from near to far; the best position must be 1.3 times as sharp as the middle of the sweep, else
  there is nothing to focus on and nothing is stored.
- A camera with absolute focus positions gets the position. One with focus moves only gets a number of steps,
  always counted from the same end, so play in the lens gear acts the same way each time.
- A visit checks the view with the autofocus on, because the reference pictures were taken that way, and sets
  the focus last. Such places do not use the fast visit.
- The autofocus is switched back on before every drive and at the end. It stays owed until the camera confirms
  it: `autofocus_off.json` in the setup folder is written before the autofocus is switched off and removed after
  the confirmation. A lost request is repeated by the next session, a killed program's by the next program (also
  by a setup). A camera without such a place never gets a focus command.
- Some cameras may switch the autofocus on and never report it. That would cost 1.5 s in every session and keep
  `focus_held_or_owed` true for good. After three commands in a row that were accepted without an error the command
  counts as done (`autofocus_unconfirmed.json` keeps the number, event `autofocus_unconfirmed`), also after later
  visits, until the camera confirms one. A failed request says nothing about the camera and is not counted. A camera
  that has no focus commands is owed nothing: the marker is removed.
- `focus_held_or_owed` tells whether pictures may show a fixed focus; nothing should be learned from them.
- `current_pose(measure=True)` ends a held focus: it looks at the scenery, which needs the autofocus.
- An ONVIF focus move returns at once while the lens still travels. The driver asks the imaging service until the
  lens stands still. A camera without such a status, or one that always answers the same, gets the time a slow
  lens (15 s from end to end) needs for the distance.
- The guard watches while a patrol stays at the place, because a camera that accepts "autofocus off" may still
  focus. It does not run after a single `go_to()`, nor where the focus was not set or has been given up.

| Default (`focus.py`) | Value | Why |
|---|---|---|
| look at the rectangle | every 5 s | one picture each; the lens does not move |
| clearly less sharp | below 60 % of what this visit started with | the measure does not depend on the brightness |
| for | 20 s | something passing or a gust in the rectangle is gone by then |
| set again | at most once in 15 min per place | wear, and an autofocus that keeps taking over cannot be beaten |
| counts as needed | only if the rectangle got 1.2 times sharper | else the scene changed, not the focus |
| give up | at least 6 visits in 24 h, half of them needed it | the place then uses the autofocus and says so |

The focus setting made on arrival does not count for the 15 minutes or for giving up.

Simulator, near object with the scenery behind it, 5 visits without and 8 with a focus of its own: sharpness
of the rectangle 2.7 with the autofocus, 17.9 with stored steps, 18.3 with a stored position (worst visit
16.5); every visit found its view. A visit takes 12 s longer with steps, no longer with positions. Finding
the focus takes about two minutes with the drive to the place, 40 to 65 s of it for the sweep (lens with 6 s
from end to end).

Focus commands are in a client of their own (`drivers/onvif_focus.py`), created only when a focus is used. The
PTZ client still has none, and its test for dangerous operations is unchanged. Alternative: methods in the PTZ
client; that would have meant weakening that test.

## After 0.3.0: following moving targets

- Known start: `start=(pan, tilt, zoom)` and `age_s`. Following then moves at once instead of finding out the
  zoom first, and boxes from before the camera stood still are left out exactly.
- Lead: a target that covered a good part of its way in both halves of the last seconds counts as moving. The
  aim is then where it will be half-way to the next look, at most a quarter of the picture away.
- Zoom pulses are sized by what the last ones did (between 0.33 and 3 times the expected change). A pulse near
  either end of the zoom range teaches nothing: it stops at the end, whatever its length.
- The way home: one zoom-out by calculation, a look near the calculated direction, the fast drive, one check on
  the home picture. If a picture does not confirm it, the careful way home follows.
- Accuracy of that way home: it ends with a closer alignment (4 instead of 6 px), and its pixel limits are for
  pictures 800 px wide and scale with the width. 24 ways home from 1.5x to 4x on 400 px pictures, distance from
  the start view, median / 9 of 10 / largest: 0.42 / 0.61 / 0.62 degrees in 15 s (median); the careful way 0.32 /
  0.52 / 0.57 degrees in 42 s. With unscaled limits it was 1.04 / 1.67 / 1.82 degrees in 11 s. `residual_deg` in
  the result is what the last picture says.

Comparison with a box detector in the loop, medians of 18 runs on x86_64 (6 noises, one box every 0.4, 1 and
2 s; the caller passes `age_s` and `start`). 0.3.0 -> now, in brackets with `lead=True`; "sized" is the share of
the time in which the box has about the wanted size:

| Camera, target | first centred s | centred % | sized % | home after s |
|---|---|---|---|---|
| even speed, sits | 11 -> 8 (8) | 82 -> 87 (87) | 56 -> 60 (60) | 41 -> 23 (22) |
| even speed, hops | 11 -> 8 (8) | 58 -> 58 (58) | 38 -> 39 (32) | 44 -> 20 (21) |
| even speed, walks | 9 -> 6 (6) | 64 -> 72 (81) | 0 -> 0 (0) | 38 -> 16 (17) |
| even speed, flies on | 11 -> 8 (8) | 32 -> 50 (50) | 4 -> 12 (12) | * |
| slow when zoomed, sits | 10 -> 6 (6) | 84 -> 90 (90) | 66 -> 73 (73) | 37 -> 17 (16) |
| slow when zoomed, hops | 10 -> 6 (6) | 45 -> 44 (45) | 32 -> 40 (27) | 37 -> 15 (15) |
| slow when zoomed, walks | 7 -> 4 (4) | 52 -> 53 (82) | 0 -> 0 (0) | 30 -> 14 (14) |
| slow when zoomed, flies on | 10 -> 6 (6) | 29 -> 64 (64) | 12 -> 33 (33) | * |

\* Not comparable: with 0.3.0 the camera was usually home already when the target left for good.

The lead is off by default. It keeps a walking target nearer to the centre and costs a hopping one its size, on
both cameras (39 -> 32 % at even speed, 40 -> 27 % when slow at zoom): several hops the same way look like steady
motion, the aim goes ahead and the zoom comes later. Small animals mostly hop. Stricter rules for "steady"
(4 or 5 boxes, a larger share in both halves) gave the size back and took the gain for walking targets away. The
test on a real camera decides again; who follows walking targets sets `FollowConfig(lead=True)`.

Tried and left out:
- Zooming out so that the camera keeps up with the target: a walking target on the slow camera was then centred
  73 % of the time instead of 85 %.
- A search after a loss (two short pulses along the last motion, one zoom-out before the timeout): a target
  that flies on was found again 1 to 2 s sooner, in the other scenes nothing changed or a resting target had
  the wanted size less often (64 -> 52 %, slow camera 75 -> 55 %). Holding still stays.

## After 0.3.0: more zoom rows where the speed jumps

The setup measures the pan/tilt speed every 0.1x from 1.8x to 2.2x and at 3.8x. Between the wide view and 1.8x
and from 2.2x to 3.8x the model draws a straight line. After the planned levels the setup now looks for the two
neighbours between which a 400 ms pulse changes its angle most. More than 1.35 times: one more level in the
middle, at most three in all. If the new row lies within 15 % of the straight line, the speed changes evenly
there and the gap is done. A level that fails is left out; the table is complete without it, and no other spot
is visited for it.

Error of the model's pulse angle from 1.05x to 4.5x (median of 4 setups; before on x86_64, after on arm64):

| Simulated camera | 90 % of the errors below | largest error | extra rows | setup |
|---|---|---|---|---|
| speed step at 1.4x | 36 -> 8 % | 55 -> 51 % | 2 | 42 -> 48 min |
| speed step at 2.8x | 57 -> 7 % | 81 -> 31 % | 2 | 40 -> 46 min |
| like the SV3C | 8 -> 7 % | 13 -> 12 % | 1 | 43 -> 47 min |
| slows down evenly | 10 -> 10 % | 20 -> 26 % | 2 | 41 -> 47 min |
| does not slow down | 6 -> 8 % | 7 -> 9 % | 0 | 39 -> 41 min |

The largest error stays right at the step, where any line between two rows is wrong. On a camera without a step
the extra rows cost some minutes once and bring nothing. Each one takes 2 to 4 minutes.

The complete table is written to `calibration.yaml` before the first extra row, and every try is noted before it
begins. Whatever ends an extra row (darkness, a lost connection, a stop) costs that row only: the stage ends with
the table it has.

Tried and left out: planning a time part by how long the levels before really took instead of a fixed three
minutes. With parts of 600 and 900 s the setup needed 7 and 4 parts before and after: it already measured up to
five levels per part, and a level takes about two minutes.

## After 0.3.0: automatic map improvement

Why: a map from autumn located 48 of 190 pictures of the same scene in snow. API:
docs/map-learning.md. The idea (further views per condition, the original always kept) comes
from the unmerged simulator-only branch of 11 December; the code is new.

- **An overlay, not a changed map.** Everything learned is in `<data-dir>/learned/`.
  `map.json`, `places.json` and the setup pictures are never written, so taking everything
  back is deleting that overlay, and an older version of the package simply ignores it. The
  alternative, versions inside `map.json`, could not promise that. A new setup makes the
  overlay void (fingerprint of the setup's positions).
- **Off by default**, and then the search does not even look at it.
- **The setup's views come first.** Learned ones are tried only while no setup view matches
  with 100 points. Near a pose at most four are tried.
- **A learned view answers only where the setup map does not**, or says the same as its weak
  match (within 3 degrees) with more points. Where the two contradict, the setup's answer
  stands. Near a pose it also has to agree with the calculated end of the drive. Two learned
  views that contradict each other say nothing.
- **Positions come from the setup map alone**, never through another learned view. The
  first version allowed four generations and eight measured steps in a row; errors added up
  to 5 to 8 degrees, and one such view then gave dozens of wrong answers. It also makes undo
  exact: nothing else rests on an entry. Drives that a learned view located do not change
  the drive factors either, and a place created that way is marked.
- **Nothing is learned from one picture.** It waits until a look at least ten minutes later,
  located without it and turned by at least a tenth of a picture, shows the same scene at the
  same position. The mean of the two measured positions is stored. Ten minutes also have to
  pass on the clock nobody sets: a small computer without a battery clock jumps by years.
- **Two looks located by the setup map, or a strong one.** One of the two may be measured by
  a step from a picture beside it if the setup map locates the other with 100 points; weak
  views that agree are not enough for that. Two steps from the same region share what is askew in the
  map there: they agree and are wrong together, and the number of points does not show it (a
  single step was more than 4 degrees off in 3 of 100 cases, also with 250 points). Without
  this rule 3 of 10 fresh random seeds had up to 11 more wrong answers on the autumn map.
- **Only points that moved along with the scene are kept.** Drops on the lens lie at the same
  pixel in every picture. In the first version, dirt over 18 % of the picture taught a view
  that afterwards "recognised" every direction and sent the camera up to 37 degrees away. The
  same rule removes burnt-in text and whatever stood there only once. The price: a camera
  that only ever looks in exactly the same directions learns no new map views, only
  pictures of its places.
- **What counts as a confirmed position**: one match of 100 points (false ones had 15 to 80
  on a real camera), or two different setup views that agree within 1.5 degrees; no other
  view may say otherwise nearly as strongly; and the calculated end of the drive has to be
  within 6 degrees, however long the drive was.
- **The matching points must lie across the picture**, over at least half of its width (2nd to
  98th percentile, all agreeing setup views together). A large object that was moved a few
  degrees and is free of snow, while the rest is under snow, matches strongly, and every
  setup view that shows it says the same wrong direction. In the simulator (objects of 20
  and 28 of 58 degrees, moved by 5.5 or 7) that taught a wrong view in 11 of 30 runs, with
  up to 42 of 48 searches wrong after the object was gone; now in none. The picture a step is
  measured from has to pass the same test. Still open: an object that fills most of the
  picture (40 of 58 degrees: 2 of 10 runs learned a view 7 degrees off).
- **A match must look like a turn of the camera.** Turning by an angle a changes the scale in
  the middle of the picture by cos(a)^-1.5. Right matches on real pictures were within 0.02
  of that (ln, 5th to 95th percentile). Of the autumn map's matches with 40 to 60 points, 4
  of 312 within 0.02 were wrong, 14 of 53 between 0.02 and 0.04.
- **The step across a sudden change.** After snow overnight the map confirms almost no
  position. A look is therefore also measured against one that the setup map located in the
  last 30 minutes. One step only: of 433 learned views measured directly or with one step, 1
  was more than 4 degrees off, of 71 with two or three steps, 34. For the same reason
  `fill_gaps()` closes only gaps right beside the known part of the map: one run measures the
  gap by a step, a later one confirms it with the located picture it starts from.
- **Pictures refused**: mean brightness below 45 or above 225, blur above 0.42 (113 real
  pictures: median 0.19 to 0.26, highest 0.47; the same ones with a slight artificial blur
  never below 0.42), or two pictures of one look that differ by more than 2 px.
- **If less than half of the textured cells appear again**, something large covered the view
  and the picture is thrown away.
- **Two limits for learned views, from real pictures**: at least 40 points, and at most 0.3
  image sizes between the picture and the learned view. With 0.4, 7 of 10 checks on the autumn
  map ended with 1 to 4 more wrong answers than without learning; with 0.3 those were gone.
- **Self-check.** A learned view that contradicts a strong setup match by more than 8
  degrees is taken out at once, above 5 degrees the second time. The first limit, 3 degrees,
  removed 20 of 29 learned views, all of them right: the views of a setup map disagree with
  each other by up to 7 degrees in places.
- **Limits**: 96 entries, 4 per spot, 64 MB, 40 waiting. The least used goes first, then the
  oldest. A view with fewer than 60 confirmed points is not kept: it could hardly answer.
- **One change at a time.** Every change takes a file lock, reads the file again, changes and
  replaces it. So an undo from the command line cannot be overwritten by an application that
  was just judging a picture. The new file is on the disk before it takes the name.
- **What was taken back stays away** for 14 days at that spot, or the next two looks would
  bring it back. The alternative, "switch off first", would have made a single undo useless
  in operation.
- **A folder that cannot be written never stops a search.** After a new setup the views of the
  old one are then only dropped in memory.
- **Places and home** get further reference pictures, always measured on the original; each
  stores where the centre of the original lies in it, so the target does not move. Below 100
  points the map has to confirm the position too. A place is always seen from the same
  direction, so what is on the lens is found with a picture of another direction from the
  last two hours, and painted over; without such a picture nothing is learned. Not covered:
  a reference picture that matches nothing at all after a night of snow. The place has to
  be saved again.
- **Faster matching.** The descriptor comparison is now a matrix product with exactly the
  result of OpenCV's matcher (400 real pairs, none different). Median time of a search
  without the feature extraction, map of 86 views, one thread, shared Mac (arm64):

  | Search | before | learning off | 26 learned views | 96 learned views |
  |---|---|---|---|---|
  | near, strong match | 244, 254 ms | 34, 43 ms | 45, 38 ms | 41, 38 ms |
  | near, weak match | 249, 264 ms | 45, 45 ms | 53, 48 ms | 48, 59 ms |
  | whole map, strong match | 4853, 5016 ms | 717, 791 ms | 862, 903 ms | 855, 905 ms |
  | whole map, weak match | 4712, 4913 ms | 837, 902 ms | 965, 877 ms | 854, 1084 ms |

  Two rounds each; other programs were running, so differences of a few milliseconds mean
  nothing. An earlier version on Linux x86_64, one thread, near search with a weak match:
  362 ms before, 67 ms with learning off, 80 ms with 96 learned views. Not measured on a
  Raspberry Pi or a small network storage device.

**The yardstick, fixed before the rework.** A first version was measured with "wrong" at
more than 8 degrees, one random seed and a fixed 6 degree reach. That hid a rise of wrong
answers at 5 to 8 degrees, so its figures are withdrawn. From here on:

- An answer is wrong when it is more than 6 degrees off; 4, 8 and 10 are reported as well.
- An autumn map and a winter map, each with at least five random seeds, with and without
  the strip in which the maps show the same scene at two positions.
- The reach is the one the drive really allows (5 degrees plus a quarter of the distance),
  with simulated drive errors of matching size.
- To pass, no map and no seed may have more wrong answers after learning than before, near
  and on the whole map.
- Kept apart, never used so far, measured once at the end whatever it shows: the seven
  recordings of the camera test of 17 December (pan, zoom, five follow drives).

**Results.** Recorded pictures of one outdoor scene in December (bare autumn, fresh snow,
thaw, after the thaw), searched in the order they were taken; all between 9 and 16 o'clock,
none known to be in fog, so dusk and fog are not covered; a picture is searched first and may be
learned only afterwards. The position comes from a map of the picture's own day (at least
100 points), never from the map under test. 30 random seeds, lowest to highest (mean):

| Map, search | found before | found after | not found before | not found after | wrong before | wrong after |
|---|---|---|---|---|---|---|
| autumn, near (924 pictures) | 537-554 (548) | 554-572 (565) | 356-367 (361) | 337-353 (344) | 9-21 (15.0) | 9-21 (15.0) |
| autumn, whole map | 582 | 585-596 (590) | 326 | 312-323 (318) | 16 | 16 |
| winter, near (561 pictures) | 407-421 (415) | 414-469 (438) | 119-130 (125) | 70-122 (101) | 17-25 (21.1) | 17-25 (21.1) |
| winter, whole map | 421 | 422-470 (440) | 107 | 58-106 (88) | 33 | 33 |
| winter with the strip, near (603, 15 seeds) | 448-461 (457) | 450-508 (475) | 120-135 (124) | 72-133 (106) | 19-24 (21.8) | 19-24 (21.8) |
| winter with the strip, whole map | 454 | 455-502 (470) | 107 | 59-106 (91) | 42 | 42 |

- **The winter rows are not a gain in operation.** The winter map was made on 16 December,
  13:19 to 13:32, and all 561 pictures searched in it are older (50 of 1 December, 511 of 11
  December, the day of the snow). They stand in for "a map without snow, then snow". For
  pictures taken after that setup the map needs no help: it finds 70 or 71 of the 71 of 17
  December by itself.
- **Nor does learning bridge the step from autumn to snow.** Of the 924 autumn pictures, 906
  are from two days, 11 December (456, snow) and 16 December (450, after the thaw). Near a
  pose, the autumn map finds 143 of the 456 in the snow, and 145 with learning; after the thaw
  388 of 450, and 402 with learning.
- No seed has more wrong answers than before at 6, 8 or 10 degrees, on either map, near or
  on the whole map, and no group of pictures has. The autumn map has no picture in the
  strip. At 4 degrees single seeds are up to 2 worse or better on the autumn map (mean 38.4
  before, 38.5 after near) and never worse on the winter map.
- Learned views gave 11690 answers: half within 0.9 degrees, 95 % within 2.7, the worst 5.8.
- Seeds 1 to 15 were used while the rules were changed; 16 to 30 only for the final rules.
  They use the same pictures, with other drive errors and so another choice of views. All 30
  were run again when the rule on the spread of the points was added: the figures above.
- **The gain is small and mostly within one session.** Of 1186 pictures newly found near a
  pose (without the strip), 704 were found by a view older than an hour, 34 by one older than
  a day. Pictures in fresh snow are found by views of the same snow, once the setup map has
  located something beside them.

**The final check**, run once after the rules were fixed, on the seven recordings of 17
December that nothing had used before (126 still pictures; 106 with a known position in the
autumn map, 71 in the winter map; five seeds):

| Map, search | not found before | not found after | wrong before | wrong after |
|---|---|---|---|---|
| autumn, near, learned from everything up to the day before | 5-8 | 1-5 | 0-4 | 0-3 |
| autumn, whole map, the same | 5 | 1-4 | 3 | 2-3 |
| autumn, near and whole map, nothing learned before | 5-8 | 5-8 | 1-5 | 1-5 |
| winter, near and whole map, both ways | 0-1 | 0-1 | 0 | 0 |

No seed had more wrong answers than before, at 4, 6, 8 or 10 degrees. The figures are from a
second run, after the rule on the spread of the points was added, so the recordings were no
longer unseen; the first run, without that rule, ended at 1-2 not found in the first two
rows and was the same otherwise. These recordings are
of the same scene without snow and one day newer, a mild test; the winter map had nothing
left to gain there.

**What did not work on the way**, each seen in these figures: four generations of learned
views and eight steps in a row (wrong answers near on the autumn map 14 before, 21 after, 56
with another seed); three steps in a row (18 of 40 checks failed); learned views answering
up to 0.4 image sizes aside (14 of 40 failed); two looks measured only by a step (3 of 10
seeds failed that five earlier seeds had not shown); a step confirmed by weak views (1 of 13).

## 0.4.0: a shorter setup

A setup on a real camera, driven by a small x86_64 computer, took 103 minutes of stage time: zoom 37, map 29,
self-check 12, calibration 9, localization 7, range 6 minutes. Two things cost most of it.

**The wait after a pulse.** It was the longest of four "still again" times of the calibration. On that camera two
were 0.6 s, one was not found and one was 1.8 s, so every pulse waited 1.8 s and then for two still pictures, 2.4 s in all. What
the wait has to bridge is only the delay of the picture: before that a picture still shows the old, still view. The
calibration measures this delay as well (`picture_delay_s`, the longest of at least two). The wait is now that delay
plus 0.1 s, at least 0.4 s, never longer than before; the test for two still pictures and the time after which a
view is given up are the same. The old wait stays:
- if the delay was not measured,
- after a zoom pulse, because an autofocus may start late,
- for pictures the map keeps,
- after two pulses in a row, or one that failed,
- if the picture does not show that the camera moved (next paragraph),
- for a picture with clearly less detail than the one before the pulse: a smear that clears over seconds looks
  alike in two early pictures (simulated: without this rule a tenth of the detail was left).

**Pictures that come late.** The delay is measured once, but a busy network can add a second for some seconds. Two
pictures from before a short pulse then look still. A first version took them for the result of the pulse: with 0.8
to 1.5 s more delay every one of 24 simulated setups up to the map had such pictures, speeds came out more than
twice as high and end stops were found where none are, and most of these setups still said PASS. Now a picture after the short
wait counts only if it differs from the one before the pulse: matched points shifted by more than 3 px. Only if
nothing matches does the still check decide, by the same 3 px: a camera that sways in the wind shifts by a pixel or
two, and with late pictures as well that was taken for the move (21 wrong pictures in six setups, now none). Otherwise the rest of the old wait follows and the still check is done again. After a pulse
into an end stop that is always so. Setups up to the map, 8 noises each, seconds on the simulator without computing
time:

| | normal delay | wrong pictures with 0.8 / 1.2 / 1.5 s more delay |
|---|---|---|
| old wait | 931 | 0 / 0 / 0 |
| short wait, first version | 654 | 57 / 81 / 98 |
| short wait, picture must show the move | 673 | 0 / 0 / 0 |

A delay longer than the old wait stays open. With 2 s, both ways take wrong pictures, the short wait somewhat more
often (25 against 16 in four setups). Also open: a stream that freezes during the move but sends the frozen picture
encoded anew each time. A picture repeated with the same bytes is not counted.

**Searching the whole map where the position is nearly known.** The self-check searched it 14 times, now once: for
the random pose, whose point is not to know. Everywhere else the setup looks near the last known position first and
accepts only a strong match (100 inliers), otherwise it searches the whole map as before.

Besides, a picture is searched for features once instead of twice, and the test of the map runs on up to four
cores with the same figures.

Twelve simulated setups before and after (four scenes, three noises, both end-stop models, computing time of a slow
computer added to the clock; all PASS):

| Mean of 12 | before | after |
|---|---|---|
| duration | 49.0 min | 35.6 min |
| map error, median / 90 % / largest | 0.098 / 0.191 / 0.312 deg | 0.084 / 0.165 / 0.248 deg |
| pulse angle error at zoom, median / 90 % / largest | 1.9 / 14.9 / 18.2 % | 2.2 / 15.1 / 18.3 % |

Single scenes gain 15 % (much gear slack, and a smear for 0.4 s after each stop) to 36 %. The number of pulses hardly
changed. "After" includes the faster search of the whole map as well.

Left out: fewer zoom levels or repeats and no check pulse after the gear slack (less exact, and the verdict would
rest on less), larger steps between the pictures of the map (a less exact map), map pulses without the end-stop
check between them (less safe), and staying at a zoom spot over a pause (in a pause the camera belongs home).

`--skip-zoom` leaves the zoom measurement out for those who want the map first. The result is never PASS then but
"zoom table incomplete", and zoomed places stay blocked until `--redo-zoom`. The largest usable zoom is then what was
measured, 1x without any level: following does not zoom in, and a new place is saved wide with a warning. That holds
for every incomplete table; before, following used the default of 10x or the range of the zoom drive.

## 0.4.0: the usable zoom is the measured one

The drive to the tele stop compares picture with picture. On a real camera the third pair did not match, and the
zoom range stayed at the lower bound of 1.8x although the levels were then measured up to 3.7x. Places drawn with a
rectangle and following used that bound. The highest measured level now raises it, also when an older file is
loaded; an incomplete table raises it only as far as it reaches, and nothing raises it beyond a measured level.

The zoom rates stay those of the first two steps, a third too low further in on that camera. No drive relies on them:
places and following measure the zoom in the picture after each pulse and learn the difference. Nothing reads the
table of times in `zoom.table`, so it is not extended.

## 0.4.0: a zoom level that crept into a stop is measured again

The pulses of a zoom level go one way and back, but not exactly; over the levels the camera creeps by a few
degrees. A spot three degrees from the lower tilt stop can so end in it: "tilt: end stop", or "speed not positive"
when the long pulses end halfway in the stop. The spot then counted as failed, and a map with one good spot got an
incomplete table (1 of 27 simulated setups with the "motor" stop model, before and after the shorter waits, with
different noises). Now the camera drives to the spot again and repeats that level, once per spot. Every limit of the
measurement applies to the repeat as well. Failures without a stop near, such as an image that does not match, go to
the next spot as before.

**A long pulse can also end in the stop after most of its way.** Only pulses below a quarter of the expected angle were
looked at again. At one seed of the gate two of three upward pulses at 3x were cut to 70 %; they agreed with each other,
so the third, right one was left out, and the table held 0.69 of the tilt speed. With the slack measured differently
up and down, a camera close to the stop gave 0.73 every time. Now a long pulse more than 20 % shorter than the longest one
of its axis is followed by one short pulse as well. If the picture stands still, it was the stop: the camera backs off, and
that pulse is left out. The level counts if two whole long pulses remain in that direction; else it is measured again
as above, and an extra row between two levels is left out. A first version gave the level up at the first such
pulse. That was too strict: at another seed 3.8x failed at every spot with two whole pulses at hand.
If the picture after the short pulse does not match, the long one is left out as well: that costs one pulse, no
longer the level.
What stays:
- A cut below 20 % is not noticed. Measured right at the stop, where every pulse up loses a part, the tilt speed was still up to
  23 % too low in the simulator (before 30 %). The setup measures at least 3 deg below the stop.
- The very first long pulse of an axis has none to be compared with. If it was cut, the other two of its direction leave it
  out as an outlier; two cut alike there are not noticed. The first direction leads away from the nearer tilt stop.
- Pulses that are all cut alike, in both directions, are not noticed. The camera would need less room than one
  pulse between its stops.
- Only pulses of the same length are compared. The long pulse of an axis gets half as long when its picture does not match,
  and longer when it says too little; the first one of a new length has nothing to be compared with.
- How much was cut decides what follows. A stop pulse that made less than 25 % of the way the model expects costs the level
  at once. One that made more is left out alone, and the level counts if two whole long ones remain in that direction.
- **A level that ended in a stop is repeated further from it.** With a slack measured larger upward than downward each of
  the three rounds ended about 1 deg higher, and the third one reached a stop 3 deg away. A simulated camera without
  scatter ended there all four times at two spots, and 3.8x stayed missing (seed 58). The repeat now keeps the usual 3 deg
  and three times the measured slack, one for each round. That is an estimate of the creep, not a bound: a take-up pulse is
  planned for 1.5 times the slack plus 0.2 deg, lasts at least 300 ms, and can go past the slack by as much (seed 47 crept
  3.2 deg per round with a slack of 3). It gives 5 deg for a slack of 0.67 deg (SV3C) and 12 for 3 deg. After a pan stop
  the tilt distance grows as well, without use or harm. A camera with less room between its stops is measured in the middle, which is never
  nearer to a stop than before. The first try still starts 3 deg away, and the level is still repeated only once.
  The same holds for an extra row between two levels (seed 72: the row at 2.9x crept into the stop, and the jump in the speed
  stayed unmeasured), but only once per spot, at that spot. If it fails again it is left out, and the table is complete.
- A camera more than 20 % slower in one direction gets one more short pulse for each long one. It moves, so nothing is left out.
- **A further try for a fine zoom level is thrown away only beside a zoom that counts.** Three zooms between 1.75x and
  2.25x are needed. A try at 2.226x was dropped because 2.262x had been measured, which lies above that range and does not
  count itself; the table stayed incomplete (simulator, camera model, seed 5). No number changed; at most one row more is
  measured. Still chance: all levels and four tries on two zooms (seed 26). The setup says so, and `--redo-zoom` repeats it.

## 0.4.0: the campaign next to the released 0.3.0

1848 runs of the final code (docs/campaign/0.4.0.md) have no violation, and no rate is in doubt against 0.3.0. The rates of the
maps and of the pan stops are the same. Three setups got worse, all with the end-stop model `motor`, and one got better (seed 11):
- seed 9, on another processor setting: the setup stops at the home stage. The start view has 0.57 of the map's median
  of matching points, and the limit is 0.6. 0.3.0 passed this run;
- seeds 8 and 35: the zoom table stays incomplete.

Each says so in its result. PASS is 48 of 50 instead of 49, and 16 of 17 instead of 17 on other processors. These numbers
are too small to prove a small regression or to exclude one. The final campaign counts the same seeds again.

## 0.4.0: what ran on a real camera

27 December 2026, state `97ba99f`, one real camera with zoom, by day: following with the map, including the corrected zoom at
the largest zoom, wide and zoomed places, a patrol, Stop, and the way home. All passed.

28 December 2026, the code of 0.4.0, the same camera, by day, dry, some wind, on a copy of its map:

| What | Result |
|---|---|
| zoom measurement again (`setup --redo-zoom`) | complete up to 3.72x in 21 min; it was 37 min on 24 December with older code |
| five visits to four zoomed places (1.6x to 2.6x), from different sides | five hits, 0.3 to 1.2 % of the picture width off, 65 to 139 s each |
| Stop while driving and while zooming | no further drive; the running pulse (2 s at most) ended first, then the camera zoomed out |
| way home | three times, 56 to 74 s, within the tolerance |

- At the first measuring spot the step to 3.8x was not measured in the picture. The setup said so, went to a second
  spot and measured it there.
- The speed falls in a step on this camera: 0.33 of the wide speed at 1.78x, 0.16 from 1.84x to 3.7x. The levels
  between 1.8x and 2.2x are there for this.
- At one place the autofocus chose the background, and the nearer railing was not sharp. The visit hit all the same. A
  focus of its own for a place is made for this; it was not tried.

Not run there: a complete new setup, the focus of a place, map learning, `fill_gaps`, and anything at night.

## Open after the last review of 0.4.0

Nothing here moves the camera without an end or reports a wrong arrival. Repairs change `src/` and need a new campaign.

- `fill_gaps` (`stages/gaps.py`, `_visit`): when the last step of a gap ends the visit, the camera has moved, but the last known
  position is still the one before. In the simulator the next gap then started 8 to 11 deg wrong in most runs, once the
  position was lost, and the drive factor for tilt down was learned as 1.116 instead of 0.978.
- `go_home_from` (`stages/places.py`): no zoom-out is sent when the estimate is 1.05x or less. A true 1.05x stayed; from 1.07x on
  it was corrected.
- 0.3.0 opens a data folder of 0.4.0, but saving a place there drops the focus, and by its code also the learned view, of all
  places. It does not know that 0.4.0 may have left the autofocus switched off after a crash.
- `PlaceController.close()` sends its Stop last, after the learning and the autofocus. Every action stops its own pulses.
- `calibration.yaml` and `map.json` are written in place; a power cut in that moment can damage them. Older than 0.4.0.
- The campaign has no case for map learning, `fill_gaps`, the focus of a place or the way home after following, and
  `tools/faults.py` puts no fault into those files. Their own tests cover them: of 12 faults put in by hand, 10 were found.

## 0.4.0: a learning test stood on its limit

`test_place_and_home_get_further_pictures_and_do_not_drift` was green on every real machine and red with the arithmetic of
processors without FMA (`OPENBLAS_CORETYPE` Prescott, Nehalem, Sandybridge). An arrival is weak below 0.3 of the usual points,
51 there, and the snow of the test keeps some 25 to 85. With one arithmetic the first arrival at the place had 50 points and
waited for a second look, with the other it had 57, and nothing was learned at the place in five rounds. Both follow the rule.

- No other amount of snow helps. With 40 different snows on two kinds of processor, the old test passed 26 and 28 times
  (amount 0.15), 35 and 37 (0.18), 35 and 37 (0.2), 30 and 32 (0.22). With less snow place or home learned nothing in five
  rounds, with more some visits did not arrive or learned too little. That is a rate and no yes or no.
- The test now sets the usual points far above the snow, so that every arrival is weak. Before that it checks that place and
  home both count their points. The limit had no exact test; it has one now, on both sides, and the counts of both
  processors are kept as a recorded case. `src/` did not change.
- Open: the test also wants every hit within 1.5 deg. The package promises 3 % of the picture width, about 1.9 deg there. The
  test runs with one noise, where the largest value is 0.54 deg; with 320 other noises two hits were at 1.53 and 1.74 deg.
  At least the second one used no learned picture, so it was no drift.

## 0.4.0 next to 0.3.0, with everything new switched off

Compared pulse by pulse on the simulator, 8 noises, each action from the same start and the same data folder,
made by 0.3.0:

| Action | the same pulses | what differs |
|---|---|---|
| create a wide place, careful way home, careful visit, fast drive | 32 of 32 | |
| create or visit a zoomed place | 12 of 16 | 0.3.0 took gear play for an end stop; the second look does not |
| patrol | 0 of 8 | the same, once in every run |
| fast visit | 0 of 8 | the last correction: its pixel limits scale with the picture (400 px wide here; none at 800 px) |
| fast way home | 0 of 8 | the closer alignment: 10 s instead of 6 s on average |

Adding map learning (off) changed no pulse at all in 84 further actions, both end-stop models.

## 0.4.0: fewer waits on the way

Two drives of 0.3.0 on a small network storage device took long: 237 s home from a view turned far below the map,
86 s to a new wide place from 4.5x. Their journals show where the time went: 126 s in four searches of the whole
map (15 s per frame) in the first, 33 s in seven zoom steps with a wait after each in the second.

**Whole map.** A sample of 250 points of the picture is compared with every view; the six views it fits best are
compared fully first. If one matches with 100 points or more the search ends there, otherwise all views are compared.
In the pictures recorded so far, from one scene, no position with 100 points or more was wrong ("the inlier minimum
stays at 15"). That proves nothing for other places, so two frames still have to agree. Recorded map of 83 views, 83 of its own pictures (each without itself) and 18 others, one thread, arm64:

| | matcher of 0.3.0 | before | now |
|---|---|---|---|
| strong match (99 pictures), median | 4.4 s | 0.57 s | 0.09 s |
| weak or none (2 pictures) | 4.3 s | 0.46, 0.53 s | 0.52, 0.59 s |
| found | - | 100 of 101 | the same 100, same view, points and position |

The best view was among the first four of the sample in all 96 pictures with a strong match of a first run. Maps of
up to 12 views and other detectors than SIFT are searched as before. Not measured on a small computer.

**Zooming out.** The steps are short because each one is measured: their product is the start zoom, which the return
to a start view and `create_here` need. A visit, a new place and the way home end elsewhere. There
(`zoom_to_stop(quick=model)`) the first short pulse shows whether the camera is zoomed in at all; if so, one series
follows, sized by the calibrated rate for the known zoom, else for 5x or the calibrated range, plus 0.4 (ln), at most
8 s in pulses of at most 1.5 s, as before. The stop still needs two pulses that change nothing. The first of them is short: a camera that ignores
long pulses would otherwise seem to stand at the stop. An unmatched picture starts a series only once, so a plain
view does not push on and on.

A session killed later needs the start zoom for `return-home`. It is logged at the wide stop, before any pan or tilt:
the scale of a match between the wide view and the start view, or else the last view before the series. Zooming does
not turn the camera, so a match counts only if the picture centre stays within 5 % of the width, measured in the wide
picture. That leaves room for a zoom axis beside the centre. Simulated false matches (6x taken for 1.11x with 14
points, 10x for 2.84x with 9) were off by 12 % and 17 %; a higher number of points would not help, right matches had
9 to 19. The zoom the map gave is only the fallback, because the picture is measured now and the map can be wrong
(real 4.0x, map 1.6x). It does not count if the camera was not at the stop after the series sized by it. If nothing
is certain, nothing is logged and the camera stays at the wide stop, up to 5.9 deg off, rather than going to a wrong
zoom.

While the series runs from a known zoom, the estimate follows by calculation, so that following can take over. When it
reaches 1.0x the zoom counts as unknown until the stop is confirmed: a simulated camera that cuts long pulses short was
still at 2.52x then. Following asks the map in that case, and if that fails, zooms out to the stop itself.

Known limits:
- During the series a zoom above 1.0x is calculated too and can be too low when following takes over: by a factor of
  1.5 in the simulator, 2.3 with a camera that cuts pulses at 700 ms. Following then corrects more often and zooms in
  less, but kept the target for 41 to 43 of 45 s. With "unknown" it zoomed out first and kept it for 25 to 28 s, so
  the calculated value is handed over.
- The way out disproves only a map value that is much too low. One that is too high is logged if no picture matches.
- Text written into every picture (date, camera name) matches at about 1.0x in the same place and can pass the 5 %
  rule: 1.17x was logged for a real 4.5x. `return-home` after a crash then stays nearly wide.

**Settled once.** The minimum wait is left out if the picture settled after the last pulse. A pulse that was
interrupted or failed is not on the list of pulses, so it clears that state before it is sent: with pictures 1 to 1.6 s
late the way back was otherwise judged on a picture from before the pulse (2.6 deg off, once reported as home). The
pictures of a new place, of a view at the tilt stop and those that may be learned keep the full wait, so that a slow
autofocus cannot spoil them for good.

**Lost below the map.** One step per pulse, up to two thirds of the picture, where the longest pulse reaches at least
80 % of that; other cameras go by thirds. The whole map was searched every two thirds with a hint and every third
without one; now it is every two thirds for both.

Simulator, 10 starts per row, a whole-map search counted as 3 s, both end-stop models:

| | seconds before | now | whole-map searches before | now |
|---|---|---|---|---|
| home from below the map, no hint | 78, 72 | 68, 67 | 4.8, 4.5 | 4.1, 4.1 |
| the same with a wrong hint | 75, 74 | 68, 68 | 4.1, 4.1 | 4.1, 4.1 |
| no hint, tilt three times as fast (20 deg/s) | 61, 62 | 56, 54 | 5.0, 5.0 | 4.1, 4.1 |
| new wide place from 4.5x | 48, 48 | 43, 43 | 0 | 0 |

Only the third row covers the single long tilt step; the simulated camera is otherwise too slow for it.

All ended where they should. The median error is the same as before (2 deg, mostly the offset of this simulated map),
the largest 2.9 instead of 2.5 deg in the third row and not larger in the others.

Left out:
- Skipping the search for views with few points: the view far below the real map had as many as any other.
- A coarser alignment on the map picture before the one on the home picture: the way home ended up to 1.6 deg off in
  the simulator instead of within 1 deg.
- Searching for the second frame only near the first: little gain once the likely views come first, and the two
  frames would no longer be independent.

Tests: `tests/gate/test_faster_drives.py`. Not checked one by one on a real camera.

## 0.4.0: a second look where one picture decided

`move_by` already looked twice before an end stop (see "After 0.3.0: a second look before an end stop is reported").
Two other places decided on one picture:

- **Alignment.** A large pulse without motion was an end stop at once. Now the next picture of the same view is
  compared; if it shows the motion, the drive goes on from there. There is no extra pulse: a small pulse needs two in
  a row anyway.
- **Range stage.** A step that moved less than 40 % of what is expected ended the sweep. Now one short pulse (0.6 s at
  most) goes the same way first. If it moves the picture the sweep goes on; an unmatched picture counts as standing
  still. The simulator with one picture from before the pulse ended a sweep 11 deg after its start before, and with
  9 deg of gear slack the model does not know after 2 deg; now both reach the stop. Price: four short pulses more per setup.

**Weak matches.** True matches of views with little detail have 8 to 13 points, wrong ones mostly 8 to 15, so no number
separates them. A match below 25 points therefore needs a second picture: a strong match there counts itself, a weak
one must agree within 3 % of the width and 0.10 (ln) in zoom. Where the zoom was just measured the match is held against
that instead, as before. Known limit: a wrong match that comes twice in the same place still passes; the check at the
end of the way home sees it. The second picture takes a moment, so later pictures have other noise: in the simulator's
fresh snow, 20 noises and 60 visits each, 60 visits hit without this rule and 59 with it. The one miss was 0.134 (ln) off
in zoom (0.10 allowed); no match had been refused.

**Zoom spots.** With one spot, wind there ends the zoom table. If fewer than two views qualify, views from 0.65 image
widths beside home on are looked at from 0.80 widths away (at most 0.15 beside the view that was judged). The limit of
0.75 stays, and the spot is still checked for texture and stillness before it is used. Of 72 simulated maps four had
one spot, now three.

Whole setups, simulator: 24 worlds with the end-stop model `camera` and 6 with `motor`, all pass before and after.
On average 731 pulses before and 733 now (`camera`), 737 and 751 (`motor`); 35.9 and 36.1, 36.4 and 37.1 minutes.

Left out, because 42 whole setups showed no effect:
- Calibration pulses that avoid an expected motion near 20 px: a pulse just below is not checked for a stop, one just
  above is, and neither answer was wrong.
- A second try for a spot refused as unsteady: none of 42 was refused (0.04 px at most, the limit is 0.15).
- Aiming at gaps of 0.04 instead of 0.02 between fine zoom levels: all tables were complete, and one more zoom step of
  about 12 % can land on a level that was already measured.
- The median of three looks at home: six of 168 ways home, all during the bring-up with the uncalibrated model,
  ended 8.2 to 12.7 px off (the limit is 8). The camera stood there, so more looks say the same.
- Ranking views by score and then number: equal scores already keep the order of their direction.

**What other seeds showed.** The tests that only 0.4.0 has had run with one motor scatter; seeds 1 to 9 failed in 52 cases.
- `fill_gaps` gave the learning the view at its start, but not a view on the way that the setup map knows. A picture
  waiting one step behind such a view never got its second look: with seeds 6 and 7 nothing was learned in nine runs.
  Now it is given, and both learn in the second run. What the two looks have to prove is the same.
- Zooming out in one series put the session's zoom back to the value from before the first, measured step. A job that
  took the camera over right then was told 1.41x while it stood at 1.0x (seed 13). Now the measured value stays.
- The first fast drive after a start learned a wrong drive factor: which way an axis turned last is not known then, so
  the gear slack was missing in the plan, and the camera seemed slow (0.72 to 0.87 with a motor exactly like the model).
  The next drives turned up to 35 % too far, and `fill_gaps` lost its position every time (seeds 30 and 45). For a
  while the first move of an axis then taught nothing; what it teaches now is under "0.3.0: what a move teaches the
  fast drive when gear slack is in it". Steps that fill a gap are noted there too.
- Left as it is: the alignment accepts the zoom after five zoom pulses, whatever the last one did. After a killed
  session the zoom ended up to 10.7 % off, once after a look that was 2.9 % off (3 % is the limit). The shortest zoom
  pulse coasts by up to 14 %.
- The other tests asked for more than is promised, or for a chance event (a first look in snow that is confirmed, a
  pulse of a certain length). They now repeat the drive, or compare with the tolerance the result itself names.

## 0.4.0: the way home no longer swings around its goal

The way home ends with fine corrections (since 0.4.0 to 4 px instead of 6). An application that tests with the simulated
camera found that they went back and forth: seeds 0 to 39 in two scenes, from a spot 34 deg away, took 13.0 s
(median) and 19.4 s at most, and 12 of the 80 more than 16 s. Two causes:
- The tilt command followed the pan command at once. A new command ends the coasting of the axis before, so every
  pan step was 1.2 deg short of its calculation, and the next correction had to repair it. Now 0.3 s lie between
  them (`FAST_AXIS_PAUSE_S`), in the corrections of visits as well. The fast drive itself still has no pause: its one look at
  the end corrects the error once.
- An axis already within the return tolerance was driven away and back when its smallest step was too long for the
  rest. This back-off is now left out there (`backoff_within_tolerance=False`), in the fine corrections only.

Now 11.4 s (median) and 15.8 s at most. The camera rests 0.27 deg (median) and 0.67 deg at most beside home; before it was
0.22 and 0.64. **The pause is proven in the simulator only.** The SV3C coasts for about 0.25 s after a stop, but whether
its next command ends that, and whether 0.3 s is enough for other cameras, nobody has measured.

The same review found that the calculated position of a careful drive left out the gear slack of every step back.
With a camera 8 % off its model it ended up to 3.7 deg beside the true direction, now up to 0.4. The calculation keeps its own
note of the directions; what the drive factors learn from stays with `PlaceRunner._note_directions`.
Tests: `tests/gate/test_fast_drive.py`, `test_a_pan_correction_...`, `test_the_way_home_does_not_back_off_...` and
`test_progress_follows_a_careful_drive_too`.

## 0.4.0: a map that tears is reported, not repaired

Found on a real camera on 26 December 2026, in a map made two days before. Every drive across one zone about
15 deg wide ended its first move about 8 deg off in tilt and up to 18 deg short in pan, and needed one correction
more. In the map two views there matched with 193 points, but were held 9.9 deg apart from what the picture says,
another pair (123 points) 19.8 deg. The pairs were left out ("disagrees with the localized poses") and nobody was told.
The break also taught the fast drive: moves across it looked 27 % slow, the others 19 % (medians).

**The matches were right, the map was wrong.** Measured only where the two pictures overlap, every one of the good
matches is a pure turn of the camera, to 0.55 deg.

**The likely cause is the width of the lens.** All good pairs solved together, the error in pixels (robust cost):

| Free besides the views and the bend of the lens | Error | Result |
|---|---|---|
| elevation of the start view | 651 | 17 deg lower than calibrated |
| width of the lens | 222 | 49 deg instead of 36, bend 0.18 |
| both | 222 | nothing more is explained |

`geo.estimate_focal` does not know that a lens bends the picture. A simulated lens of 48 deg with a bend of 0.18 is
read as 1.34 times its focal length; the map needs 1.38. That fits, but it is an estimate from the matches: the
width of this lens has not been measured in another way.

**Why nothing is repaired.** A first version of this change took the elevation for the cause and solved the map anew
with it. A second reviewer showed that this fits as well: when a camera that looks down pans, the picture also turns, and a
wrong width turns it much as a wrong elevation does. In simulated maps with a right elevation and a wrong lens
that repair was accepted 40 times of 40, and the largest error of a direction grew from 2 to 5 deg to 15 to 32. A right
repair would have to change the calibration, the map, places, home, learned views, the end stops and the drive
factors together. That is not safe within this change, so the user is told and the map stays as it is.

What is done, when the setup has finished the map:
- A break is a pair that matches well (25 points or more, a pure turn) and that the map holds more than 5 deg apart.
- With a break, the pairs are solved in memory with the lens free, with the elevation free, and with both. One of them is
  named as the likely cause only if it leaves at most 0.6 of the other's error, if more than half of the breaks fit then
  (3 deg), and if both together are not clearly better. A lens less than 10 % off is not named, nor an elevation less
  than 1.5 deg off.
- In 79 simulated maps with one cause and a break, that cause was named each time. In 6 with both and in 16 with only a
  bent picture, none was.
- The note in the setup's result says where, how far, and that likely cause or "The cause is not clear (a lens that
  bends the picture can do this as well)". When the map stage runs again, the old note goes first.
- When most of the good matches are no pure turn of the camera, there is hardly a pair to judge. The note then says
  "could not be judged", instead of nothing.

Limits:
- A map bends before it tears. With a small error of the lens or of the elevation there is no break, and nothing is said.
- **A lens that bends the picture is reported as breaks although every match and the width are right, and the wider the view
  the more.** With a bend of 0.1 most simulated maps of a 47 deg lens had one or two such pairs, 4 to 5 deg apart, with
  0.2 more than a hundred. In another set of maps a bend of 0.1 gave 1 break at 45 deg, 40 of 106 pairs at 70 deg (up to
  8.5 deg) and 14 at 90 deg (up to 17 deg). How many depends on the map too: a third set, four rows over 220 deg, had 33 of
  375 at 45 deg and 179 of 276 at 70 deg. They are reported without a cause; the note names the bend as a possible
  one. The limit of 5 deg stays: higher, it would miss real breaks.
- At 90 deg with a bend of 0.3 none of 89 pairs could be judged ("could not be judged", see above).
- One wrong match is reported as well, without a cause. `map_extend` names breaks in its report, but no cause.
- Open: a calibration that measures the bend together with the width.
- Checked with the numbers of one real map and on the simulator, **not on a camera**.

## After 0.4.0: following keeps the camera calm

Released with 0.5.0.

A real camera with a slow zoomed drive followed a target that hardly moved. For two minutes it went past it, back and
forth, before it zoomed in; then it made 13 corrections in 56 s, because the box jumped between two targets. The turn of
every pulse was measured between the pictures before and after it, and compared with what was planned.

| Lead | Result |
|---|---|
| Pulses too long at the zoom of the home view (1.9x) | **Yes.** The camera turns with 0.31 of its wide speed there, the calibration said 0.15. Tilt pulses planned as 0.50-0.64 deg turned 1.20-1.54 |
| The measured turn never changes the next pulse | **Yes.** The ratio stayed at 2.2-2.8 through 18 tilt pulses |
| One dead zone of 0.04 for start and stop | **Yes.** The offsets went from -0.045...-0.08 to +0.04...+0.08 and back |
| The zoom waits for the centre | **Yes.** First zoom 118 s after the start |
| The best score picks the box | **Yes**, in the application. Two targets sat 0.18 of the picture apart |
| Old boxes | **No.** Every pulse fits the offset in a picture taken at least 1.5 s after the last stop |

### What was changed, and the sizes

- **Two zones.** With the camera at rest the centre of the box jumped by 0.085 of the width (median) and by up to 0.138,
  by up to 0.115 of the height, and by 0.18 between the two targets. So `calm_zone` is 0.2: the next round number above all
  of these, and the box is still well inside the picture. `dead_zone`, to which a correction goes, stays 0.04.
  The way back only starts from outside the calm zone, so an overshoot of less than that is left alone.
- **The size** jumped by up to a factor of e^0.99 on a still target: `zoom_calm_ln` is 1.0.
- **The turn is learned** per axis and for zooms within 10 % of the one it was measured at; the speed can fall in a step
  between two zooms. Gear slack is an angle and is counted apart. The first pulse of a run may or may not have taken
  it up: counted as if it had, because a move that falls short goes on, while one that goes too far has to turn back. If a
  pulse could not be measured and the target is on the other side now, the next one is half as long.
- **Zoom first.** The condition is the one that matters: the whole box, plus the way the target went lately until a move
  after the zoom is done, stays within 0.8 of the half picture. If only one axis is in the way, only that one is turned.
- **Walking targets.** The early zoom alone lost more of them. So it does not zoom in where the camera would turn more
  slowly than the target walks, zooms out if a steady walker leaves the calm zone, and uses one pulse of up to 2 s
  where the zoom slows the camera down.
- **Zoom out before giving up**, once per loss, after 40 % of the timeout. If the target is then found where it had been, it
  was never out of the picture, only not recognized (or it looks like the target only from afar): then this is not done
  again in this run. A first version zoomed out at every gap; a reviewer found that a detector with a picture every 2 s that
  misses one in ten swung the zoom for ever. The time until the look after this zoom does not count towards the timeout.
- **The zoom does not swing with the box.** Zooming back after zooming the other way counts as having the wanted size, so
  a box that shrinks and grows is followed once in and once out at most.
- **Two looks after a turn.** `nearest_box()` is asked before the next box is used, so the turn is measured as soon as the
  camera should rest. That picture may be late and still show the move, so what is learned comes from a second look, with the
  next box.
- **A false match cannot stay.** A pulse counts as a stall only against what the calibration expects, if that is less.
  Otherwise a camera at half its calibrated speed and one false match would lose the axis until the program ends.

Tried and dropped: a rule that zooms out as soon as a target seems to walk (the jumping box of a still target set it
off), and reversing for the last bit of room before a zoom (a slightly smaller zoom is calmer).

### Old and new on the simulator

The lens, speeds and slack of that camera, its speed at 1.8x as measured instead of as calibrated, a box that jumps
like the recorded one, 100 noises each. Old is the state before this change. "Corrections" are looks with a
pan or tilt pulse before the first zoom in; "turns" are changes of direction on the worse axis in 110 s (recording: 218 s).

| Target | Corrections, median / most | First zoom, median | Never zoomed | Turns, median / most | Lost |
|---|---|---|---|---|---|
| still, near the middle | 8 / 27 -> 1 / 2 | 39 s -> 6 s | 15 % -> 0 | 19 / 26 -> 0 / 1 | 0 -> 0 |
| still, far from the middle | 10 / 27 -> 2 / 3 | 46 s -> 12 s | 18 % -> 0 | 16 / 24 -> 0 / 1 | 0 -> 0 |
| two side by side | 9 / 26 -> 1 / 4 | 42 s -> 6 s | 17 % -> 0 | 18 / 24 -> 0 / 2 | 0 -> 0 |
| that recording, target by target | 12 / 50 -> 5 / 8 | 57 s -> 38 s | 1 % -> 0 | 35 / 45 -> 1 / 3 | 0 -> 0 |
| hops | 6 / 25 -> 1 / 3 | 31 s -> 7 s | 1 % -> 0 | 13 / 21 -> 2 / 4 | 0 -> 0 |
| hops far | 8 / 25 -> 1 / 5 | 36 s -> 8 s | 13 % -> 0 | 11 / 21 -> 3 / 6 | 13 % -> 4 % |
| walks and rests | 14 / 26 -> 2 / 28 | 66 s -> 11 s | 35 % -> 3 % | 13 / 23 -> 2 / 4 | 23 % -> 6 % |
| walks fast | 7 / 28 -> 5 / 25 | never -> 28 s | 77 % -> 1 % | 3 / 22 -> 4 / 6 | 70 % -> 28 % |

With a camera whose calibration is right at every zoom a still target was already zoomed in on after 7 s (now 6 s), but
with 3 turns (median; 18 at most), now 0 and 1.

With a picture only every 2 s, one in ten missed and a timeout of 8.2 s the losses were: still 15 % -> 5 %, hops 14 % -> 4 %,
walks and rests 33 % -> 8 %, hops far 30 % -> 15 %. The price: such a detector makes it zoom out and in about once per run
without need, and a target that stays for a minute has its size for about a tenth of that time less. Waiting for two or
three missed pictures instead would lose 35 % of the targets that hop far.

### What it does not do

- It does not tell two targets apart. If the followed one leaves, or is not recognized once, and another is near, that one is
  followed on. Two targets further apart than the calm zone (3.5 deg at 4x, every fifth box missed) still turn the camera
  back and forth, about half as often as before.
- A target that hops can leave the picture from the edge of the calm zone. In an application's simulation with 900 runs
  that happened in 22, mostly for a few seconds (before: 11); not found again were 1 (before: 2). A smaller zone would
  let the box that jumps between two targets move the camera again.
- A target that paces to and fro as fast as the zoomed camera turns stays in the picture, but smaller than wanted.
- A target that walks as fast as the zoomed camera turns is still lost in some runs, less often than before.
- No real animal or person was followed with it yet, only simulated targets on a real camera (below).

### On a real camera

30 December 2026, the camera of that recording. The target was a window that stands still, its box made to jump like the
recorded one; 60 s with the code before and 60 s with this one, from the same view (within 0.7 deg):

| | before | now |
|---|---|---|
| Corrections before the first zoom | 6 | 0 |
| First zoom after | 14.7 s | 0.7 s |
| Changes of direction | 18 | 0 |
| Moves | 24 | 7 |
| Last move after | 58.3 s | 27.7 s |

One run each, so it shows that the simulator had the direction right, not how often it works.

31 December 2026, the final code, the same camera by day, driven by an application. The target was simulated: boxes on a
stored path in the first picture, carried over into each later picture by matching the two. The camera and its pictures were
real. What this cannot show: whether a detector finds the target while the camera moves, and how an animal reacts to it.
The application brought the camera home by a preset of its own, so the way home of the package was not part of it. One
run each, limits set before:

| Target | Result |
|---|---|
| sits, box jumps like the recorded one, 110 s | no correction before the zoom (after 6.5 s), no change of direction, then 84 s without a move |
| two side by side, each missed in 3 of 10 pictures, 110 s | no change of direction; it zoomed out and in again once |
| walks to and fro at 0.3 deg/s, 120 s | visible in every still picture, one turn back for each turn of the target, the zoom never went back |
| sits 40 s, then leaves | following ended by itself, at home 24 s after it left |
| Stop during the first move | the picture moved for 0.7 s in all, then stood still |
| recorded path of two animals (49 points in 219 s) | never given up, 14 moves, 72 s without one; 7 corrections before the zoom after 71 s, **more than the 3 allowed** |
| visits to two places | arrived each time: one after 45 and 52 s, the other, 76 deg away, after 107 s |

All 7 corrections were in the first 30 s, while the target crossed the picture from the edge to the middle. The limit of 3 was
made for a target that sits. On the simulator the same path took 5 (median) to 8 corrections, and the zoom came after 38 s
(median).

The walk ran twice. In the first run the computer was busy with something else and had a picture only every 2 to 3 s for a
while. It zoomed out and in once without need, as in the simulator with such a slow detector (above).

Tests: `tests/gate/test_follow_calm.py`; each repaired cause is also a fault in `tools/faults.py`. Older tests that check how
exactly it centres set `calm_zone=0.04`, those that count every pulse switch the zoom out after a loss off. One bound is new:
as it zooms before it is centred, a rest too short for the shortest pulse may stay, up to half of that pulse (before: 0.06).
