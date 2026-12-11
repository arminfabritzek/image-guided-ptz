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

- `data/`, `reports/` and `.env` are still resolved relative to the source tree,
  as in the test bench; this fits an editable install. The new environment
  variable `IMAGE_GUIDED_PTZ_HOME` moves all three elsewhere. A better default for
  a non-editable install is an open point (docs/roadmap.md).
- The setup records the git commit of the source tree, not of
  `IMAGE_GUIDED_PTZ_HOME`.

## Dependencies

- OpenCV stays on 4.x: OpenCV 5 dropped AKAZE from the main package.
- `pytest` moved from the runtime dependencies into the `dev` extra.

## The one fix: a zoom rounded to 1.00x is reported

Creating a place lets the reference be up to about 13 % wider than requested
(`CREATE_ZOOM_UNDER_LN = 0.12`) and at most 3 % tighter. A rectangle that asks
for, say, 1.09x therefore ends as a wide place at 1.00x without a single zoom
pulse. That stays as it was; what is new:

- The create report carries `zoom_note`, a short German warning with the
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

## CI: required tests on macOS arm64, Linux for information

With the same Python, OpenCV and NumPy versions the simulator suites pass on
macOS arm64 but not on Linux. Two separate effects:

1. A marginal zoom step. The first zoom-out in some scenarios changes the zoom
   by about 2x in one pulse. On arm64 (macOS and Linux) the two images align
   only with the retry capture (quality 0.62); on x86_64 they do not align at
   all. The unchanged test-bench code gives the same numbers, so this is not
   from the migration.
2. Rounding differences between platforms. On Linux arm64, on the same
   hardware as the Mac (a Linux VM), a simulated setup builds a map with 55
   instead of 56 keyframes and the home stage fails. The result is identical
   in repeated Linux runs, with one or several BLAS threads: it is
   deterministic per platform, not random. The likely source is the math
   libraries (NumPy uses Apple Accelerate on macOS and OpenBLAS on Linux;
   the C library differs too); the exact first difference was not traced.
   The simulator pipeline turns such last-digit differences into different
   decisions (one keyframe more or less). On x86_64 CI the set of failing
   setup tests changed between runs on different CPU models, which fits
   CPU-specific code paths in these libraries.

So the required test jobs run on `macos-latest` (arm64), the platform the
suites are verified on, in their own workflow (`tests-macos.yml`, the README
badge). A `tests-linux` job in `ci.yml` runs the same suites on Linux arm64
and x86_64 with `continue-on-error` and prints the CPU and the BLAS library.
It runs only when started by hand (`workflow_dispatch`): on every push it showed
a red mark for the known Linux failures, which said nothing new. The privacy
job in `ci.yml` still runs on every push and pull request.
The macOS job runs automatically on pushes and pull requests to `main` only in
the public repository (`github.repository` is checked); in a private copy or a
fork it runs only when started by hand (`workflow_dispatch`), because macOS
minutes count tenfold for private repositories. The README states both limits; the roadmap has the zoom-step fix, which needs
a real-camera test. Making the pipeline robust on Linux is open.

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
