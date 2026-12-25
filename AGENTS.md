# Working on image-guided-ptz

For people and coding agents. The package drives real cameras of people we do not know, so a change is
finished when it is proven, not when it is written.

## Two kinds of statements

- **Must always hold:** every start of the motor gets its stop, no drive outside the map, "arrived" only
  where the camera really is, no crash, a refusal gives its reason. These are tests, and they pass in 100 %
  of the runs on every computer.
- **Is a rate:** how often a place is found with real pictures. One run says nothing about it. Rates are
  counted over many runs by `tools/campaign.py` and compared with the last release.

Do not write a rate as a test, and do not accept a failed test as "only a rate".

## Rules

1. No limit is loosened to make a test green, neither in the package nor in the test.
2. No test is skipped, or repeated until it passes. A known fault that stays is a strict `xfail` with its
   reason, and stands under "Open" in `docs/decisions.md`.
3. A decision in a test must not lie close to a limit. Build the situation so that it is clear; do not
   search for a seed that works. "Exactly at the limit" is tested on the deciding function
   (`tests/gate/test_limits.py`).
4. All chance comes from `PTZ_TEST_SEED` (`image_guided_ptz.testing`). A new or changed test in `tests/gate`
   passes for the seeds 0 to 99 at both end-stop models: `python tools/seeds.py tests/gate/test_x.py`.
5. A test that fails on another computer is first saved as a case in `tests/replay` that is red everywhere.
   Only then it is repaired. Show both: red on the commit before, green after.
6. A new function that looks at pictures gets its part in the stand-in (`testing.py`) and a small test with
   real pictures in `tests/gate/vision`.
7. A new limit goes into `limits.py`, with rows below, at and above it.
8. Before a release the campaign runs once in full and its table goes into `docs/campaign/`
   (`docs/releasing.md`). GitHub runs no campaign, it only checks the table.

Where the tests are and how to run them: `tests/README.md`. Why things are as they are: `docs/decisions.md`.

## Privacy

No camera addresses, credentials, home-directory paths, locations or pictures of real cameras, neither in
code nor in tests, commits or docs. `python3 tools/privacy_check.py --all` must find nothing.
