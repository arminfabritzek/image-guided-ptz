# Changelog

## 0.3.0

First version on PyPI.

Added
- Fast drive: `go_to_pose(pan, tilt, start=...)`, also for `go_to`, `go_home` and `run_patrol`. The whole
  way is planned at once and checked with one look at the end. If the picture does not confirm it, the
  careful drive follows. Zoomed places always use the careful drive.
- `drive_progress()`: where the camera should be by calculation, during fast and careful drives.
- `current_pose(near=..., near_only=True)` and `expect_pose()`: look near a known direction first
  instead of searching the whole map.
- The journal of a session says how close its decisions were to their limits (`limit`, `limits`): numbers
  only, nothing changes in what the camera does.
- `image-guided-ptz demo`: web page or one visit on a simulated camera.
- `image-guided-ptz paths` (`--create` makes the data folder) and `--version`.

Changed
- An installed package keeps its files in the data folder of the user, no longer inside the Python
  environment. Files an earlier version left there are used on, or named when another folder is in use.
  Nothing changes with `IMAGE_GUIDED_PTZ_HOME` or in a source checkout.
- A visit from a zoomed-in view and going home from a lost view look near the last known direction first
  and search the whole map less often (15 s per frame on a small computer). A wrong direction only costs
  time.
- Messages, the setup report and the web page are in English, except two words of `places patrol` on the command
  line ("TREFFER" for a hit, "daneben" for a miss). Programs that search these texts for
  German words need a change.

Fixed
- The end of the zoom range was recognised only by luck where the measured zoom scatters. The setup then
  ended without a zoom table (seen on Linux x86_64).
- A visit that arrives at a wrong zoom zooms out and tries once more, in small measured steps. Before, only
  a lost view was tried again and this visit counted as missed.
- `~` works in the data folder of `PlaceController` and of quoted `--data-dir` arguments.
- The bring-up no longer calls an axis dead when large gear slack swallows its first pulses.
- The setup no longer ends at the calibration when the bring-up did not get back to its start view.
- A place is no longer saved when the camera lost the drawn spot while centring on it after the zoom.
- A zoomed place is no longer saved when an end stop keeps the drawn spot outside the picture.
- A correction no longer moves an axis that is already close enough.
- A good start view is no longer refused as home because distant views matched it weakly. The three
  neighbours that overlap it most decide. The message says that the view may be used all the same.
- A camera that turns (almost) all the way round no longer gets a distorted map when its first and last
  views match each other. Set such a camera up again.
- A camera with pan stops far apart is no longer taken for one that turns without end. One match with the
  first view was enough for that, also a true one from the other end of a 350 deg range. The second stop was
  then never measured and the camera could take a short way that does not exist. If your camera has stops
  and the setup report says `endless: yes`, set it up again.
- A new zoomed place is no longer refused because of one wrong match in the last check of its zoom. The
  camera looks up to three times. Creating a place can take about 4 s longer.
- A zoom match that contradicts the direction of the zoom pulse is no longer believed. Fewer new places are
  saved at a wrong zoom; it can still happen at about 5x.
- One wrong match no longer sets a wrong end of the pan or tilt range. A weak match now counts only when it
  fits the pulse just sent. In a picture with very little detail the end is reported as not measured.
- One wrong match on a short pulse no longer gives a wrong speed at zoom that counts as valid.
- `zoomcheck` says in its summary that its long pulses are not confirmed (`long_pulses_confirmed`): it makes one
  per direction, so nothing notices a wrong match.
- Centring on a new zoomed place no longer steers on a wrong match. Before, the camera could drive away and
  the place was refused, or saved a few degrees off.
- The first move of a map session is no longer taken for an end stop when it only takes up gear slack.
  Before, the lower part of the map was sometimes missing, and with it the spots for the zoom table.
- Something that moves in front of the start view is less often taken for a near wall.
- Following no longer keeps a wrong zoom after a pulse that more than doubles the picture.
- A patrol that finds it too dark for the way home ends with its report. Before, it raised an error and the
  run was not recorded. The camera stays where it is, as before.

## 0.2.1

Fixed
- A missing home view raises `HomeViewError` and no longer ends the calling program.
- The warning about a distorted map comes from the map itself, not from one camera's pan angle.

## 0.2.0

Added
- Target following: `follow()`, `no_target()`, `hold_visit()`, `release_visit()`.

Changed
- No move on a single localization; long moves go in parts.
- Going home tilts up in small steps when the map does not match.
- OpenCV 5.1 or newer is required.

## 0.1.0

First version: setup, named places, patrol, command line, web page, Python API and simulator.
