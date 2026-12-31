# Changelog

## 0.5.0 (December 2026)

Everything marked with (*) changes how a camera moves. It ran on the simulator, and on 30 December 2026 on one real camera
that followed a thing that stands still, with a box made to jump like one of a real detector: 60 s with the code before
and 60 s with this one. Corrections before the first zoom 6 -> 0, first zoom after 14.7 s -> 0.7 s, changes of direction
18 -> 0. On 31 December the same camera followed simulated targets that sit, walk, stand side by side and leave: the
camera and its pictures were real, the target was a box on a stored path. **No real animal or person was followed with this
version yet.** Maps, places and calibrations of 0.4.0 stay as they are.

Changed: following keeps the camera calm
- (*) Two zones around the centre. Nothing is corrected while the target is within `FollowConfig.calm_zone` (0.2 of
  the frame per axis, new); a correction then goes on to within `dead_zone` (0.04, as before). A detector whose box
  jumps on a still target, or between two targets that are both in this zone, no longer moves the camera.
- (*) It zooms in as soon as the whole box stays inside the picture for it, centred or not. Before, the zoom
  waited until the target was within 0.04 of the centre.
- (*) It learns from the picture how far a pulse turns the camera at this zoom (`TURN_GAIN_LIMITS`), and keeps that
  until the program ends. Before, a camera that is faster there than its calibration swung past the target for minutes.
- (*) Once the target has its size, the zoom moves again only when the area is off by a factor of e (`zoom_calm_ln`).
- (*) A target that walks faster than the zoomed camera turns is followed from further out, and one long pulse (up to
  `max_slow_pulse_ms`, 2 s) replaces several short ones where the zoom makes the camera slow.
- (*) Nothing seen for 4 of the 10 seconds after zooming in: it zooms out once before it gives up (`widen_after`), and
  looks once more. `target_given_up` then comes a few seconds later than `lost_timeout_s`.
- `nearest_box(boxes, frame_shape)`: which of several boxes is nearest to the target followed so far, with the
  camera's own movement taken into account. It does not tell one target from another.
- `calm_zone=0.04, zoom_calm_ln=0.28, widen_after=1.0` come close to the old behaviour. The learned turn and the
  early zoom stay.

## 0.4.0 (December 2026)

Everything marked with (*) changes how a camera moves and is **not tested one by one on a real camera**, only on
the simulator. On one real camera, following with the map, places, patrol and Stop passed on 27 December 2026 with an
earlier state, and the zoom measurement of the setup, zoomed places, Stop and the way home on 28 December with the
code of this version. A complete new setup has not run there. The two larger additions are off until you use them: maps that improve themselves, and a focus of its own for a place.

Added: maps that improve themselves (off by default)
- **The gain is small, and it does not bridge the step from autumn to snow.** With recorded pictures of one
  outdoor scene an autumn map found about 2 more of 100 pictures after learning, and hardly any more in fresh snow. After
  a real change of season make a new setup. Learning is off until you switch it on.
- (*) With `set_map_learning(True)` the map adds further views by itself (another light or weather) from
  ordinary drives and visits, and places and the home view get further reference pictures. Two looks at least
  ten minutes apart must agree; the pictures of the setup are never changed. Checked with recorded pictures of
  real cameras and on the simulator. See docs/map-learning.md.
- `map_learning()`, `undo_learned(id)`, `undo_all_learned()`, `learned_image(id)` and `map_areas()` show and take
  back what was learned; event `map_learned`; command `image-guided-ptz map-learning`.
- (*) `fill_gaps()` drives to spots the map cannot locate and learns them. A view on the way that the setup map knows
  counts as a second look, like the one at the start.
- Nothing is learned while the lens is held at the focus of a place, or while the camera has not confirmed that
  its autofocus is back.

Added: a focus of its own for a place (off until a place gets one)
- (*) For cameras whose autofocus goes for the background: draw what has to be sharp, the focus is moved once
  through its range, every visit sets the best position. Web page card "Focus", `find_focus()`, `nudge_focus()`,
  `clear_focus()`, `live_picture(focus_peaking=True)`. Needs a driver with focus commands; the ONVIF driver has them.
- `focus_held_or_owed`: pictures may show the fixed focus of a place.
- Event `autofocus_unconfirmed`: the camera accepted "autofocus on" three times without ever reporting it; from
  then on the command counts.

Added: following
- `follow(..., age_s=)`: how old the picture is.
- (*) `follow(..., start=)`: where the camera looks when following starts.
- (*) `FollowConfig(lead=True)`: aim ahead of a target that moves steadily. Off, because hopping targets then have
  the wanted size less often.
- `forget_pose()`: somebody else moved the camera.
- Event `target_given_up` when following is over, before the camera drives home, also after a stop or an error
  (`target_lost` still comes when it is there).

Changed
- `places patrol` prints "hit" or "missed" after each visit, no longer "TREFFER" or "daneben". Programs that read this
  line need a change.
- `places patrol` ends with exit code 2 when it was too dark for the way home, after a safety stop, after too many failed
  visits in a row, and when the way home was not confirmed; before, with 0. An ordinary end (0) and Ctrl-C (130) stay.
- (*) Following corrects the length of its zoom pulses by what the last ones did.
- (*) After following, the camera drives home with the fast drive if the picture confirms where it looks
  (`FollowConfig.fast_home`); otherwise as before.
- (*) The fast way home, also with `go_home(start=...)`, ends with a closer alignment on the home picture.
  On the simulator it takes about 10 s instead of 6 s from a view 20 degrees away.
- (*) The pixel limits of the alignment after a fast drive scale with the width of the picture. Nothing changes
  for pictures 800 pixels wide.
- (*) A move that seems to push against an end stop looks at a second picture and sends one more short
  pulse before it reports the stop. Two pulses in a row that needed this second look are a stop in any case.
- (*) A fast drive corrects its drive factor only by what gear slack cannot explain, also after a start, a careful drive
  or a step into a gap of the map.
- (*) The fast way home no longer swings around its goal: a short pause between pan and tilt, and no turning away
  from what is near enough. In the simulator 15.8 s at most instead of 19.4 s.
- The calculated position of a careful drive (`drive_progress()`) counts the gear slack of a step back.
  Before, the next drives could turn too far and needed a correction.
- (*) Following that takes over while a visit zooms out gets the zoom measured last, not the one from before.
- (*) The alignment on a picture and the setup's search for the end stops look twice as well: a single picture
  without motion, for example one from before the pulse, is no end stop any more.
- (*) A match of fewer than 25 points no longer steers the alignment or the way home by itself: the next picture must
  say the same, or the zoom just measured must fit. Otherwise it counts as no match.
- (*) A map with fewer than two spots for the zoom measurement also uses views a little nearer to home, looked at
  from further away. The distance to home a spot needs is the same.
- (*) The setup measures up to three more zoom levels where the pan/tilt speed changes a lot between two
  neighbours (2 to 4 minutes each). A camera whose speed hardly changes gets none.
- (*) From a strong zoom a visit, a new place and the way home zoom out most of the way in one series of pulses
  without a look in between: 4 waits instead of 7 or more. No pulse is longer than before (1.5 s), Stop acts between
  two of them, and the two looks at the wide stop remain. The start zoom, which `return-home` needs after a crash,
  then comes from a match of the wide view with the start view, or from the map if there is no sure match. If neither
  is certain, or if the crash comes before the camera is at the wide stop, `return-home` does not know it and leaves
  the zoom wide.
- (*) Lost below the map, a camera whose longest pulse reaches that far tilts up in steps of two thirds of a picture
  instead of one third. The whole map is searched every two thirds in any case.
- (*) When the alignment after a drive finds nothing, the camera is looked for where the drive ended before the whole
  map is searched.
- (*) A picture that has settled is not waited for a second time (about 2 s each, several times per drive). Two
  fresh frames without motion are still needed. After an interrupted or failed pulse, and for pictures that are
  stored as a reference, the full wait stays.
- Searching the whole map compares the likely views first and stops if one of them matches strongly: about a sixth
  of the time on a map of 83 views, with the same result for all of 101 recorded pictures. Weak and unknown views
  are compared with every view as before, which costs a tenth more.
- (*) The setup is shorter. After a pan or tilt pulse it waits for the measured delay of the picture instead of the
  longest time any test move needed; two still pictures are required as before. If the picture does not show that the
  camera moved (the pictures may come late for a while), after a zoom pulse, for pictures the map keeps and for
  pictures that look smeared the wait is the old one. Limits and verdict are unchanged. Twelve simulated setups took
  36 instead of 49 minutes on average.
- (*) In the setup a position is looked for near the last known one first. Only a strong match counts there,
  otherwise the whole map is searched. The test from a random pose still searches the whole map.
- The setup's test of the map uses up to four processor cores; the figures are the same.
- (*) `image-guided-ptz setup --skip-zoom` leaves the zoom measurement out. Map and wide places are ready earlier,
  zoomed places stay blocked, the setup ends with exit code 5; `--redo-zoom` measures the zoom later. If all planned
  levels are there already, only the further ones are left out.
- (*) While the zoom table is incomplete, following zooms in only as far as was measured (event `follow_started` says
  so in `zoom_max` and `zoom_limited`), and a new place is cut to that zoom with a warning; before, following used up
  to 10x, and a new place was saved but could not be visited. Saving the current view beyond that zoom is refused.
- A picture is searched for features once, not again for the comparison after the next pulse.
- Finding a view on the map is faster for everybody, also with learning off: comparing the points of two pictures
  takes about a fifth of the time and gives exactly the same matches.

Fixed
- (*) A map that tears although its pictures match is reported at the end of the setup: where, how far, and the likely
  cause if the matches point to one, the width of the lens or the elevation of the start view. On a real camera drives
  across such a tear ended up to 18 degrees beside their goal and needed a second correction. The map is not changed.
  A wide lens that bends the picture gives such reports as well, or the note that the map could not be judged. See
  docs/decisions.md.
- (*) A zoom level that ended in the upper or lower stop is repeated further from it. Before, a camera that always
  moves alike ended there again, and the zoom table stayed incomplete (simulator). An extra row where the speed
  jumps gets the same second try.
- (*) Following a small target at the largest zoom no longer swings: when one pulse passed the limit, the camera
  zoomed out and in again without end. Seen on the simulator with the zoom speeds of a real camera; 0.3.0 has it too.
- (*) A connection that delays the Stop made short zoom-stage pulses nearly as long as the long ones; the setup
  then ended with "no line through the pulses" and without the 3.8x level.
- (*) If the setup's drive to the longest zoom lost the picture early, places drawn with a rectangle and following
  stayed below that zoom (1.8x on a real camera), although the zoom levels were then measured up to 3.7x. Now the
  highest measured level counts, also for the files of earlier setups: no new setup is needed.
- (*) A further try for a missing zoom level was thrown away beside a level that did not count itself; the zoom
  table then stayed incomplete although the zoom had been reached.
- (*) The zoom measurement creeps a little with every level. If that ended at an end stop, the spot was given up,
  and a map with one good spot got an incomplete zoom table. Now the camera drives to the spot again and repeats the
  level, once per spot.
- (*) The zoom measurement of the setup took long pulses that ended in an end stop after most of their way for a slow
  camera (0.7 of the true tilt speed near the upper stop). Now a clearly shorter one is checked with one short pulse,
  and left out if it was the stop.
- A drawn rectangle that needs more zoom than was measured gives a warning in the result
  (`warnings`, `requested.warnings`); before, the zoom was cut without a word.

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
