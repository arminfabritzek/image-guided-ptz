"""Do the tests find real faults? Puts known faults into a copy of the package, one at a time.

    python tools/faults.py [NAME ...] [--jobs 3] [--list] [--tests PATH ...]

Every fault gets a new temporary folder with the tracked files of this checkout, exactly one
change, and a run of tests/gate and tests/replay (seed 0, end-stop model ``camera``, then ``motor``
if that stayed green; the first failing test ends a run). First the unchanged code has to be green
with both models, in the same way. A table in markdown at the end. Ends with 1 if the
unchanged code is red, if a fault that the gate must find was not found, or if a fault could not be
tried: its old text is gone (the code changed: write the fault anew), or its new text does not run.

Kinds: ``repaired`` was in the package once and is put back as it was (CHANGELOG 0.3.0, "Fixed");
``built`` never was; ``matching`` makes the picture matching itself worse. The gate calculates its
matches, so how often matching works is a question for tools/campaign.py: a ``matching`` fault may
stay unfound here, and the table says so. Found or not, it tells nothing about the rate: gate/vision
sees coarse changes only, partly by chance.

All of them take about an hour with --jobs 3 (Apple M-series, low priority)."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("src") / "image_guided_ptz"
SUITES = ["tests/gate", "tests/replay"]
MODELS = ("camera", "motor")
MAX_SECONDS = 3600
# These compare the source text or the value of a constant with a copy of it. Any edit turns them
# red, also a harmless one: that proves nothing about what the camera does. The unchanged code runs them.
TEXT_ONLY = ["tests/gate/test_limits.py::test_every_named_decision_has_its_row",
             "tests/gate/test_limits.py::test_the_limits_have_their_values",
             "tests/gate/test_fast_drive.py::test_config_defaults_are_the_documented_ones"]
# the new text of a fault does not run: found by any test, for the wrong reason
BROKEN = re.compile(r"(?:\w+\.)*(?:NameError|UnboundLocalError|ImportError|ModuleNotFoundError|SyntaxError)\b")


@dataclass(frozen=True)
class Edit:
    file: str
    old: str
    new: str
    times: int = 1  # how often ``old`` stands in the file; all are replaced


@dataclass(frozen=True)
class Fault:
    name: str
    kind: str  # repaired, built, matching
    seen: str  # what a user would see
    edits: tuple[Edit, ...]

    @property
    def must(self) -> bool:
        return self.kind != "matching"


def one(name: str, kind: str, seen: str, file: str, old: str, new: str, times: int = 1) -> Fault:
    return Fault(name, kind, seen, (Edit(file, old, new, times),))


FAULTS = [
    # ---------------------------------------------- CHANGELOG 0.3.0, "Fixed", in its order
    Fault("zoom_end_by_luck", "repaired", "setup ends without a zoom table where the measured zoom scatters", (
        Edit("stages/calibrate.py", "(_tele_stall_ln(chain) if direction > 0 else ZOOM_STALL_LN)", "ZOOM_STALL_LN"),
        Edit("stages/calibrate.py", 'if c.get("scale") and not c.get("stalled")]\n        moving = [p',
             'if c.get("scale")]\n        moving = [p'))),
    Fault("wrong_zoom_not_retried", "repaired", "a visit that arrives at a wrong zoom counts as missed", (
        Edit("stages/places.py", 'if zres["status"] == "lost" or self._zoom_is_off(s, ref, anchor=used.anchor, ln_scale=used.ln_scale):',
             'if zres["status"] == "lost":'),
        Edit("stages/places.py", 'label="visit-again",\n                                              '
             "max_step_ln=ZOOM_STEP_TARGET_LN)", 'label="visit-again")'))),
    Fault("home_folder_not_expanded", "repaired", "`~/camera` as data folder: no map found", (
        Edit("api.py", "Path(data_dir).expanduser()", "Path(data_dir)"),
        Edit("cli.py", "Path(args.data_dir).expanduser(), sim", "Path(args.data_dir), sim"),
        Edit("cli.py", "Path(args.data_dir).expanduser(), tilt", "Path(args.data_dir), tilt"),
        Edit("places_cli.py", "Path(args.data_dir).expanduser()", "Path(args.data_dir)"))),
    Fault("slack_looks_dead", "repaired", "the bring-up calls an axis dead that has much gear slack", (
        Edit("stages/bringup.py", "for _ in range(MOVE_TRIES - 1):", "for _ in range(0):"),
        Edit("stages/bringup.py", "for _ in range(MOVE_TRIES):", "for _ in range(2):"))),
    one("bringup_not_zoomed_out", "repaired", "setup ends at the calibration after a bring-up that missed its start view",
        "stages/setup.py", 'if s.get("return_home_ok") is False:', "if False:"),
    one("drifted_place_saved", "repaired", "a new place is saved although the camera lost the drawn spot and drove away",
        "stages/places.py", 'if cres["status"] == "lost" and cres["pulses"] > 0:', "if False:"),
    one("spot_outside_saved", "repaired", "a zoomed place is saved that does not show the drawn spot (end stop)",
        "stages/places.py", 'if (abs(res["final_dx"]) * target.zoom > wide.width / 2\n                    or '
        'abs(res["final_dy"]) * target.zoom > wide.height / 2):', "if False:"),
    one("good_axis_corrected", "repaired", "a correction moves an axis that was right, and makes it worse",
        "stages/fast.py", "if attempt and abs(aim[i] - pose[i]) <= cfg.aim_deg:", "if False:"),
    Fault("start_view_far_neighbours", "repaired", "a good start view is refused as home", (
        Edit("stages/setup.py", 'c.get("near_density", c.get("density_median"))', 'c.get("density_median")'),
        Edit("stages/setup.py", 'c.get("near_nonrot", c.get("nonrot_median", float("inf")))',
             'c.get("nonrot_median", float("inf"))'))),
    Fault("full_turn_squeezes_map", "repaired", "distorted map on a camera that turns all the way round", (
        Edit("mapping.py", "turns = 360.0 * round((x[j, 0] - x[i, 0] - rel[0]) / 360.0)", "turns = 0.0"),
        Edit("mapping.py", "        r[0] = geo.wrap_deg(r[0])\n", ""))),
    Fault("endless_by_one_match", "repaired", "a camera with stops counts as endless; it takes a short way that does not exist", (
        Edit("stages/range.py", "                look = _look_at_first(tr, axis, d, first, travel)\n"
             "                if look is not None:\n                    looks.append(look)\n"
             '                    out["first_view_seen"] = looks\n'
             "            wrapped = _wrapped(looks, travel) if wrap_check else None\n",
             "                if tr.s.aligner.align(first.frame.image, tr.known.frame.image).success:\n"
             '                    out["end"], out["wrapped_by"] = "wrap", "first view"\n                    break\n'
             '            wrapped = "travel" if wrap_check and travel > 360.0 else None\n'),
        Edit("stages/range.py", "CAP_OVER_MODEL = 1.25", "CAP_OVER_MODEL = 1.0"))),
    Fault("one_look_refuses_place", "repaired", "a good new place is refused because of one wrong match", (
        Edit("stages/places.py", "CREATE_ZOOM_LOOKS = 3", "CREATE_ZOOM_LOOKS = 1"),
        Edit("stages/places.py", "        others.append(scale)\n",
             '        out["disagrees"] = scale\n        return frame, out\n'))),
    Fault("zoom_match_against_the_pulse", "repaired", "a new place is saved at a wrong zoom: a match that zooms out is "
          "believed after a zoom-in", (
        Edit("stages/places.py", '\n                and (guessed or limits.over("place.step_wide_way", direction * '
             'math.log(r.scale / z), -ZOOM_WRONG_WAY_LN))):', "):"),
        Edit("stages/places.py", '\n                    and limits.over("place.step_chain_way", direction * '
             'math.log(rc.scale), -ZOOM_WRONG_WAY_LN)):', "):"))),
    one("weak_match_ends_range", "repaired", "wrong end of the pan or tilt range after one wrong match",
        "stages/range.py", 'if (limits.count("range.step_points", r.inliers or 0, MIN_STEP_INLIERS)\n'
        '                        or limits.under("range.weak_step", off, WEAK_STEP_MAX_OFF * predicted)):', "if True:"),
    one("short_pulses_not_compared", "repaired", "wrong speed at zoom, marked valid", "stages/zoomcheck.py",
        "if len(shorts) >= 3:", "if False:"),
    one("long_pulses_called_confirmed", "repaired", "`zoomcheck` hides that nothing checked its long pulses",
        "stages/zoomcheck.py", '"long_confirmed": all(v is not None for v in spread.values()),', '"long_confirmed": True,'),
    one("centring_on_wrong_match", "repaired", "the camera drives away while it centres on a new zoomed place",
        "stages/places.py", 'label="create:recentre", known_scale=zr["reached"])', 'label="create:recentre")'),
    one("first_pulse_is_end_stop", "repaired", "the lower part of the map is missing: gear slack taken for an end stop",
        "control.py", "elif shows and first:", "elif False:"),
    one("slack_taken_for_slowness", "repaired", "after a start the fast drive takes a camera that is right for a slow "
        "one, and overshoots", "stages/fast.py", "low, high = 0.0, slack", "low, high = 0.0, 0.0"),
    one("slow_camera_not_learned", "repaired", "the fast drive gives up more often on a camera slower than its calibration",
        "stages/fast.py", "elif slack > 0.0:", "elif False:"),
    one("careful_drive_not_noted", "repaired", "after a careful drive the fast one plans without the gear slack, falls short "
        "and keeps a wrong factor", "stages/places.py", "for rec in s.pulses[since:]:", "for rec in ():"),
    one("corrections_leave_no_slack", "built", "gears count as engaged after small corrections; the fast drive learns slack "
        "as slowness", "stages/places.py", "self.gain.engaged.discard(axis)", "pass"),
    one("short_move_engages", "built", "gears count as engaged after a move shorter than the slack", "stages/fast.py",
        ">= max(model.backlash_deg(_key(a, d)), 0.01)}", ">= 0.01}"),
    one("moved_by_others_not_seen", "built", "the same after somebody else moved the camera", "stages/places.py",
        "self.gain.engaged.clear()  # somebody", "pass  # somebody"),
    one("gap_steps_not_noted", "built", "the same after filling a gap of the map", "stages/gaps.py",
        "runner._note_directions()", "pass"),
    one("way_back_pushes_into_the_stop", "built", "while it drives back over the range the camera keeps pushing into a stop",
        "stages/range.py", 'if row["matched"] and row["clean"] and row["predicted_deg"] > 1.0 and limits.under(\n'
        '                "range.back_end_stop"', 'if False and limits.under(\n                "range.back_end_stop"'),
    one("guard_stays_on_while_blind", "built", "the range measurement ends in front of a plain wall: it takes not seeing for a "
        "movement by others", "stages/range.py", "self.s.guard_external = False  # blind view",
        "self.s.guard_external = True  # blind view"),
    one("tilt_cuts_off_the_pan", "repaired", "the way home swings around its goal and takes up to 19 s instead of 10",
        "stages/places.py", "FAST_AXIS_PAUSE_S = 0.3", "FAST_AXIS_PAUSE_S = 0.0"),
    one("back_off_from_near_enough", "repaired", "at home the camera turns away and comes back, and stands no better",
        "stages/places.py", "backoff_within_tolerance=False", "backoff_within_tolerance=True"),
    one("steps_back_without_slack", "repaired", "the calculated position of a careful drive ends up to 3.7 degrees off",
        "stages/fast.py", "reversal=last is not None and last != direction).angle(duration_ms)\n        self.",
        "reversal=False).angle(duration_ms)\n        self."),
    one("break_not_told", "repaired", "a torn map is kept without a word: drives across the tear end up to 18 deg off",
        "stages/setup.py", "breaks = self._report_breaks()", "breaks = {}"),
    one("break_limit_far_too_high", "repaired", "pairs of views held up to 17 deg apart are not seen as a break",
        "mapping.py", "BREAK_DEG = 5.0", "BREAK_DEG = 50.0"),
    one("lens_taken_for_elevation", "built", "a map torn by a wrong lens width is blamed on the elevation of the start view",
        "mapping.py", "if explains(lens, elevation) and", "if False and"),
    one("half_a_cause_named", "built", "one cause is named although lens and elevation are both wrong",
        "mapping.py", "and both.cost >= CAUSE_SHARE * this.cost - _FIT_NOISE", "and True"),
    one("elevation_as_calibrated_named", "built", "the start view is said to look 0 deg lower than calibrated",
        "mapping.py", 'and abs(out["elevation"]["off_deg"]) >= ELEVATION_OFF_MIN_DEG', "and True"),
    one("silent_when_nothing_is_judged", "repaired", "a strongly bent wide lens leaves hardly a pair to judge, and the map counts as sound",
        "mapping.py", "if left_out > judged:", "if False:"),
    one("old_map_note_stays", "repaired", "a map made anew and sound still carries the note about its breaks",
        "stages/setup.py", 'notes = [n for n in said if not (n.startswith("map: ")', 'notes = [n for n in said if not (n.startswith("map!: ")'),
    one("breaks_judged_from_view_0", "built", "the elevation of view 0 is checked, not that of the start view",
        "stages/setup.py", 'judge_breaks(m, int(m.meta.get("fixed_keyframe", 0)))', "judge_breaks(m, 0)"),
    one("way_back_forgets_the_back_off", "repaired", "after backing off from a stop the gear slack is taken up on the wrong side",
        "stages/zoomcheck.py", "last_dir=last_dir, fit=fit)", "last_dir=-first_dir, fit=fit)"),
    one("zoom_forgotten_too_early", "built", "following takes the camera over near 1.25x and does not know the zoom",
        "control.py", "z if z > 1.0 else None", "z if z > 1.3 else None"),
    one("cut_short_not_checked", "repaired", "pulses cut short by an end stop at zoom are taken for a slow camera: 0.7 of the tilt speed",
        "stages/zoomcheck.py", "if small or cut_short:", "if small:"),
    one("repeat_at_the_same_distance", "repaired", "a camera that always moves alike creeps into the stop again, and 3.8x stays missing",
        "stages/setup.py", "return ZOOM_TILT_STOP_MARGIN_DEG + ZOOM_LONG_REPEATS * slack", "return ZOOM_TILT_STOP_MARGIN_DEG"),
    one("no_repeat_for_an_extra_row", "repaired", "an extra row crept into a stop, and the jump in the speed stays unmeasured",
        "stages/setup.py", 'elif ran_into_stop(error, current["measure_pose"][1], top, bottom) and', "elif False and"),
    one("fine_try_thrown_away", "repaired", "the zoom table stays incomplete although a further try gave the missing fine zoom",
        "stages/zoomcheck.py", "distinct_zooms(have) if counts else have", "have"),
    one("wall_by_three_neighbours", "repaired", "a start view is refused as near a wall when something moves in front of it",
        "stages/setup.py", "START_WALL_NEIGHBOURS = 5", "START_WALL_NEIGHBOURS = 3"),
    one("follow_drops_big_zoom", "repaired", "following goes on with a wrong zoom after a large zoom step", "follow.py",
        "0.5 < r.scale / math.exp(zm[0].predicted) < 2.0", "0.5 < r.scale < 2.0"),
    one("follow_swings_at_the_zoom_limit", "repaired", "following zooms in and out for ever around the largest zoom",
        "follow.py", "max(0.0, math.log(state.zoom_max / (state.zoom or 1.0)))", "math.log(state.zoom_max / (state.zoom or 1.0))"),
    one("follow_never_learns_to_turn", "repaired", "following swings past the target for minutes where the camera is faster than "
        "its calibration", "follow.py", "        st.learn(mv.axis, zoom, ratio)\n", ""),
    one("follow_has_one_zone", "repaired", "following corrects every small offset, back and forth", "follow.py",
        "        alone = max(cfg.calm_zone, cfg.dead_zone)\n", "        alone = cfg.dead_zone\n"),
    one("follow_centres_before_it_zooms", "repaired", "the zoom waits until the target is exactly in the middle", "follow.py",
        '    if zooms and zooms[0].predicted > 0 and limits.under("follow.zoom_room", zooms[0].predicted, room):\n        return zooms\n',
        ""),
    one("follow_zooms_on_every_box", "repaired", "a box that changes its size moves the zoom", "follow.py",
        "                        self.state.sized = True\n", "                        self.state.sized = False\n"),
    one("follow_zooms_out_at_every_gap", "built", "a detector that misses a still target now and then swings the zoom", "follow.py",
        "if widened_by and self._did_not_move(obs, widened_by):", "if False:"),
    one("follow_believes_a_false_match", "built", "one false match blocks an axis until the program ends", "follow.py",
        "min(mv.predicted, mv.calibrated or mv.predicted)", "mv.predicted"),
    one("follow_zooms_in_on_a_walker", "built", "the early zoom loses a target that walks", "follow.py",
        "    fast = drift or (0.0, 0.0)\n", "    fast = (0.0, 0.0)\n"),
    one("follow_learns_from_a_late_picture", "built", "a camera whose pictures come late is taken for a slow one", "follow.py",
        "                    self._look_where(before, pending)\n                    looked = True\n",
        "                    self._measure(before, pending, zoom_before)\n                    before, pending = None, []\n"),
    one("follow_takes_any_box", "built", "of two boxes the wrong one counts as nearest after a turn", "follow.py",
        "        points = self.track.points\n        if points:", "        points = self.track.points\n        if False:"),
    one("dark_patrol_unreported", "repaired", "a patrol that ends in the dark raises an error and leaves no report",
        "stages/places.py", "except SafetyAbort as exc:  # e.g. night has fallen", "except ZeroDivisionError as exc:  # e.g. night has fallen"),
    # ------------------------------------------------------------------------ stop missing
    one("no_stop_at_the_end", "built", "the camera may run on after a session", "session.py",
        "        try:\n            self.driver.stop()\n        except Exception as stop_exc",
        "        try:\n            pass\n        except Exception as stop_exc"),
    one("no_stop_on_ctrl_c", "built", "Ctrl-C leaves the camera moving", "session.py",
        "            try:\n                self.driver.stop()\n            finally:", "            try:\n                pass\n            finally:"),
    one("no_stop_after_following", "built", "following ends without a Stop", "follow.py",
        "s.driver.stop()  # whatever", "pass  # whatever"),
    one("stop_without_zoom", "built", "Stop does not end a zoom move", "drivers/onvif_driver.py",
        "self.client.stop(pan_tilt=True, zoom=True)", "self.client.stop(pan_tilt=True, zoom=False)"),
    one("stop_request_ignored", "built", "the Stop button does nothing during a drive", "session.py",
        "if self.cancel_event is not None and self.cancel_event.is_set() and not self._exiting:", "if False:"),
    # -------------------------------------------------------------------------- wrong side
    one("drawn_spot_mirrored", "built", "a new place shows the other side of the drawn spot", "stages/places.py",
        "anchor=target.anchor,", "anchor=(target.anchor[0], 1 - target.anchor[1]),", 2),
    one("no_wrap_at_180", "built", "a view just past 180 deg counts as a whole turn away", "geometry.py",
        "    a = (angle + 180.0) % 360.0 - 180.0\n    return 180.0 if a == -180.0 else a",
        "    return angle if abs(angle) < 200 else (angle + 180.0) % 360.0 - 180.0"),
    one("picture_centre_shifted", "built", "every view is taken 3 % beside where it is", "geometry.py",
        "return np.array(\n        [[focal_px, 0.0, width / 2.0]", "return np.array(\n        [[focal_px, 0.0, width * 0.53]"),
    one("overview_mirrored", "built", "the overview picture shows left and right swapped", "places.py",
        "canvas[take] = warped[take]", "canvas[take] = warped[:, ::-1][take]"),
    # --------------------------------------------------------------------------- limit off
    one("turned_match_accepted", "built", "the camera believes it stands where a rotated wrong match says", "mapping.py",
        "if res is None or abs(res[1]) > max_roll_deg:", "if res is None:"),
    one("few_points_are_enough", "built", "matches with five agreeing points steer the camera", "vision/align.py",
        "min_inliers: int = 8", "min_inliers: int = 5"),
    one("map_pairs_unchecked", "built", "one wrong pair of views bends the whole map", "stages/map_extend.py",
        'if limits.over("map.pair_pose", err, EDGE_CONSISTENCY_DEG, strict=True):', "if False:"),
    one("dark_picture_accepted", "built", "the camera drives in the dark, blind", "session.py",
        'raise SafetyAbort(f"image too dark', 'return SafetyAbort(f"image too dark'),
    one("patrol_goes_on_in_the_dark", "built", "a patrol does not end at night", "stages/places.py",
        "if light < self.cfg.min_brightness:", "if False:"),
    one("no_margin_at_tilt_stop", "built", "the zoom table is measured on a spot at the end stop", "stages/setup.py",
        "tilt = min(tilt, top - margin)", "tilt = min(tilt, top)"),
    one("no_wait_after_a_pulse", "built", "pictures are taken while the camera still coasts", "settle.py",
        "    t0 = now()\n    sleep(min_s)", "    t0 = now()"),
    # --------------------------------------------------------------- second look left out
    one("one_frame_is_enough", "built", "one wrong match on the whole map decides where the camera is", "stages/goto.py",
        "        if loc.success:\n            for other in ok:", "        if loc.success:\n            for other in [loc]:"),
    one("weak_match_near_hint_trusted", "built", "a similar-looking spot near the last direction is believed at once",
        "stages/goto.py", 'strong = loc.success and limits.count("localize.strong", loc.inliers, NEAR_STRONG_INLIERS)',
        "strong = loc.success"),
    one("weak_start_not_searched", "built", "a visit starts from a wrong direction after a wrong hint", "stages/places.py",
        "if weak and (loc.zoom or 1.0) <= WIDE_MAX_ZOOM:", "if False:"),
    one("return_not_corrected", "built", "one look counts as the return to the start view", "control.py",
        "for iteration in range(cfg.max_iterations + 1):", "for iteration in range(1):"),
    one("cached_picture_is_still", "built", "a camera that sends the same picture twice counts as standing still", "settle.py",
        'return "undecided"  # a cached snapshot', 'return "still"  # a cached snapshot'),
    # ------------------------------------------------------ outside the map, into the stop
    one("no_room_for_overrun", "built", "a fast drive near the border runs out of the map", "stages/fast.py",
        "max(0.0, room) / (1.0 + share)), delta)", "max(0.0, room)), delta)"),
    one("target_outside_the_map", "built", "a fast drive goes where the camera has never been", "stages/fast.py",
        "aim = (min(max(target[0], pans[0]), pans[1]), min(max(target[1], tilts[0]), tilts[1]))", "aim = tuple(target)"),
    one("pushes_on_into_the_stop", "built", "the motor keeps pushing against its end stop", "control.py",
        "if at_stop.get(axis) == direction:", "if False:"),
    one("no_pulse_back_from_the_stop", "built", "the camera stays pressed against its end stop", "control.py",
        'session.pulse(duration_ms=back_ms, note=f"{label}:{axis}:backoff", **{axis: -d})', "pass"),
    one("end_stop_when_looking_down", "built", "pan ends too early when the camera looks down", "control.py",
        "pan_scale = max(0.1, math.cos(math.radians(tilt_deg)))", "pan_scale = 1.0"),
    # ------------------------------------------------------ wrong place called arrived
    one("visit_hit_far_away", "built", "a visit counts as a hit with the place up to 25 % beside the centre", "stages/places.py",
        "ALIGNED_MAX_FOV = 0.03", "ALIGNED_MAX_FOV = 0.30"),
    one("visit_hit_at_any_zoom", "built", "a visit at a wrong zoom counts as a hit", "stages/places.py",
        "ALIGNED_MAX_LN_SCALE = 0.10", "ALIGNED_MAX_LN_SCALE = 9.0"),
    one("visit_error_hidden", "built", "a visit always reports that it is exactly right", "stages/places.py",
        "    e = math.hypot(fr.pixel_dx, fr.pixel_dy)\n    ln_s", "    e = 0.0\n    ln_s"),
    one("missed_zoom_step_ignored", "built", "wrong start zoom: one unseen zoom step is left out", "control.py",
        'gap = series > 0 or any(c["scale"] is None for c in chain)', "gap = series > 0"),
    # ------------------------------------------------------------ the second looks of 0.4.0
    one("drive_stops_after_one_look", "built", "a drive ends early: one still picture is an end stop", "control.py",
        'out["stop"] = moved is None or limits.under("drive.check_moved", moved, enough, strict=True)', 'out["stop"] = True'),
    one("align_stops_after_one_look", "repaired", "the camera stays beside the place: one still picture is an end stop",
        "control.py", "if again.success and again.quality >= cfg.min_quality and again.scale and any(", "if False and any("),
    one("range_stops_after_one_look", "repaired", "half of the map is missing: one still picture is the end of the range",
        "stages/range.py", "    return not moved, row", "    return True, row"),
    one("weak_match_steers", "repaired", "the camera drives the wrong way after a chance match of a few points", "control.py",
        "SURE_MATCH_INLIERS = 25", "SURE_MATCH_INLIERS = 0"),
    one("one_zoom_spot_is_enough", "repaired", "wind at the only zoom spot, and the zoom table stays incomplete",
        "stages/setup.py", "    if len(picked) < 2:", "    if False:"),
    # ------------------------------------------------------------- what other seeds showed
    one("zoom_of_before_handed_over", "repaired", "following takes over with the zoom from before the zoom-out", "control.py",
        "    if zoom is None:\n        session.zoom_estimate = None\n", "    session.zoom_estimate = zoom\n    if zoom is None:\n"),
    one("known_view_beside_a_gap_unused", "repaired", "gaps of the map are visited again and again, never learned",
        "stages/gaps.py", "found=moved, inliers=loc.inliers,", "found=None, inliers=0,"),
    # ------------------------------------------------------------------ home not reached
    one("home_at_any_distance", "built", "\"home\" is reported wherever the camera ended", "control.py",
        '                and limits.under("home.residual", abs(dx), tolerance["pan"])\n                and '
        'limits.under("home.residual", abs(dy), tolerance["tilt"]))', "                )"),
    one("home_offset_hidden", "built", "going home reports no error although there is one", "stages/places.py",
        '"dx": res["final_dx"], "dy": res["final_dy"],\n              "scale"', '"dx": 0.0, "dy": 0.0,\n              "scale"'),
    one("stays_zoomed_after_failure", "built", "after a failed visit the camera stays zoomed in", "stages/places.py",
        "zr = zoom_to_stop(s, -1)  # never strand", 'zr = {"reached_stop": True}  # never strand'),
    one("other_picture_size_not_resized", "built", "a place drawn on a picture of another size is not found",
        "stages/places.py", "if img.shape[1] != self.m.width:", "if False:"),
    # -------------------------------------------------------------------- following, files
    one("follows_old_boxes", "built", "following steers on where the target was before the last move", "follow.py",
        "                    if moves:\n                        ready_at = clock.now() + cfg.frame_delay_s", "                    if moves:\n                        ready_at = 0.0"),
    one("zoom_lost_at_takeover", "built", "following takes a zoomed visit over and turns far too much", "stages/places.py",
        'self.handover = {"zoom": zoom,', 'self.handover = {"zoom": 1.0,'),
    one("places_file_not_atomic", "built", "a power cut while saving destroys the list of places", "places.py",
        "            fh.write(text)\n        os.replace(tmp, path)",
        "            fh.write(text)\n        path.write_text(text)\n        os.replace(tmp, path)"),
    # ------------------------------------------------- the matching itself: tools/campaign.py
    one("ratio_test_loose", "matching", "more wrong matches, more missed visits", "vision/align.py",
        "ratio_threshold: float = 0.75", "ratio_threshold: float = 0.9"),
    one("few_features", "matching", "views with little detail are no longer found", "vision/align.py",
        "max_features: int = 2500", "max_features: int = 300"),
    one("ransac_coarse", "matching", "positions scatter, places end beside their spot", "vision/align.py",
        "ransac_threshold_px: float = 4.0", "ransac_threshold_px: float = 16.0"),
    one("pictures_shrunk", "matching", "small and distant detail is lost, high zoom is found less often", "vision/align.py",
        "max_dimension: int = 1280", "max_dimension: int = 320"),
    one("ratio_test_a_little_loose", "matching", "a few more wrong matches", "vision/align.py",
        "ratio_threshold: float = 0.75", "ratio_threshold: float = 0.8"),
    one("half_the_features", "matching", "views with little detail are found less often", "vision/align.py",
        "max_features: int = 2500", "max_features: int = 1250"),
    one("saved_points_rounded", "matching", "matches with saved views are up to 2 px off", "vision/align.py",
        "points=self.points.astype(np.float32)", "points=(np.round(self.points / 4) * 4).astype(np.float32)"),
]


def misfit(fault: Fault, root: Path = ROOT) -> str:
    """Why the fault cannot be put into this code; empty if it can."""
    for e in fault.edits:
        found = (root / PACKAGE / e.file).read_text(encoding="utf-8").count(e.old)
        if found != e.times:
            return f"{e.file}: old text found {found} times, not {e.times}: {e.old.strip().splitlines()[0][:60]}"
    return ""


def put_in(fault: Fault, root: Path) -> None:
    for e in fault.edits:
        path = root / PACKAGE / e.file
        text = path.read_text(encoding="utf-8").replace(e.old, e.new)
        compile(text, str(path), "exec")
        path.write_text(text, encoding="utf-8")


def copy_tree(to: Path) -> None:
    names = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    for name in filter(None, names.split("\0")):
        if (ROOT / name).is_file():  # not one that was deleted and not yet committed
            (to / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, to / name)


def first_failure(report: Path) -> tuple[str, str] | None:
    """(test, first line of the reason) of a JUnit report."""
    for case in ET.parse(report).iter("testcase"):
        for kind in ("failure", "error"):
            bad = case.find(kind)
            if bad is not None:
                return (f"{(case.get('classname') or '').rpartition('.')[2]}::{case.get('name')}",
                        ((bad.get("message") or kind).splitlines() or [kind])[0])
    return None


def run(tree: Path, model: str, tests: Sequence[str], options: Sequence[str]) -> tuple[str, str, str]:
    """("green" | "red" | "error", test, reason or summary) of one pytest run in ``tree``."""
    report, work = tree.parent / f"{model}.xml", tree.parent / f"work-{model}"
    env = {k: v for k, v in os.environ.items() if k != "PTZ_TEST_SHAKE"}
    env.update(PTZ_TEST_SEED="0", PTZ_SIM_END_STOP=model, PYTHONPATH=str(tree / "src"), OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    try:
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}",
                               f"--basetemp={work}", *options, *tests], cwd=tree, env=env, text=True, check=False,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=MAX_SECONDS)
    except subprocess.TimeoutExpired:
        return "error", "", f"no end within {MAX_SECONDS // 60} min"
    last = (done.stdout.strip().splitlines() or ["no output"])[-1]
    if done.returncode not in (0, 1) or not report.exists():  # not collected, wrong option, crash
        return "error", "", f"pytest ended with {done.returncode}: {last}"
    bad = first_failure(report)
    if bad is None:
        cases = list(ET.parse(report).iter("testcase"))
        odd = sum(c.find("skipped") is not None for c in cases)  # skipped, or a known failure (xfail)
        return ("green" if done.returncode == 0 else "error"), "", f"{len(cases) - odd} passed, {odd} skipped or known to fail"
    return ("error" if BROKEN.match(bad[1]) else "red"), *bad


@dataclass
class Row:
    fault: Fault | None  # None: the unchanged code
    state: str  # found, NOT FOUND, green, RED, ERROR
    model: str = ""
    test: str = ""
    reason: str = ""
    seconds: float = 0.0


def try_out(fault: Fault | None, tests: Sequence[str], models: Sequence[str] = MODELS) -> Row:
    t0 = time.monotonic()
    row = Row(fault, "green" if fault is None else "NOT FOUND")
    if fault is not None and (why := misfit(fault)):
        return Row(fault, "ERROR", reason=why)
    options = [] if fault is None else ["-x", *(f"--deselect={t}" for t in TEXT_ONLY)]
    with tempfile.TemporaryDirectory(prefix="igp-fault-", ignore_cleanup_errors=True) as tmp:
        tree = Path(tmp) / "tree"
        tree.mkdir()
        copy_tree(tree)
        if fault is not None:
            put_in(fault, tree)
        for model in models:
            state, test, reason = run(tree, model, tests, options)
            if state != "green":
                row = Row(fault, "ERROR" if state == "error" else "RED" if fault is None else "found", model, test, reason)
                break
            row.reason = ", ".join(filter(None, [row.reason, f"{model}: {reason}"]))
    row.seconds = time.monotonic() - t0
    return row


def cell(text: str, most: int = 110) -> str:
    text = " ".join(text.split()).replace("|", "/")
    return text if len(text) <= most else text[: most - 3] + "..."


def table(rows: Sequence[Row]) -> str:
    out = ["| Fault | Kind | What a user would see | Result | First test that finds it (model) | Reason | s |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        name, kind, seen = (f"`{r.fault.name}`", r.fault.kind, r.fault.seen) if r.fault else ("none: the code as it is", "control", "")
        state = "not found (left to the campaign)" if r.state == "NOT FOUND" and not r.fault.must else r.state
        where = f"`{r.test}` ({r.model})" if r.test else ""
        out.append(f"| {name} | {kind} | {cell(seen)} | {state if state.islower() else f'**{state}**'} | {where} | "
                   f"{cell(r.reason)} | {r.seconds:.0f} |")
    return "\n".join(out)


def failed(rows: Sequence[Row]) -> bool:
    return any(r.state in ("RED", "ERROR") or (r.state == "NOT FOUND" and r.fault.must) for r in rows)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="NAME", help="only these faults (default: all)")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--list", action="store_true", help="show the faults and run nothing")
    ap.add_argument("--tests", nargs="+", default=SUITES, metavar="PATH", help="other tests than the gate, to try a new fault")
    args = ap.parse_args(argv)
    if unknown := set(args.names) - {f.name for f in FAULTS}:
        ap.error(f"no such fault: {', '.join(sorted(unknown))}")
    chosen = [f for f in FAULTS if not args.names or f.name in args.names]
    if args.list:
        for f in chosen:
            print(f"{f.name:32} {f.kind:9} {f.seen}{'  ** ' + why if (why := misfit(f)) else ''}")
        return int(any(misfit(f) for f in chosen))
    t0, todo = time.monotonic(), [None, *chosen]
    rows: dict[int, Row] = {}
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = {pool.submit(try_out, f, args.tests): i for i, f in enumerate(todo)}
        try:
            for job in as_completed(jobs):
                r = rows[jobs[job]] = job.result()
                print(f"[{len(rows)}/{len(todo)}] {r.fault.name if r.fault else 'unchanged code'}: {r.state} {r.test} "
                      f"{cell(r.reason)} ({r.seconds:.0f} s)", file=sys.stderr, flush=True)
        except KeyboardInterrupt:
            pool.shutdown(cancel_futures=True)
            raise
    done = [rows[i] for i in range(len(todo))]
    print(table(done))
    must = [r for r in done if r.fault and r.fault.must]
    print(f"\n{sum(r.state == 'found' for r in must)} of {len(must)} faults that the gate must find were found, "
          f"{sum(r.state == 'found' for r in done if r.fault and not r.fault.must)} of {len(done) - 1 - len(must)} in the "
          f"matching itself; {(time.monotonic() - t0) / 60:.0f} min with {args.jobs} at a time")
    return int(failed(done))


if __name__ == "__main__":
    if hasattr(os, "nice"):
        os.nice(max(0, 15 - os.nice(0)))
    sys.exit(main())
