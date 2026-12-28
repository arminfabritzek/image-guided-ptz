"""Named places on the camera: create, visit, go home, patrol.

Visit = (zoom out if not wide) -> global localization -> coarse legs at the
widest zoom -> fine alignment against the place's own wide reference ->
closed-loop zoom (measured against that wide reference after every pulse) ->
a bounded alignment against the zoomed reference -> independent final check
and one saved frame.

Every camera action is one :class:`Session` (stationarity check, bounded
pulses with stop in ``finally``, settled check, journal). A visit ends at its
place on purpose (like ``restore``); a visit that fails zooms out in its
session end, and the patrol then drives home through ``restore``.

Stop rules: Ctrl-C (or ``cancel_event`` from another thread) stops the camera
at once; the patrol then drives home in a new session; a second Ctrl-C stops
that too. ``stop_event`` ends the patrol after the current visit (then home).
"""

from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from image_guided_ptz import geometry as geo
from image_guided_ptz import limits
from image_guided_ptz.control import (ZOOM_STEP_TARGET_LN, AlignConfig, return_tolerance_px, visual_align, within_return_tolerance,
                                      zoom_match_ok, zoom_to_stop)
from image_guided_ptz.drivers.base import MIN_PULSE_MS
from image_guided_ptz.focus import FocusError, FocusGuard, FocusHistory, FocusHold, Lens, PlaceFocus
from image_guided_ptz.frames.base import Frame
from image_guided_ptz.learning import Look, MapLearning, Reference
from image_guided_ptz.mapping import KeyframeMap, localize
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.places import (
    PLACES_DIR,
    VISITS_DIR,
    VISITS_LOG,
    Place,
    PlaceStore,
    PlaceTarget,
    due_places,
    load_patrol_state,
    save_patrol_state,
    seconds_until_due,
    slugify,
)
from image_guided_ptz.safety import describe_exception, sanitize
from image_guided_ptz.session import Preempted, SafetyAbort, Session
from image_guided_ptz.stages.common import Rig, utc_now, write_json
from image_guided_ptz.stages.fast import GAIN_FILE, DriveGain, DriveProgress, FastConfig, fast_move
from image_guided_ptz.stages.goto import NEAR_STRONG_INLIERS
from image_guided_ptz.vision.align import FeatureAligner, brightness_stats

logger = logging.getLogger(__name__)

# ---- criteria of a visit (frozen before the first real-camera test) ----
IN_FRAME_FRAC = 0.25  # target in frame: the reference centre within the central half (|dx| <= W/4, |dy| <= H/4)
ALIGNED_MAX_FOV = 0.03  # aligned: residual <= 3 % of the image width at the place's zoom ...
ALIGNED_MAX_LN_SCALE = 0.10  # ... and the zoom within 10 % of the reference
WIDE_MAX_ZOOM = 1.08  # a localized start view at most this zoom counts as wide: no zoom-out needed
VISIT_ZOOM_TOL_LN = 0.06  # closed-loop zoom on a visit: within +-6 % of the reference zoom
CREATE_ZOOM_UNDER_LN = 0.12  # creating: the reference may be up to 12 % wider than requested ...
CREATE_ZOOM_OVER_LN = 0.03  # ... but at most 3 % tighter ("not a tighter zoom")
# creating: the scale of the final match (wide reference vs zoomed reference) must agree
# with the zoom the closed loop reached; at the map edge a match once returned 0.31x
# for a camera at 2.93x and the place was saved with that zoom
CREATE_ZOOM_AGREE_LN = 0.10
CREATE_ZOOM_LOOKS = 3
# a match scale this close below 1 is the wide stop measured with noise, not a zoom below it
WIDE_STOP_NOISE_SCALE = 0.99
# a place is not saved at a zoom that was not measured in the image: when the final
# check finds no match, the zoom loop's last steps may add at most this much open-loop
# zoom (|ln|) after its last measured step (open-loop zoom is off by 15-35 % on the SV3C)
CREATE_MAX_UNMEASURED_LN = 0.25
ZOOM_MAX_PULSES = 8
# A zoom pulse cannot zoom the other way: a match that says so by more than the scatter of
# a scale (ln; the setup's zoom range uses the same) is a false one. In a simulated setup
# the wide view matched at 1.94x after a zoom-in from 2.65x (true: 3.9x)
ZOOM_WRONG_WAY_LN = 0.05
START_AGREES_DEG = 2.0  # a look this close to the expected direction confirms it
ZOOM_WIDE_BELOW = 1.05  # a place below this zoom is a wide place (no zoom on a visit)


PIXEL_LIMITS_WIDTH = 800  # picture width the pixel limits of the fast drive's alignment are meant for
FINE_DEADBAND_PX = 4.0  # the fast way home: about as exact as the careful one
FINE_BACKOFFS = 2
FINE_CORRECTIONS = 6  # then the usual 8 px are enough
# Between pan and tilt of one correction. A new command ends the coasting of the axis before, so without
# a pause every pan step was short of its calculation and the next one had to repair it. The simulated
# camera coasts for 0.25 s, as the SV3C did; the pause itself was only tried in the simulator.
FAST_AXIS_PAUSE_S = 0.3
# going home after following: zoom out this much (ln) further than calculated
ZOOM_OUT_EXTRA_LN = 0.4
ZOOM_OUT_MAX_PULSES = 8


def zoom_rounding_note(requested: float | None, actual: float | None) -> str | None:
    """Short warning when a zoom was asked for but the creation tolerance
    (the reference may be up to CREATE_ZOOM_UNDER_LN wider) left the place at the
    wide stop; None otherwise. Behaviour is unchanged, this only says so."""
    if requested is None or actual is None or not (requested > ZOOM_WIDE_BELOW and actual < ZOOM_WIDE_BELOW):
        return None
    tol = round(100 * (math.exp(CREATE_ZOOM_UNDER_LN) - 1))
    return (f"Zoom {actual:.2f}× instead of the requested {requested:.2f}×: within the tolerance when creating a place "
            f"(up to {tol} % wider), so not zoomed. For a close-up draw a smaller rectangle.")
# ---- patrol ----
PATROL_MIN_BRIGHTNESS = 45.0  # below: go home and end (the session hard stop is 25; returns failed at dusk)
PATROL_MAX_FAILURES = 3  # consecutive failed visits -> home and end
PATROL_VISIT_ESTIMATE_S = 75.0  # do not start a visit that would not fit the time budget
PATROL_HOME_RESERVE_S = 60.0
PATROL_POLL_S = 5.0
PATROL_MAX_HOLD_S = 600.0  # cap of a held or extended dwell (a forgotten hold must not stop the patrol)
# following takes a visit over on its way to the place only when the target was seen in
# this many frames (one spurious box must not cost a visit) ...
PATROL_TAKEOVER_MIN_BOXES = 2
# ... and at most this many approaches to a place in a row (a full visit resets it): a
# detector that fires on every approach must not keep a place from ever being visited
# (its dwell still hands over)
PATROL_MAX_TAKEOVERS = 2



# minimum inliers of the logged check localization at a known pose (below localize's 15,
# so the log shows which poses a lower or higher minimum would accept)
CHECK_MIN_INLIERS = 8


def log_localization(s: Session, where: str, loc: Any, truth: tuple[float, float] | None = None) -> dict[str, Any]:
    """One journal line per localization: inliers (also the best below the minimum), pose
    and, at a known pose, the error in degrees. Returns the logged values."""
    d = {k: loc.to_dict().get(k) for k in ("success", "pan", "tilt", "zoom", "keyframe", "inliers", "max_inliers",
                                            "method", "reason")}
    if truth is not None:
        d["truth"] = list(truth)
        if loc.success and loc.pan is not None:
            d["error_deg"] = geo.angular_distance((loc.pan, loc.tilt), truth)
    s.log("localize", where=where, **d)
    return d

class PlaceError(RuntimeError):
    pass


def _session_settle(model: MotionModel) -> float:
    return max(1.0, float(model.notes.get("settle_s", 1.5) or 1.5))


def _step_fits(name: str, ratio: float) -> bool:
    return limits.over(name, ratio, 0.5, strict=True) and limits.under(name, ratio, 2.0, strict=True)


def zoom_closed_loop(s: Session, model: MotionModel, wide_ref: np.ndarray, target: float, *, under: float,
                     over: float, max_pulses: int = ZOOM_MAX_PULSES, label: str = "place",
                     max_step_ln: float | None = None) -> dict[str, Any]:
    """Zoom from about the wide stop to ``target``; after every pulse the zoom is
    measured as the scale of the settled frame against ``wide_ref`` (fallback:
    the step against the previous frame, then the model). Stops when
    ln(zoom / target) lies in [-under, +over]. Open-loop zoom reaches 3x only
    within 15-35 % on the SV3C (measured), so the zoom is never commanded blind."""
    aligner = s.aligner
    prev = s.settled_or_new()
    r = aligner.align(wide_ref, prev.image)
    est = s.zoom_estimate
    # the start match must be plausible: never below the wide stop, and near the session's
    # estimate. A zoom setup step at 2.56x matched the wide frame at scale 0.04, and every
    # step after it built on that (simulator)
    plausible = bool(zoom_match_ok(r) and r.scale >= 0.9 and (est is None or 0.5 < r.scale / est < 2.0))
    z = float(r.scale) if plausible else (est or 1.0)
    max_pulse = s.driver.capabilities.max_pulse_ms
    gain = 1.0  # observed / predicted zoom change, learned from the big steps
    steps: list[dict[str, Any]] = []
    for _ in range(max_pulses):
        err = math.log(z / target)  # > 0: tighter than the target
        if limits.over("place.zoom_reached", err, -under) and limits.under("place.zoom_reached", err, over):
            break
        # aim at the middle of the tolerance band (zoom coasts after the stop)
        aim = (over - under) / 2 - err
        if max_step_ln is not None:
            # e.g. at most about 1.4x per step: a step stays measurable against the wide
            # view or at least the frame before it. A first step of 2.5x often matched
            # neither and the zoom went open loop (x86, and in the simulator with one
            # frame more or less before it)
            aim = max(-max_step_ln, min(max_step_ln, aim))
        direction = 1 if aim > 0 else -1
        dur = model.zoom.duration_ms(aim / gain)
        dur = int(round(min(max_pulse, max(MIN_PULSE_MS, dur))))
        s.pulse(zoom=direction, duration_ms=dur, note=f"{label}:zoom")
        frame = s.settled_frame()
        predicted = model.zoom.ln_change(direction, dur) * gain
        r = aligner.align(wide_ref, frame.image)
        how = "wide"
        z_new: float | None = None
        # after a guess (step or start) the zoom before is not known: nothing to compare with
        guessed = steps[-1]["how"] == "model" if steps else not plausible
        if (zoom_match_ok(r) and _step_fits("place.step_wide", r.scale / (z * math.exp(predicted)))
                and (guessed or limits.over("place.step_wide_way", direction * math.log(r.scale / z), -ZOOM_WRONG_WAY_LN))):
            z_new = float(r.scale)
        else:
            rc = aligner.align(prev.image, frame.image)
            if (zoom_match_ok(rc) and _step_fits("place.step_chain", rc.scale / math.exp(predicted))
                    and limits.over("place.step_chain_way", direction * math.log(rc.scale), -ZOOM_WRONG_WAY_LN)):
                z_new, how = z * float(rc.scale), "chain"
            else:
                z_new, how = z * math.exp(predicted), "model"
        observed = math.log(z_new / z)
        if how != "model" and abs(predicted) > 0.04 and observed * direction > 0:
            gain = min(3.0, max(0.33, gain * (observed / predicted) ** 0.75))
        steps.append({"dir": direction, "ms": dur, "zoom": z_new, "how": how, "predicted_ln": predicted,
                      "observed_ln": observed})
        z, prev = z_new, frame
        s.zoom_estimate = z  # after every step: a visit taken over mid-zoom hands over this
    s.zoom_estimate = z
    err = math.log(z / target)
    # open-loop zoom since the last step measured against the wide view: a "chain" step
    # measures only the change from the step before, so a guessed step stays a guess
    # (OpenCV 5 on x86: the first step to 2.5x matched nothing, three chain steps
    # followed, and the place was saved at 3.03x with the camera at 3.61x)
    unmeasured = 0.0
    for st in reversed(steps):
        if st["how"] == "wide":
            break
        if st["how"] == "model":
            unmeasured += abs(st["predicted_ln"])
    return {"target": target, "reached": z, "ln_error": err, "within": -under <= err <= over,
            "pulses": len(steps), "steps": steps, "unmeasured_ln": unmeasured}


def final_zoom(s: Session, wide_ref: np.ndarray, reached: float) -> tuple[Frame, dict[str, Any]]:
    """The zoom of a new place, measured once more: the frame to save and what the looks say.

    A look at ``reached`` is a measurement ("measured"). At high zoom most looks match nothing
    and a few match wrongly, so one that does not fit is no measurement, and the camera looks
    again. Two that do not fit but agree with each other speak against ``reached``
    ("disagrees")."""
    others: list[float] = []
    looks: list[float | None] = []
    out: dict[str, Any] = {"reached": reached, "measured": None, "disagrees": None, "looks": looks}
    first: Frame | None = None
    for _ in range(CREATE_ZOOM_LOOKS):
        # stored for good: the full wait, so that a slow autofocus has finished
        frame = s.settled_frame(s.settle_s)
        first = first or frame
        r = s.aligner.align(wide_ref, frame.image)
        looks.append(float(r.scale) if zoom_match_ok(r) else None)
        if looks[-1] is None:
            continue
        # two frames at the wide stop: the match scale is 1 up to noise (seen: 0.99996);
        # the place is the wide stop, never below it
        scale = 1.0 if WIDE_STOP_NOISE_SCALE <= looks[-1] < 1.0 else looks[-1]
        if scale >= 1.0 and limits.under("place.final_zoom", abs(math.log(scale / reached)), CREATE_ZOOM_AGREE_LN):
            out["measured"] = scale
            return frame, out
        if any(limits.under("place.looks_agree", abs(math.log(scale / o)), CREATE_ZOOM_AGREE_LN) for o in others):
            out["disagrees"] = scale
            return frame, out
        others.append(scale)
    assert first is not None
    return first, out


def final_check(aligner: Any, ref: np.ndarray, frame: np.ndarray, focal_px: float, *,
                anchor: tuple[float, float] = (0.5, 0.5), ln_scale: float = 0.0) -> dict[str, Any]:
    """Residual of a visit: where the reference centre sits in the frame. ``anchor`` and
    ``ln_scale``: where the original's centre lies in a learned reference, and its zoom
    relative to the original, so that every check measures against the original."""
    h, w = frame.shape[:2]
    fr = aligner.align(ref, frame, reference_anchor=anchor)
    out: dict[str, Any] = {"success": bool(fr.success), "dx": fr.pixel_dx, "dy": fr.pixel_dy, "scale": fr.scale,
                           "quality": fr.quality, "inliers": fr.inliers}
    if not fr.success or fr.pixel_dx is None or fr.pixel_dy is None:
        out.update(in_frame=False, aligned=False, hit=False, residual_fov=None, residual_deg=None)
        return out
    e = math.hypot(fr.pixel_dx, fr.pixel_dy)
    ln_s = abs(math.log(max(fr.scale or 1.0, 1e-6)) + ln_scale)
    in_frame = (limits.under("visit.in_frame", abs(fr.pixel_dx), IN_FRAME_FRAC * w)
                and limits.under("visit.in_frame", abs(fr.pixel_dy), IN_FRAME_FRAC * h))
    aligned = (in_frame and limits.under("visit.centred", e / w, ALIGNED_MAX_FOV)
               and limits.under("visit.zoom", ln_s, ALIGNED_MAX_LN_SCALE))
    out.update(in_frame=in_frame, aligned=aligned, hit=in_frame and aligned, residual_px=e, residual_fov=e / w,
               residual_deg=math.degrees(math.atan(e / focal_px)), ln_scale=ln_s)
    return out


@dataclass
class HomeView:
    reference: Path
    wide_pose: tuple[float, float]
    zoom: float


class PlaceRunner:
    """Camera operations for the places of one setup data directory."""

    def __init__(self, data_dir: Path, m: KeyframeMap | None = None, model: MotionModel | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.m = m or KeyframeMap.load(self.data_dir / "map")
        self.model = model or MotionModel.load(self.data_dir / "calibration.yaml")
        # off until an application switches it on; then the search also uses what was learned
        self.learning = MapLearning(self.data_dir, self.m)
        self.m.learned = self.learning
        self.store = PlaceStore(self.data_dir)
        self.places_dir = self.data_dir / PLACES_DIR
        self.visits_dir = self.data_dir / VISITS_DIR
        self.last_pose: dict[str, Any] | None = None  # last known (pan, tilt, zoom), with time and source
        # where a visit stood when following took it over: the zoom the visit measured
        # last (None: unknown) and the place's tilt; read once by the follower
        self.handover: dict[str, Any] | None = None
        self.gain = DriveGain.load(self.data_dir / GAIN_FILE)
        self.progress: DriveProgress | None = None  # of a drive until its end is located
        self.focus_at: str | None = None  # the place whose focus the lens is held at
        self.focus_history = FocusHistory(self.data_dir)
        self.on_event: Callable[[dict[str, Any]], None] = lambda _: None  # set by the controller
        self._focus_hold = FocusHold(self.data_dir, lambda ev: self.on_event(ev))
        self.gap_runs = 0
        self._by_learned: tuple[float, float] | None = None  # last position, if a learned view gave it
        self._watched: tuple[Session, int] | None = None  # its pulses from there on: see _note_directions

    # ----------------------------------------------------------- helpers
    @property
    def _may_learn(self) -> bool:
        """Learning is on, and the pictures show what the autofocus makes of the scenery."""
        return self.learning.active and not self.focus_held_or_owed

    def _look(self, s: Session, loc: Any, expected: tuple[float, float], slack_deg: float) -> None:
        """Hand the still view to the map learning, which works on it after the drive."""
        self._note_source(loc)
        if not self._may_learn:
            return
        found = (float(loc.pan), float(loc.tilt)) if loc is not None and loc.success else None
        inliers, view = (loc.inliers, loc.view) if found is not None else (0, None)
        if not self.learning.wants(found, inliers, view):
            if found is not None:
                self.learning.located(s.settled_or_new().image, found, utc_now(), loc.keyframe, self.learning.clock())
            return
        try:
            image = s.settled_or_new().image
            second = s.read(check_light=False).image
        except (SafetyAbort, Preempted):
            raise
        except Exception:  # noqa: BLE001 - a missed picture must not fail the drive
            return
        look = Look(image, utc_now(), expected=expected, slack_deg=slack_deg, second=second, found=found,
                    inliers=inliers, view=view, keyframe=loc.keyframe if found is not None else None,
                    mono=self.learning.clock())
        self.learning.submit(lambda: self.learning.observe(look))

    def _note_source(self, loc: Any) -> None:
        self._by_learned = (float(loc.pan), float(loc.tilt)) if loc is not None and loc.success and loc.view else None

    def _start_by_map(self, start: tuple[float, float]) -> bool:
        return self._by_learned is None or geo.angular_distance(start, self._by_learned) > 0.2

    @staticmethod
    def _stamp(*parts: Any) -> str:
        return "|".join(str(p) for p in parts)

    def _choose(self, s: Session, place: str | None, stamp: str, original: Reference) -> Reference:
        if not self.learning.references(place, stamp):
            return original
        return self.learning.choose_reference(place, stamp, original, s.settled_or_new().image, s.aligner)

    def _arrived(self, s: Session, place: str | None, stamp: str, used: Reference, original: Reference,
                 image: np.ndarray, wide: np.ndarray | None, pose: tuple[float, float], zoom: float) -> None:
        """A confirmed arrival: its picture may become a further reference of the place or home."""
        if not self._may_learn:
            return
        try:
            second = s.read(check_light=False).image
        except (SafetyAbort, Preempted):
            raise
        except Exception:  # noqa: BLE001 - a missed picture must not fail the visit
            return
        look = Look(image, utc_now(), expected=pose, second=second, source="visit",
                    mono=self.learning.clock())
        self.learning.submit(lambda: self.learning.observe_reference(place, stamp, used, look, wide, pose, zoom,
                                                                      original))

    @property
    def zoom_max(self) -> float:
        return float(getattr(self.model.zoom, "zoom_max", 10.0) or 10.0)

    def home_view(self) -> HomeView:
        from image_guided_ptz.stages.restore import resolve_view

        _, v = resolve_view(self.data_dir / "home.json", None)
        return HomeView(self.data_dir / v["reference"], (float(v["wide_pose"][0]), float(v["wide_pose"][1])),
                        float(v.get("start_zoom", 1.0)))

    def _session(self, rig: Rig, name: str, *, home_fn: Callable[[Session], dict[str, Any]] | None,
                 cancel_event: Any = None, preempt: Callable[[], bool] | None = None,
                 known_start: bool = False) -> Session:
        self.release_focus(rig)
        return self._watch(Session(
            rig.driver, rig.frames, name=name, clock=rig.clock, settle_s=_session_settle(self.model),
            return_home=home_fn is not None, home_fn=home_fn, cancel_event=cancel_event, preempt=preempt,
            known_start=known_start))

    def _watch(self, s: Session) -> Session:
        self._note_directions()
        self._watched = (s, 0)
        return s

    def _note_directions(self) -> None:
        """Which way each axis turned last, also in careful drives, corrections and following. They
        may end inside the gear slack: the next fast drive must not take that for slowness."""
        if self._watched is None:
            return
        s, since = self._watched
        for rec in s.pulses[since:]:
            for axis in ("pan", "tilt"):
                if v := getattr(rec, axis):
                    self.gain.directions[axis] = 1 if v > 0 else -1
                    self.gain.engaged.discard(axis)
        self._watched = (s, len(s.pulses))

    @staticmethod
    def _zoom_out_on_failure(ctx: dict[str, Any]) -> Callable[[Session], dict[str, Any]]:
        def fn(s: Session) -> dict[str, Any]:
            if ctx.get("finished"):
                return {"ok": True, "skipped": "ends at the place on purpose"}
            s.settle_strict = False
            s.guard_external = False
            zr = zoom_to_stop(s, -1)  # never strand the camera zoomed in (seen on a real camera)
            return {"ok": False, "zoomed_out": zr["reached_stop"], "note": "failed: zoomed out, caller drives home"}
        return fn

    def _wide_start(self, s: Session) -> Any:
        """Localization at the widest zoom; zooms out only if the view is not wide."""
        # the start pose sets off the move to the place: two frames must agree (goto.stable_localization)
        from image_guided_ptz.stages.goto import NEAR_STRONG_INLIERS, confirmed_localization, stable_localization

        near = self._near()
        # with a hint, look only there before zooming out: a zoomed-in view seldom matches
        # the wide map, and three frames on the whole map took 45 s on a small computer
        loc, _ = stable_localization(s, self.m, prior=near, where="start")
        # a weak match near the hint may be a similar-looking spot: the hint can be wrong
        weak = near is not None and loc.success and not limits.count("localize.strong", loc.inliers, NEAR_STRONG_INLIERS)
        if weak and (loc.zoom or 1.0) <= WIDE_MAX_ZOOM:
            loc, _ = stable_localization(s, self.m, where="start")
            weak = False
        log_localization(s, "start", loc)
        zoomed_out = False
        if not loc.success or (loc.zoom or 1.0) > WIDE_MAX_ZOOM:
            if loc.success and loc.zoom:
                s.zoom_estimate = float(loc.zoom)  # known (two frames agree); zoom_to_stop follows it down
                if not weak:
                    near = (loc.pan, loc.tilt)
            zoom_to_stop(s, -1, quick=self.model)  # a visit does not return to its start view
            zoomed_out = True
            # zooming does not turn the camera: the hint still holds
            loc, _ = confirmed_localization(s, self.m, near, where="start:wide")
            log_localization(s, "start:wide", loc)
        else:
            s.zoom_estimate = 1.0
        self._note_source(loc)
        return loc, zoomed_out

    @staticmethod
    def _zoom_is_off(s: Session, ref: np.ndarray, *, anchor: tuple[float, float] = (0.5, 0.5),
                     ln_scale: float = 0.0) -> bool:
        """The zoomed view matches the reference, but at a zoom that makes the visit a miss.
        The first zoom step of a visit is large; when it matches nothing its zoom is a guess
        and the loop ends elsewhere (simulator: at 6.5x for a place at 4.8x). ``anchor``
        and ``ln_scale``: where the centre of the place's own picture lies in ``ref`` and
        the zoom of ``ref`` relative to it, for another picture of the same place."""
        r = s.aligner.align(ref, s.settled_or_new().image, reference_anchor=anchor)
        return bool(zoom_match_ok(r) and limits.over("place.zoom_is_off", abs(math.log(r.scale) + ln_scale),
                                                     ALIGNED_MAX_LN_SCALE, strict=True))

    def _near(self) -> tuple[float, float] | None:
        """Where to look first: the last known direction, else where an unfinished
        drive should have ended. The picture decides."""
        p = self.last_pose
        if p:
            return float(p["pan"]), float(p["tilt"])
        return self.progress.pose() if self.progress is not None else None

    def _remember_pose(self, pan: float | None, tilt: float | None, zoom: float | None, source: str) -> None:
        if pan is None or tilt is None:
            return
        self.last_pose = {"pan": pan, "tilt": tilt, "zoom": zoom, "utc": utc_now(), "source": source}
        self.progress = None

    # ------------------------------------------------------------- focus
    @property
    def focus_held_or_owed(self) -> bool:
        """The autofocus is off: the lens is held at a place's focus, or the camera has not
        confirmed yet that the autofocus is back. Pictures taken now are no measure of how
        the scenery looks, so nothing may be learned from them."""
        return self.focus_at is not None or self._focus_hold.active

    def release_focus(self, rig: Rig) -> None:
        """Autofocus back on, before the camera drives anywhere: with the focus of a near
        object the rest of the scene is a blur. It stays owed until the camera confirms
        it, so every session asks again, also in a later program; a camera that never
        confirms anything is believed after a few times (:class:`FocusHold`)."""
        if not self.focus_held_or_owed:
            return
        self.focus_at = None
        self._focus_hold.give_back(rig)

    def _hold_focus(self, lens: Lens, place: Place) -> bool:
        """Autofocus off for ``place``; noted on disk first, because a program that is
        killed at the place cannot switch it back on."""
        self._focus_hold.begin(place.slug)
        self.focus_at = place.slug
        return bool(lens.driver.set_autofocus(False))

    def _lens(self, rig: Rig, cancel_event: Any) -> Lens:
        def check() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise KeyboardInterrupt("stop requested")

        return Lens(rig, check)

    def set_focus(self, rig: Rig, place: Place, cancel_event: Any = None) -> dict[str, Any] | None:
        """At the place: its stored focus. A failure never fails a visit."""
        if not place.focus:
            return None
        stopped = self.focus_history.stopped(place.slug)
        if stopped:
            return {"set": False, "note": stopped}
        t0 = rig.clock.now()
        out: dict[str, Any] = {"set": False}
        try:
            focus = PlaceFocus.from_dict(place.focus)
            lens = self._lens(rig, cancel_event)
            out["before"], _ = lens.look(focus.rect)
            out["autofocus_off"] = self._hold_focus(lens, place)
            lens.go(focus)
            out["after"], _ = lens.look(focus.rect)
            out.update(set=True, stored=focus.sharpness, position=focus.position)
        except KeyboardInterrupt:
            self.release_focus(rig)
            raise
        except Exception as exc:  # noqa: BLE001
            out["error"] = describe_exception(exc)
            self.release_focus(rig)
        out["seconds"] = rig.clock.now() - t0
        return out

    def find_focus(self, rig: Rig, place: Place, rect: Any, cancel_event: Any = None) -> dict[str, Any]:
        """Once through the focus range; the camera looks at the place. Stores the result
        and leaves the camera there with that focus, for the fine tuning."""
        lens = self._lens(rig, cancel_event)
        try:
            off = self._hold_focus(lens, place)
            focus, curve = lens.sweep(rect)
        except BaseException:
            self.release_focus(rig)
            raise
        self.save_focus(place, focus)
        return {"focus": focus.to_dict(), "autofocus_off": off, **curve}

    def save_focus(self, place: Place, focus: PlaceFocus | None) -> None:
        self.store.update(place.slug, focus=focus.to_dict() if focus else None)
        self.focus_history.forget(place.slug)

    def focus_guard(self, rig: Rig, place: Place, visit: dict[str, Any], wall: Callable[[], float],
                    cancel_event: Any = None) -> FocusGuard | None:
        """For the stay after a visit that set the focus."""
        done = visit.get("focus") or {}
        if not done.get("set") or not place.focus:
            return None
        return FocusGuard(self._lens(rig, cancel_event), PlaceFocus.from_dict(place.focus), float(done["after"]), wall,
                          self.focus_history.last_refocus(place.slug))

    def forget_pose(self) -> None:
        """Nothing is known about where the camera looks (somebody else moved it)."""
        self.last_pose = self.progress = self.handover = None

    def _follow_drive(self, s: Session, start: tuple[float, float], target: tuple[float, float]) -> None:
        """From here on :attr:`progress` follows the careful drive as it does a fast one."""
        self.last_pose = None  # unknown until the end of the drive is located
        if self._watched is None or self._watched[0] is not s:  # the way home has a session of its own
            self._watch(s)
        self._note_directions()  # what this session did before
        # a copy: what a move teaches needs to know which moves were a fast drive's own
        self.progress = s.progress = DriveProgress(start, target, s.clock.now, self.model, dict(self.gain.directions))

    def _limit_zoom(self, target: PlaceTarget) -> None:
        """Cut a new place to the zoom an incomplete zoom table was measured for (it could
        not be visited otherwise) and say so in ``target.warnings``."""
        why = self.model.zoom_blocked_reason(target.zoom)
        if why is not None:
            top = max(1.0, float(self.model.zoom_table_status()["valid_up_to"] or 1.0))
            target.warnings.append(f"The place is saved at {top:.1f}× instead of {target.zoom:.1f}×. {why}")
            target.zoom = top
        elif target.cut_from is not None and (why := self.model.zoom_blocked_reason(target.cut_from)) is not None:
            target.warnings.append(why)

    def _read_ref(self, target: PlaceTarget) -> np.ndarray:
        if target.ref_kind == "keyframe":
            kf = next(k for k in self.m.keyframes if k.id == target.ref_keyframe)
            return self.m.image(kf)
        p = Path(str(target.ref_image))
        if not p.is_absolute():
            p = self.data_dir / p
        img = cv2.imread(str(p))
        if img is None:
            raise PlaceError(f"reference image {p} not readable")
        if img.shape[1] != self.m.width:
            img = cv2.resize(img, (self.m.width, round(img.shape[0] * self.m.width / img.shape[1])),
                             interpolation=cv2.INTER_AREA)
        return img

    # ------------------------------------------------------------ create
    def create(self, rig: Rig, name: str, target: PlaceTarget, *, dwell_s: float = 10.0,
               interval_s: float | None = 3600.0, window: list[str] | None = None, overwrite: bool = False,
               cancel_event: Any = None) -> dict[str, Any]:
        """Drive to a target, align on the drawn spot at the widest zoom, keep that
        frame as the wide reference, zoom (closed loop, never tighter than asked),
        re-centre and keep the frame as the reference. The camera stays there."""
        slug = slugify(name)
        if not overwrite and any(p.slug == slug for p in self.store.load()):
            raise PlaceError(f"place {name!r} exists already")
        ref_img = self._read_ref(target)
        self._limit_zoom(target)
        report: dict[str, Any] = {"action": "create", "name": name, "slug": slug, "target": target.to_dict(),
                                  "started_utc": utc_now()}
        ctx: dict[str, Any] = {}
        t0 = rig.clock.now()
        # 2 px is below the smallest step of many cameras (a real one: 13 px); the view
        # then swings around the spot, which took 50 s, so one step of error is accepted
        cfg_wide = AlignConfig(deadband_px=2.0, max_iterations=12, match_zoom=False, accept_return_after=3)
        with self._session(rig, f"place-create-{slug}", home_fn=self._zoom_out_on_failure(ctx),
                           cancel_event=cancel_event) as s:
            from image_guided_ptz.stages.goto import goto_pose

            loc, _ = self._wide_start(s)
            if not loc.success:
                raise PlaceError("start view does not localize on the map")
            self._follow_drive(s, (loc.pan, loc.tilt), (target.pan, target.tilt))
            g = goto_pose(s, self.m, self.model, (target.pan, target.tilt), current=(loc.pan, loc.tilt), visual=False)
            report["coarse"] = {k: g.get(k) for k in ("legs", "ok")}
            res = visual_align(s, ref_img, self.model, anchor=target.anchor,
                               focal_px=self.m.focal_wide_px * target.ref_zoom, tilt_deg=target.tilt, cfg=cfg_wide,
                               label="create:wide")
            if res["status"] == "lost":
                g2 = goto_pose(s, self.m, self.model, (target.pan, target.tilt))
                report["fallback_goto"] = {k: g2.get(k) for k in ("ok", "final_error_fov", "error")}
                res = visual_align(s, ref_img, self.model, anchor=target.anchor,
                                   focal_px=self.m.focal_wide_px * target.ref_zoom, tilt_deg=target.tilt, cfg=cfg_wide,
                                   label="create:wide-retry")
            report["wide_align"] = {k: v for k, v in res.items() if k != "history"}
            if res["status"] == "lost":
                raise PlaceError("could not find the drawn spot in the camera image")
            # stored for good: the full wait, so that a slow autofocus has finished
            wide = s.settled_frame(s.settle_s)
            if (abs(res["final_dx"]) * target.zoom > wide.width / 2
                    or abs(res["final_dy"]) * target.zoom > wide.height / 2):
                # e.g. a spot above the upper tilt stop: the wide view shows it, a zoomed one does not
                raise PlaceError(f"the camera cannot turn far enough: at {target.zoom:.1f}x the drawn spot would be "
                                 "outside the picture; choose less zoom; place not saved")
            wloc = localize(self.m, s.aligner, wide.image, prior=(target.pan, target.tilt))
            if not wloc.success:
                wloc = localize(self.m, s.aligner, wide.image)
            pose = (wloc.pan, wloc.tilt) if wloc.success else (target.pan, target.tilt)
            report["wide_localization"] = wloc.to_dict()
            zoom = 1.0
            ref = wide
            if target.zoom > 1.05:
                zr = zoom_closed_loop(s, self.model, wide.image, target.zoom, under=CREATE_ZOOM_UNDER_LN,
                                      over=CREATE_ZOOM_OVER_LN, label="create",
                                      max_step_ln=ZOOM_STEP_TARGET_LN)  # the saved zoom: every step measured
                report["zoom"] = zr
                # the zoom axis is not exactly the image centre: re-centre on the spot
                cres = visual_align(s, wide.image, self.model, focal_px=self.m.focal_wide_px * zr["reached"],
                                    tilt_deg=pose[1], cfg=AlignConfig(deadband_px=3.0, max_iterations=6, match_zoom=False),
                                    label="create:recentre", known_scale=zr["reached"])
                report["recentre"] = {k: v for k, v in cres.items() if k != "history"}
                if cres["status"] == "lost" and cres["pulses"] > 0:
                    # it drove on a match that then proved wrong (simulator: up to 12 deg away).
                    # Lost without a pulse is common at high zoom and harmless: the camera
                    # still stands where the wide view was centred on the spot
                    raise PlaceError("the drawn spot was lost while centring on it after the zoom, and the camera "
                                     "had moved; place not saved. Try again, or choose less zoom")
                reached = float(zr["reached"])
                ref, check = final_zoom(s, wide.image, reached)
                report["zoom_check"] = check
                if check["disagrees"] is not None:
                    raise PlaceError(f"zoom check failed: the zoomed reference matches the wide view at "
                                     f"{check['disagrees']:.2f}x, but the camera reached {reached:.2f}x; place not saved")
                zoom = reached if check["measured"] is None else check["measured"]
                if check["measured"] is None and limits.over(
                        "place.unmeasured", zr.get("unmeasured_ln", 0.0), CREATE_MAX_UNMEASURED_LN, strict=True):
                    raise PlaceError(f"the zoom could not be measured in the image ({zr['unmeasured_ln']:.2f} "
                                     f"ln of the zoom are open loop, not measured against the wide view, "
                                     f"and the final check found no match that fits); place not saved")
            ctx["finished"] = True
        report["seconds"] = rig.clock.now() - t0
        note = zoom_rounding_note(target.zoom, zoom)
        if note:
            report["zoom_note"] = note
        place = self._save_place(name, slug, pose, zoom, ref.image, wide.image, dwell_s=dwell_s, interval_s=interval_s,
                                 window=window, source=target.source, requested=target.to_dict(),
                                 learned_view=wloc.view if wloc.success else None)
        self._remember_pose(pose[0], pose[1], zoom, f"created {slug}")
        report["place"] = place.to_dict()
        report["finished_utc"] = utc_now()
        write_json(self.places_dir / "log" / f"create_{slug}_{report['started_utc'].replace(':', '')}.json", report)
        return report

    def create_here(self, rig: Rig, name: str, *, dwell_s: float = 10.0, interval_s: float | None = 3600.0,
                    window: list[str] | None = None, overwrite: bool = False,
                    cancel_event: Any = None) -> dict[str, Any]:
        """Save the camera's current view (at its current zoom) as a place: the
        reference is the start frame; zoom out (the zoom chain and a match give
        the zoom), localize the wide view, then return to the view."""
        from image_guided_ptz.control import return_home

        slug = slugify(name)
        if not overwrite and any(p.slug == slug for p in self.store.load()):
            raise PlaceError(f"place {name!r} exists already")
        report: dict[str, Any] = {"action": "create_here", "name": name, "slug": slug, "started_utc": utc_now()}
        t0 = rig.clock.now()
        with self._session(rig, f"place-here-{slug}", home_fn=lambda s: return_home(s, self.model),
                           cancel_event=cancel_event) as s:
            ref = s.start_frame
            assert ref is not None
            zoom_to_stop(s, -1)
            wide = s.wide_start_frame or s.settled_or_new()
            r = s.aligner.align(wide.image, ref.image)
            zoom = float(r.scale) if zoom_match_ok(r) else float(s.start_zoom_estimate or 1.0)
            if zoom < 1.05:
                zoom = 1.0
            why = self.model.zoom_blocked_reason(zoom)
            if why is not None:  # it could not be visited; the camera drives back to the view
                raise PlaceError(f"{why} Place not saved")
            loc = localize(self.m, s.aligner, wide.image)
            report["wide_localization"] = loc.to_dict()
            if not loc.success:
                raise PlaceError("the view does not localize on the map")
            s.pose_estimate = (0.0, 0.0)  # pan/tilt untouched
        report["return"] = {k: v for k, v in (s.home_result or {}).items() if k != "history"}
        report["seconds"] = rig.clock.now() - t0
        place = self._save_place(name, slug, (loc.pan, loc.tilt), zoom, ref.image, wide.image, dwell_s=dwell_s,
                                 interval_s=interval_s, window=window, source="current view",
                                 requested={"start_zoom_chain": s.start_zoom_estimate}, learned_view=loc.view)
        self._remember_pose(loc.pan, loc.tilt, zoom, f"saved view {slug}")
        report["place"] = place.to_dict()
        report["finished_utc"] = utc_now()
        write_json(self.places_dir / "log" / f"create_{slug}_{report['started_utc'].replace(':', '')}.json", report)
        return report

    def _save_place(self, name: str, slug: str, pose: tuple[float, float], zoom: float, ref: np.ndarray,
                    wide: np.ndarray, **kw: Any) -> Place:
        if not zoom >= 1.0:  # 1.0 = the wide stop; also catches NaN
            raise PlaceError(f"a place zoom of {zoom:.2f}x is below the wide stop (1.0x); place not saved")
        self.places_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.store.image_path(slug)), ref, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(self.store.image_path(slug, wide=True)), wide, [cv2.IMWRITE_JPEG_QUALITY, 95])
        place = Place(name=name, slug=slug, pan=float(pose[0]), tilt=float(pose[1]), zoom=float(zoom),
                      reference=f"{PLACES_DIR}/{slug}.jpg", wide_reference=f"{PLACES_DIR}/{slug}_wide.jpg",
                      created_utc=utc_now(), **kw)
        self.store.upsert(place)
        return place

    def zoom_blocked(self, place: Place) -> str | None:
        """Reason why ``place`` must not be visited (its zoom lies beyond an
        incomplete zoom table), or None."""
        return self.model.zoom_blocked_reason(place.zoom) if place.zoomed else None

    # ------------------------------------------------------------- visit
    def visit(self, rig: Rig, place: Place, *, cancel_event: Any = None, run_id: str | None = None,
              save_frame: bool = True, preempt: Callable[[], bool] | None = None,
              start: tuple[float, float] | None = None) -> dict[str, Any]:
        """Visit one place; returns the result (also appended to visits.jsonl).

        ``start``: where the still camera looks now, at the widest zoom. A place at the
        widest zoom is then visited with the fast drive; if the picture does not confirm
        the place, and for every zoomed place, the careful way follows.

        ``preempt()`` true (checked before every pulse): another job takes the camera
        over - the camera stops where it is (no zoom-out), the result has
        ``preempted`` and ``handover`` holds the zoom the visit measured last."""
        from image_guided_ptz.stages.goto import goto_pose

        wide_ref = cv2.imread(str(self.data_dir / place.wide_reference))
        ref = cv2.imread(str(self.data_dir / place.reference))
        if wide_ref is None or ref is None:
            raise PlaceError(f"reference images of {place.slug} missing")
        original = used = Reference(ref, wide_ref)
        stamp = self._stamp(place.created_utc, place.reference)
        out: dict[str, Any] = {"place": place.name, "slug": place.slug, "zoomed": place.zoomed,
                               "zoom_target": place.zoom, "started_utc": utc_now(), "run": run_id}
        ctx: dict[str, Any] = {}
        t0 = rig.clock.now()
        blocked = self.zoom_blocked(place)
        if blocked:
            # the camera does not move: the zoom table does not cover this zoom
            out.update(error=blocked, blocked=True)
            return self._finish_visit(out, t0, rig, None, save_frame)
        frame_img: np.ndarray | None = None
        sess: list[Session] = []
        cfg_wide = AlignConfig(deadband_px=2.0, max_iterations=10, match_zoom=False)
        cfg_zoom = AlignConfig(deadband_px=4.0, max_iterations=8, match_zoom=False)
        try:
            if start is not None and not place.zoomed and not place.focus:
                with self._fast_session(rig, f"place-visit-fast-{place.slug}", cancel_event, preempt) as s:
                    sess.append(s)
                    s.zoom_estimate = 1.0
                    fast = self._fast_visit(s, place, original, stamp, start)
                sess.clear()
                if fast is not None:
                    self._remember_pose(place.pan, place.tilt, place.zoom, f"visit {place.slug}")
                    out.update(fast[0])
                    return self._finish_visit(out, t0, rig, fast[1], save_frame)
            with self._session(rig, f"place-visit-{place.slug}", home_fn=self._zoom_out_on_failure(ctx),
                               cancel_event=cancel_event, preempt=preempt) as s:
                sess.append(s)
                pulses0 = len(s.pulses)
                loc, zoomed_out = self._wide_start(s)
                out["start"] = {"localization": loc.to_dict(), "zoomed_out": zoomed_out}
                if not loc.success:
                    raise PlaceError("start view does not localize on the map")
                self._follow_drive(s, (loc.pan, loc.tilt), (place.pan, place.tilt))
                g = goto_pose(s, self.m, self.model, (place.pan, place.tilt), current=(loc.pan, loc.tilt),
                              visual=False)
                out["coarse"] = {"legs": len(g.get("legs") or []), "ok": g.get("ok"),
                                 "dr_only_error_fov": g.get("dr_only_error_fov")}
                used = self._choose(s, place.slug, stamp, original)
                wide_ref, ref = used.wide, used.image
                if used.entry is not None:
                    out["reference"] = used.entry.id
                wres = visual_align(s, wide_ref, self.model, anchor=used.wide_anchor, focal_px=self.m.focal_wide_px,
                                    tilt_deg=place.tilt, cfg=cfg_wide, label="visit:wide")
                if wres["status"] == "lost":
                    g2 = goto_pose(s, self.m, self.model, (place.pan, place.tilt))
                    out["fallback_wide"] = {k: g2.get(k) for k in ("ok", "final_error_fov", "error")}
                    wres = visual_align(s, wide_ref, self.model, anchor=used.wide_anchor,
                                        focal_px=self.m.focal_wide_px, tilt_deg=place.tilt,
                                        cfg=cfg_wide, label="visit:wide-retry")
                out["wide"] = {k: wres.get(k) for k in ("status", "iterations", "pulses", "final_dx", "final_dy")}
                if wres["status"] == "lost":
                    raise PlaceError("place not found at the widest zoom")
                # the camera now looks at the place's wide reference, a known pose: how many
                # inliers a localization of this view gets and how far off its pose is
                # (logging only, for the inlier minimum of localize; roadmap 15 or 25)
                try:
                    chk = localize(self.m, s.aligner, s.settled_or_new().image, min_inliers=CHECK_MIN_INLIERS)
                    out["loc_check"] = log_localization(s, "aligned", chk, truth=(place.pan, place.tilt))
                except (SafetyAbort, Preempted, KeyboardInterrupt):
                    raise
                except Exception as exc:  # noqa: BLE001 - logging must never fail a visit
                    out["loc_check"] = {"error": describe_exception(exc)}
                focal = self.m.focal_wide_px
                wide_img = s.settled_or_new().image if place.zoomed and self._may_learn else None
                if place.zoomed:
                    zr = zoom_closed_loop(s, self.model, wide_ref, place.zoom, under=VISIT_ZOOM_TOL_LN,
                                          over=VISIT_ZOOM_TOL_LN, label="visit")
                    out["zoom"] = {k: zr[k] for k in ("reached", "ln_error", "pulses")}
                    focal = self.m.focal_wide_px * zr["reached"]
                    zres = visual_align(s, ref, self.model, anchor=used.anchor, focal_px=focal, tilt_deg=place.tilt,
                                        cfg=cfg_zoom, label="visit:zoom")
                    if zres["status"] == "lost" or self._zoom_is_off(s, ref, anchor=used.anchor, ln_scale=used.ln_scale):
                        # one fallback through the wide view (a gust, a wrong first zoom step)
                        out["fallback_zoom"] = True
                        zoom_to_stop(s, -1)
                        visual_align(s, wide_ref, self.model, anchor=used.wide_anchor, focal_px=self.m.focal_wide_px,
                                     tilt_deg=place.tilt, cfg=cfg_wide, label="visit:wide-again")
                        zr = zoom_closed_loop(s, self.model, wide_ref, place.zoom, under=VISIT_ZOOM_TOL_LN,
                                              over=VISIT_ZOOM_TOL_LN, label="visit-again",
                                              max_step_ln=ZOOM_STEP_TARGET_LN)  # every step measured
                        focal = self.m.focal_wide_px * zr["reached"]
                        zres = visual_align(s, ref, self.model, anchor=used.anchor, focal_px=focal,
                                            tilt_deg=place.tilt, cfg=cfg_zoom, label="visit:zoom-again")
                    out["zoom_align"] = {k: zres.get(k) for k in ("status", "iterations", "pulses", "final_dx",
                                                                  "final_dy", "quantum_px")}
                # the full wait where the picture may be kept as a further reference
                final = s.settled_frame(s.settle_s if self._may_learn else None)
                frame_img = final.image
                out["final"] = final_check(s.aligner, ref, final.image, self.m.focal_wide_px * place.zoom,
                                           anchor=used.anchor, ln_scale=used.ln_scale)
                if out["final"]["hit"]:
                    self._arrived(s, place.slug, stamp, used, original, final.image, wide_img, (place.pan, place.tilt),
                                  place.zoom)
                out["brightness"] = brightness_stats(final.image)["mean"]
                out["pulses"] = len(s.pulses) - pulses0
                ctx["finished"] = True
                self._remember_pose(place.pan, place.tilt, place.zoom, f"visit {place.slug}")
                # last: the reference picture was taken with the autofocus, so the check
                # above needs it too
                focused = self.set_focus(rig, place, cancel_event)
                if focused is not None:
                    out["focus"] = focused
                    if focused["set"]:
                        frame_img = rig.frames.read().image
        except PlaceError as exc:
            out["error"] = str(exc)
            self.last_pose = None
        except Preempted:
            out["error"] = "following took over"
            out["preempted"] = True
            self.last_pose = None
            zoom = sess[0].zoom_estimate if sess else None
            self.handover = {"zoom": zoom, "tilt": place.tilt, "source": f"visit {place.slug} taken over"}
            out["handover"] = dict(self.handover)
            return self._finish_visit(out, t0, rig, None, save_frame)
        except SafetyAbort as exc:
            out["error"] = f"safety: {exc}"
            out["safety_abort"] = True
            self.last_pose = None
            self._finish_visit(out, t0, rig, None, save_frame)
            raise
        except KeyboardInterrupt:
            out["error"] = "interrupted"
            self.last_pose = None
            self._finish_visit(out, t0, rig, None, save_frame)
            raise
        except Exception as exc:  # noqa: BLE001 - a failed visit must not end the patrol by itself
            out["error"] = describe_exception(exc)
            self.last_pose = None
        return self._finish_visit(out, t0, rig, frame_img, save_frame)

    def _finish_visit(self, out: dict[str, Any], t0: float, rig: Rig, frame: np.ndarray | None,
                      save_frame: bool) -> dict[str, Any]:
        out["seconds"] = rig.clock.now() - t0
        fin = out.get("final") or {}
        out["hit"] = bool(fin.get("hit"))
        out["in_frame"] = bool(fin.get("in_frame"))
        out["aligned"] = bool(fin.get("aligned"))
        out["finished_utc"] = utc_now()
        if frame is not None and save_frame:
            day = out["finished_utc"][:10]
            rel = f"{VISITS_DIR}/{day}/{out['finished_utc'][11:19].replace(':', '')}Z_{out['slug']}.jpg"
            (self.data_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.data_dir / rel), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            out["frame"] = rel
        self.visits_dir.mkdir(parents=True, exist_ok=True)
        with (self.visits_dir / VISITS_LOG).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sanitize(out), default=str) + "\n")
        out["_frame_image"] = frame  # for callbacks; never serialized
        return out

    # -------------------------------------------------------------- home
    def _fast_session(self, rig: Rig, name: str, cancel_event: Any,
                      preempt: Callable[[], bool] | None = None) -> Session:
        self.release_focus(rig)
        return self._watch(Session(
            rig.driver, rig.frames, name=name, clock=rig.clock, settle_s=_session_settle(self.model),
            return_home=False, cancel_event=cancel_event, guard_external=False, known_start=True, preempt=preempt))

    def _fast(self, s: Session, target: tuple[float, float], start: tuple[float, float],
              cfg: FastConfig) -> dict[str, Any]:
        def show(progress: DriveProgress) -> None:
            self.progress = progress

        self._note_directions()
        p = self.last_pose
        if p is None or p["source"] == "caller" or geo.angular_distance((p["pan"], p["tilt"]), start) > START_AGREES_DEG:
            self.gain.engaged.clear()  # somebody else may have moved the camera
        self.last_pose = None  # unknown until the end of the drive is located
        try:
            return fast_move(s, self.m, self.model, target, start=start, gain=self.gain, cfg=cfg, on_progress=show,
                             start_by_map=self._start_by_map(start),
                             on_look=lambda loc, expected, slack: self._look(s, loc, expected, slack))
        finally:
            if self.progress is not None:
                self.progress.end()
            self._watched = (s, len(s.pulses))  # fast_move noted its own

    def upper_tilt_stop(self) -> float | None:
        """Tilt of the upper end stop, if the setup found it at one of its views."""
        try:
            views = json.loads((self.data_dir / "home.json").read_text(encoding="utf-8"))["views"].values()
            return max((float(v["wide_pose"][1]) for v in views if v.get("at_upper_tilt_stop")), default=None)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def go_to_pose(self, rig: Rig, target: tuple[float, float], start: tuple[float, float], *,
                   cancel_event: Any = None, cfg: FastConfig | None = None) -> dict[str, Any]:
        """Fast drive from ``start`` (known, widest zoom); see :mod:`image_guided_ptz.stages.fast`."""
        with self._fast_session(rig, "go-to-pose", cancel_event) as s:
            cfg = cfg or FastConfig()
            out = self._fast(s, target, start, cfg)
        stop = self.upper_tilt_stop()
        out["beyond_stop"] = stop is not None and target[1] > stop + cfg.tolerance_deg
        if out["pose"] is not None:
            self._remember_pose(out["pose"][0], out["pose"][1], 1.0, "fast drive")
        return out

    def _fast_align_config(self, **kw: Any) -> AlignConfig:
        """One alignment after a fast drive. The pixel limits are for a picture 800 wide and
        scale with it: the same 8 px are twice the angle in a picture of half the width."""
        k = self.m.width / PIXEL_LIMITS_WIDTH
        d = AlignConfig()
        return AlignConfig(**{"deadband_px": 6.0 * k, "home_tolerance_px": d.home_tolerance_px * k,
                              "home_tolerance_max_px": d.home_tolerance_max_px * k, "backoff_px": d.backoff_px * k,
                              "overshoot_px": d.overshoot_px * k, "max_iterations": 8,
                              "max_stagnant": 8, "match_zoom": False, "max_backoffs": 0, "accept_return_after": 0,
                              "settle_s": FastConfig().settle_s, "inter_axis_pause_s": FAST_AXIS_PAUSE_S, **kw})

    def _fast_to_view(self, s: Session, pose: tuple[float, float], choose: Callable[[], Reference],
                      start: tuple[float, float], label: str, *, fine: bool = False) -> dict[str, Any] | None:
        """Fast drive to ``pose`` and one alignment on the wide picture taken there that
        ``choose`` picks at the end of the drive (``fine``: a closer one); the alignment's
        result, or None when the drive did not get near it."""
        # the alignment below corrects what is left; only an end too far off for it
        # (6 degrees after a real drive of 79) gets a correction first
        near = self.m.vfov() / 4
        moved = self._fast(s, pose, start, FastConfig(aim_deg=near, good_enough_deg=near, tolerance_deg=near))
        if moved["pose"] is not None:
            self._remember_pose(moved["pose"][0], moved["pose"][1], 1.0, "fast drive")
        if not moved["ok"]:
            return None
        # an error below the camera's smallest step stays: backing off and coming
        # again took 9 pulses and 33 s on a real camera and gained 2 px of 800. Slow
        # commands make small steps too long, and the view then swings around the
        # goal: the return tolerance is enough
        used = choose()
        pulses, quantum = 0, {}

        def align(cfg: AlignConfig) -> dict[str, Any]:
            nonlocal pulses
            res = visual_align(s, used.wide, self.model, anchor=used.wide_anchor,
                               focal_px=self.model.focal_wide_px, tilt_deg=pose[1], cfg=cfg, label=label)
            pulses += res["pulses"]
            quantum.update(res["quantum_px"])
            s.log(f"{label}_align", status=res["status"], pulses=res["pulses"], quantum_px=res["quantum_px"],
                  errors_px=[[h["dx"], h["dy"]] for h in res["history"]])
            return res

        coarse = self._fast_align_config()
        if not fine:
            res = align(coarse)
        else:
            k = self.m.width / PIXEL_LIMITS_WIDTH
            res = align(self._fast_align_config(deadband_px=FINE_DEADBAND_PX * k, max_backoffs=FINE_BACKOFFS,
                                                accept_return_after=FINE_CORRECTIONS, backoff_within_tolerance=False,
                                                home_tolerance_max_px=coarse.home_tolerance_px))
            got = {"success": res["status"] != "lost", "dx": res["final_dx"], "dy": res["final_dy"]}
            if got["success"] and not within_return_tolerance(got, return_tolerance_px(quantum, coarse)):
                res = align(coarse)  # its small steps swing around the goal: back to near enough
        res = {**res, "pulses": pulses, "quantum_px": quantum}
        self._note_directions()
        return res

    def _fast_visit(self, s: Session, place: Place, original: Reference, stamp: str,
                    start: tuple[float, float]) -> tuple[dict[str, Any], np.ndarray] | None:
        """A visit at the widest zoom from a known direction: the fields of its result and
        the picture, or None when the picture does not confirm the place."""
        from image_guided_ptz.settle import NotSettled

        used = original

        def choose() -> Reference:
            nonlocal used
            used = self._choose(s, place.slug, stamp, original)
            return used

        try:
            res = self._fast_to_view(s, (place.pan, place.tilt), choose, start, "visit")
            if res is None or res["status"] == "lost":
                return None
            image = s.settled_or_new().image
        except NotSettled:
            return None
        final = final_check(s.aligner, used.image, image, self.m.focal_wide_px * place.zoom, anchor=used.anchor,
                            ln_scale=used.ln_scale)
        if not final["hit"]:
            return None
        self._arrived(s, place.slug, stamp, used, original, image, None, (place.pan, place.tilt), place.zoom)
        picked = {"reference": used.entry.id} if used.entry is not None else {}
        return {"fast": True, "final": final, **picked, "brightness": brightness_stats(image)["mean"],
                "wide": {k: res.get(k) for k in ("status", "iterations", "pulses", "final_dx", "final_dy")},
                "pulses": len(s.pulses)}, image

    def _home_stamp(self, hv: HomeView) -> str:
        return self._stamp(hv.reference.name, round(hv.wide_pose[0], 3), round(hv.wide_pose[1], 3), round(hv.zoom, 3))

    def _fast_home(self, rig: Rig, start: tuple[float, float], cancel_event: Any) -> dict[str, Any] | None:
        """Fast drive to the home direction and one alignment on the home picture; None
        when that did not end within the return tolerance."""
        hv = self.home_view()
        ref = cv2.imread(str(hv.reference))
        if ref is None or hv.zoom > ZOOM_WIDE_BELOW:
            return None
        t0 = rig.clock.now()
        original = used = Reference(ref, ref)
        with self._fast_session(rig, "home", cancel_event) as s:
            def choose() -> Reference:
                nonlocal used
                used = self._choose(s, None, self._home_stamp(hv), original)
                return used

            res = self._fast_to_view(s, hv.wide_pose, choose, start, "home", fine=True)
            if res is not None and res["status"] != "lost" and self._may_learn and within_return_tolerance(
                    {"success": True, "dx": res["final_dx"], "dy": res["final_dy"], "scale": res["final_scale"]},
                    return_tolerance_px(res.get("quantum_px"), self._fast_align_config())):
                self._arrived(s, None, self._home_stamp(hv), used, original, s.settled_or_new().image, None,
                              hv.wide_pose, hv.zoom)
        if res is None:
            return None
        fc = {"success": res["status"] != "lost", "dx": res["final_dx"], "dy": res["final_dy"],
              "scale": res["final_scale"], "quality": res["final_quality"]}
        tol = return_tolerance_px(res.get("quantum_px"), self._fast_align_config())
        if not within_return_tolerance(fc, tol):
            return None
        self._remember_pose(hv.wide_pose[0], hv.wide_pose[1], hv.zoom, "home")
        off = math.degrees(math.atan(math.hypot(fc["dx"], fc["dy"]) / self.model.focal_wide_px))
        return {"ok": True, "final_check": fc, "tolerance_px": tol, "error": None, "fast": True, "residual_deg": off,
                "corrections": res["pulses"], "seconds": rig.clock.now() - t0}

    def go_home(self, rig: Rig, *, cancel_event: Any = None,
                start: tuple[float, float] | None = None) -> dict[str, Any]:
        """Back to the home view. From a known ``start`` (widest zoom) with the fast
        drive; if that is not confirmed, or without a start, with the careful one."""
        from image_guided_ptz.settle import NotSettled
        from image_guided_ptz.stages.restore import restore_from_home_file

        self.release_focus(rig)
        if start is not None:
            try:
                fast = self._fast_home(rig, start, cancel_event)
            except NotSettled:
                fast = None
            if fast is not None:
                return fast
        choose = arrived = None
        if self.learning.active:
            hv = self.home_view()

            def choose(s: Session) -> Reference:
                ref = cv2.imread(str(hv.reference))
                return self._choose(s, None, self._home_stamp(hv), Reference(ref, ref))

            def arrived(s: Session, used: Reference, image: np.ndarray, wide: np.ndarray | None) -> None:
                check = final_check(s.aligner, used.image, image, self.m.focal_wide_px * hv.zoom, anchor=used.anchor,
                                    ln_scale=used.ln_scale)
                if check["hit"]:
                    ref = cv2.imread(str(hv.reference))
                    self._arrived(s, None, self._home_stamp(hv), used, Reference(ref, ref), image, wide, hv.wide_pose,
                                  hv.zoom)

        try:
            rep = restore_from_home_file(rig, self.data_dir / "home.json", self.m, self.model, target=None,
                                         near=self._near(), out=self.data_dir / "stage_reports" / "places_home",
                                         cancel_event=cancel_event, choose=choose, on_restored=arrived,
                                         on_located=lambda s, at: self._follow_drive(s, at, self.home_view().wide_pose))
        except BaseException:
            self.last_pose = None  # it zooms out before it looks around
            raise
        fc = rep.get("final_check") or {}
        tol = return_tolerance_px((rep.get("align") or {}).get("quantum_px"))
        ok = within_return_tolerance(fc, tol)
        if ok:
            hv = self.home_view()
            self._remember_pose(hv.wide_pose[0], hv.wide_pose[1], hv.zoom, "home")
        else:
            self.last_pose = None
        return {"ok": ok, "final_check": fc, "tolerance_px": tol, "error": rep.get("error")}

    def go_home_from(self, rig: Rig, at: tuple[float, float, float] | None, *,
                     cancel_event: Any = None) -> dict[str, Any]:
        """Home from a calculated (pan, tilt, zoom), as after following: zoom out in one go,
        one look near that direction, then the fast drive. Whatever a picture does not
        confirm ends in :meth:`go_home`, which searches."""
        from image_guided_ptz.settle import NotSettled
        from image_guided_ptz.stages.goto import near_localization

        if at is None:
            return self.go_home(rig, cancel_event=cancel_event)
        pan, tilt, zoom = at
        t0 = rig.clock.now()
        start = None
        # the zoom is unknown from the first pulse on; the direction stays the hint for a
        # search, whatever interrupts this
        self.last_pose = None
        self.progress = DriveProgress((pan, tilt), (pan, tilt), rig.clock.now, self.model)
        self.progress.end()
        try:
            with self._fast_session(rig, "home-zoom-out", cancel_event) as s:
                if zoom > ZOOM_WIDE_BELOW:
                    # pushing on at the wide stop does no harm, stopping short of it would
                    left = self.model.zoom.duration_ms(-(math.log(zoom) + ZOOM_OUT_EXTRA_LN))
                    longest = s.driver.capabilities.max_pulse_ms
                    while left > 0 and len(s.pulses) < ZOOM_OUT_MAX_PULSES:
                        s.pulse(zoom=-1, duration_ms=int(min(longest, max(MIN_PULSE_MS, left))), note="home:zoom-out")
                        left -= longest
                s.settled_frame(FastConfig().settle_s)
                loc = near_localization(s, self.m, (pan, tilt), where="home:near")
                self._note_source(loc)  # not a look to learn from: the direction before it is only calculated
                if loc.success and (loc.zoom or 1.0) <= WIDE_MAX_ZOOM:
                    start = (float(loc.pan), float(loc.tilt))
                    self._remember_pose(*start, 1.0, "home:near")
        except (NotSettled, SafetyAbort):
            pass  # the careful way home checks light and stillness itself and reports
        out = self.go_home(rig, cancel_event=cancel_event, start=start)
        out["seconds"] = rig.clock.now() - t0
        return out

    def current_pose(self, rig: Rig | None = None, near: tuple[float, float] | None = None,
                     near_only: bool = False) -> dict[str, Any]:
        """Last known pose (no motion). With a rig and a wide-ish view: measured now,
        around ``near`` first if given, else (or if nothing matches strongly there) on
        the whole map, unless ``near_only`` (a zoomed view against the wide map is not
        trusted)."""
        out: dict[str, Any] = {"last_known": self.last_pose}
        if rig is not None:
            self.release_focus(rig)
            frame = rig.frames.read()
            aligner = FeatureAligner()
            loc = None
            if near is not None:
                loc = localize(self.m, aligner, frame.image, prior=near, enough_inliers=NEAR_STRONG_INLIERS)
            if loc is None or not (near_only or (loc.success and limits.count("localize.strong", loc.inliers, NEAR_STRONG_INLIERS))):
                loc = localize(self.m, aligner, frame.image)
            meas = loc.to_dict()
            meas["utc"] = utc_now()
            meas["trusted"] = bool(loc.success and (loc.zoom or 1.0) <= 1.3)
            out["measured"] = meas
        return out


# ------------------------------------------------------------------ patrol
@dataclass
class PatrolConfig:
    max_seconds: float | None = None
    max_visits: int | None = None
    only: list[str] | None = None  # slugs
    max_failures: int = PATROL_MAX_FAILURES
    min_brightness: float = PATROL_MIN_BRIGHTNESS
    poll_s: float = PATROL_POLL_S
    dwell_override_s: float | None = None
    stop_when_idle: bool = False  # end (at home) instead of waiting when nothing is due
    max_hold_s: float = PATROL_MAX_HOLD_S  # a held or extended dwell never lasts longer than this
    takeover_min_boxes: int = PATROL_TAKEOVER_MIN_BOXES
    max_takeovers: int = PATROL_MAX_TAKEOVERS
    # where the still camera looks at the start (pan, tilt), at the widest zoom, if known
    start: tuple[float, float] | None = None


class VisitHold:
    """Requests to stay longer at the current place (thread-safe). ``extend(s)``: the
    dwell lasts at least ``s`` more seconds from now; ``hold()``: until ``release()``.
    A request applies to the visit that runs (or dwells) when it arrives; the next
    visit starts without one. The patrol caps every dwell at ``max_hold_s``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._until: float | None = None
        self._held = False
        self.active = False  # the patrol is visiting or dwelling at a place

    def extend(self, seconds: float, now: float) -> bool:
        with self._lock:
            if not self.active:
                return False
            self._until = max(self._until or now, now + float(seconds))
            return True

    def hold(self) -> bool:
        with self._lock:
            if not self.active:
                return False
            self._held = True
            return True

    def release(self) -> None:
        with self._lock:
            self._held = False
            self._until = None

    def until(self) -> float | None:
        """End of the requested stay (``math.inf`` while held), or None."""
        with self._lock:
            return math.inf if self._held else self._until

    def start(self) -> None:
        with self._lock:
            self._until, self._held, self.active = None, False, True

    def end(self) -> None:
        with self._lock:
            self._until, self._held, self.active = None, False, False


class Patrol:
    """Visit places by their schedule; go home and wait when nothing is due.

    Resumable: ``patrol_state.json`` holds the last attempt per place (written
    after every visit), so a new run continues the schedule."""

    def __init__(self, runner: PlaceRunner, rig: Rig, cfg: PatrolConfig | None = None, *,
                 stop_event: threading.Event | None = None, cancel_event: threading.Event | None = None,
                 on_visit: Callable[[dict[str, Any]], None] | None = None,
                 on_status: Callable[[dict[str, Any]], None] | None = None,
                 follow: Any = None, hold: VisitHold | None = None) -> None:
        self.runner = runner
        # ``follow.wanted(min_boxes=1) -> bool`` and ``follow.run() -> dict`` (target
        # following to its end, then home). Following takes the patrol over while it
        # waits or dwells, and a visit on its way to the place (``_takeover``)
        self.follow = follow
        self.hold = hold
        self._takeovers: dict[str, int] = {}  # per place: approaches taken over since its last full visit
        self.rig = rig
        self.cfg = cfg or PatrolConfig()
        self.stop_event = stop_event or threading.Event()
        self.cancel_event = cancel_event
        self.on_visit = on_visit
        self.on_status = on_status
        self.clock0 = rig.clock.now()
        self.wall0 = datetime.now(UTC).timestamp()
        self.position = "unknown"  # "home" | slug | "unknown"
        # direction at the widest zoom that a picture confirmed; the next drive is fast from it
        self.stands_at = self.cfg.start
        self.blocked: dict[str, str] = {}  # slug -> reason (zoom beyond an incomplete zoom table)
        self.status: dict[str, Any] = {"state": "idle"}

    def wall(self) -> float:
        return self.wall0 + (self.rig.clock.now() - self.clock0)

    def local(self) -> datetime:
        return datetime.fromtimestamp(self.wall()).astimezone()

    def _set_status(self, **kw: Any) -> None:
        self.status = {**kw, "utc": utc_now()}
        if self.on_status:
            try:
                self.on_status(dict(self.status))
            except Exception:  # noqa: BLE001
                pass

    def _wait(self, seconds: float, run: dict[str, Any] | None = None, *, dwell: bool = False,
              guard: FocusGuard | None = None) -> bool:
        """Wait (or dwell at a place: requests to stay longer apply); True if following
        took the camera in the meantime."""
        clock = self.rig.clock
        start = clock.now()
        end = start + seconds
        while not self.stop_event.is_set():
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise KeyboardInterrupt("stop requested")
            if run is not None and self._follow(run):
                return True
            stay = end
            if dwell and self.hold is not None:
                asked = self.hold.until()
                if asked is not None:
                    stay = min(max(end, asked), start + max(seconds, self.cfg.max_hold_s))
            now = clock.now()
            if now >= stay:
                break
            if guard is not None:
                try:
                    guard.tick()
                except Exception as exc:  # noqa: BLE001 - the focus must not end the patrol
                    logger.warning("focus check ended: %s", describe_exception(exc))
                    guard = None
                now = clock.now()
            clock.sleep(min(1.0, stay - now))
        return False

    def _dwell(self, place: Place, res: dict[str, Any], run: dict[str, Any]) -> None:
        """Stay at the place; its focus is watched meanwhile, if it has one."""
        guard = None
        try:
            guard = self.runner.focus_guard(self.rig, place, res, self.wall, self.cancel_event)
        except FocusError as exc:
            logger.warning("focus of %s not watched: %s", place.slug, exc)
        seconds = self.cfg.dwell_override_s if self.cfg.dwell_override_s is not None else place.dwell_s
        try:
            self._wait(seconds, run, dwell=True, guard=guard)
        finally:
            if guard is not None:
                note = self.runner.focus_history.add(place.slug, self.wall(), needed=guard.needed, moved=guard.moved)
                run.setdefault("focus", []).append({"slug": place.slug, "lowest": guard.lowest, "refocused": guard.moved,
                                                    "needed": guard.needed, "stopped": note})

    def _takeover(self, run: dict[str, Any], place: Place) -> Callable[[], bool] | None:
        """For a visit: the check, before every pulse, whether following takes the visit
        over (target seen in ``takeover_min_boxes`` frames; at most ``max_takeovers``
        approaches to a place in a row, i.e. until the place had a full visit again)."""
        if self.follow is None:
            return None
        if self._takeovers.get(place.slug, 0) >= self.cfg.max_takeovers:
            return None
        n = self.cfg.takeover_min_boxes
        return lambda: bool(self.follow.wanted(min_boxes=n))

    def _follow(self, run: dict[str, Any], *, force: bool = False) -> bool:
        """Hand the camera to target following if a target is wanted (``force``: a visit
        was just taken over for it); afterwards the patrol goes on from wherever
        following left the camera (normally home)."""
        if self.follow is None or not (force or self.follow.wanted()):
            return False
        if self.hold is not None:
            self.hold.end()
        before = self.status
        self._set_status(state="following", interrupted=before.get("state"), place=before.get("place"))
        self.stands_at = None
        res = self.follow.run()
        home = res.get("home") or {}
        self.position = "home" if home.get("ok") else "unknown"
        run.setdefault("follows", []).append({k: res.get(k) for k in ("reason", "seconds", "pulses", "zoom")}
                                             | {"home_ok": home.get("ok")})
        return True

    def _places(self) -> list[Place]:
        places = self.runner.store.load()
        if self.cfg.only:
            places = [p for p in places if p.slug in self.cfg.only]
        # zoomed places beyond an incomplete zoom table are left out (never driven with a
        # table that was not measured there); the run lists them once
        keep = []
        for p in places:
            why = self.runner.zoom_blocked(p)
            if why:
                self.blocked[p.slug] = why
            else:
                keep.append(p)
        return keep

    def _start(self) -> tuple[float, float] | None:
        """Where the next fast drive starts: the last confirmed direction, if one look at
        the picture still agrees (somebody may have moved the camera meanwhile)."""
        expected, self.stands_at = self.stands_at, None
        if expected is None:
            return None
        seen = self.runner.current_pose(self.rig, near=expected, near_only=True)["measured"]
        if not seen["trusted"] or (seen["zoom"] or 1.0) > WIDE_MAX_ZOOM:
            return None
        off = math.hypot((seen["pan"] - expected[0]) * math.cos(math.radians(expected[1])), seen["tilt"] - expected[1])
        return expected if limits.under("visit.start_agrees", off, START_AGREES_DEG) else None

    def _home(self) -> dict[str, Any]:
        self._set_status(state="going_home")
        start = self._start()
        res = self.runner.go_home(self.rig, cancel_event=self.cancel_event, start=start)
        self.position = "home" if res["ok"] else "unknown"
        if res["ok"]:
            hv = self.runner.home_view()
            self.stands_at = hv.wide_pose if hv.zoom <= ZOOM_WIDE_BELOW else None
        return res

    def run(self) -> dict[str, Any]:
        data = self.runner.data_dir
        state = load_patrol_state(data)
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run: dict[str, Any] = {"id": run_id, "started_utc": utc_now(), "config": self.cfg.__dict__, "visits": [],
                               "homes": [], "blocked": self.blocked}
        fails = 0
        reason = "?"
        t_start = self.rig.clock.now()
        try:
            while True:
                if self.stop_event.is_set():
                    reason = "stopped"
                    break
                elapsed = self.rig.clock.now() - t_start
                if self.cfg.max_visits is not None and len(run["visits"]) >= self.cfg.max_visits:
                    reason = "max visits"
                    break
                if self.cfg.max_seconds is not None and \
                        elapsed + PATROL_VISIT_ESTIMATE_S + PATROL_HOME_RESERVE_S > self.cfg.max_seconds:
                    reason = "time budget"
                    break
                places = self._places()
                due = due_places(places, state, self.wall(), self.local())
                if not due:
                    if self.position != "home":
                        run["homes"].append(self._home())
                    if self.cfg.stop_when_idle:
                        reason = "nothing due"
                        break
                    wait = seconds_until_due(places, state, self.wall(), self.local())
                    self._set_status(state="waiting_at_home", next_due_s=wait)
                    step = self.cfg.poll_s if wait is None else max(0.5, min(self.cfg.poll_s, wait))
                    if self.cfg.max_seconds is not None:
                        step = min(step, max(0.5, self.cfg.max_seconds - elapsed))
                    self._wait(step, run)
                    continue
                if self._follow(run):
                    continue
                light = brightness_stats(self.rig.frames.read().image)["mean"]
                if light < self.cfg.min_brightness:
                    reason = f"too dark (brightness {light:.0f} < {self.cfg.min_brightness:.0f})"
                    break
                place = due[0]
                self._set_status(state="visiting", place=place.slug)
                if self.hold is not None:
                    self.hold.start()
                before_attempt = state["last_attempt"].get(place.slug)
                state["last_attempt"][place.slug] = self.wall()
                start = None if place.zoomed else self._start()
                self.stands_at = None
                try:
                    res = self.runner.visit(self.rig, place, cancel_event=self.cancel_event, run_id=run_id,
                                            preempt=self._takeover(run, place), start=start)
                except SafetyAbort as exc:
                    self._record(state, place, {"error": f"safety: {exc}", "hit": False}, run)
                    self.position = "unknown"
                    reason = f"safety: {exc}"
                    return self._end(state, run, reason, go_home=False)
                if res.get("preempted"):
                    # following took the visit over on its way: not a failed visit, and the
                    # place is due again (bounded by max_takeovers)
                    if before_attempt is None:
                        state["last_attempt"].pop(place.slug, None)
                    else:
                        state["last_attempt"][place.slug] = before_attempt
                    save_patrol_state(self.runner.data_dir, state)
                    self._takeovers[place.slug] = self._takeovers.get(place.slug, 0) + 1
                    run.setdefault("taken_over", []).append({"slug": place.slug, "seconds": res.get("seconds"),
                                                             "zoom": (res.get("handover") or {}).get("zoom")})
                    self.position = "unknown"
                    if self.hold is not None:
                        self.hold.end()
                    self._follow(run, force=True)
                    continue
                self._takeovers.pop(place.slug, None)  # a full visit: approaches may be taken over again
                self._record(state, place, res, run)
                self._callback(res, place)
                failed = bool(res.get("error")) or not res.get("in_frame")
                fails = fails + 1 if failed else 0
                self.position = "unknown" if res.get("error") else place.slug
                if res.get("hit") and not place.zoomed:
                    self.stands_at = (place.pan, place.tilt)
                if fails >= self.cfg.max_failures:
                    reason = f"{fails} failed visits in a row"
                    break
                if not res.get("error"):
                    self._set_status(state="dwelling", place=place.slug)
                    self._dwell(place, res, run)
                if self.hold is not None:
                    self.hold.end()
        except SafetyAbort as exc:  # from following (a visit's own safety abort is handled above)
            self.position = "unknown"
            return self._end(state, run, f"safety: {exc}", go_home=False)
        except KeyboardInterrupt:
            # first Ctrl-C / immediate stop: the camera is stopped; drive home in a new
            # session (a second Ctrl-C stops that too and ends here)
            if self.cancel_event is not None:
                self.cancel_event.clear()
            reason = "interrupted"
            try:
                return self._end(state, run, reason, go_home=True)
            except KeyboardInterrupt:
                run["second_interrupt"] = True
                return self._end(state, run, "interrupted twice: camera stopped where it was", go_home=False)
        return self._end(state, run, reason, go_home=not reason.startswith("safety"))

    def _record(self, state: dict[str, Any], place: Place, res: dict[str, Any], run: dict[str, Any]) -> None:
        c = state["counts"].setdefault(place.slug, {"visits": 0, "hits": 0, "errors": 0})
        c["visits"] += 1
        c["hits"] += int(bool(res.get("hit")))
        c["errors"] += int(bool(res.get("error")))
        if res.get("hit"):
            state["last_ok"][place.slug] = self.wall()
        run["visits"].append({k: res.get(k) for k in ("slug", "hit", "in_frame", "aligned", "seconds", "error", "frame")})
        save_patrol_state(self.runner.data_dir, state)

    def _callback(self, res: dict[str, Any], place: Place) -> None:
        if self.on_visit is None:
            return
        event = {k: v for k, v in res.items() if k != "_frame_image"}
        event["frame_image"] = res.get("_frame_image")
        event["place_info"] = place.to_dict()
        try:
            self.on_visit(event)
        except Exception as exc:  # noqa: BLE001 - a listener must not end the patrol
            res["callback_error"] = describe_exception(exc)

    def _end(self, state: dict[str, Any], run: dict[str, Any], reason: str, *, go_home: bool) -> dict[str, Any]:
        if self.hold is not None:
            self.hold.end()
        if go_home and self.position != "home":
            try:
                run["homes"].append(self._home())
            except SafetyAbort as exc:  # e.g. night has fallen: the camera stays, the run is still reported
                self.position = "unknown"
                run["homes"].append({"ok": False, "error": f"safety: {exc}"})
                reason = f"{reason}; not home: {exc}"
        self.runner.release_focus(self.rig)
        run["reason"] = reason
        run["finished_utc"] = utc_now()
        run["seconds"] = self.rig.clock.now() - self.clock0
        run["position"] = self.position
        state["runs"].append({k: run[k] for k in ("id", "started_utc", "finished_utc", "reason")} |
                             {"visits": len(run["visits"])})
        save_patrol_state(self.runner.data_dir, state)
        write_json(self.runner.data_dir / "patrol_runs" / f"{run['id']}.json", run)
        self._set_status(state="idle", last_run=run["id"], reason=reason)
        return run


# ------------------------------------------------------------- statistics
def summarize_visits(data_dir: Path, *, since_utc: str | None = None, run_ids: list[str] | None = None,
                     ) -> dict[str, Any]:
    """Hit rate, residual and time per visit, per place and for wide/zoomed places."""
    path = Path(data_dir) / VISITS_DIR / VISITS_LOG
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if since_utc and str(r.get("started_utc", "")) < since_utc:
                continue
            if run_ids and r.get("run") not in run_ids:
                continue
            if r.get("preempted"):
                continue  # taken over by following on its way: no visit to judge
            rows.append(r)

    def stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
        def q(vals: list[float]) -> dict[str, Any]:
            if not vals:
                return {"n": 0}
            a = np.asarray(vals, float)
            return {"n": len(vals), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
                    "max": float(a.max())}
        n = len(rs)
        fin = [r.get("final") or {} for r in rs]
        return {
            "visits": n,
            "hits": sum(1 for r in rs if r.get("hit")),
            "hit_rate": (sum(1 for r in rs if r.get("hit")) / n) if n else None,
            "in_frame_rate": (sum(1 for r in rs if r.get("in_frame")) / n) if n else None,
            "aligned_rate": (sum(1 for r in rs if r.get("aligned")) / n) if n else None,
            "within_2pct": sum(1 for f in fin if f.get("residual_fov") is not None and f["residual_fov"] <= 0.02),
            "errors": [r.get("error") for r in rs if r.get("error")],
            "residual_fov": q([f["residual_fov"] for f in fin if f.get("residual_fov") is not None]),
            "residual_deg": q([f["residual_deg"] for f in fin if f.get("residual_deg") is not None]),
            "zoom_ln_error": q([abs((r.get("zoom") or {}).get("ln_error") or 0.0) for r in rs if r.get("zoom")]),
            "seconds": q([float(r["seconds"]) for r in rs if r.get("seconds") is not None]),
            "pulses": q([float(r["pulses"]) for r in rs if r.get("pulses") is not None]),
        }

    by_place: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_place.setdefault(r.get("slug", "?"), []).append(r)
    return {
        "criteria": {"in_frame": f"|dx| <= {IN_FRAME_FRAC} W and |dy| <= {IN_FRAME_FRAC} H",
                     "aligned": f"residual <= {ALIGNED_MAX_FOV:.0%} of the width and |ln scale| <= {ALIGNED_MAX_LN_SCALE}",
                     "hit": "in_frame and aligned"},
        "all": stats(rows),
        "wide": stats([r for r in rows if not r.get("zoomed")]),
        "zoomed": stats([r for r in rows if r.get("zoomed")]),
        "places": {k: {**stats(v), "zoom_target": v[0].get("zoom_target")} for k, v in by_place.items()},
    }


__all__ = ["Patrol", "PatrolConfig", "PlaceError", "PlaceRunner", "final_check", "summarize_visits",
           "zoom_closed_loop", "geo"]
