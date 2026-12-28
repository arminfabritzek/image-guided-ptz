"""Fill the marked gaps of the map: drive there in steps whose pictures overlap.

A gap is reached by the camera but matches no view of the map, so its position cannot be
read there. It is measured instead: from the last located view, each step's picture is
matched on the one before it. Such a picture still has to pass everything the map learning
asks of any other one (:mod:`image_guided_ptz.learning`), including a second look later.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from image_guided_ptz import geometry as geo
from image_guided_ptz import limits
from image_guided_ptz.learning import CHAIN_MAX_HOPS, MIN_FEATURES, STRONG_INLIERS, Look
from image_guided_ptz.mapping import localize
from image_guided_ptz.stages.common import utc_now
from image_guided_ptz.settle import NotSettled
from image_guided_ptz.stages.fast import FastConfig, plan_axis

if TYPE_CHECKING:
    from image_guided_ptz.stages.places import PlaceRunner

STEP = 0.3  # image sizes per step, one axis at a time: neighbouring pictures share 70 %
MAX_STEPS = 6  # at most CHAIN_MAX_HOPS of them in a row without the setup map
LOCATED_INLIERS = STRONG_INLIERS
# a chained position may differ this much from what the pulses should have done
CHAIN_SLACK_DEG = 5.0
# Measuring starts this far (image sizes) from a setup view towards the gap, in turns: the
# second look at a view has to be turned a little against the first
STARTS = (0.25, 0.1)


def _step(s: Any, runner: PlaceRunner, pose: tuple[float, float], goal: tuple[float, float]) -> tuple[float, float]:
    """One small move towards ``goal``; returns where it should have ended."""
    m = runner.m
    cos = max(0.2, math.cos(math.radians(pose[1])))
    room = {"pan": STEP * m.hfov() / cos, "tilt": STEP * m.vfov()}
    expected = list(pose)
    left = [abs(goal[0] - pose[0]) / room["pan"], abs(goal[1] - pose[1]) / room["tilt"]]
    for i, axis in enumerate(("pan", "tilt")):
        if left[i] < max(left):
            continue
        delta = max(-room[axis], min(room[axis], goal[i] - pose[i]))
        for st in plan_axis(runner.model, runner.gain, axis, delta, last=runner.gain.directions.get(axis),
                            max_pulse_ms=s.driver.capabilities.max_pulse_ms):
            s.pulse(duration_ms=st.duration_ms, note=f"gap:{axis}", **{axis: st.direction})
            expected[i] += st.direction * st.degrees
        runner._note_directions()  # the other axis or the next step plans with it
    return expected[0], expected[1]


def _visit(s: Any, runner: PlaceRunner, gap: dict[str, Any], start: tuple[float, float]) -> str:
    """Drive to one gap; "looked", "plain" (nothing to recognise) or "unreached"."""
    learning, m = runner.learning, runner.m
    goal = (float(gap["pan"]), float(gap["tilt"]))
    known = min(m.keyframes, key=lambda k: learning.distance((k.pan, k.tilt), goal))
    if learning.distance((known.pan, known.tilt), goal) > STARTS[0] + STEP * (CHAIN_MAX_HOPS + 1):
        return "unreached"
    share = STARTS[runner.gap_runs % len(STARTS)]
    cos = max(0.2, math.cos(math.radians(known.tilt)))
    room = (share * m.hfov() / cos, share * m.vfov())
    begin = (known.pan + max(-room[0], min(room[0], goal[0] - known.pan)),
             known.tilt + max(-room[1], min(room[1], goal[1] - known.tilt)))
    near = runner._fast(s, begin, start, FastConfig(tolerance_deg=5.0))
    if near["pose"] is None:
        return "unreached"
    image = s.settled_or_new().image
    loc = localize(m, s.aligner, image, prior=(near["pose"][0], near["pose"][1]))
    if not loc.success or loc.view is not None or not limits.count("gap.located", loc.inliers, LOCATED_INLIERS):
        return "unreached"  # measuring starts at a view the setup map knows well
    pose = (float(loc.pan), float(loc.tilt))
    before = s.aligner.extract(image)
    if not learning.sound(before, pose):
        return "unreached"
    # the setup map locates this picture; it is the second look at what an earlier run saw
    # of the gap from here (one step beside the map proves no position by itself)
    look = Look(image, utc_now(), expected=(near["pose"][0], near["pose"][1]), second=s.read(check_light=False).image,
                found=pose, inliers=loc.inliers, keyframe=loc.keyframe, source="gap", mono=learning.clock())
    learning.submit(lambda look=look: learning.observe(look))
    hops = weakest = looks = 0
    for _ in range(MAX_STEPS + 2):
        if learning.distance(pose, goal) < STEP / 2:
            return "looked"
        expected = _step(s, runner, pose, goal)
        try:
            image = s.settled_frame().image
        except NotSettled:
            return "unreached"
        feats = s.aligner.extract(image)
        chained = learning.measure(before, pose, feats)
        loc = localize(m, s.aligner, image, prior=expected)
        second = s.read(check_light=False).image
        if chained is None or limits.over("gap.step", geo.angular_distance((chained.pan, chained.tilt), expected),
                                          CHAIN_SLACK_DEG, strict=True):
            if len(feats) < MIN_FEATURES or not loc.success:
                look = Look(image, utc_now(), expected=expected, slack_deg=CHAIN_SLACK_DEG, second=second,
                            mono=learning.clock())
                learning.submit(lambda look=look: learning.observe(look))
                return "plain"
            return "unreached"
        moved = (chained.pan, chained.tilt)
        if loc.success and loc.view is None and limits.count("gap.located", loc.inliers, LOCATED_INLIERS) \
                and limits.under("gap.map_agrees", geo.angular_distance((loc.pan, loc.tilt), expected), CHAIN_SLACK_DEG) \
                and learning.sound(feats, (float(loc.pan), float(loc.tilt))):
            # the map knows this view: the chain starts anew here
            moved, hops, weakest = (float(loc.pan), float(loc.tilt)), 0, 0
            # and it is a second look like the one at the start: a picture that waits one step
            # further on may be out of reach from there
            look = Look(image, utc_now(), expected=expected, second=second, found=moved, inliers=loc.inliers,
                        keyframe=loc.keyframe, source="gap", mono=learning.clock())
            learning.submit(lambda look=look: learning.observe(look))
        elif hops >= CHAIN_MAX_HOPS:
            break  # as far as it can be measured
        else:
            hops += 1
            looks += 1
            weakest = chained.inliers if weakest == 0 else min(weakest, chained.inliers)
            look = Look(image, utc_now(), expected=expected, slack_deg=CHAIN_SLACK_DEG, second=second, chained=moved,
                        chain_inliers=weakest, chain_hops=hops - 1, source="gap", mono=learning.clock())
            learning.submit(lambda look=look: learning.observe(look))
        pose, before = moved, feats
        runner._remember_pose(pose[0], pose[1], 1.0, "filling gaps")
    return "looked" if looks else "unreached"


def fill_gaps(runner: PlaceRunner, rig: Any, *, max_seconds: float = 300.0, cancel_event: Any = None) -> dict[str, Any]:
    """Visit the marked gaps, the nearest first, and go home."""
    learning = runner.learning
    if not learning.active:
        raise RuntimeError("map learning is switched off")
    t0 = rig.clock.now()
    known = {e["id"] for e in learning.state()["learned"]}
    plain0 = sum(a["kind"] == "not_locatable" for a in learning.areas())
    out: dict[str, Any] = {"ok": True, "visited": 0, "learned": [], "waiting": 0, "not_locatable": 0, "home": None,
                           "seconds": 0.0, "reason": None}
    todo = [a for a in learning.areas() if a["kind"] == "gap"]
    if todo:
        start = None
        try:
            with runner._session(rig, "fill-gaps", home_fn=None, cancel_event=cancel_event) as s:
                loc, _ = runner._wide_start(s)
                if loc.success:
                    start = (float(loc.pan), float(loc.tilt))
                    runner._remember_pose(start[0], start[1], 1.0, "filling gaps")
        except NotSettled:
            start = None
        if start is None:
            out.update(ok=False, reason="start not located")
        elif runner.focus_held_or_owed:  # the pictures may show the fixed focus of a place
            out.update(ok=False, reason="autofocus not confirmed")
            start = None
        while start is not None and todo:
            if rig.clock.now() - t0 >= max_seconds:
                out.update(ok=False, reason="out of time")
                break
            here = start
            gap = min(todo, key=lambda a: geo.angular_distance((a["pan"], a["tilt"]), here))
            todo.remove(gap)
            with runner._fast_session(rig, "fill-gap", cancel_event) as s:
                s.zoom_estimate = 1.0
                result = _visit(s, runner, gap, start)
            learning.flush()
            out["visited"] += result != "unreached"
            at = runner.last_pose
            if at is None:
                # the drive ended somewhere unknown: the way home finds the camera again
                out.update(ok=False, reason="lost the position")
                break
            start = (float(at["pan"]), float(at["tilt"]))
    learning.flush()
    out["home"] = runner.go_home(rig, cancel_event=cancel_event)
    if not out["home"].get("ok"):
        out.update(ok=False, reason=out["reason"] or "home not reached")
    state = learning.state()
    out["learned"] = [e["id"] for e in state["learned"] if e["id"] not in known]
    out["waiting"] = state["waiting"]
    out["not_locatable"] = max(0, sum(a["kind"] == "not_locatable" for a in learning.areas()) - plain0)
    out["seconds"] = rig.clock.now() - t0
    runner.gap_runs += 1
    return out


__all__ = ["fill_gaps"]
