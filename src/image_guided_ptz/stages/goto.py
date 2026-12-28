"""Stage 5 - goto: drive to a map pose (or keyframe + pixel).

1. know where we are (local localization with the dead-reckoned prior, global
   relocalization as fallback),
2. coarse open-loop move with the two-state motion model,
3. measure the open-loop error (dead reckoning only) by localizing,
4. visual correction against the keyframe that contains the target, so targets
   that do not overlap the start view work too,
5. optional zoom-in at the target and a second visual correction,
6. final independent check by localization against the map.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

from image_guided_ptz import geometry as geo
from image_guided_ptz import limits
from image_guided_ptz.control import AlignConfig, _zoom_by, move_by, return_home, visual_align, zoom_to_stop
from image_guided_ptz.mapping import Keyframe, KeyframeMap, LocalizationResult, localize
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Session
from image_guided_ptz.stages.common import Rig, report_dir, utc_now, write_json


def choose_keyframe(m: KeyframeMap, pan: float, tilt: float, margin: float = 0.12) -> tuple[Keyframe, tuple[float, float]]:
    """Keyframe whose image shows the target closest to its centre."""
    best: tuple[float, Keyframe, tuple[float, float]] | None = None
    for kf in m.nearest(pan, tilt, n=6):
        px = m.target_pixel(kf, pan, tilt)
        if px is None:
            continue
        u, v = px
        if not (margin * m.width <= u <= (1 - margin) * m.width and margin * m.height <= v <= (1 - margin) * m.height):
            continue
        d = math.hypot(u / m.width - 0.5, v / m.height - 0.5)
        if best is None or d < best[0]:
            best = (d, kf, (u, v))
    if best is None:
        raise ValueError(f"target ({pan:.1f}, {tilt:.1f}) is not inside the map")
    return best[1], best[2]


def pixel_error_of_target(m: KeyframeMap, pose: tuple[float, float], zoom: float, target: tuple[float, float]) -> tuple[float, float] | None:
    """Where the target appears relative to the image centre at ``pose``."""
    px = geo.direction_to_pixel(geo.direction(*target), pose, m.focal_wide_px * zoom, m.width, m.height)
    if px is None:
        return None
    return px[0] - m.width / 2, px[1] - m.height / 2


# A localization that sets off a move must be confirmed: two of up to three fresh frames
# of the still view within LOC_AGREE_DEG. Real camera: single wide frames of one still view
# localized 3-7 deg apart with 15-80 inliers, one with 43 inliers 18 deg off; once a single
# wrong localization after a long move sent a goto on a second long pan into the end stop.
LOC_FRAMES = 3
LOC_AGREE_DEG = 2.0
# one open-loop leg moves at most this many image widths (pan) / heights (tilt); a longer
# move goes in parts with a confirmed localization in between
LEG_MAX_FOV = 1.5


def stable_localization(s: Session, m: KeyframeMap, *, frames: int = LOC_FRAMES, agree_deg: float = LOC_AGREE_DEG,
                        prior: tuple[float, float] | None = None, where: str = "",
                        slack_deg: float | None = None) -> tuple[Any, list[dict[str, Any]]]:
    """Localize up to ``frames`` fresh frames of the settled view; returns the better of
    the first two localizations that agree within ``agree_deg`` (else a failed result)
    and every frame's result. With ``prior`` the search starts near that pose."""
    tried: list[dict[str, Any]] = []
    ok: list[Any] = []
    for i in range(frames):
        frame = s.settled_or_new() if i == 0 else s.read()
        loc = localize(m, s.aligner, frame.image, prior=prior, slack_deg=slack_deg) if prior is not None else localize(m, s.aligner, frame.image)
        tried.append({k: loc.to_dict().get(k) for k in ("success", "pan", "tilt", "zoom", "inliers", "max_inliers")})
        if loc.success:
            for other in ok:
                if limits.under("localize.frames_agree", geo.angular_distance((loc.pan, loc.tilt), (other.pan, other.tilt)),
                                agree_deg):
                    best = max((loc, other), key=lambda r: (r.inliers, r.quality))
                    s.log("localize_frames", where=where or "confirm", frames=tried, accepted=True)
                    return best, tried
            ok.append(loc)
        if len(ok) + (frames - 1 - i) < 2:
            break  # the frames left cannot make a pair
    s.log("localize_frames", where=where or "confirm", frames=tried, accepted=False)
    failed = LocalizationResult(False, reason=f"no two of {len(tried)} frames agree",
                                max_inliers=max((d.get("max_inliers") or 0) for d in tried))
    return failed, tried


# A search near an expected pose tries few keyframes, so a wrong match has no better one
# beside it. Alone it counts only with this many inliers: false matches on the real camera
# had 15-80, correct daylight ones 270-470. Weaker ones need a second frame or the whole map.
NEAR_STRONG_INLIERS = 100


def near_localization(s: Session, m: KeyframeMap, near: tuple[float, float], *, where: str = "near",
                      trust_within_deg: float | None = None) -> LocalizationResult:
    """Where the settled view is, searched only near ``near``: one frame if it matches
    strongly (and within ``trust_within_deg``), else two that agree; never the whole map."""
    loc = localize(m, s.aligner, s.settled_or_new().image, prior=near, enough_inliers=NEAR_STRONG_INLIERS,
                   slack_deg=trust_within_deg)
    strong = loc.success and limits.count("localize.strong", loc.inliers, NEAR_STRONG_INLIERS)
    if strong and (trust_within_deg is None or geo.angular_distance((loc.pan, loc.tilt), near) <= trust_within_deg):
        s.log("localize_near", where=where, accepted=True, pan=loc.pan, tilt=loc.tilt, zoom=loc.zoom,
              inliers=loc.inliers, seconds=loc.seconds)
        return loc
    return stable_localization(s, m, prior=near, where=where, slack_deg=trust_within_deg)[0]


def confirmed_localization(s: Session, m: KeyframeMap, near: tuple[float, float] | None, *,
                           where: str) -> tuple[Any, list[dict[str, Any]]]:
    """Two agreeing frames, searched near ``near`` first and on the whole map only if that
    finds nothing strong. On a small computer the whole map costs 15 s per frame, the
    neighbourhood under 1 s."""
    if near is not None:
        loc, tried = stable_localization(s, m, prior=near, where=f"{where}:near")
        if loc.success and limits.count("localize.strong", loc.inliers, NEAR_STRONG_INLIERS):
            return loc, tried
    return stable_localization(s, m, where=where)


def pan_delta(m: KeyframeMap, frm: float, to: float) -> float:
    """Pan move from ``frm`` to ``to`` (map degrees). The short way round only when that
    way stays inside the map's pan extent (half an image width beyond the outer
    keyframes): the camera has been there. Otherwise the direct way: map pans run on
    without a wrap, and on a camera without endless pan the short way round of a move
    over 180 deg leads into the end stop."""
    raw = to - frm
    wrapped = geo.wrap_deg(raw)
    if abs(raw - wrapped) < 1e-9:
        return raw
    pans = [k.pan for k in m.keyframes]
    lo, hi = min(pans) - 0.5 * m.hfov(), max(pans) + 0.5 * m.hfov()
    if hi - lo >= 360.0:
        return wrapped  # the map goes all the way round: endless pan
    end = frm + wrapped
    if lo - 1e-6 <= min(frm, end) and max(frm, end) <= hi + 1e-6:
        return wrapped
    return raw


def _leg_step(m: KeyframeMap, d_pan: float, d_tilt: float) -> tuple[float, float, bool]:
    """The part of a move one leg may drive (same direction), and whether it is cut."""
    f = 1.0
    if abs(d_pan) > LEG_MAX_FOV * m.hfov():
        f = min(f, LEG_MAX_FOV * m.hfov() / abs(d_pan))
    if abs(d_tilt) > LEG_MAX_FOV * m.vfov():
        f = min(f, LEG_MAX_FOV * m.vfov() / abs(d_tilt))
    return d_pan * f, d_tilt * f, f < 1.0


def goto_pose(
    session: Session,
    m: KeyframeMap,
    model: MotionModel,
    target: tuple[float, float],
    *,
    current: tuple[float, float] | None = None,
    zoom_target: float = 1.0,
    visual: bool = True,
    cfg: AlignConfig | None = None,
    max_legs: int = 3,
) -> dict[str, Any]:
    t0 = time.monotonic()
    aligner = session.aligner
    cfg = cfg or AlignConfig(deadband_px=2.0, max_iterations=10, match_zoom=False)
    out: dict[str, Any] = {"target": list(target), "zoom_target": zoom_target}
    pulses_before = len(session.pulses)
    frame = session.settled_or_new()
    if current is None:
        loc, _ = stable_localization(session, m, where="goto:start")
        out["start_localization"] = loc.to_dict()
        if not loc.success:
            out.update(ok=False, error="start pose unknown (global relocalization failed)", seconds=time.monotonic() - t0)
            return out
        current = (loc.pan, loc.tilt)
    out["start"] = list(current)
    # coarse open-loop move; after a long move (more than half the image) or a
    # failed localization dead reckoning is not trusted: only a strong match near it
    # counts, else relocalize globally; then
    # drive another leg until the target lies well inside the image (real camera:
    # one 124 deg move into the distorted left part of the map ended 25 deg short)
    # every localization between legs is confirmed by a second frame (stable_localization),
    # and a move longer than LEG_MAX_FOV image sizes is driven in parts
    legs: list[dict[str, Any]] = []
    loc = None
    d0_pan, d0_tilt = pan_delta(m, current[0], target[0]), target[1] - current[1]
    parts = math.ceil(max(abs(d0_pan) / (LEG_MAX_FOV * m.hfov()), abs(d0_tilt) / (LEG_MAX_FOV * m.vfov()), 1.0))
    for leg in range(max(max_legs, parts + 2)):
        d_pan = pan_delta(m, current[0], target[0])
        d_tilt = target[1] - current[1]
        d_pan, d_tilt, cut = _leg_step(m, d_pan, d_tilt)
        long_move = cut or (abs(d_pan) * math.cos(math.radians(current[1])) > 0.5 * m.hfov()
                            or abs(d_tilt) > 0.5 * m.vfov())
        mv = move_by(session, model, d_pan, d_tilt, label="goto:coarse", tilt_deg=current[1])  # pan runs first, at this tilt
        dr = (current[0] + mv["predicted_deg"]["pan"], current[1] + mv["predicted_deg"]["tilt"])
        if long_move:
            loc, tried = confirmed_localization(session, m, dr, where="goto:leg")
            if not loc.success:
                loc, tried = stable_localization(session, m, prior=dr, where="goto:leg-prior")
        else:
            loc, tried = stable_localization(session, m, prior=dr, where="goto:leg-prior")
            if not loc.success:
                loc, tried = stable_localization(session, m, where="goto:leg")
        legs.append({"move_deg": [d_pan, d_tilt], "long_move": long_move, "cut": cut, "stalled": mv["stalled"],
                     "localization": loc.to_dict(), "frames": tried})
        if mv["stalled"]:
            break  # an end stop: no further leg on top of it
        if leg == 0:
            out["coarse"] = {"predicted_deg": mv["predicted_deg"], "stalled": mv["stalled"], "chunks": len(mv["chunks"])}
            out["after_coarse_localization"] = loc.to_dict()
            if loc.success:
                out["dr_only_error_deg"] = geo.angular_distance((loc.pan, loc.tilt), target)
                pe = pixel_error_of_target(m, (loc.pan, loc.tilt), 1.0, target)
                out["dr_only_error_px"] = list(pe) if pe else None
                out["dr_only_error_fov"] = math.hypot(*pe) / m.width if pe else None
                out["dr_pose_error_deg"] = geo.angular_distance((loc.pan, loc.tilt), dr)
        if not loc.success:
            break
        current = (loc.pan, loc.tilt)
        if session.progress is not None:
            session.progress.correct(current)
        rem_pan = pan_delta(m, current[0], target[0]) * math.cos(math.radians(current[1]))
        if not cut and abs(rem_pan) <= 0.35 * m.hfov() and abs(target[1] - current[1]) <= 0.35 * m.vfov():
            break
    out["legs"] = legs
    assert loc is not None
    if not visual:
        out.update(ok=loc.success, seconds=time.monotonic() - t0, pulses=len(session.pulses) - pulses_before)
        return out
    # visual correction at the wide zoom
    kf, (u, v) = choose_keyframe(m, *target)
    out["keyframe"] = kf.id
    anchor = (u / m.width, v / m.height)
    res = visual_align(session, m.image(kf), model, anchor=anchor, focal_px=m.focal_wide_px * kf.zoom, tilt_deg=kf.tilt,
                       cfg=cfg, label="goto:visual")
    if res["status"] == "lost":
        # failed alignment: relocalize before trusting dead reckoning again. Where the last leg
        # ended is known if two frames agreed on it; the alignment has moved the camera by less
        # than a picture since. The whole map only if nothing matches strongly there.
        rl, _ = confirmed_localization(session, m, (loc.pan, loc.tilt) if loc.success else None, where="goto:lost")
        out["relocalized_after_lost"] = rl.to_dict()
        if rl.success:
            d_pan = pan_delta(m, rl.pan, target[0])
            d_tilt = target[1] - rl.tilt
            move_by(session, model, d_pan, d_tilt, label="goto:recover", tilt_deg=rl.tilt)
            res = visual_align(session, m.image(kf), model, anchor=anchor, focal_px=m.focal_wide_px * kf.zoom,
                               tilt_deg=kf.tilt, cfg=cfg, label="goto:visual-retry")
            out["visual_retry"] = True
    out["visual"] = {k: v for k, v in res.items() if k != "history"}
    out["visual_history"] = res["history"]
    final_zoom = 1.0
    if zoom_target > 1.0 and res["status"] != "lost":
        out["zoom"] = _zoom_by(session, model, math.log(zoom_target))
        zres = visual_align(session, m.image(kf), model, anchor=anchor, focal_px=m.focal_wide_px * kf.zoom,
                            tilt_deg=kf.tilt, cfg=cfg, label="goto:visual-zoom")
        out["visual_zoom"] = {k: v for k, v in zres.items() if k != "history"}
        out["visual_zoom_history"] = zres["history"]
        res = zres
        final_zoom = float(zres.get("final_scale") or zoom_target)
        if not 0.5 * zoom_target <= final_zoom <= 2.0 * zoom_target:
            # implausible match scale (seen at dusk): fall back to the commanded zoom
            out["final_zoom_implausible"] = final_zoom
            final_zoom = zoom_target
    out["final_zoom"] = final_zoom
    # final pixel error at the anchor (direct visual measurement)
    if res.get("final_dx") is not None:
        e = math.hypot(res["final_dx"], res["final_dy"])
        out["final_error_px"] = [res["final_dx"], res["final_dy"]]
        out["final_error_fov"] = e / m.width
        out["final_error_deg"] = math.degrees(math.atan(e / (m.focal_wide_px * final_zoom)))
    # independent check against the map
    frame = session.settled_or_new()
    floc = localize(m, aligner, frame.image, prior=target)
    out["final_localization"] = floc.to_dict()
    if floc.success:
        out["final_map_error_deg"] = geo.angular_distance((floc.pan, floc.tilt), target)
    out["pulses"] = len(session.pulses) - pulses_before
    out["iterations"] = res.get("iterations")
    out["ok"] = bool(res["ok"] and out.get("final_error_fov") is not None and out["final_error_fov"] <= 0.02)
    out["seconds"] = time.monotonic() - t0
    out["pose_after"] = [floc.pan, floc.tilt] if floc.success else list(target)
    return out


def run_goto_cli(rig: Rig, args: argparse.Namespace) -> dict[str, Any]:
    from image_guided_ptz.stages.benchmark import load_inputs

    map_dir = getattr(args, "map_dir", None)
    m, model = load_inputs(sim=args.sim, map_dir=Path(map_dir) if map_dir else None)
    if args.pose:
        target = (float(args.pose[0]), float(args.pose[1]))
    elif args.keyframe is not None and args.pixel:
        kf = m.keyframes[int(args.keyframe)]
        target = m.pose_of_pixel(kf, float(args.pixel[0]), float(args.pixel[1]))
    else:
        raise SystemExit("goto needs --pose PAN TILT or --keyframe ID --pixel U V")
    out_dir = report_dir("goto", sim=args.sim)
    settle = max(1.0, float(model.notes.get("settle_s", 1.5) or 1.5))
    home_ctx: dict[str, Any] = {}
    with Session(rig.driver, rig.frames, name="goto", clock=rig.clock, settle_s=settle,
                 home_fn=lambda s: map_return_home(s, m, model, home_ctx.get("start_pose"))) as session:
        zoom_to_stop(session, -1)
        res = goto_pose(session, m, model, target)
        start = res.get("start_localization") or {}
        if start.get("success"):
            home_ctx["start_pose"] = (start["pan"], start["tilt"])
        _set_pose_estimate(session, m, res)
    res["return_home"] = {k: v for k, v in (session.home_result or {}).items() if k != "history"}
    res["finished_utc"] = utc_now()
    res["summary"] = {k: res.get(k) for k in ("ok", "target", "final_error_fov", "final_error_deg", "dr_only_error_fov",
                                               "final_map_error_deg", "iterations", "pulses", "seconds")}
    write_json(out_dir / f"goto_{utc_now().replace(':', '')}.json", res)
    return res


def map_return_home(session: Session, m: KeyframeMap, model: MotionModel, start_pose: tuple[float, float] | None,
                    cfg: AlignConfig | None = None) -> dict[str, Any]:
    """Return home via the map: wide stop, global relocalization, visual goto to the
    start direction, then the regular return (wide alignment, zoom in, final alignment).
    Robust even when the session was aborted in the middle of a move."""
    pre: dict[str, Any] = {}
    session.settle_strict = False  # a return must finish (see control.return_home)
    if start_pose is not None:
        session.guard_external = False  # our own last pulses may still be coasting
        try:
            zoom_to_stop(session, -1)
            loc = localize(m, session.aligner, session.settled_or_new().image)
            pre["localization"] = loc.to_dict()
            if loc.success:
                g = goto_pose(session, m, model, start_pose, current=(loc.pan, loc.tilt))
                pre["goto"] = {k: v for k, v in g.items() if not k.endswith("history")}
                if g.get("ok"):  # goto's own pixel limit; the visual 'ok' also covers end_stop/quantized residuals
                    session.pose_estimate = (0.0, 0.0)
                elif g.get("pose_after"):
                    session.pose_estimate = (geo.wrap_deg(g["pose_after"][0] - start_pose[0]),
                                             g["pose_after"][1] - start_pose[1])
        except Exception as exc:  # noqa: BLE001 - fall back to the regular return
            pre["error"] = f"{type(exc).__name__}: {exc}"
    res = return_home(session, model, cfg)
    res["map_prestep"] = pre
    return res


def _set_pose_estimate(session: Session, m: KeyframeMap, res: dict[str, Any], start_pose: tuple[float, float] | None = None) -> None:
    """Offset from the session start view for the return home, if known."""
    start = start_pose
    if start is None:
        sl = res.get("start_localization") or {}
        if sl.get("success"):
            start = (sl["pan"], sl["tilt"])
    if start is not None and res.get("pose_after"):
        session.pose_estimate = (geo.wrap_deg(res["pose_after"][0] - start[0]), res["pose_after"][1] - start[1])


__all__ = ["choose_keyframe", "goto_pose", "run_goto_cli", "Path"]
