"""External-motion guard: did the camera move although we sent no pulse?

On a real camera, 6 of 8 zoomed sessions were aborted because two frames of
a still camera did not match by features ("only 4-11 ratio-test matches"). The
old rule treated *any* failed feature match as motion. The rule here needs
positive evidence of motion:

* features match -> the measured shift/scale decides (as before);
* features fail -> a dense check on blurred thumbnails: zero-shift normalised
  cross-correlation (same scene?) and phase correlation (shifted scene?).
  Blur from refocusing, JPEG noise or leaves in the wind keep the thumbnail
  correlation high; a foreign move changes or shifts the thumbnail;
* neither cue is clear -> "inconclusive" (logged, no abort).

The session alarms only when two frames in a row say "moved".

``GuardRecorder`` replaces the check during a recording run: it stores the
reference and two fresh frames of every check, evaluates the old and the new
rule, can inject a foreign move (direct, bounded driver pulses the session does
not know about) and never aborts.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from image_guided_ptz.session import Session
    from image_guided_ptz.vision.align import FeatureAligner

THUMB_WIDTH = 160
NCC_SAME = 0.80  # thumbnails at least this similar at zero shift: same view
NCC_CHANGED = 0.55  # below this: the view changed
DENSE_RESPONSE_MIN = 0.15  # phase-correlation peak that counts as a real shift
MIN_STD = 3.0  # thumbnail grey-level std below this: textureless, guard blind
MIN_INLIERS = 15  # fewer feature inliers: the match itself is not trusted (8 inliers gave a bogus 158 px)
FOCUS_MAX_LN_SCALE = 0.05  # scale change up to ~5 % with a small shift: autofocus breathing


@dataclass
class GuardVerdict:
    state: str  # "still" | "moved" | "inconclusive"
    evidence: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _thumb(img: np.ndarray, width: int = THUMB_WIDTH) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h = max(8, int(round(g.shape[0] * width / g.shape[1])))
    t = cv2.resize(g, (width, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.GaussianBlur(t, (0, 0), 1.5)


def dense_compare(a: np.ndarray, b: np.ndarray, width: int = THUMB_WIDTH) -> dict[str, Any]:
    ta, tb = _thumb(a, width), _thumb(b, width)
    sa, sb = float(ta.std()), float(tb.std())
    if sa < MIN_STD or sb < MIN_STD:
        return {"textured": False, "std": [sa, sb]}
    ncc0 = float(((ta - ta.mean()) * (tb - tb.mean())).mean() / (sa * sb))
    win = cv2.createHanningWindow((ta.shape[1], ta.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(ta, tb, win)
    f = a.shape[1] / width
    return {"textured": True, "ncc0": ncc0, "dx": float(dx * f), "dy": float(dy * f), "response": float(resp)}


def classify(aligner: FeatureAligner, ref: np.ndarray, cur: np.ndarray, threshold_px: float = 2.5) -> GuardVerdict:
    from image_guided_ptz import settle

    # shared verdict (settle check, start check, guard): the stable majority of the
    # image holds still -> still, whatever one swinging object does to the features
    c = settle.compare(ref, cur)
    if c.get("majority") and settle.verdict(c, shift_max_px=threshold_px) == "still":
        return GuardVerdict("still", "stable majority", {k: c.get(k) for k in ("shift_px", "cells_agree", "cells_reliable")})
    r = aligner.align(ref, cur)
    if r.success and (r.inliers or 0) >= MIN_INLIERS:
        shift = float(math.hypot(r.pixel_dx or 0.0, r.pixel_dy or 0.0))
        scale = float(r.scale or 1.0)
        ln_s = abs(math.log(max(scale, 1e-6)))
        det = {"shift_px": shift, "dx": r.pixel_dx, "dy": r.pixel_dy, "scale": scale, "inliers": r.inliers}
        if shift <= threshold_px and ln_s < 0.02:
            return GuardVerdict("still", "features", det)
        if ln_s < FOCUS_MAX_LN_SCALE and shift <= max(3 * threshold_px, 8.0) and ln_s >= 0.005:
            # focus breathing after a zoom move (real camera, one check of a
            # guard recording: scale 0.99-0.98, 3-6 px): not a pan/tilt move
            return GuardVerdict("inconclusive", "focus breathing", det)
        return GuardVerdict("moved", "features", det)
    if r.reason.startswith("not enough image features"):
        # textureless view (e.g. a plain wall at zoom): blind, as with the old rule
        return GuardVerdict("inconclusive", "textureless", {"feature_reason": r.reason})
    d = dense_compare(ref, cur)
    d["feature_reason"] = r.reason
    if not d["textured"]:
        return GuardVerdict("inconclusive", "textureless", d)
    shift = math.hypot(d["dx"], d["dy"])
    if d["ncc0"] >= NCC_SAME and shift <= max(threshold_px, 4.0):
        return GuardVerdict("still", "dense", d)
    if d["ncc0"] < NCC_CHANGED:
        return GuardVerdict("moved", "scene changed", d)
    if d["response"] >= DENSE_RESPONSE_MIN and shift > max(2 * threshold_px, 6.0):
        return GuardVerdict("moved", "dense shift", d)
    return GuardVerdict("inconclusive", "features failed, dense ambiguous", d)


def decide(verdicts: list[GuardVerdict]) -> str:
    """Session rule over consecutive frames: 'still' as soon as one frame is
    still, 'moved' after two 'moved' in a row, else 'inconclusive'."""
    run = 0
    for v in verdicts:
        if v.state == "still":
            return "still"
        run = run + 1 if v.state == "moved" else 0
        if run >= 2:
            return "moved"
    return "inconclusive"


def legacy_decide(aligner: FeatureAligner, ref: np.ndarray, frames: list[np.ndarray], threshold_px: float = 2.5) -> str:
    """The old rule, for replays: two frames; textureless -> blind (no alarm);
    any other failed match or a shift counts as motion; alarm if both say so."""
    for cur in frames[:2]:
        r = aligner.align(ref, cur)
        if not r.success and r.reason.startswith("not enough image features"):
            return "inconclusive"
        if not r.success:
            continue
        shift = float(math.hypot(r.pixel_dx or 0.0, r.pixel_dy or 0.0))
        if shift <= threshold_px and abs(math.log(max(r.scale or 1.0, 1e-6))) < 0.02:
            return "still"
    return "moved"


@dataclass
class Injection:
    at_pulse: int  # inject at the first guard check with at least this many session pulses
    axis: str  # "pan" | "tilt" | "zoom"
    direction: int
    duration_ms: int
    repeats: int = 1
    done: bool = False


class GuardRecorder:
    """Record every guard check (frames + old/new verdicts); inject foreign moves."""

    def __init__(self, dump_dir: Path, injections: list[Injection] | None = None) -> None:
        self.dump_dir = dump_dir
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        self.injections = injections or []
        self.n = 0

    def check(self, s: Session) -> None:
        idx = self.n
        self.n += 1
        injected = None
        for inj in self.injections:
            if not inj.done and len(s.pulses) >= inj.at_pulse:
                inj.done = True
                for _ in range(inj.repeats):
                    # direct driver pulse: bounded, stop in the driver's finally; the session does not see it
                    s.driver.pulse(duration_ms=inj.duration_ms, **{inj.axis: inj.direction})
                s.clock.sleep(1.2)
                injected = {k: v for k, v in asdict(inj).items() if k != "done"}
                break
        ref = s.last_settled
        assert ref is not None
        a = s.read()
        s.clock.sleep(0.5)
        b = s.read()
        s.clock.sleep(1.0)
        c = s.read()
        for tag, fr in (("ref", ref), ("a", a), ("b", b), ("c", c)):
            cv2.imwrite(str(self.dump_dir / f"check_{idx:04d}_{tag}.jpg"), fr.image, [cv2.IMWRITE_JPEG_QUALITY, 97])
        legacy = legacy_decide(s.aligner, ref.image, [a.image, b.image], s.external_threshold_px)
        vs = [classify(s.aligner, ref.image, f.image, s.external_threshold_px) for f in (a, b, c)]
        row = {"idx": idx, "pulses_so_far": len(s.pulses), "zoom_estimate": s.zoom_estimate, "injected": injected,
               "legacy": legacy, "new": decide(vs), "verdicts": [v.to_dict() for v in vs]}
        with (self.dump_dir / "index.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        s.log("guard_record", **{k: v for k, v in row.items() if k != "verdicts"})
        s.last_settled = c
        s._pulses_at_settled = len(s.pulses)


def recording_injections() -> list[Injection]:
    """Three foreign moves for a zoomed recording run (each pulse <= 2 s, stop in
    the driver): a small pan, a zoom-out, and a large pan (4 x 2 s) that leaves
    little or no overlap at ~3.5x."""
    return [Injection(at_pulse=25, axis="pan", direction=1, duration_ms=300),
            Injection(at_pulse=55, axis="zoom", direction=-1, duration_ms=1500),
            Injection(at_pulse=85, axis="pan", direction=-1, duration_ms=2000, repeats=4)]


ACTIVE_RECORDER: GuardRecorder | None = None
