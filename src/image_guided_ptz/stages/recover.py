"""Standalone return-to-start for a crashed or interrupted session."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from image_guided_ptz.config import DATA_DIR
from image_guided_ptz.control import return_home, zoom_to_stop
from image_guided_ptz.drivers.base import PulseRecord
from image_guided_ptz.frames.base import Frame
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz import session as session_mod
from image_guided_ptz.session import Session, load_journal
from image_guided_ptz.stages.common import Rig

CALIBRATION_FILE = DATA_DIR / "calibration.yaml"


def load_model(width: int, height: int) -> MotionModel:
    if CALIBRATION_FILE.exists():
        return MotionModel.load(CALIBRATION_FILE)
    return MotionModel.prior(width, height)


def journal_pulses(entries: list[dict[str, Any]]) -> list[PulseRecord]:
    out = []
    fields = PulseRecord.__dataclass_fields__.keys()
    for e in entries:
        if e.get("event") in ("pulse_done", "pulse_failed") and e.get("record"):
            rec = {k: v for k, v in e["record"].items() if k in fields}
            out.append(PulseRecord(**rec))
    return out


def recover_last_session(rig: Rig, session_dir: Path | None = None, model: MotionModel | None = None) -> dict[str, Any]:
    if session_dir is None:
        latest = session_mod.SESSIONS_DIR / "LATEST"
        if not latest.exists():
            return {"ok": False, "error": "no recorded session"}
        session_dir = Path(latest.read_text(encoding="utf-8").strip())
    image = cv2.imread(str(session_dir / "start_keyframe.jpg"))
    if image is None:
        return {"ok": False, "error": "start keyframe missing"}
    entries = load_journal(session_dir)
    pulses = journal_pulses(entries)
    model = model or load_model(image.shape[1], image.shape[0])
    with Session(rig.driver, rig.frames, name="recover", clock=rig.clock, return_home=False,
                 recovery_start=True, allow_textureless_start=True, guard_external=False) as session:
        session.start_frame = Frame(image, 0.0, 0.0, 0, "disk")
        session.settle_strict = False
        # always zoom out first (harmless; a check run: a failed return had left the
        # camera at 3x and its own reversed pulses made the journal net zero)
        zoom_to_stop(session, -1)
        if session.start_unverified:
            # e.g. left zoomed onto a near object swinging in the wind: confirm stillness at the wide stop
            session.require_still()
        # that zoom-out measured where *this* session began, not the failed session's start view
        session.wide_start_frame = None
        session.start_zoom_estimate = None
        logged = [e.get("value") for e in entries if e.get("event") == "start_zoom" and e.get("value")]
        if logged:
            session.start_zoom_estimate = float(logged[0])
        session.pulses = list(pulses)
        result = return_home(session, model)
    result["recovered_session"] = session_dir.name
    result["journal_pulses"] = len(pulses)
    return result
