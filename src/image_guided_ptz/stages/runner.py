"""Dispatch ``image-guided-ptz <stage>`` to the stage implementations."""

from __future__ import annotations

import argparse
import json

from image_guided_ptz.safety import sanitize
from image_guided_ptz.stages.common import open_onvif_rig, open_sim_rig


def _rig(args: argparse.Namespace, max_pulse_ms: int = 2000):
    if args.sim:
        return open_sim_rig(max_pulse_ms=max_pulse_ms)
    return open_onvif_rig(max_pulse_ms=max_pulse_ms, source=args.source)


def run(args: argparse.Namespace) -> int:
    stage = args.stage
    if stage == "localize":  # offline: no camera needed
        from image_guided_ptz.stages.localize import run_localization

        report = run_localization(sim=args.sim)
        print(json.dumps(sanitize(report.get("summary", {})), indent=2, default=str)[:6000])
        return 0
    rig = _rig(args)
    try:
        if stage == "calibrate":
            from image_guided_ptz.stages.calibrate import run_calibration

            report = run_calibration(rig, quick=args.quick, sim=args.sim, save_to=_cal_path(args))
        elif stage == "map" and args.extend:
            report = _map_extend(rig, args)
        elif stage == "map":
            from image_guided_ptz.stages.mapping import run_mapping

            report = run_mapping(rig, quick=args.quick, sim=args.sim)
        elif stage == "range":
            from image_guided_ptz.stages.benchmark import load_inputs
            from image_guided_ptz.stages.range import run_range

            m, model = load_inputs(sim=args.sim, map_dir=_path(args.map_dir))
            report = run_range(rig, model, m=m, axes=args.axes, sim=args.sim,
                               max_seconds=args.max_seconds if args.max_seconds is not None else (None if args.sim else 360.0))
        elif stage == "define-view":
            from image_guided_ptz.config import DATA_DIR
            from image_guided_ptz.stages.benchmark import load_inputs
            from image_guided_ptz.stages.views import define_view

            if not args.name:
                raise SystemExit("define-view needs --name")
            m, model = load_inputs(sim=args.sim, map_dir=_path(args.map_dir))
            report = define_view(rig, model, m, name=args.name, home_file=DATA_DIR / "home.json",
                                 map_dir=_path(args.map_dir), tilt_to_stop=args.tilt_to_stop,
                                 set_default=args.set_default, sim=args.sim)
        elif stage == "localize":
            from image_guided_ptz.stages.localize import run_localization

            report = run_localization(rig, trials=args.trials, sim=args.sim)
        elif stage == "goto":
            from image_guided_ptz.stages.goto import run_goto_cli

            report = run_goto_cli(rig, args)
        elif stage == "benchmark":
            from image_guided_ptz.stages.benchmark import run_benchmark

            if getattr(args, "guard_record", None):
                from image_guided_ptz import guard

                guard.ACTIVE_RECORDER = guard.GuardRecorder(_path(args.guard_record), guard.recording_injections())
            report = run_benchmark(rig, trials=args.trials, zoom_trials=args.zoom_trials, sim=args.sim,
                                   max_seconds=None if args.sim else 420.0)
        elif stage == "zoomcheck":
            from image_guided_ptz.stages.zoomcheck import run_zoomcheck

            report = run_zoomcheck(rig, sim=args.sim, update_calibration=args.update_calibration)
        elif stage == "paramcheck":
            from image_guided_ptz.stages.benchmark import load_inputs
            from image_guided_ptz.stages.paramcheck import run_paramcheck

            _, model = load_inputs(sim=args.sim)
            report = run_paramcheck(rig, model, sim=args.sim)
        elif stage == "restore":
            report = _restore(rig, args)
        else:
            raise ValueError(f"unknown stage {stage}")
    finally:
        rig.close()
    print(json.dumps(sanitize(report.get("summary", {})), indent=2, default=str)[:6000])
    return 0


def _restore(rig, args: argparse.Namespace) -> dict:
    from image_guided_ptz.config import DATA_DIR
    from image_guided_ptz.stages.benchmark import load_inputs
    from image_guided_ptz.stages.restore import restore_from_home_file

    m, model = load_inputs(sim=args.sim, map_dir=_path(args.map_dir))
    return restore_from_home_file(rig, DATA_DIR / "home.json", m, model, target=args.target, sim=args.sim,
                                  idle_watch_s=args.idle_watch)


def _map_extend(rig, args: argparse.Namespace) -> dict:
    from image_guided_ptz.config import DATA_DIR
    from image_guided_ptz.motion_model import MotionModel
    from image_guided_ptz.stages.calibrate import CALIBRATION_FILE
    from image_guided_ptz.stages.map_extend import run_map_extend

    if None in (args.pan_from, args.pan_to, args.tilt_from, args.tilt_to):
        raise SystemExit("map --extend needs --pan-from --pan-to --tilt-from --tilt-to (map coordinates, deg)")
    if not CALIBRATION_FILE.exists():
        raise SystemExit("no calibration: run `image-guided-ptz calibrate` first")
    source = DATA_DIR / ("sim_map" if args.sim else "map")
    return run_map_extend(
        rig, MotionModel.load(CALIBRATION_FILE),
        map_dir=_path(args.map_dir) or DATA_DIR / ("sim_map_full" if args.sim else "map_full"), source_map=source,
        pan_range=(args.pan_from, args.pan_to), tilt_range=(args.tilt_from, args.tilt_to), sim=args.sim,
        max_seconds=args.max_seconds if args.max_seconds is not None else (None if args.sim else 420.0),
        overlap=args.overlap,
    )


def _path(value):
    from pathlib import Path

    return Path(value) if value else None


def _cal_path(args: argparse.Namespace):
    from image_guided_ptz.stages.calibrate import CALIBRATION_FILE

    return None if args.sim else CALIBRATION_FILE
