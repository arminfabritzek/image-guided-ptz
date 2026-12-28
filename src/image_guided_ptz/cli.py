"""Command line: ``image-guided-ptz <stage> [--sim]``."""

from __future__ import annotations

import argparse
import errno
import json
import logging
import sys
from pathlib import Path
from typing import Any

from image_guided_ptz import __version__
from image_guided_ptz.safety import describe_exception, sanitize


def _rig(args: argparse.Namespace, *, max_pulse_ms: int) -> Any:
    from image_guided_ptz.stages.common import open_onvif_rig, open_sim_rig

    if args.sim:
        return open_sim_rig(max_pulse_ms=max_pulse_ms)
    return open_onvif_rig(max_pulse_ms=max_pulse_ms, source=args.source)


def cmd_bringup(args: argparse.Namespace) -> int:
    from image_guided_ptz.stages.bringup import run_bringup

    rig = _rig(args, max_pulse_ms=500)
    try:
        report = run_bringup(rig, pulse_ms=args.pulse_ms, sim=args.sim)
    finally:
        rig.close()
    print(json.dumps(sanitize(report["summary"]), indent=2))
    return 0


def cmd_return_home(args: argparse.Namespace) -> int:
    from image_guided_ptz.stages.recover import recover_last_session

    rig = _rig(args, max_pulse_ms=2000)
    try:
        result = recover_last_session(rig)
    finally:
        rig.close()
    print(json.dumps(sanitize(result), indent=2, default=str)[:4000])
    return 0 if result.get("ok") else 3


def cmd_setup(args: argparse.Namespace) -> int:
    from pathlib import Path

    from image_guided_ptz.stages.setup import SetupConfig, run_setup

    from image_guided_ptz.config import DATA_DIR

    cfg = SetupConfig(data_dir=Path(args.data_dir).expanduser(), sim=args.sim, max_seconds=args.max_seconds,
                      home_override=args.home, seed=args.seed, argv=list(sys.argv[1:]),
                      home_reference=None if args.sim else DATA_DIR / "home.json", new_home=args.new_home,
                      redo_zoom=args.redo_zoom, skip_zoom=args.skip_zoom)
    rig = _rig(args, max_pulse_ms=2000)
    try:
        result = run_setup(rig, cfg)
    finally:
        rig.close()
    print(json.dumps(sanitize(result), indent=2, default=str))
    if result["status"] == "not_at_home":
        print(result["message"], file=sys.stderr)
        return 4
    if result["status"] == "paused":
        print("paused: run the same command again to continue", file=sys.stderr)
        return 3
    if result["status"] != "done":
        return 1
    v = result.get("verdict") or {}
    for w in v.get("warnings") or []:
        print(f"warning: {w}", file=sys.stderr)
    if v.get("result") == "ZOOM_INCOMPLETE":
        return 5
    return 0 if v.get("result") == "PASS" else 2


def cmd_set_home(args: argparse.Namespace) -> int:
    from pathlib import Path

    from image_guided_ptz.stages.setup import set_home

    rig = _rig(args, max_pulse_ms=2000)
    try:
        report = set_home(rig, Path(args.data_dir).expanduser(), tilt_to_stop=args.tilt_to_stop, sim=args.sim)
    finally:
        rig.close()
    print(json.dumps(sanitize(report["summary"]), indent=2, default=str))
    return 0 if not report["summary"].get("error") else 1


def cmd_settle_report(args: argparse.Namespace) -> int:
    from image_guided_ptz.session import SESSIONS_DIR
    from image_guided_ptz.settle import aggregate

    since = args.since.replace("-", "").replace(":", "")
    journals = [d / "journal.jsonl" for d in sorted(SESSIONS_DIR.iterdir())
                if d.is_dir() and d.name >= since and (d / "journal.jsonl").exists()]
    print(json.dumps(aggregate(journals), indent=2))
    return 0


def cmd_map_learning(args: argparse.Namespace) -> int:
    from image_guided_ptz.learning import MapLearning

    if not (args.data_dir / "map" / "map.json").exists():
        print(f"{args.data_dir} holds no setup map", file=sys.stderr)
        return 1
    learning = MapLearning(args.data_dir)
    try:
        if args.action in ("on", "off"):
            out: object = learning.set_enabled(args.action == "on")
        elif args.action == "undo":
            if not args.all and args.id is None:
                print("undo needs an id or --all", file=sys.stderr)
                return 2
            out = learning.undo_all() if args.all else learning.undo(args.id)
        else:
            out = {**learning.state(), "areas": learning.areas()}
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


def cmd_places(args: argparse.Namespace) -> int:
    from image_guided_ptz.places_cli import run_places

    return run_places(args)


def cmd_paths(args: argparse.Namespace) -> int:
    from image_guided_ptz import config

    if args.create:
        config.REPO_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"folder:  {config.REPO_ROOT}  ({config.HOME_REASON})")
    for label, path in (("data", config.DATA_DIR), ("reports", config.REPORTS_DIR), ("camera", config.REPO_ROOT / ".env")):
        print(f"{label + ':':<9}{path}{'' if path.exists() else '  (not there yet)'}")
    if config.UNUSED_OLD_FOLDER is not None:
        print(f"old:     {config.UNUSED_OLD_FOLDER}  (files of an earlier version, not used)")
    print(f"Set {config.HOME_ENV} to use another folder.")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from pathlib import Path

    from image_guided_ptz.config import DATA_DIR
    from image_guided_ptz.demo import run_demo

    if not args.verbose:
        logging.getLogger().setLevel(logging.WARNING)
    data = Path(args.data_dir).expanduser() if args.data_dir else DATA_DIR / "demo"
    return run_demo(data, port=args.port, once=args.once)


def cmd_stage(args: argparse.Namespace) -> int:
    from image_guided_ptz.stages import runner

    return runner.run(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="image-guided-ptz", description=__doc__)
    parser.add_argument("--version", action="version", version=f"image-guided-ptz {__version__}")
    parser.add_argument("--sim", action="store_true", help="use the simulated camera")
    parser.add_argument("--source", choices=("snapshot", "rtsp"), default="snapshot")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("paths", help="show the folder for data, reports and the camera settings (.env)")
    p.add_argument("--create", action="store_true", help="create the folder if it is not there yet")
    p.set_defaults(handler=cmd_paths)

    p = sub.add_parser("demo", help="try the web page on a simulated camera (no camera needed)")
    p.add_argument("--data-dir", default=None, help="folder of the simulated setup (default: demo/ in the data folder)")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--once", action="store_true", help="create and visit one place, print the result and end")
    p.set_defaults(handler=cmd_demo)

    p = sub.add_parser("bringup", help="stage 1: connect, frames, one pulse per axis/direction")
    p.add_argument("--pulse-ms", type=int, default=300)
    p.set_defaults(handler=cmd_bringup)

    p = sub.add_parser("setup", help="one command: bring-up, calibration, range, map, home, self-check (resumable)")
    p.add_argument("--data-dir", required=True, help="fresh directory for everything this setup writes")
    p.add_argument("--home", type=int, default=None, help="use this keyframe id as the home view instead of the rule")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="pause before a stage that would not fit; rerun the same command to continue")
    p.add_argument("--seed", type=int, default=1, help="seed of the random relocalization pose")
    p.add_argument("--new-home", action="store_true",
                   help="the current view becomes the new home view (skips the check that the camera starts at home)")
    zoom = p.add_mutually_exclusive_group()
    zoom.add_argument("--skip-zoom", action="store_true",
                      help="leave out the zoom measurement: the map is ready much earlier, zoomed places stay blocked "
                           "until --redo-zoom; exit 5 (if all levels are measured already: no further ones)")
    zoom.add_argument("--redo-zoom", action="store_true",
                   help="run only the zoom stage again (after 'zoom table incomplete'); exit 5 while it stays incomplete")
    p.set_defaults(handler=cmd_setup)

    p = sub.add_parser("set-home", help="make the camera's current view the home view of a setup data directory")
    p.add_argument("--data-dir", required=True, help="the setup's data directory (needs its map)")
    p.add_argument("--tilt-to-stop", action="store_true",
                   help="zoom out and tilt up to the upper stop first, record the view there")
    p.set_defaults(handler=cmd_set_home)

    p = sub.add_parser("settle-report", help="settle times per axis from the session journals (no camera needed)")
    p.add_argument("--since", required=True, help="UTC start, e.g. 2030-01-01T07:00 (session directory names)")
    p.set_defaults(handler=cmd_settle_report)

    from image_guided_ptz.places_cli import add_places_parser

    add_places_parser(sub, cmd_places)

    p = sub.add_parser("map-learning", help="views the map learned by itself: show, switch, take back (no camera needed)")
    p.add_argument("action", choices=["status", "on", "off", "undo"], nargs="?", default="status")
    p.add_argument("id", nargs="?", help="with undo: the entry, for example v12")
    p.add_argument("--all", action="store_true", help="with undo: everything")
    p.add_argument("--data-dir", type=Path, required=True)
    p.set_defaults(handler=cmd_map_learning)

    p = sub.add_parser("return-home", help="return to the start view of the last session")
    p.set_defaults(handler=cmd_return_home)

    for name, help_text in (
        ("calibrate", "stage 2: latency, motion model, backlash, zoom, focal length"),
        ("map", "stage 3: scan the reachable range at wide zoom"),
        ("localize", "stage 4: localization and global relocalization test"),
        ("goto", "stage 5: drive to a map pose or keyframe+pixel"),
        ("benchmark", "stage 6: random goto trials vs dead reckoning"),
        ("zoomcheck", "pan and tilt speed at an intermediate zoom (tilt was not calibrated at zoom)"),
        ("paramcheck", "does the ONVIF speed argument or Timeout change a pulse? (same-direction, repeated)"),
        ("restore", "bring the camera back to a named view in data/home.json via the map"),
        ("range", "mechanical range at the wide stop: tilt stops, pan stops on the top row, endless pan?"),
        ("define-view", "record the current view (or the upper tilt stop) as a named view in data/home.json"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--trials", type=int, default=None)
        p.add_argument("--zoom-trials", type=int, default=None)
        p.add_argument("--quick", action="store_true", help="fewer repetitions")
        p.add_argument("--keyframe", default=None)
        p.add_argument("--pixel", type=float, nargs=2, default=None)
        p.add_argument("--pose", type=float, nargs=2, default=None)
        p.add_argument("--update-calibration", action="store_true", help="zoomcheck: store the measured tilt factor")
        p.add_argument("--overlap", type=float, default=0.3, help="map --extend: image overlap of the grid cells")
        p.add_argument("--idle-watch", type=float, default=0.0,
                       help="restore: seconds of frames-only watching before the first command (abort on motion)")
        p.add_argument("--target", default=None, help="restore: view name in data/home.json (default: its default)")
        p.add_argument("--map-dir", default=None, help="map directory (range, define-view, map --extend target)")
        p.add_argument("--max-seconds", type=float, default=None,
                       help="range / map --extend: stop starting new work after this many seconds")
        p.add_argument("--axes", choices=("both", "tilt", "pan"), default="both", help="range: which axes")
        p.add_argument("--guard-record", default=None,
                       help="benchmark: record every guard check (frames + old/new verdicts) into this directory, "
                            "inject three foreign moves, never abort on the guard")
        p.add_argument("--extend", action="store_true", help="map: append to a copy of data/map (resumable)")
        p.add_argument("--pan-from", type=float, default=None)
        p.add_argument("--pan-to", type=float, default=None)
        p.add_argument("--tilt-from", type=float, default=None)
        p.add_argument("--tilt-to", type=float, default=None)
        p.add_argument("--name", default=None, help="define-view: view name")
        p.add_argument("--tilt-to-stop", action="store_true",
                       help="define-view: tilt up to the upper stop at the wide zoom first and record the view there")
        p.add_argument("--set-default", action="store_true", help="define-view: make it the default restore target")
        p.set_defaults(handler=cmd_stage, stage=name)
    return parser


def main(argv: list[str] | None = None) -> int:
    from image_guided_ptz.stages.restore import HomeViewError

    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        print("interrupted; stop was sent", file=sys.stderr)
        return 130
    except HomeViewError as exc:
        print(exc, file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"image-guided-ptz: {describe_exception(exc)}", file=sys.stderr)
        if isinstance(exc, PermissionError) or getattr(exc, "errno", None) == errno.EROFS:
            from image_guided_ptz import config

            print(f"The data folder in use is {config.REPO_ROOT}; set {config.HOME_ENV} to a folder that can be "
                  "written.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
