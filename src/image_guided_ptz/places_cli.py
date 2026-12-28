"""``image-guided-ptz places <command>``: named places and the patrol on the command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from image_guided_ptz.safety import sanitize


def add_places_parser(sub: Any, handler: Any) -> None:
    p = sub.add_parser("places", help="named places: create, visit, patrol, web page")
    p.add_argument("--data-dir", required=True, help="setup data directory (map, calibration, home.json)")
    ps = p.add_subparsers(dest="places_cmd", required=True)

    ps.add_parser("list", help="list the places")

    a = ps.add_parser("add", help="create a place (the camera drives there and records its reference image)")
    a.add_argument("--name", required=True)
    how = a.add_mutually_exclusive_group(required=True)
    how.add_argument("--here", action="store_true", help="the camera's current view, at its current zoom")
    how.add_argument("--overview-rect", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                     help="rectangle in pixels of places/overview.jpg")
    how.add_argument("--image", help="an image of the camera (e.g. views/home.jpg) with --rect")
    how.add_argument("--pose", type=float, nargs=2, metavar=("PAN", "TILT"), help="map pose of the centre")
    a.add_argument("--rect", type=float, nargs=4, metavar=("FX0", "FY0", "FX1", "FY1"),
                   help="with --image: rectangle as fractions of the image width/height")
    a.add_argument("--zoom", type=float, default=None,
                   help="zoom instead of the one from the rectangle (with --pose: default 1)")
    _schedule_args(a)
    a.add_argument("--overwrite", action="store_true")

    s = ps.add_parser("set", help="change the schedule of a place (no camera)")
    s.add_argument("--name", required=True)
    s.add_argument("--interval-min", default=None, help="minutes between visits; 'none' = only on demand")
    s.add_argument("--window", default=None, help="HH:MM-HH:MM local time; '-' = always")
    s.add_argument("--dwell-s", type=float, default=None)

    r = ps.add_parser("remove", help="delete a place (no camera)")
    r.add_argument("--name", required=True)

    v = ps.add_parser("visit", help="visit one place now")
    v.add_argument("--name", required=True)
    v.add_argument("--home-after", action="store_true", help="drive home after the visit")

    ps.add_parser("home", help="drive to the home view")

    t = ps.add_parser("patrol", help="visit the places by their schedule (Ctrl-C: stop and drive home)")
    t.add_argument("--max-seconds", type=float, default=None,
                   help="stop starting visits so that the end (home) fits; real camera: 480 per foreground chunk")
    t.add_argument("--max-visits", type=int, default=None)
    t.add_argument("--only", default=None, help="comma-separated place names")
    t.add_argument("--dwell-s", type=float, default=None, help="override the dwell time of every place")
    t.add_argument("--stop-when-idle", action="store_true", help="end at home when nothing is due")

    w = ps.add_parser("serve", help="local web page (http://127.0.0.1:8765)")
    w.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this computer")
    w.add_argument("--port", type=int, default=8765)

    ps.add_parser("overview", help="render places/overview.jpg (no camera)")

    m = ps.add_parser("summary", help="hit rate, residual and seconds per visit (no camera)")
    m.add_argument("--since", default=None, help="UTC ISO time, e.g. 2030-01-01T08:00")
    m.add_argument("--runs", default=None, help="comma-separated patrol run ids")
    m.add_argument("--out", default=None, help="write the JSON here as well")
    p.set_defaults(handler=handler)


def _schedule_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--interval-min", type=float, default=60.0, help="minutes between visits (0 = only on demand)")
    p.add_argument("--window", default=None, help="HH:MM-HH:MM local time")
    p.add_argument("--dwell-s", type=float, default=10.0)


def _print(data: Any) -> None:
    print(json.dumps(sanitize(data), indent=2, default=str)[:8000])


def _strip(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k not in ("frame_image", "_frame_image")}


def run_places(args: argparse.Namespace) -> int:
    from image_guided_ptz.api import PlaceController
    from image_guided_ptz.places import PlaceStore, load_or_render_overview
    from image_guided_ptz.stages.places import summarize_visits

    data = Path(args.data_dir).expanduser()
    cmd = args.places_cmd
    if cmd == "summary":
        res = summarize_visits(data, since_utc=args.since, run_ids=args.runs.split(",") if args.runs else None)
        if args.out:
            from image_guided_ptz.stages.common import write_json

            write_json(Path(args.out), res)
        _print(res)
        return 0
    if cmd == "overview":
        from image_guided_ptz.mapping import KeyframeMap

        img, _, g = load_or_render_overview(data, KeyframeMap.load(data / "map"))
        _print({"image": str(img), **g.to_dict()})
        return 0
    if cmd in ("list", "set", "remove"):
        store = PlaceStore(data)
        if cmd == "list":
            ctl = PlaceController(data, sim=args.sim)
            _print([{k: p[k] for k in ("name", "slug", "pan", "tilt", "zoom", "interval_s", "window", "dwell_s",
                                       "counts", "source")} for p in ctl.list_places()])
            return 0
        place = store.get(args.name)
        if cmd == "remove":
            _print(store.remove(place.slug).to_dict())
            return 0
        ctl = PlaceController(data, sim=args.sim)
        iv: Any = "keep"
        if args.interval_min is not None:
            iv = None if args.interval_min.lower() in ("none", "0") else float(args.interval_min)
        win: Any = "keep" if args.window is None else (None if args.window == "-" else args.window)
        _print(ctl.update_place(place.slug, interval_min=iv, window=win, dwell_s=args.dwell_s))
        return 0

    ctl = PlaceController(data, sim=args.sim, source=args.source)
    try:
        if cmd == "serve":
            from image_guided_ptz.web import serve

            if args.host not in ("127.0.0.1", "localhost", "::1"):
                print(f"warning: the page is reachable from the network ({args.host}); it has no password",
                      file=sys.stderr)
            return serve(ctl, args.host, args.port)
        if cmd == "add":
            sched = {"interval_min": args.interval_min or None, "window": args.window, "dwell_s": args.dwell_s}
            if args.here:
                rep = ctl.add_place_here(args.name, overwrite=args.overwrite, **sched)
            elif args.overview_rect:
                rep = ctl.add_place_from_overview(args.name, tuple(args.overview_rect), zoom=args.zoom,
                                                  overwrite=args.overwrite, **sched)
            elif args.image:
                if not args.rect:
                    raise SystemExit("--image needs --rect FX0 FY0 FX1 FY1")
                rep = ctl.add_place_from_image(args.name, args.image, tuple(args.rect), zoom=args.zoom,
                                               overwrite=args.overwrite, **sched)
            else:
                rep = ctl.add_place_at_pose(args.name, args.pose[0], args.pose[1], args.zoom or 1.0,
                                            overwrite=args.overwrite, **sched)
            zoom = {k: (rep.get("zoom") or {}).get(k) for k in ("target", "reached", "pulses")}
            zoom["place"] = (rep.get("place") or {}).get("zoom")  # the zoom the place actually got
            _print({"place": rep.get("place"), "warnings": rep.get("warnings"), "seconds": rep.get("seconds"),
                    "zoom": zoom})
            for w in rep.get("warnings") or []:
                print(f"warning: {w}", file=sys.stderr)
            return 0
        if cmd == "visit":
            try:
                res = ctl.go_to(args.name)
            except KeyboardInterrupt:
                print("interrupted: camera stopped; driving home (Ctrl-C again stops that too)", file=sys.stderr)
                ctl.go_home()
                return 130
            _print({k: _strip(res).get(k) for k in ("place", "hit", "in_frame", "aligned", "final", "zoom", "wide",
                                                     "zoom_align", "seconds", "pulses", "frame", "error")})
            if args.home_after:
                _print({"home": ctl.go_home()})
            return 0 if res.get("hit") else 2
        if cmd == "home":
            res = ctl.go_home()
            _print(res)
            return 0 if res["ok"] else 2
        if cmd == "patrol":
            only = None
            if args.only:
                store = PlaceStore(data)
                only = [store.get(n.strip()).slug for n in args.only.split(",")]

            def show(ev: dict[str, Any]) -> None:
                f = ev.get("final") or {}
                print(f"{ev.get('finished_utc', '')[11:19]} {ev.get('slug')}: "
                      f"{'hit' if ev.get('hit') else 'missed'} "
                      f"residual {f.get('residual_fov') if f.get('residual_fov') is None else round(100 * f['residual_fov'], 2)} % "
                      f"{ev.get('seconds', 0):.0f} s {ev.get('error') or ''}", flush=True)
            ctl.add_listener(show)
            run = ctl.run_patrol(max_seconds=args.max_seconds, max_visits=args.max_visits, only=only,
                                 dwell_override_s=args.dwell_s, stop_when_idle=args.stop_when_idle)
            _print({k: run.get(k) for k in ("id", "reason", "position", "seconds", "visits", "homes")})
            reason = str(run.get("reason", ""))
            if reason.startswith("interrupted"):
                return 130
            # not at home: too dark for the way, a safety stop, or a way home that no picture confirmed
            return 2 if run.get("position") != "home" or "failed visits in a row" in reason else 0
        raise SystemExit(f"unknown places command {cmd}")
    finally:
        if cmd != "serve":
            ctl.close()
