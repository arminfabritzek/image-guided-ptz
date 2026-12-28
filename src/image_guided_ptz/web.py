"""Small local web page for places and the patrol (stdlib only, no cloud).

``image-guided-ptz places serve --data-dir D`` -> http://127.0.0.1:8765

The HTTP server runs in a background thread and only queues jobs; every camera
action runs in the main thread, so Ctrl-C and the session signal handlers work
as on the command line. First Ctrl-C: the running action stops and the camera
drives home; Ctrl-C while idle ends the server.

Every request must name this server in ``Host`` (127.0.0.1 / localhost / [::1]
or the bound address, with the port): a foreign domain that resolves to
127.0.0.1 (DNS rebinding) gets 403. POSTs must be JSON
(``Content-Type: application/json``) and an ``Origin``, if sent, must be one of
the same allowed hosts: a page on another site cannot trigger a camera move.
"""

from __future__ import annotations

import itertools
import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2

from image_guided_ptz.api import Busy, PlaceController
from image_guided_ptz.focus import valid_rect
from image_guided_ptz.places import place_rect_on_overview, valid_slug
from image_guided_ptz.safety import describe_exception, sanitize

logger = logging.getLogger(__name__)

MAX_BODY = 64 * 1024


class Job:
    _ids = itertools.count(1)

    def __init__(self, kind: str, fn: Callable[[], Any], label: str) -> None:
        self.id = next(self._ids)
        self.kind = kind
        self.fn = fn
        self.label = label
        self.state = "queued"
        self.result: Any = None
        self.error: str | None = None
        self.started: float | None = None
        self.finished: float | None = None

    def to_dict(self) -> dict[str, Any]:
        res = self.result
        if isinstance(res, dict):
            res = {k: v for k, v in res.items() if k not in ("frame_image", "_frame_image", "history")}
        return {"id": self.id, "kind": self.kind, "label": self.label, "state": self.state, "error": self.error,
                "result": res, "started": self.started, "finished": self.finished}


class WebApp:
    def __init__(self, ctl: PlaceController) -> None:
        self.ctl = ctl
        self.jobs: queue.Queue[Job] = queue.Queue()
        self.current: Job | None = None
        self.history: list[Job] = []
        self.lock = threading.Lock()
        img, _, self.geom = ctl.overview()  # render once at start (a few seconds)
        self.overview_path = img

    # ---------------------------------------------------------- jobs
    def submit(self, kind: str, label: str, fn: Callable[[], Any]) -> Job:
        with self.lock:
            if self.current is not None or not self.jobs.empty() or self.ctl.busy:
                raise Busy("The camera is busy: " + (self.current.label if self.current else "…"))
            job = Job(kind, fn, label)
            self.jobs.put(job)
            self.history.append(job)
            self.history = self.history[-30:]
            self.current = job
        return job

    def run_job(self, job: Job) -> None:
        job.state, job.started = "running", time.time()
        try:
            job.result = job.fn()
            job.state = "done"
        except KeyboardInterrupt:
            # Ctrl-C or "stop now": the camera is stopped; drive home (a second Ctrl-C stops that too)
            job.state, job.error = "interrupted", "stopped"
            if job.kind != "patrol":  # the patrol drives home itself
                try:
                    self.ctl.go_home()
                except KeyboardInterrupt:
                    job.error = "stopped (drive home cancelled, the camera stands still)"
                except Exception as exc:  # noqa: BLE001
                    job.error = f"stopped; the drive home failed: {describe_exception(exc)}"
        except Exception as exc:  # noqa: BLE001
            job.state, job.error = "failed", describe_exception(exc)
            logger.warning("job %s failed: %s", job.label, job.error)
        finally:
            job.finished = time.time()
            with self.lock:
                self.current = None

    def work_forever(self, should_stop: Callable[[], bool] = lambda: False) -> None:
        """Main-thread loop: run queued camera jobs."""
        while not should_stop():
            try:
                job = self.jobs.get(timeout=0.3)
            except queue.Empty:
                continue
            self.run_job(job)

    # ------------------------------------------------------- payloads
    def places_payload(self) -> list[dict[str, Any]]:
        m = self.ctl.runner.m
        out = []
        for d in self.ctl.list_places():
            p = self.ctl.store.get(d["slug"])
            d["rect"] = place_rect_on_overview(p, self.geom, m)
            out.append(d)
        return out

    def status_payload(self) -> dict[str, Any]:
        return {
            "busy": self.ctl.busy or self.current is not None,
            "status": self.ctl.status,
            "job": self.current.to_dict() if self.current else (self.history[-1].to_dict() if self.history else None),
            "last_visit": self.ctl.last_visit,
            "last_patrol": {k: v for k, v in (self.ctl.last_patrol or {}).items() if k in ("reason", "visits", "id")},
            "pose": self.ctl.runner.last_pose,
            "focus_at": self.ctl.runner.focus_at,
            "zoom_table": self.ctl.zoom_table(),
        }

    def overview_payload(self) -> dict[str, Any]:
        m = self.ctl.runner.m
        try:
            hv = self.ctl.runner.home_view()
            home = list(self.geom.pixel(*hv.wide_pose))
        except Exception:  # noqa: BLE001 - no home view: no initial scroll
            home = None
        return {**self.geom.to_dict(), "image_w": m.width, "image_h": m.height, "focal_wide_px": m.focal_wide_px,
                "zoom_max": self.ctl.runner.zoom_max, "hfov": m.hfov(), "vfov": m.vfov(), "home": home}


def _schedule_args(body: dict[str, Any]) -> dict[str, Any]:
    iv = body.get("interval_min")
    out: dict[str, Any] = {"interval_min": None if iv in (None, "", "0", 0) else float(iv),
                           "window": (body.get("window") or None), "dwell_s": float(body.get("dwell_s") or 10.0)}
    return out


def make_handler(app: WebApp) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ptz-places/1"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet
            logger.debug("web: " + fmt, *args)

        # ---------------------------------------------------- helpers
        def _allowed_hosts(self) -> set[str]:
            bound, port = self.server.server_address[:2]
            names = {"127.0.0.1", "localhost", "[::1]"}
            if bound not in ("", "0.0.0.0", "::"):
                names.add(f"[{bound}]" if ":" in bound else bound)
            return {f"{n}:{port}" for n in names}

        def _host_ok(self) -> bool:
            if (self.headers.get("Host") or "").lower() in self._allowed_hosts():
                return True
            self._json(403, {"error": "unknown host"})
            return False

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: Any) -> None:
            self._send(code, json.dumps(sanitize(data), default=str).encode(), "application/json; charset=utf-8")

        def _file(self, path: Path, ctype: str = "image/jpeg") -> None:
            if not path.exists():
                self._json(404, {"error": "not found"})
                return
            self._send(200, path.read_bytes(), ctype)

        def _body(self) -> dict[str, Any] | None:
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": "JSON expected"})
                return None
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc.lower() not in self._allowed_hosts():
                self._json(403, {"error": "unknown origin"})
                return None
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0:
                self._json(400, {"error": "invalid Content-Length"})
                return None
            if n > MAX_BODY:
                self._json(413, {"error": "too large"})
                return None
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                self._json(400, {"error": "not valid JSON"})
                return None
            return data if isinstance(data, dict) else {}

        # ------------------------------------------------------- GET
        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                return
            path = urlparse(self.path).path
            ctl = app.ctl
            try:
                if path in ("/", "/index.html"):
                    self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                elif path == "/api/overview.jpg":
                    self._file(app.overview_path)
                elif path == "/api/overview":
                    self._json(200, app.overview_payload())
                elif path == "/api/places":
                    self._json(200, app.places_payload())
                elif path == "/api/status":
                    self._json(200, app.status_payload())
                elif path == "/api/live.jpg":
                    peaks = parse_qs(urlparse(self.path).query).get("peaking") == ["1"]
                    ok, data = cv2.imencode(".jpg", ctl.live_picture(focus_peaking=peaks))
                    self._send(200, data.tobytes(), "image/jpeg")
                elif path == "/api/visits/latest.jpg":
                    lv = ctl.last_visit or {}
                    rel = lv.get("frame")
                    if rel:
                        self._file(ctl.data_dir / rel)
                    else:
                        self._json(404, {"error": "no visit yet"})
                elif path.startswith("/api/places/") and path.endswith((".jpg",)):
                    parts = path.split("/")  # /api/places/<slug>/reference.jpg|wide.jpg
                    if len(parts) != 5 or not valid_slug(parts[3]) or parts[4] not in ("reference.jpg", "wide.jpg"):
                        self._json(404, {"error": "not found"})
                        return
                    self._file(ctl.store.image_path(parts[3], wide=parts[4] == "wide.jpg"))
                else:
                    self._json(404, {"error": "not found"})
            except Busy as exc:
                self._json(409, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._json(500, {"error": describe_exception(exc)})

        # ------------------------------------------------------ POST
        def do_POST(self) -> None:  # noqa: N802
            if not self._host_ok():
                return
            path = urlparse(self.path).path
            body = self._body()
            if body is None:
                return
            ctl = app.ctl
            try:
                if path == "/api/places":
                    name = str(body.get("name") or "").strip()
                    rect = [float(x) for x in body.get("rect") or []]
                    if not name or len(rect) != 4:
                        self._json(400, {"error": "name and rectangle needed"})
                        return
                    sched = _schedule_args(body)
                    zoom = float(body["zoom"]) if body.get("zoom") else None
                    job = app.submit("create", f"create place “{name}”",
                                     lambda: ctl.add_place_from_overview(name, tuple(rect), zoom=zoom, **sched))
                    self._json(202, job.to_dict())
                elif path == "/api/places/here":
                    name = str(body.get("name") or "").strip()
                    if not name:
                        self._json(400, {"error": "name needed"})
                        return
                    sched = _schedule_args(body)
                    job = app.submit("create", f"save the current view as “{name}”",
                                     lambda: ctl.add_place_here(name, **sched))
                    self._json(202, job.to_dict())
                elif path.startswith("/api/places/") and path.count("/") == 4:
                    _, _, _, slug, action = path.split("/")
                    if not valid_slug(slug):
                        self._json(404, {"error": "unknown place"})
                        return
                    p = ctl.store.get(slug)
                    if action == "goto":
                        job = app.submit("goto", f"drive to “{p.name}”", lambda: ctl.go_to(slug))
                        self._json(202, job.to_dict())
                    elif action == "focus":
                        rect = [float(x) for x in body.get("rect") or []]
                        if len(rect) != 4:
                            self._json(400, {"error": "rectangle needed"})
                            return
                        area = valid_rect(rect)
                        job = app.submit("focus", f"find the focus of “{p.name}”", lambda: ctl.find_focus(slug, area))
                        self._json(202, job.to_dict())
                    elif action == "nudge-focus":
                        step = 1 if float(body.get("direction") or 0) > 0 else -1
                        job = app.submit("focus", f"adjust the focus of “{p.name}”", lambda: ctl.nudge_focus(slug, step))
                        self._json(202, job.to_dict())
                    elif action == "clear-focus":
                        ctl.clear_focus(slug)
                        self._json(200, {"ok": True})
                    elif action == "update":
                        sched = _schedule_args(body)
                        self._json(200, ctl.update_place(slug, interval_min=sched["interval_min"],
                                                         window=sched["window"], dwell_s=sched["dwell_s"]))
                    elif action == "delete":
                        if app.current is not None:
                            raise Busy("The camera is busy")
                        self._json(200, ctl.remove_place(slug))
                    else:
                        self._json(404, {"error": "unknown action"})
                elif path == "/api/home":
                    job = app.submit("home", "drive home", ctl.go_home)
                    self._json(202, job.to_dict())
                elif path == "/api/patrol/start":
                    minutes = body.get("max_minutes")
                    cfg: dict[str, Any] = {}
                    if minutes not in (None, "", 0, "0"):
                        cfg["max_seconds"] = float(minutes) * 60.0
                    job = app.submit("patrol", "patrol", lambda: ctl.run_patrol(**cfg))
                    self._json(202, job.to_dict())
                elif path == "/api/stop":
                    ctl.stop_patrol(immediate=bool(body.get("immediate")), wait=False)
                    self._json(200, {"ok": True})
                else:
                    self._json(404, {"error": "not found"})
            except Busy as exc:
                self._json(409, {"error": str(exc)})
            except KeyError as exc:
                self._json(404, {"error": str(exc)})
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._json(500, {"error": describe_exception(exc)})

    return Handler


def start_server(app: WebApp, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(app))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="ptz-web", daemon=True).start()
    return server


def serve(ctl: PlaceController, host: str = "127.0.0.1", port: int = 8765) -> int:
    app = WebApp(ctl)
    server = start_server(app, host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"Places and patrol: {url}  (Ctrl-C ends)", flush=True)
    try:
        app.work_forever()
    except KeyboardInterrupt:
        print("ended", flush=True)
    finally:
        server.shutdown()
        ctl.close()
    return 0


# --------------------------------------------------------------------- page
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Places and patrol</title>
<style>
:root{--bg:#f6f5f1;--fg:#1d2321;--mut:#69716d;--line:#d9d6cc;--acc:#2f6f4f;--warn:#a5492a;--card:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#161a18;--fg:#e8ebe8;--mut:#9aa39e;--line:#2d3431;--acc:#6fbf8f;--warn:#e08a6a;--card:#1e2421}}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--fg)}
header{position:sticky;top:0;z-index:10;display:flex;gap:1rem;align-items:baseline;flex-wrap:wrap;padding:.7rem 1.2rem;
 border-bottom:1px solid var(--line);background:var(--bg)}
header h1{font-size:1.1rem;margin:0}header .st{font-size:.95rem;font-weight:600}header .st.idle{color:var(--mut);font-weight:400}
header .st.err{color:var(--warn)}
main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:1rem;padding:1rem 1.2rem}
@media (max-width:1000px){main{grid-template-columns:minmax(0,1fr)}}
main>section,main>aside{min-width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.8rem}
.tools{display:flex;gap:.4rem;align-items:center;margin-bottom:.5rem;flex-wrap:wrap}.tools .small{margin-left:.3rem}
#wrap{position:relative;overflow:auto;max-height:75vh;width:100%;border-radius:6px;background:#000}
#inner{position:relative;width:max-content}
#ov{display:block;max-width:none;user-select:none;-webkit-user-drag:none}
#svg{position:absolute;left:0;top:0;width:100%;height:100%;cursor:crosshair;touch-action:none}
.place rect{fill:none;stroke:#ffd34d;stroke-width:2}.place text{fill:#ffd34d;font:600 13px system-ui;paint-order:stroke;stroke:#000;stroke-width:3}
#draw{fill:rgba(111,191,143,.18);stroke:#6fbf8f;stroke-width:2;stroke-dasharray:6 4;cursor:move}
.handle{fill:#6fbf8f;stroke:#000;stroke-width:1}.h-nw,.h-se{cursor:nwse-resize}.h-ne,.h-sw{cursor:nesw-resize}
#mini{position:absolute;right:.6rem;bottom:.6rem;width:220px;border:1px solid #fff8;border-radius:4px;background:#000;display:none;cursor:pointer;z-index:2}
#mini img{display:block;width:100%;opacity:.85}#mini div{position:absolute;border:2px solid #ffd34d;box-shadow:0 0 0 9999px #0006 inset}
#ovbox{position:relative}
.hint{color:var(--mut);font-size:.85rem;margin:.4rem 0 0}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;padding:.35rem .7rem;cursor:pointer}
button.pri{background:var(--acc);border-color:var(--acc);color:#fff}button.warn{border-color:var(--warn);color:var(--warn)}
button.sq{min-width:2.2rem;padding:.3rem .5rem}
button:disabled{opacity:.45;cursor:default}
.row{display:flex;gap:.5rem;flex-wrap:wrap;align-items:center;margin:.4rem 0}
label{font-size:.85rem;color:var(--mut)}input{font:inherit;padding:.3rem .4rem;border:1px solid var(--line);border-radius:5px;background:var(--bg);color:var(--fg);width:7.5rem}
input.name{width:12rem}
ul{list-style:none;padding:0;margin:0}li.pl{display:grid;grid-template-columns:96px 1fr;gap:.6rem;padding:.6rem 0;border-top:1px solid var(--line)}
li.pl img{width:96px;border-radius:4px;display:block}li.pl b{display:block}.small{font-size:.82rem;color:var(--mut)}
#frame{width:100%;border-radius:6px;display:none;margin-top:.5rem}
#fbox{position:relative;touch-action:none;cursor:crosshair;border-radius:6px;overflow:hidden;background:#000;max-width:800px}
#fbox img{display:block;width:100%;user-select:none;-webkit-user-drag:none}
#frect{position:absolute;display:none;border:2px solid #6fbf8f;box-shadow:0 0 0 1px #000;pointer-events:none}
#fcard button{min-height:2.4rem}#fcard input[type=checkbox]{width:auto}
.ok{color:var(--acc)}.bad{color:var(--warn)}h2{font-size:1rem;margin:.2rem 0 .5rem}
</style></head><body>
<header><h1>Places and patrol</h1><span class="st idle" id="state" role="status" aria-live="polite">…</span></header>
<div id="zoomwarn" class="bad" role="alert" style="display:none;margin:.4rem 1rem;padding:.5rem .7rem;border:1px solid var(--warn);border-radius:6px"></div>
<main>
<section>
 <div class="card">
  <div class="tools"><button class="sq" id="zout" title="Zoom the overview out">−</button><button class="sq" id="zin" title="Zoom the overview in">+</button>
   <button id="zfit">Whole overview</button><span class="small" id="zlabel"></span></div>
  <div id="ovbox"><div id="wrap"><div id="inner"><img id="ov" src="/api/overview.jpg" alt="Overview of the map"><svg id="svg"></svg></div></div>
   <div id="mini" title="Jump here"><img id="miniimg" src="/api/overview.jpg" alt=""><div id="minibox"></div></div></div>
  <p class="hint">Draw a rectangle (it keeps the shape of the camera image): its centre is where the camera will look, its size sets the zoom.
   Then move it (drag inside) or resize it at the corners. The mouse wheel or −/+ zooms the overview for precise drawing.</p>
  <div id="newform" style="display:none">
   <div class="row"><label>Name <input class="name" id="nm" placeholder="e.g. Gate"></label><span id="zinfo" class="small"></span></div>
   <div class="row"><label>every <input id="iv" value="60" inputmode="decimal"> min</label>
    <label>Time window <input id="win" placeholder="07:30-16:00"></label>
    <label>Stay <input id="dw" value="10" inputmode="decimal"> s</label></div>
   <div class="row"><button class="pri" id="create">Create place (camera drives there)</button><button id="cancel">Discard</button></div>
  </div>
 </div>
 <div class="card" id="fcard" style="margin-top:1rem;display:none">
  <h2>Focus: <span id="fname"></span></h2>
  <div id="fbox"><img id="fimg" alt="Picture of the place"><div id="frect"></div></div>
  <p class="hint" id="fhint" role="status" aria-live="polite"></p>
  <div class="row"><button class="pri" id="ffind">Find focus</button><button id="fminus">F−</button><button id="fplus">F+</button>
   <label><input type="checkbox" id="fpeak"> Show sharp edges</label></div>
  <div class="row"><button id="fauto">Use autofocus</button><button id="fclose">Close</button></div>
 </div>
 <div class="card" style="margin-top:1rem">
  <h2>Last visit</h2><div id="last" class="small">none yet</div><img id="frame" alt="Image of the last visit">
 </div>
</section>
<aside>
 <div class="card">
  <h2>Patrol</h2>
  <div class="row"><label>Duration <input id="pmin" placeholder="unlimited"> min</label></div>
  <div class="row"><button class="pri" id="pstart">Start patrol</button><button id="pstop">Stop</button><button class="warn" id="pnow">Stop now</button></div>
  <div class="row"><button id="home">Home</button></div>
  <p class="hint">“Stop” finishes the current visit and then drives home. “Stop now” stops the camera at once and then drives home.</p>
 </div>
 <div class="card" style="margin-top:1rem">
  <h2>Places</h2>
  <div class="row"><input class="name" id="herename" placeholder="Name"><button id="here">Save current view</button></div>
  <ul id="places"></ul>
 </div>
</aside>
</main>
<script>
const $=s=>document.querySelector(s);
let OV=null,PLACES=[],rect=null,op=null,busy=false,view={s:1,fit:true};
const HANDLE=7;  // screen px
async function api(path,body){const r=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||r.status);return j}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
// ---- overview scale: fit to the window width by default, zoom for precise drawing
function natW(){return $('#ov').naturalWidth||OV.width}function natH(){return $('#ov').naturalHeight||OV.height}
function fitScale(){return $('#wrap').clientWidth/natW()}
function minScale(){return Math.min(1,fitScale())}function maxScale(){return Math.max(3,fitScale()*2)}
function setScale(s,cx,cy){const w=$('#wrap');s=Math.max(minScale(),Math.min(maxScale(),s));
 const r=w.getBoundingClientRect();if(cx==null){cx=r.left+w.clientWidth/2;cy=r.top+w.clientHeight/2}
 const px=(w.scrollLeft+cx-r.left)/view.s,py=(w.scrollTop+cy-r.top)/view.s;  // native point under the anchor
 view.s=s;view.fit=Math.abs(s-fitScale())<1e-3;const img=$('#ov');img.style.width=(natW()*s)+'px';img.style.height=(natH()*s)+'px';
 w.scrollLeft=px*s-(cx-r.left);w.scrollTop=py*s-(cy-r.top);
 $('#zlabel').textContent=view.fit?'whole overview':`${(s/fitScale()).toFixed(1)}× zoomed in`;render();mini()}
function fit(){setScale(fitScale());view.fit=true;$('#zlabel').textContent='whole overview';mini()}
function mini(){const m=$('#mini'),w=$('#wrap');if(view.fit||view.s<=fitScale()+1e-3){m.style.display='none';return}
 m.style.display='block';const k=m.clientWidth/(natW()*view.s),b=$('#minibox');
 b.style.left=(w.scrollLeft*k)+'px';b.style.top=(w.scrollTop*k)+'px';b.style.width=(w.clientWidth*k)+'px';b.style.height=(Math.min(w.clientHeight,natH()*view.s)*k)+'px'}
function svgPt(ev){const b=$('#svg').getBoundingClientRect();return [(ev.clientX-b.left)/view.s,(ev.clientY-b.top)/view.s]}
function tiltAt(y){return OV.tilt0-y/OV.px_per_deg}
function aspectH(w,yc){return w*Math.cos(tiltAt(yc)*Math.PI/180)*OV.image_h/OV.image_w}
function zoomFor(r){const w=(r[2]-r[0])/OV.px_per_deg*Math.cos(tiltAt((r[1]+r[3])/2)*Math.PI/180),h=(r[3]-r[1])/OV.px_per_deg,f=OV.focal_wide_px,
 zw=(OV.image_w/2)/(f*Math.tan(w*Math.PI/360)),zh=(OV.image_h/2)/(f*Math.tan(h*Math.PI/360));return Math.max(1,Math.min(OV.zoom_max,zw,zh))}
function clampRect(r){const w=r[2]-r[0],h=r[3]-r[1];let x0=Math.max(0,Math.min(natW()-w,r[0])),y0=Math.max(0,Math.min(natH()-h,r[1]));return [x0,y0,x0+w,y0+h]}
// ---- drawing: places, the new rectangle with corner handles
function render(){if(!OV)return;const s=view.s;let g='';
 for(const p of PLACES){const r=p.rect;if(!r)continue;g+=`<g class="place"><rect x="${r[0]*s}" y="${r[1]*s}" width="${(r[2]-r[0])*s}" height="${(r[3]-r[1])*s}"/><text x="${r[0]*s+4}" y="${r[1]*s+15}">${esc(p.name)}</text></g>`}
 if(rect){g+=`<rect id="draw" x="${rect[0]*s}" y="${rect[1]*s}" width="${(rect[2]-rect[0])*s}" height="${(rect[3]-rect[1])*s}"/>`;
  for(const [n,x,y] of [['nw',rect[0],rect[1]],['ne',rect[2],rect[1]],['sw',rect[0],rect[3]],['se',rect[2],rect[3]]])
   g+=`<rect class="handle h-${n}" data-h="${n}" x="${x*s-HANDLE}" y="${y*s-HANDLE}" width="${2*HANDLE}" height="${2*HANDLE}"/>`}
 $('#svg').innerHTML=g;if(rect)$('#zinfo').textContent=`≈ ${zoomFor(rect).toFixed(1)}× zoom`}
function hitTest(ev,p){const h=ev.target.dataset&&ev.target.dataset.h;if(h&&rect)return{kind:'resize',corner:h};
 if(rect&&p[0]>=rect[0]&&p[0]<=rect[2]&&p[1]>=rect[1]&&p[1]<=rect[3])return{kind:'move',dx:p[0]-rect[0],dy:p[1]-rect[1]};return{kind:'draw'}}
function onDown(ev){if(ev.button>0)return;const p=svgPt(ev);op=hitTest(ev,p);op.start=p;op.moved=false;
 if(op.kind==='resize'){const c=op.corner;op.fixed=[c.includes('w')?rect[2]:rect[0],c.includes('n')?rect[3]:rect[1]]}
 if(op.kind==='draw')op.fixed=p;try{$('#svg').setPointerCapture(ev.pointerId)}catch(e){}ev.preventDefault()}
function spanRect(fx,fy,p){const w=Math.max(4,Math.abs(p[0]-fx));const h=aspectH(w,(fy+p[1])/2);
 const x0=p[0]<fx?fx-w:fx,y0=p[1]<fy?fy-h:fy;return [x0,y0,x0+w,y0+h]}
function onMove(ev){if(!op)return;const p=svgPt(ev);if(Math.hypot(p[0]-op.start[0],p[1]-op.start[1])*view.s>3)op.moved=true;if(!op.moved)return;
 if(op.kind==='move'){const w=rect[2]-rect[0],h=rect[3]-rect[1];rect=clampRect([p[0]-op.dx,p[1]-op.dy,p[0]-op.dx+w,p[1]-op.dy+h])}
 else{rect=spanRect(op.fixed[0],op.fixed[1],p);if(op.kind==='draw')$('#newform').style.display='none'}
 render()}
function onUp(ev){if(!op)return;const kind=op.kind,moved=op.moved;op=null;
 if(kind==='draw'){if(!moved||!rect||(rect[2]-rect[0])*view.s<8){rect=null;$('#newform').style.display='none';render();return}
  $('#newform').style.display='block';$('#nm').focus()}
 render()}
// ---- places list and status
async function loadPlaces(){PLACES=await api('/api/places');render();
 $('#places').innerHTML=PLACES.map(p=>{const c=p.counts||{};const last=p.last_attempt?new Date(p.last_attempt*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'}):'–';
  return `<li class="pl"><img src="/api/places/${p.slug}/reference.jpg?${encodeURIComponent(p.created_utc)}" alt=""><div><b>${esc(p.name)}</b>
  <span class="small">Zoom ${p.zoom_note?p.zoom.toFixed(2):p.zoom.toFixed(1)}× · ${p.interval_s?('every '+Math.round(p.interval_s/60)+' min'):'on demand only'}${p.window?(' · '+p.window.join('–')):''} · last ${last} · hits ${c.hits||0}/${c.visits||0}</span>
  ${p.zoom_blocked?`<div class="small bad">Blocked: ${esc(p.zoom_blocked)}</div>`:''}
  ${p.zoom_note?`<div class="small bad">${esc(p.zoom_note)}</div>`:''}
  ${p.focus?`<div class="small${p.focus_note?' bad':''}">${p.focus_note?'Focus control stopped: '+esc(p.focus_note):'Own focus'}</div>`:''}
  <div class="row"><button data-go="${p.slug}"${p.zoom_blocked?' data-blocked="1"':''}>Go</button><button data-focus="${p.slug}"${p.zoom_blocked?' data-blocked="1"':''}>Focus</button><button class="warn" data-del="${p.slug}" data-name="${esc(p.name)}">Delete</button></div></div></li>`}).join('')||'<li class="small">No places yet.</li>';
 setBusy(busy);focusView()}
// ---- focus of a place: a rectangle on its picture, then the live picture for the fine tuning
let FP=null,frect=null,fop=null,held=null;
function focusPlace(){return PLACES.find(p=>p.slug===FP)}
function focusView(){const p=focusPlace();$('#fcard').style.display=p?'block':'none';if(!p)return;
 $('#fname').textContent=p.name;const live=held===FP&&p.focus;
 $('#fhint').textContent=live?'The camera holds this focus and it is saved. Adjust it with F− and F+; every visit sets it.'
  :p.focus?'This place has its own focus. Press Go to adjust it, or draw a new rectangle.'
  :'Draw a small rectangle on what has to be sharp, for example the sign. The camera then drives there and tries its focus range (about a minute).';
 $('#fminus').disabled=$('#fplus').disabled=busy||!live;$('#ffind').disabled=busy||!frect;$('#fauto').disabled=busy||!p.focus;
 $('#fpeak').disabled=!live;const r=frect,b=$('#frect');b.style.display=r?'block':'none';
 if(r){b.style.left=r[0]*100+'%';b.style.top=r[1]*100+'%';b.style.width=(r[2]-r[0])*100+'%';b.style.height=(r[3]-r[1])*100+'%'}
 if(!live)focusImage(`/api/places/${p.slug}/reference.jpg?${encodeURIComponent(p.created_utc)}`)}
function focusImage(src){const i=$('#fimg');if(i.dataset.src!==src){i.dataset.src=src;i.src=src}}
function focusLive(){if(FP&&held===FP&&!busy)focusImage('/api/live.jpg?peaking='+($('#fpeak').checked?1:0)+'&t='+Date.now())}
function focusOpen(slug){FP=slug;const p=focusPlace();frect=p&&p.focus?p.focus.rect.slice():null;focusView();$('#fcard').scrollIntoView({block:'nearest'})}
function focusPt(ev){const b=$('#fbox').getBoundingClientRect();return [(ev.clientX-b.left)/b.width,(ev.clientY-b.top)/b.height].map(v=>Math.max(0,Math.min(1,v)))}
function focusDraw(ev){if(!fop)return;const p=focusPt(ev);frect=[Math.min(p[0],fop[0]),Math.min(p[1],fop[1]),Math.max(p[0],fop[0]),Math.max(p[1],fop[1])];focusView()}
function setBusy(b){busy=b;focusView();document.querySelectorAll('button[data-go],button[data-focus],#create,#here,#pstart,#home').forEach(x=>x.disabled=b||x.dataset.blocked==='1')}
let lastJob=null;
async function status(){try{const s=await api('/api/status');const st=s.status||{};const j=s.job;
 let t=s.busy?(j&&j.state==='running'?j.label:(st.state||'busy')):'ready';
 if(st.state==='waiting_at_home')t='Patrol: waiting at home'+(st.next_due_s!=null?` (next place in ${Math.round(st.next_due_s)} s)`:'');
 if(st.state==='visiting')t='Patrol: driving to '+st.place;if(st.state==='dwelling')t='Patrol: at '+st.place;
 if(!s.busy&&j&&j.state!=='done')t+=` · last action: ${j.state}${j.error?(' – '+j.error):''}`;
 const el=$('#state');el.textContent=t;el.className='st'+(s.busy?'':(j&&j.state==='failed'?' err':' idle'));held=s.focus_at;setBusy(s.busy);focusLive();
 const zt=s.zoom_table||{},zw=$('#zoomwarn');if(zw){if(zt.complete===false){zw.style.display='block';
  zw.textContent='Zoom table incomplete'+(zt.valid_up_to>1.05?` (measured up to ${zt.valid_up_to.toFixed(1)}×)`:' (no zoom level measured)')
   +(zt.missing&&zt.missing.length?`, missing ${zt.missing.map(z=>z.toFixed(1)+'×').join(', ')}`:'')
   +(zt.reason?`. Reason: ${zt.reason}`:'')+'. Places with more zoom are blocked; wide places work normally. To repeat it: image-guided-ptz setup --data-dir … --redo-zoom'}
  else zw.style.display='none'}
 const v=s.last_visit;if(v){const ok=v.hit?'<span class="ok">hit</span>':'<span class="bad">missed</span>';const f=v.final||{};
  $('#last').innerHTML=`${esc(v.place)} · ${ok} · remaining error ${f.residual_fov!=null?(100*f.residual_fov).toFixed(1)+' % of the image width':'–'} · ${v.seconds!=null?v.seconds.toFixed(0)+' s':''}${v.error?(' · '+esc(v.error)):''}`;
  if(v.frame){const fr=$('#frame');const src='/api/visits/latest.jpg?'+encodeURIComponent(v.frame);if(fr.dataset.src!==src){fr.src=src;fr.dataset.src=src;fr.style.display='block'}}}
 const key=j?`${j.id}:${j.state}`:null;if(key!==lastJob){lastJob=key;if(j&&j.state!=='running')loadPlaces()}
 }catch(e){const el=$('#state');el.textContent='no connection';el.className='st err'}}
async function act(fn){try{await fn()}catch(e){const el=$('#state');el.textContent='Error: '+e.message;el.className='st err';return}status()}
function sched(){return{interval_min:$('#iv').value,window:$('#win').value,dwell_s:$('#dw').value}}
window.addEventListener('load',async()=>{OV=await api('/api/overview');fit();loadPlaces();status();setInterval(status,2000);
 const sv=$('#svg');sv.addEventListener('pointerdown',onDown);sv.addEventListener('pointermove',onMove);sv.addEventListener('pointerup',onUp);sv.addEventListener('pointercancel',onUp);
 $('#wrap').addEventListener('wheel',ev=>{ev.preventDefault();setScale(view.s*Math.exp(-ev.deltaY*0.0015),ev.clientX,ev.clientY)},{passive:false});
 $('#wrap').addEventListener('scroll',mini);
 $('#zin').onclick=()=>setScale(view.s*1.5);$('#zout').onclick=()=>setScale(view.s/1.5);$('#zfit').onclick=fit;
 $('#mini').addEventListener('click',ev=>{const m=$('#mini').getBoundingClientRect(),w=$('#wrap'),k=(natW()*view.s)/m.width;
  w.scrollLeft=(ev.clientX-m.left)*k-w.clientWidth/2;w.scrollTop=(ev.clientY-m.top)*k-w.clientHeight/2;mini()});
 window.addEventListener('resize',()=>{if(view.fit)fit();else setScale(view.s)});
 $('#cancel').onclick=()=>{rect=null;$('#newform').style.display='none';render()};
 $('#create').onclick=()=>act(async()=>{await api('/api/places',{name:$('#nm').value,rect,...sched()});rect=null;$('#nm').value='';$('#newform').style.display='none';render()});
 $('#here').onclick=()=>act(async()=>{await api('/api/places/here',{name:$('#herename').value,...sched()});$('#herename').value=''});
 $('#pstart').onclick=()=>act(()=>api('/api/patrol/start',{max_minutes:$('#pmin').value}));
 $('#pstop').onclick=()=>act(()=>api('/api/stop',{immediate:false}));$('#pnow').onclick=()=>act(()=>api('/api/stop',{immediate:true}));
 $('#home').onclick=()=>act(()=>api('/api/home',{}));
 const fb=$('#fbox');fb.addEventListener('pointerdown',ev=>{if(ev.button>0)return;fop=focusPt(ev);try{fb.setPointerCapture(ev.pointerId)}catch(e){}ev.preventDefault()});
 fb.addEventListener('pointermove',focusDraw);
 for(const n of ['pointerup','pointercancel'])fb.addEventListener(n,()=>{fop=null;if(frect&&(frect[2]-frect[0]<.02||frect[3]-frect[1]<.02))frect=null;focusView()});
 $('#ffind').onclick=()=>act(()=>api(`/api/places/${FP}/focus`,{rect:frect}));
 $('#fplus').onclick=()=>act(()=>api(`/api/places/${FP}/nudge-focus`,{direction:1}));$('#fminus').onclick=()=>act(()=>api(`/api/places/${FP}/nudge-focus`,{direction:-1}));
 $('#fauto').onclick=()=>act(async()=>{await api(`/api/places/${FP}/clear-focus`,{});frect=null;loadPlaces()});
 $('#fclose').onclick=()=>{FP=null;focusView()};$('#fpeak').onchange=focusLive;
 $('#places').addEventListener('click',ev=>{const b=ev.target;if(b.dataset.focus)focusOpen(b.dataset.focus);if(b.dataset.go)act(()=>api(`/api/places/${b.dataset.go}/goto`,{}));
  if(b.dataset.del&&confirm(`Delete place “${b.dataset.name}”?`))act(async()=>{await api(`/api/places/${b.dataset.del}/delete`,{});loadPlaces()})});
});
</script></body></html>
"""
