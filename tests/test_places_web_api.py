"""Web page and Python API on the simulator (HTTP in a thread, camera jobs in the test thread)."""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from datetime import datetime

import pytest

from image_guided_ptz.api import Busy, PlaceController
from image_guided_ptz.stages.places import CREATE_ZOOM_OVER_LN, CREATE_ZOOM_UNDER_LN, Patrol
from image_guided_ptz.web import WebApp, start_server

from test_goto_benchmark import sim_map  # noqa: F401
from test_places_sim import _rig, make_place_dir


def _req(base, path, body=None, *, ctype="application/json", origin=None, host=None):
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(base + path, data=data, method="GET" if body is None else "POST")
    if body is not None:
        r.add_header("Content-Type", ctype)
    if origin:
        r.add_header("Origin", origin)
    if host:
        r.add_header("Host", host)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            raw = resp.read()
            return resp.status, (json.loads(raw) if resp.headers.get_content_type() == "application/json" else raw)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_web_page_create_goto_patrol_stop(sim_map, tmp_path, monkeypatch):  # noqa: F811
    # The patrol checks a place's window against the local wall clock. Pin it to
    # noon, inside the 06:00-18:00 window set below, so the result does not depend
    # on the time of day the suite runs.
    monkeypatch.setattr(Patrol, "local", lambda self: datetime.now().astimezone().replace(hour=12, minute=0))
    data = make_place_dir(sim_map, tmp_path)
    ctl = PlaceController(data, rig=_rig())
    app = WebApp(ctl)
    server = start_server(app, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        code, page = _req(base, "/")
        assert code == 200 and b"Orte und Rundgang" in page
        for el in (b'id="zfit"', b'id="zin"', b'id="zout"', b'id="mini"', b"position:sticky"):
            assert el in page, el  # fit/zoom controls, mini map, sticky status line
        code, ov = _req(base, "/api/overview")
        assert code == 200 and ov["width"] > 100 and ov["home"] is not None
        assert _req(base, "/api/overview.jpg")[0] == 200
        # rectangle around the home direction, a camera frame at ~2x
        x, y = ov["home"]
        w = ov["hfov"] / 2 * ov["px_per_deg"]
        h = ov["vfov"] / 2 * ov["px_per_deg"]
        rect = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
        # protections: no JSON / foreign origin / bad slug
        assert _req(base, "/api/places", {"name": "a", "rect": rect}, ctype="text/plain")[0] == 415
        assert _req(base, "/api/places", {"name": "a", "rect": rect}, origin="http://evil.example")[0] == 403
        assert _req(base, "/api/places/..%2f/goto", {})[0] == 404
        # DNS rebinding: a foreign name for 127.0.0.1, with a matching Origin
        port = server.server_address[1]
        evil = f"evil.example:{port}"
        assert _req(base, "/api/places", host=evil)[0] == 403
        assert _req(base, "/api/home", {}, host=evil, origin=f"http://{evil}")[0] == 403
        assert _req(base, "/api/places", host=f"localhost:{port}")[0] == 200
        # a negative or non-numeric Content-Length must not read until EOF
        import http.client

        for bad in ("-1", "abc"):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.putrequest("POST", "/api/home")
            c.putheader("Content-Type", "application/json")
            c.putheader("Content-Length", bad)
            c.endheaders()
            assert c.getresponse().status == 400
            c.close()
        code, job = _req(base, "/api/places", {"name": "Tor", "rect": rect, "interval_min": 2, "dwell_s": 1})
        assert code == 202, job
        assert _req(base, "/api/home", {})[0] == 409  # one camera owner
        app.run_job(app.jobs.get_nowait())
        st = _req(base, "/api/status")[1]
        assert st["job"]["state"] == "done", st["job"]
        places = _req(base, "/api/places")[1]
        assert [p["slug"] for p in places] == ["tor"] and len(places[0]["rect"]) == 4
        # the drawn rect asks for about 2x; the zoom loop stops between 12 % wider and 3 %
        # tighter than asked (CREATE_ZOOM_UNDER/OVER_LN); the place keeps the zoom its final
        # check measured, which is the reached zoom within 1 % here (docs/decisions.md)
        asked = places[0]["requested"]["zoom"]
        assert 1.6 < asked < 2.1
        reached = st["job"]["result"]["zoom"]["reached"]
        assert -CREATE_ZOOM_UNDER_LN <= math.log(reached / asked) <= CREATE_ZOOM_OVER_LN, (reached, asked)
        assert abs(math.log(places[0]["zoom"] / reached)) <= 0.01, (places[0]["zoom"], reached)
        assert _req(base, "/api/places/tor/reference.jpg")[0] == 200
        code, job = _req(base, "/api/places/tor/goto", {})
        assert code == 202
        app.run_job(app.jobs.get_nowait())
        st = _req(base, "/api/status")[1]
        assert st["last_visit"]["hit"], st
        assert _req(base, "/api/visits/latest.jpg")[0] == 200
        # schedule change without the camera
        code, p = _req(base, "/api/places/tor/update", {"interval_min": 5, "window": "06:00-18:00", "dwell_s": 2})
        assert code == 200 and p["interval_s"] == 300 and p["window"] == ["06:00", "18:00"]
        # patrol, stopped from the page after the first visit
        code, job = _req(base, "/api/patrol/start", {"max_minutes": 30})
        assert code == 202
        ctl.add_listener(lambda ev: _req(base, "/api/stop", {"immediate": False}))
        app.run_job(app.jobs.get_nowait())
        assert ctl.last_patrol["reason"] == "stopped", ctl.last_patrol
        assert len(ctl.last_patrol["visits"]) == 1
        # a setup with "zoom table incomplete" (nothing measured at zoom): the page warns,
        # the zoomed place is blocked and a goto does not move the camera
        assert b'id="zoomwarn"' in _req(base, "/")[1]
        assert _req(base, "/api/status")[1]["zoom_table"]["complete"] is True
        ctl.runner.model.notes["zoom_table"] = {"complete": False, "valid_up_to": 1.0, "missing": [1.8, 3.8],
                                                "reason": "alle 3 angefahrenen Messpunkte hatten eine unruhige Bildmitte"}
        st = _req(base, "/api/status")[1]
        assert st["zoom_table"] == {"complete": False, "valid_up_to": 1.0, "missing": [1.8, 3.8],
                                    "reason": "alle 3 angefahrenen Messpunkte hatten eine unruhige Bildmitte"}
        blocked = _req(base, "/api/places")[1][0]["zoom_blocked"]
        assert blocked and "keine Zoomstufe gemessen" in blocked and "--redo-zoom" in blocked, blocked
        pose = ctl.rig.sim_camera.true_pose()
        assert _req(base, "/api/places/tor/goto", {})[0] == 202
        app.run_job(app.jobs.get_nowait())
        v = _req(base, "/api/status")[1]["last_visit"]
        assert v["blocked"] and not v["hit"] and v["error"] == blocked, v
        assert ctl.rig.sim_camera.true_pose() == pose
    finally:
        server.shutdown()


def test_api_listener_busy_pose_and_thread_stop(sim_map, tmp_path):  # noqa: F811
    data = make_place_dir(sim_map, tmp_path)
    ctl = PlaceController(data, rig=_rig())
    m = ctl.runner.m
    kf = m.keyframes[1]
    ctl.add_place_at_pose("Mast", kf.pan, kf.tilt, 1.8, interval_min=1, dwell_s=1)
    events = []
    ctl.add_listener(events.append)
    ctl.add_listener(lambda ev: 1 / 0)  # a broken listener must not matter
    res = ctl.go_to("Mast")
    assert res["hit"] and events and events[-1]["frame_image"] is not None
    assert ctl.current_pose()["last_known"]["source"] == "visit mast"
    assert ctl.list_places()[0]["name"] == "Mast"
    # patrol in a background thread (as an embedding application would), stopped immediately from here
    started = threading.Event()
    ctl.add_listener(lambda ev: started.set())
    t = ctl.start_patrol(max_seconds=900)
    with pytest.raises(Busy):
        ctl.go_to("Mast")
    assert started.wait(300)
    ctl.stop_patrol(immediate=True, timeout=300)
    assert not t.is_alive()
    assert ctl.last_patrol["reason"] in ("interrupted", "stopped"), ctl.last_patrol
    assert ctl.last_patrol["position"] == "home"
    ctl.close()
