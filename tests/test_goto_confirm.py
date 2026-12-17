"""A single localization never sets off a long move; long moves go in parts."""

from __future__ import annotations

import pytest

import image_guided_ptz.stages.goto as goto_mod
from image_guided_ptz.mapping import KeyframeMap, LocalizationResult
from image_guided_ptz.session import Session

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture (seed 5 world)
from test_places_sim import _rig


def _session(rig, tmp_path):
    return Session(rig.driver, rig.frames, name="goto", clock=rig.clock, out_dir=tmp_path / "s",
                   install_signals=False, return_home=False)


def _journal(tmp_path):
    return "\n".join(p.read_text() for p in (tmp_path / "s").rglob("journal.jsonl"))


def test_one_wrong_localization_after_a_long_move_does_not_send_the_camera_on(sim_map, tmp_path, monkeypatch):  # noqa: F811
    """Real camera: after a long pan one frame localized far off, the goto drove a second
    long pan on it and ran into the end stop. Here the first localization after the long
    move claims the camera is 100 deg short of the target; a second leg on it would run
    into the pan end stop at +120. The next frames of the same still view disagree with it."""
    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    rig = _rig(start_pan=-20.0, start_tilt=-8.0)  # pan end stops at -120 / +120
    target = (20.0, -8.0)
    real = goto_mod.localize
    calls = {"n": 0}

    def lying_once(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:  # the first localization after the coarse move
            return LocalizationResult(True, pan=target[0] - 100.0, tilt=-8.0, zoom=1.0, inliers=43, max_inliers=43)
        return real(*a, **k)

    monkeypatch.setattr(goto_mod, "localize", lying_once)
    with _session(rig, tmp_path) as s:
        g = goto_mod.goto_pose(s, m, model, target, current=(-20.0, -8.0))
    p, t, _ = rig.sim_camera.true_pose()
    assert "end_stop_suspected" not in _journal(tmp_path), g.get("legs")
    assert not any(leg.get("stalled") for leg in g.get("legs") or []), g.get("legs")
    assert abs(p - target[0]) < 3.0 and abs(t - target[1]) < 3.0, (p, t, [(lg["move_deg"], lg["localization"].get("pan"), lg["localization"].get("tilt"), [(f["success"], f["pan"], f["tilt"]) for f in lg["frames"]]) for lg in g["legs"]], g.get("visual"))
    assert g["ok"], {k: g.get(k) for k in ("legs", "visual", "final_error_fov")}


def test_a_long_move_goes_in_parts_with_a_confirmed_localization_between(sim_map, tmp_path, monkeypatch):  # noqa: F811
    """With legs capped at half an image width a 40 deg move takes several legs, each
    ended by a localization two frames agree on."""
    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    monkeypatch.setattr(goto_mod, "LEG_MAX_FOV", 0.5)
    rig = _rig(start_pan=-20.0, start_tilt=-8.0)
    with _session(rig, tmp_path) as s:
        g = goto_mod.goto_pose(s, m, model, (20.0, -8.0), current=(-20.0, -8.0))
    legs = g["legs"]
    cap = 0.5 * m.hfov() + 1e-6
    assert len(legs) >= 2 and all(abs(leg["move_deg"][0]) <= cap for leg in legs), [lg["move_deg"] for lg in legs]
    assert all(leg["localization"]["success"] for leg in legs)
    assert all(sum(1 for f in leg["frames"] if f["success"]) >= 2 for leg in legs)
    p, t, _ = rig.sim_camera.true_pose()
    assert abs(p - 20.0) < 3.0 and abs(t + 8.0) < 3.0 and g["ok"], (p, t)


def test_no_move_when_no_two_frames_agree(sim_map, tmp_path, monkeypatch):  # noqa: F811
    """Without a known start pose the goto localizes first; frames that do not agree
    end it with an error before any pulse."""
    map_dir, model = sim_map
    m = KeyframeMap.load(map_dir)
    poses = iter([(-20.0, -8.0), (5.0, -8.0), (25.0, -20.0)])

    def disagreeing(*a, **k):
        p = next(poses)
        return LocalizationResult(True, pan=p[0], tilt=p[1], zoom=1.0, inliers=60, max_inliers=60)

    monkeypatch.setattr(goto_mod, "localize", disagreeing)
    rig = _rig(start_pan=0.0, start_tilt=-8.0)
    with _session(rig, tmp_path) as s:
        g = goto_mod.goto_pose(s, m, model, (30.0, -8.0))
        assert not s.pulses
    assert g["ok"] is False and "start pose unknown" in g["error"]


@pytest.mark.parametrize("d", [(100.0, 0.0), (0.0, -70.0), (200.0, -90.0)])
def test_leg_step_keeps_the_direction(sim_map, d):  # noqa: F811
    map_dir, _ = sim_map
    m = KeyframeMap.load(map_dir)
    dp, dt, cut = goto_mod._leg_step(m, *d)
    assert cut and abs(dp) <= 1.5 * m.hfov() + 1e-6 and abs(dt) <= 1.5 * m.vfov() + 1e-6
    if d[0] and d[1]:
        assert dp / dt == pytest.approx(d[0] / d[1])


def _fake_map(pans, hfov=58.0):
    from types import SimpleNamespace

    kfs = [SimpleNamespace(pan=p, tilt=-8.0) for p in pans]
    return SimpleNamespace(keyframes=kfs, hfov=lambda: hfov)


def test_a_move_over_180_deg_takes_the_way_through_the_map_not_the_short_way_round():
    """A camera without endless pan, map from -103 to +148 deg: from +103.6 to -103 is
    206.6 deg to the left. The short way round (+153.4) leads into the end stop near +148
    (seen in the setup's zoom stage on Linux ARM: three end stops, the level not measured)."""
    m = _fake_map([-103.0, -60.0, 0.0, 60.0, 103.6, 148.0])
    assert goto_mod.pan_delta(m, 103.6, -103.0) == pytest.approx(-206.6)
    assert goto_mod.pan_delta(m, -103.0, 103.6) == pytest.approx(206.6)
    assert goto_mod.pan_delta(m, 10.0, 40.0) == pytest.approx(30.0)


def test_an_endless_map_still_takes_the_short_way_round():
    m = _fake_map(list(range(-180, 180, 30)))
    assert goto_mod.pan_delta(m, 170.0, -170.0) == pytest.approx(20.0)
    assert goto_mod.pan_delta(m, -170.0, 170.0) == pytest.approx(-20.0)
