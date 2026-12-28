"""The setup's zoom speed measurement on a simulated SV3C.

On the real SV3C every pan/tilt pulse at zoom makes a fixed jump (~0.35 deg) and
then moves at 15-33 % of the wide speed, with a step between 1.8x and 2.2x. The
setup used to time one 400 ms pulse and folded both into one factor (0.127),
so every correction at ~2x went twice too far and zoomed places oscillated.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from image_guided_ptz.control import zoom_to_stop
from image_guided_ptz.drivers.simulated import SV3C_ZOOM_SPEED, _table_factor, real_like_params
from image_guided_ptz.motion_model import MotionModel
from image_guided_ptz.session import Session
from image_guided_ptz.stages.setup import ZOOM_TILT_STOP_MARGIN_DEG
from image_guided_ptz.stages.zoomcheck import ZOOM_SPEED_LEVELS, measure_zoom_speeds

from test_mapping import _sim_rig
from test_session_bringup import STEADY, _true_model


def _session(rig, tmp_path):
    return Session(rig.driver, rig.frames, name="t", clock=rig.clock, out_dir=tmp_path / "s",
                   install_signals=False, return_home=False)


def _measure(rig, model, tmp_path):
    with _session(rig, tmp_path) as s:
        zoom_to_stop(s, -1)
        res = measure_zoom_speeds(s, model)
        zoom_to_stop(s, -1)
    return res


def test_setup_zoom_measurement_finds_the_jump_and_the_step(tmp_path):
    # pulses without scatter: with 8 % each, one row of a level is one draw, and the limits
    # below had to be 30 % wide (campaign: the same with scatter)
    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, **SV3C_ZOOM_SPEED, **STEADY)
    model = _true_model(rig.sim_camera.params)  # wide only: nothing known about zoom
    assert not model.speed_scale_axis and not model.intercept_axis
    res = _measure(rig, model, tmp_path)
    assert res["ok"], res["levels"]
    # the fine levels need not be hit: rows hold the zoom reached,
    # at least three distinct ones around the step; the level above the step near 3.8x
    from image_guided_ptz.stages.zoomcheck import ZOOM_FINE_MIN_DISTINCT, distinct_zooms

    _assert_every_level_accounted_for(res, ZOOM_SPEED_LEVELS)
    assert len(distinct_zooms([r[0] for r in res["rows"]["pan"]])) >= ZOOM_FINE_MIN_DISTINCT, res["rows"]["pan"]
    top = [lv for lv in res["levels"] if lv["target"] == 3.8][-1]
    assert abs(math.log(top["reached"] / 3.8)) <= 0.12, top["reached"]
    measured = [lv for lv in res["levels"] if lv.get("speeds") and not lv.get("error")]
    for axis in ("pan", "tilt"):
        table = SV3C_ZOOM_SPEED[f"{axis}_zoom_speed_table"]
        assert len(res["rows"][axis]) == len(measured), res["levels"]
        wide = model.axes[f"{axis}+"]
        for z, factor, fixed in res["rows"][axis]:
            true_factor = _table_factor(table, z)
            assert factor == pytest.approx(true_factor, rel=0.05), (axis, z)
            # the fixed part of a pulse = the jump plus the coast after the stop at the
            # zoomed speed (the simulator coasts 0.25 s; the real SV3C barely coasts)
            expected = SV3C_ZOOM_SPEED["zoom_pulse_intercept_deg"] - wide.speed_dps * true_factor * wide.dead_time_s
            assert fixed == pytest.approx(expected, abs=0.05), (axis, z, expected)
    # no false end stop: the cautious prior kept the expectation low enough
    for lv in measured:
        for axis in ("pan", "tilt"):
            assert not any(r.get("end_stop") for r in lv["speeds"][axis]["clean"])
    # the old single-pulse table is gone; the model reproduces the clean pulses
    assert model.speed_scale == [[1.0, 1.0]]
    for lv in measured:
        for axis in ("pan", "tilt"):
            for r in lv["speeds"][axis]["clean"]:
                if r.get("deg") is None or r.get("excluded"):
                    continue
                pred = model.fit_for(axis, r["direction"], zoom=lv["reached"]).angle(r["duration_ms"])
                assert pred == pytest.approx(r["deg"], abs=0.05 + 0.05 * r["deg"]), (axis, lv["reached"], r, pred)


def test_a_camera_without_zoom_slowdown_is_measured_too(tmp_path):
    # the default simulator does not slow down at zoom: 800 ms at 3.8x shifts the
    # image too far to match, so the long pulse is halved. Pulses without scatter: with it the
    # fixed part is a matter of luck (0.3 deg off at 8 % speed noise, 0.23 at 3 %). Without it
    # seeds 0 to 99 stay within 0.03 deg and 1.3 %.
    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, **STEADY)
    model = _true_model(rig.sim_camera.params)
    res = _measure(rig, model, tmp_path)
    assert res["ok"], res["levels"]
    for axis in ("pan", "tilt"):
        wide = model.axes[f"{axis}+"]
        for z, factor, fixed in res["rows"][axis]:
            assert factor == pytest.approx(1.0, rel=0.05), (axis, z)
            # no jump: the fixed part is only the coast after the stop
            assert fixed == pytest.approx(-wide.speed_dps * wide.dead_time_s, abs=0.05), (axis, z)


def _measured_lengths(level, axis):
    return {r["duration_ms"] for r in level["speeds"][axis]["clean"]
            if r.get("deg") is not None and not r.get("excluded")}


def test_scatter_does_not_spoil_the_speed_at_zoom(tmp_path):
    """The same camera with the usual scatter (8 % speed noise). Up to 2.6x the speed itself stays usable, from
    pulses of at least 400 ms. At every level the way of a pulse is right within a quarter, at the lengths
    that were measured. Longer pulses at 4x are not promised: see the known fault below."""
    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    model = _true_model(rig.sim_camera.params)
    res = _measure(rig, model, tmp_path)
    assert res["ok"], res["levels"]
    for axis in ("pan", "tilt"):
        for z, factor, _ in res["rows"][axis]:
            assert z > 2.6 or factor == pytest.approx(1.0, rel=0.3), (axis, z)
    measured = [lv for lv in res["levels"] if lv.get("speeds") and not lv.get("error")]
    assert len(measured) == len(res["rows"]["pan"]) == len(res["rows"]["tilt"]) >= 3
    for lv in measured:
        for axis in ("pan", "tilt"):
            lengths = _measured_lengths(lv, axis)
            assert len(lengths) >= 2 and (lv["reached"] > 2.6 or max(lengths) >= 400), (axis, lv["reached"], lengths)
            for direction in (1, -1):
                for ms in lengths:  # this camera is as fast at zoom as at the widest view
                    way = model.fit_for(axis, direction, zoom=lv["reached"]).angle(ms)
                    true = model.fit_for(axis, direction).angle(ms)
                    assert way == pytest.approx(true, rel=0.25), (axis, direction, lv["reached"], ms)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "fault in zoomcheck.measure_axis_speeds: on a camera that does not slow down at zoom, tilt at 4x is measured with "
    "80 and 200 ms only, but corrected with longer pulses"))
def test_tilt_at_4x_is_measured_with_a_pulse_as_long_as_a_correction(tmp_path):
    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, **STEADY)
    res = _measure(rig, _true_model(rig.sim_camera.params), tmp_path)
    top = [lv for lv in res["levels"] if lv.get("speeds") and not lv.get("error") and lv["reached"] > 3.0]
    assert max(_measured_lengths(top[-1], "tilt")) >= 400


def _align_back_at_home_place_zoom(model, tmp_path, tag):
    """Zoom to ~1.93x, take the reference, push the camera ~1 deg off in pan and
    tilt, then let ``visual_align`` bring it back with ``model`` - the zoomed
    correction of a place visit (same configuration). Pulses without scatter: the two
    models are compared, not the luck of single pulses."""
    from image_guided_ptz.control import AlignConfig, visual_align
    from image_guided_ptz.stages.places import zoom_closed_loop

    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, **SV3C_ZOOM_SPEED, **STEADY)
    with _session(rig, tmp_path / tag) as s:
        zoom_to_stop(s, -1)
        wide = s.settled_or_new().image
        zr = zoom_closed_loop(s, model, wide, 1.93, under=0.04, over=0.04)
        ref = s.settled_frame().image
        for _ in range(2):  # the first pulse mostly takes up the gear slack (1.8 deg in the sim)
            s.pulse(pan=1, duration_ms=900)
            s.pulse(tilt=-1, duration_ms=900)
        s.settled_frame()
        res = visual_align(s, ref, model, focal_px=model.focal_wide_px * zr["reached"], tilt_deg=-8.0,
                           cfg=AlignConfig(deadband_px=4.0, max_iterations=8, match_zoom=False), label="test:zoom")
        zoom_to_stop(s, -1)
    return res


def test_home_place_zoom_aligns_with_the_measured_model_and_oscillates_with_the_old(tmp_path):
    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, **SV3C_ZOOM_SPEED, **STEADY)
    measured = _true_model(rig.sim_camera.params)
    _measure(rig, measured, tmp_path / "measure")
    old = _true_model(rig.sim_camera.params)
    # what a real setup run stored: one factor from 400 ms pulses at ~1.93x, no jump
    old.speed_scale = [[1.0, 1.0], [1.93, 0.127]]
    new_res = _align_back_at_home_place_zoom(measured, tmp_path, "new")
    old_res = _align_back_at_home_place_zoom(old, tmp_path, "old")
    err = lambda r: math.hypot(r["final_dx"], r["final_dy"])  # noqa: E731
    assert new_res["status"] in ("aligned", "quantized"), new_res
    assert err(new_res) <= 0.02 * 800, new_res
    assert new_res["iterations"] <= 4, [h.get("dx") for h in new_res["history"]]
    # the simulator reproduces the real failure: with the old value every correction
    # overshoots (the sign of the error flips), it needs clearly more steps or gives up
    flips = sum(1 for a, b in zip(old_res["history"], old_res["history"][1:])
                if a.get("dx") and b.get("dx") and a["dx"] * b["dx"] < 0 and abs(b["dx"]) > 4)
    assert (old_res["status"] == "no_progress" or old_res["iterations"] > new_res["iterations"] + 1
            or err(old_res) > 2 * err(new_res) + 4), (
        [(h.get("dx"), h.get("dy")) for h in new_res["history"]], [(h.get("dx"), h.get("dy")) for h in old_res["history"]])
    assert flips >= 1, [(h.get("dx"), h.get("dy")) for h in old_res["history"]]


# A hypothetical tilt axis slower than the cautious guess just below its jump: factor
# 0.2 at 1.77x, no fixed jump below 2x (pan as on the SV3C). Not the SV3C (its tilt
# jumped ~0.3 deg at 1.77x/1.88x); a guard that a wrong guess cannot fake an end stop.
# The old code lost the 1.8x tilt row here (seeds 6 and 7: 0.35 deg against ~1.6).
SLOW_TILT = dict(SV3C_ZOOM_SPEED, tilt_zoom_speed_table=((1.0, 1.0), (1.77, 0.2), (2.19, 0.150), (3.83, 0.150)),
                 tilt_zoom_intercept_min_zoom=2.0)


def _slow_tilt_rig(seed=6, **kw):
    return _sim_rig(seed=seed, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, **{**SLOW_TILT, **kw})


def _assert_every_level_accounted_for(res, levels):
    """Every planned level is measured (a row at its reached zoom), landed on a zoom
    measured before (that zoom has a row), or is reported missing: failed with an
    error, not in ``done``, and the result is not ok."""
    zs = [r[0] for r in res["rows"]["tilt"]]
    has_row = lambda z: any(abs(math.log(z / r)) < 1e-9 for r in zs)  # noqa: E731
    for target in levels:
        entries = [lv for lv in res["levels"] if lv["target"] == target and not lv.get("fill")]
        assert entries, (target, res["levels"])
        last = entries[-1]
        if target in res["done"]:
            assert has_row(last["same_zoom_as"] if last.get("same_zoom_as") else last["reached"]), (target, last, zs)
        else:
            assert last.get("failed") and last.get("error") and not res["ok"], (target, last)
            assert target in ([res["failed_level"]] if res["failed_level"] is not None else []) or res["paused"], res


def _assert_tilt_rows_at_every_level(res, levels=ZOOM_SPEED_LEVELS, stop_above=False):
    """``stop_above``: long pulses up may end in the upper stop; each has to be proven and left out."""
    # one row per level measured: a level that landed on a measured zoom adds none, a
    # fill level in the fine range adds one (rows hold the reached zoom)
    nominal = [lv for lv in res["levels"] if not lv.get("fill")]
    assert {lv["target"] for lv in nominal} == set(levels), res["levels"]
    _assert_every_level_accounted_for(res, levels)
    assert set(res["done"]) == set(levels) and res["ok"], [(lv["target"], lv.get("error")) for lv in nominal]
    assert not any(lv.get("error") for lv in nominal), [(lv["target"], lv.get("error")) for lv in nominal]
    # a fill try may only fail by landing on a measured zoom (it is then not measured)
    assert all(lv.get("error", "").startswith("fill zoom landed") for lv in res["levels"]
               if lv.get("fill") and lv.get("error")), res["levels"]
    measured = [lv for lv in res["levels"] if not lv.get("same_zoom_as") and not lv.get("error")]
    assert len(res["rows"]["tilt"]) == len(measured) and all(lv.get("speeds") for lv in measured), [
        (lv["reached"], lv.get("error"), (lv.get("speeds") or {}).get("tilt", {}).get("clean")) for lv in res["levels"]]
    for lv in measured:
        pulses = lv["pulses"]["tilt"]
        ended = [n for n, r in enumerate(pulses) if r.get("end_stop") and r["kind"] == "clean"]
        assert stop_above or not ended, pulses
        for n in ended:
            repeat = pulses[n + 1]
            assert pulses[n]["direction"] == 1 and pulses[n]["duration_ms"] > 80, pulses[n]
            assert repeat["kind"] == "confirm" and repeat["end_stop"] and repeat["deg"] < 0.1, repeat
        assert sum(bool(r.get("end_stop")) for r in pulses) == 2 * len(ended), pulses


def test_slow_tilt_below_its_jump_is_measured_not_an_end_stop(tmp_path):
    rig = _slow_tilt_rig()
    model = _true_model(rig.sim_camera.params)
    res = _measure(rig, model, tmp_path)
    assert res["ok"], res["levels"]
    _assert_tilt_rows_at_every_level(res)
    z, factor, _ = sorted(res["rows"]["tilt"])[0]
    assert factor == pytest.approx(_table_factor(SLOW_TILT["tilt_zoom_speed_table"], z), rel=0.35), (z, factor)


def test_the_repeat_pulse_decides_not_the_guess(tmp_path, monkeypatch):
    """Even with the old, too fast guess (linear in ln zoom: 0.75 of the wide speed at
    1.83x) a small move is no end stop when a repeat of the pulse moves as well.
    The tilt here makes 0.13 of the wide speed: 80 ms move 6.5 x 0.13 x 0.33 s = 0.28 deg,
    against 0.40 deg, a quarter of the 1.6 deg the old guess expects; that is 3.2 px, and
    1.5 px would count as standing still."""
    import image_guided_ptz.stages.zoomcheck as zc

    def old_prior(model):
        for axis in ("pan", "tilt"):
            if not model.speed_scale_axis.get(axis):
                model.speed_scale_axis[axis] = [[1.0, 1.0], [8.0, 0.125]]

    monkeypatch.setattr(zc, "zoom_prior", old_prior)
    # 1.5 deg of slack: with the usual 3 the four take-up pulses (0.8 deg each here) just reach it
    rig = _slow_tilt_rig(seed=7, tilt_zoom_speed_table=((1.0, 1.0), (1.4, 0.13), (3.83, 0.13)), backlash_tilt_deg=1.5,
                         **STEADY)
    model = _true_model(rig.sim_camera.params)
    res = _measure(rig, model, tmp_path)
    _assert_tilt_rows_at_every_level(res)
    first = res["levels"][0]["pulses"]["tilt"]
    small = [r for r in first if r.get("small_move")]
    assert small, first  # the old guess still flags the first pulse ...
    confirm = [r for r in first if r.get("confirm_of") is not None]
    assert confirm and all(r["kind"] == "clean" for r in confirm), first  # ... and the repeat clears it


def _measure_near_the_lower_stop(tmp_path, room_deg):
    """Tilt speed at ~2.2x with ``room_deg`` left above the lower stop, as far as the camera
    really gets. Down comes first: a take-up of 300 ms (0.35 + 0.98 x 0.55 = 0.89 deg, less
    half the slack = 0.69), a check of 80 ms (0.67), then the first pulse that counts."""
    from image_guided_ptz.control import _zoom_by
    from image_guided_ptz.stages.zoomcheck import measure_axis_speeds

    lower, slack = -45.0, 0.4
    probe = _sim_rig(seed=5)
    reach = lower + (slack / 2 if probe.sim_camera.params.end_stop_model == "motor" else 0.0)
    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(lower, 0.0), start_tilt=reach + room_deg,
                   backlash_tilt_deg=slack, **SV3C_ZOOM_SPEED)
    model = _true_model(rig.sim_camera.params)
    with _session(rig, tmp_path) as s:
        zoom_to_stop(s, -1)
        _zoom_by(s, model, math.log(2.2))
        zoom = rig.sim_camera.true_pose()[2]
        calls: list[dict] = []
        real_pulse = s.pulse

        def recording_pulse(**kw):
            calls.append(kw)
            return real_pulse(**kw)

        s.pulse = recording_pulse  # type: ignore[method-assign]
        sp = measure_axis_speeds(s, model, zoom)
    return sp["tilt"], [c for c in calls if c.get("tilt")], rig.sim_camera.true_pose()[1] - reach


@pytest.mark.parametrize("room_deg", [1.0, 1.6])
def test_a_real_end_stop_at_zoom_is_still_found_and_backed_off(tmp_path, room_deg):
    """Near the lower tilt stop at ~2.2x: the pulse that runs into the stop is
    repeated once with the SHORT pulse (never a second long one), both stay still,
    and the back-off undoes both. With 1.0 deg of room the gears engage (the check moves
    0.31 deg) and the first pulse does not move, with 1.6 it still moves 0.24 of 0.67 deg."""
    result, pulses, _ = _measure_near_the_lower_stop(tmp_path, room_deg)
    tilt = result["pulses"]
    stop = [i for i, r in enumerate(tilt) if r.get("end_stop")]
    assert stop, tilt
    i = stop[0]
    assert tilt[i].get("small_move") and tilt[i + 1].get("confirm_of") == i, tilt
    assert tilt[i + 1]["duration_ms"] == 80, tilt  # the repeat is the short pulse
    assert not result["valid"] and result["invalid"] == "end stop", result
    # pulses into the stop direction after the suspect: exactly the one short repeat,
    # then one reverse pulse as long as both together
    k = next(j for j, c in enumerate(pulses) if c["note"].endswith(":confirm"))
    assert pulses[k]["tilt"] == tilt[i]["direction"] and pulses[k]["duration_ms"] == 80
    back = pulses[k + 1]
    assert back["tilt"] == -tilt[i]["direction"] and back["duration_ms"] == tilt[i]["duration_ms"] + 80, back
    assert len(pulses) == k + 2, [(c["note"], c["duration_ms"]) for c in pulses[k:]]


def test_an_end_stop_reached_while_the_slack_is_taken_up_is_named_and_backed_off(tmp_path):
    """With 0.5 deg of room the first take-up pulse is already at the stop: no check moves, the
    gears never count as engaged. Four tries at most, one pulse back, no speed from it."""
    result, pulses, above = _measure_near_the_lower_stop(tmp_path, 0.5)
    rows = result["pulses"]
    assert rows[-1].get("end_stop_or_blind") and {r["kind"] for r in rows} == {"takeup", "takeup_check"}, rows
    assert not result["valid"] and result["invalid"].startswith("no motion seen in one direction"), result
    down = [c for c in pulses if c["tilt"] < 0]
    assert sum(c["note"].endswith(":takeup") for c in down) == 4 and pulses[:-1] == down, pulses
    assert pulses[-1]["note"] == "zoomcheck:tilt:backoff" and pulses[-1]["duration_ms"] == down[0]["duration_ms"], pulses
    assert above > 0.2, above  # off the stop again: 0.89 deg less the slack of 0.4


def _measure_after_pressing_up_into_the_stop(rig, model, tmp_path, levels=ZOOM_SPEED_LEVELS):
    """The sequence of a real setup run: the home stage's 1000 ms tilt-up into the upper
    stop, then the zoom measurement, which starts tilt with a reversal (down)."""
    with _session(rig, tmp_path) as s:
        zoom_to_stop(s, -1)
        s.pulse(tilt=1, duration_ms=1000, note="define-view:tilt-up")
        s.settled_frame()
        res = measure_zoom_speeds(s, model, levels=levels)
        zoom_to_stop(s, -1)
    return res


@pytest.mark.parametrize("slack, seed", [(3.0, 5), (3.0, 6), (1.5, 6)])
def test_leftover_slack_after_the_stop_is_taken_up_before_measuring(tmp_path, slack, seed):
    """Elastic give at the stop (0.4 deg, a simulator choice) plus more slack than the
    model knows (0.7 deg, the SV3C's wide calibration): the take-up's spring-back moves
    the image while the slack is still open. Old code: the first 80 ms pulse and its
    repeat stayed still - a false end stop, one tilt row of three (slack 3.0), or a
    first pulse half as long as the second kept in the fit (slack 1.5, seed 6).
    First level only: measured right at the stop, the later levels creep up into it
    (the setup measures a margin below the stop, ``zoom_measure_pose``)."""
    rig = _sim_rig(seed=seed, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-1.0,
                   backlash_tilt_deg=slack, tilt_stop_give_deg=0.4, **SV3C_ZOOM_SPEED)
    model = _true_model(rig.sim_camera.params)
    for k in ("tilt+", "tilt-"):
        model.axes[k].backlash_deg = 0.7
    res = _measure_after_pressing_up_into_the_stop(rig, model, tmp_path, levels=(1.8,))
    # the reversal away from the stop (down): no end stop there, both short pulses agree,
    # none ran in the slack. Not the upward pass: started at the stop, it runs back into
    # it (800 ms up moved 1.23 deg, down 2.43; slack 1.5 / seed 6 after a later change: up
    # 0.87, down 2.46, repeat 0.0 - a true end stop, correctly found, so this world may
    # lose its tilt row) - why the setup measures below the stop.
    pulses = res["levels"][0]["pulses"]["tilt"]
    assert not any(r.get("end_stop") for r in pulses if r["direction"] == -1), pulses
    _assert_every_level_accounted_for(res, (1.8,))
    if not res["rows"]["tilt"]:
        # no tilt row: the gap must be reported - the level missing, and the setup's
        # "zoom table incomplete" warning built from this result names it
        from image_guided_ptz.stages.setup import zoom_incomplete_warning

        lv = res["levels"][0]
        assert lv["failed"] and lv["error"].startswith("tilt:") and res["failed_level"] == 1.8, lv
        assert 1.8 not in res["done"] and not res["ok"], res["done"]
        warn = zoom_incomplete_warning({"complete": False, "levels_missing": [z for z in (1.8,) if z not in res["done"]],
                                        "valid_up_to": 1.0, "reason": lv["error"]})
        assert warn.startswith("Zoom table incomplete: missing levels 1.8×") and "tilt: end stop" in warn, warn
    else:
        _assert_tilt_rows_at_every_level(res, levels=(1.8,), stop_above=True)
    shorts = [r["deg"] for r in pulses if r.get("kind") == "clean" and r.get("deg") is not None
              and r["direction"] == -1 and r["duration_ms"] == 80 and not r.get("excluded")]
    assert len(shorts) >= 2 and min(shorts) >= 0.6 * max(shorts), pulses


@pytest.mark.parametrize("margin", [ZOOM_TILT_STOP_MARGIN_DEG])
def test_tilt_is_measured_at_every_level_a_margin_below_the_stop(tmp_path, margin):
    """The setup's measurement pose (``zoom_measure_pose``): pressed into the upper stop,
    then down by the margin before measuring. Measured right at the stop (margin 0) the
    same camera gave tilt 0.07 at 3.56x (true 0.15): the upward pulses ran into it."""
    rig = _sim_rig(seed=6, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-1.0,
                   backlash_tilt_deg=1.5, tilt_stop_give_deg=0.4, **SV3C_ZOOM_SPEED)
    model = _true_model(rig.sim_camera.params)
    for k in ("tilt+", "tilt-"):
        model.axes[k].backlash_deg = 0.7
    cam = rig.sim_camera
    with _session(rig, tmp_path) as s:
        zoom_to_stop(s, -1)
        s.pulse(tilt=1, duration_ms=1000, note="define-view:tilt-up")
        s.settled_frame()
        top = cam.true_pose()[1]
        while cam.true_pose()[1] > top - margin:  # the goto to the measurement pose
            s.pulse(tilt=-1, duration_ms=150)
            s.settled_frame()
        res = measure_zoom_speeds(s, model)
        zoom_to_stop(s, -1)
    _assert_tilt_rows_at_every_level(res)
    table = SV3C_ZOOM_SPEED["tilt_zoom_speed_table"]
    for z, factor, _ in res["rows"]["tilt"]:
        assert factor == pytest.approx(_table_factor(table, z), rel=0.35), (z, factor)  # type: ignore[arg-type]


# the SV3C's step seems to lie above 1.9x (real camera: tilt 0.31-0.32, pan 0.32-0.35 at
# 1.82-1.89x in three runs). A camera with its step at 1.95-2.05x; the zoom coasts as in
# the real-like simulator (~12 % per pulse; the SV3C's own zoom step is not measured)
STEP_AT_2 = dict(SV3C_ZOOM_SPEED, pan_zoom_speed_table=((1.0, 1.0), (1.95, 0.33), (2.05, 0.166), (3.83, 0.163)),
                 tilt_zoom_speed_table=((1.0, 1.0), (1.95, 0.30), (2.05, 0.150), (3.83, 0.150)))


def _long_pulses_each_way(lv, n):
    for axis in ("pan", "tilt"):
        longs = [r for r in lv["pulses"][axis] if r.get("kind") == "clean" and r["duration_ms"] > 80 and r.get("deg")]
        for d in (1, -1):
            assert sum(1 for r in longs if r["direction"] == d) == n, (lv["target"], axis, d)


def test_fine_levels_give_three_distinct_zooms_and_three_long_pulses(tmp_path):
    from image_guided_ptz.stages.zoomcheck import ZOOM_FINE_MIN_DISTINCT, ZOOM_FINE_RANGE, ZOOM_LONG_REPEATS, distinct_zooms

    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0, **STEP_AT_2)
    model = _true_model(rig.sim_camera.params)
    res = _measure(rig, model, tmp_path)
    assert res["ok"], [(lv["target"], lv.get("error")) for lv in res["levels"]]
    measured = [lv for lv in res["levels"] if lv.get("speeds") and not lv.get("failed")]
    # every row holds the zoom measured in the image, not the level's nominal zoom
    assert sorted(r[0] for r in res["rows"]["pan"]) == sorted(lv["reached"] for lv in measured)
    have = distinct_zooms([r[0] for r in res["rows"]["pan"]])
    lo, hi = ZOOM_FINE_RANGE
    assert len(have) >= ZOOM_FINE_MIN_DISTINCT and all(lo <= z <= hi for z in have), have
    assert res["fine"]["ok"] and res["fine"]["distinct"] == have, res["fine"]
    for lv in measured:
        _long_pulses_each_way(lv, ZOOM_LONG_REPEATS)
    true = {axis: _table_factor(STEP_AT_2[f"{axis}_zoom_speed_table"], 1.93) for axis in ("pan", "tilt")}
    for axis in ("pan", "tilt"):
        for z, factor, _ in res["rows"][axis]:
            assert factor == pytest.approx(_table_factor(STEP_AT_2[f"{axis}_zoom_speed_table"], z), rel=0.25), (axis, z)
    print("reached", [round(lv["reached"], 3) for lv in res["levels"]], "fine", have, "at 1.93x", true,
          {a: model.speed_factor(1.93, a) for a in ("pan", "tilt")})


def test_bunched_fine_levels_retry_with_small_zoom_steps(tmp_path):
    """Five fine levels 1 % apart: with ~12 % per zoom pulse they land on one zoom. Small
    zoom steps and fill levels in the widest gap must still give three distinct zooms. Far from both
    stops: from 8 deg below the upper one the camera crept into it within two levels, when each take-up of
    the gear slack upward took two pulses (seed 47), and the measurement rightly said so."""
    from image_guided_ptz.stages.zoomcheck import ZOOM_FINE_MIN_DISTINCT, distinct_zooms

    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-22.0, **STEP_AT_2)
    model = _true_model(rig.sim_camera.params)
    with _session(rig, tmp_path) as s:
        zoom_to_stop(s, -1)
        res = measure_zoom_speeds(s, model, levels=(1.8, 1.81, 1.82, 1.83, 1.84), long_repeats=2, fine_check=True)
        zoom_to_stop(s, -1)
    assert res["ok"], [(lv["target"], lv.get("reached"), lv.get("error")) for lv in res["levels"]]
    assert any(lv.get("bunched_with") or lv.get("same_zoom_as") for lv in res["levels"]), res["levels"]
    have = distinct_zooms([r[0] for r in res["rows"]["pan"]])
    assert len(have) >= ZOOM_FINE_MIN_DISTINCT, (have, [(lv["target"], round(lv["reached"], 3)) for lv in res["levels"]])


@pytest.mark.parametrize("landed, measured", [
    (2.226, True),  # beside 2.262x, which lies above the fine range and does not count
    (2.01, False),  # beside 2.0x, which counts: nothing new
    (2.262, False), (1.70, False),  # outside the fine range
])
def test_a_further_try_is_measured_only_where_it_adds_a_fine_zoom(monkeypatch, landed, measured):
    from image_guided_ptz.stages import places, zoomcheck

    s = SimpleNamespace(zoom_estimate=1.0, settled_or_new=lambda: SimpleNamespace(image=None))
    levels = iter((1.8, 2.0, 2.262))

    def to_level(*_a, **_k):
        s.zoom_estimate = next(levels)
        return {"reached": s.zoom_estimate, "within": True, "steps": []}

    monkeypatch.setattr(places, "zoom_closed_loop", to_level)
    monkeypatch.setattr(zoomcheck, "_zoom_from_wide", lambda *_a: (landed, [{"how": "wide"}], 1.0))
    monkeypatch.setattr(zoomcheck, "_small_zoom_step", lambda *_a: (landed, "wide"))
    row = {"factor": 1.0, "intercept_deg_at_zoom": 0.0, "valid": True}
    monkeypatch.setattr(zoomcheck, "measure_axis_speeds", lambda *_a, **_k: {"pan": row, "tilt": row})
    monkeypatch.setattr(zoomcheck, "ZOOM_STEP_MAX_LN", 9.0)  # no steps on the way to a level
    res = zoomcheck.measure_zoom_speeds(s, _true_model(real_like_params()), levels=(1.8, 2.0, 2.2))
    zooms = [r[0] for r in res["rows"]["pan"]]
    assert res["ok"] is measured and zooms == [1.8, 2.0, 2.262, *([landed] if measured else [])], (res["fine"], zooms)
    assert len(res["fine"]["tries"]) == (1 if measured else zoomcheck.ZOOM_FILL_TRIES)


def test_a_level_without_enough_matched_long_pulses_adds_no_row(tmp_path):
    """A real setup run's tilt row at 3.80x came from one halved long pulse per direction
    and was wrong; a level now counts only with two matched long pulses each way."""
    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0,
                   zoom_blind_region=(0.0, -8.0, 180.0, 3.0), **SV3C_ZOOM_SPEED)
    model = _true_model(rig.sim_camera.params)
    res = _measure(rig, model, tmp_path)
    assert not res["ok"] and res["failed_level"] == 3.8, [(lv["target"], lv.get("error")) for lv in res["levels"]]
    last = res["levels"][-1]
    assert last["failed"] and last["error"], last
    for axis in ("pan", "tilt"):
        assert all(z < 3.0 for z, _, _ in res["rows"][axis]), res["rows"][axis]
        assert all(z < 3.0 for z, _ in model.speed_scale_axis[axis]), model.speed_scale_axis[axis]


def _interp_rows_for_test(rows: list[tuple[float, float]], zoom: float) -> float:
    """Factor at ``zoom`` from (zoom, factor) rows, linear in ln zoom as the model does."""
    pts = sorted(rows)
    lz = math.log(zoom)
    (z0, f0), (z1, f1) = pts[0], pts[-1]
    return f0 + (f1 - f0) * (lz - math.log(z0)) / (math.log(z1) - math.log(z0))


def test_a_zoom_out_that_stops_short_of_the_stop_counts_its_steps_once(tmp_path):
    """zoom_to_stop follows a known zoom estimate step by step on the way out. A zoom-out
    that runs out of pulses before the stop must not apply the measured scale a second
    time at the end (3x, two steps out to ~2.4x read as ~1.9x)."""
    rig = _sim_rig(seed=5, start_zoom=3.0, tilt_limits=(-45.0, 0.0), start_tilt=-8.0)
    with _session(rig, tmp_path) as s:
        s.zoom_estimate = 3.0
        res = zoom_to_stop(s, -1, chunk_ms=300, max_pulses=2)
        true_zoom = math.exp(rig.sim_camera.state.ln_zoom)
        assert true_zoom > 1.3, "the test needs a zoom-out that stops short of the wide stop"
        assert s.zoom_estimate is not None
        assert s.zoom_estimate == pytest.approx(3.0 * math.exp(res["total_ln_scale"]), rel=1e-6)
        assert s.zoom_estimate == pytest.approx(true_zoom, rel=0.15)


@pytest.mark.parametrize("delay_ms", [0, 65])
def test_a_connection_that_stretches_short_pulses_does_not_cost_the_tele_row(tmp_path, delay_ms):
    """A simulated camera on a Linux loopback at three times the speed: every Stop came
    145 ms after its move at the earliest. The 80 ms pulses then lasted nearly as long as
    the halved 200 ms ones, "no line through the pulses", and 3.8x was missing."""
    import dataclasses

    from image_guided_ptz.stages.zoomcheck import LINE_MIN_SPAN_S

    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-12.0)
    model = _true_model(rig.sim_camera.params)
    real = rig.driver.pulse

    def pulse(pan=0.0, tilt=0.0, zoom=0.0, duration_ms=200, speed=None, **kw):
        rec = real(pan, tilt, zoom, max(duration_ms, 80 + delay_ms), speed)
        return dataclasses.replace(rec, duration_ms=duration_ms)

    rig.driver.pulse = pulse
    with _session(rig, tmp_path) as s:
        zoom_to_stop(s, -1)
        res = measure_zoom_speeds(s, model, levels=(2.2, 3.8), fine_check=False)
    assert res["ok"], [lv.get("error") for lv in res["levels"]]
    for lv in res["levels"]:
        for axis in ("pan", "tilt"):
            windows = [r["window_s"] for r in lv["speeds"][axis]["clean"] if r["window_s"]]
            assert max(windows) - min(windows) >= LINE_MIN_SPAN_S


def test_extra_levels_only_where_the_speed_jumps():
    from image_guided_ptz.stages.zoomcheck import jump_level, store_zoom_rows

    def level(*factors, tried=(), fine=()):
        zooms = (1.8, 1.9, 2.0, 2.1, 2.2, 3.8)
        model = _true_model(_sim_rig(seed=5).sim_camera.params)
        wide = model.axes["pan+"]
        # the fixed part of a pulse is what the camera coasts, slower at a slower speed
        rr = [[z, f, -wide.speed_dps * f * wide.dead_time_s] for z, f in zip(zooms, factors, strict=True)]
        rows = {"pan": rr, "tilt": [list(r) for r in rr]}
        store_zoom_rows(model, rows, "test")
        return jump_level(model, rows, list(tried), list(fine))

    assert level(1.0, 0.98, 1.0, 1.02, 1.0, 1.0) is None  # does not slow down
    assert level(0.95, 0.93, 0.9, 0.88, 0.85, 0.75) is None  # slows down gently
    above = level(1.0, 1.0, 1.0, 1.0, 1.0, 0.3)
    assert above == pytest.approx(math.sqrt(2.2 * 3.8))
    assert level(1.0, 1.0, 1.0, 1.0, 1.0, 0.3, tried=[above]) is None  # tried there: once is enough
    assert level(0.3, 0.3, 0.3, 0.3, 0.3, 0.3) == pytest.approx(math.sqrt(1.8))
    # neighbours 0.1x apart are fine enough whatever the step
    assert level(1.0, 1.0, 0.8, 0.8, 0.8, 0.8) is None
    # a row that lay on the straight line ends the search in the gaps next to it
    assert level(1.0, 1.0, 1.0, 1.0, 1.0, 0.3, fine=[3.8]) is None
    assert level(1.0, 1.0, 1.0, 1.0, 1.0, 0.3, fine=[1.8]) == pytest.approx(math.sqrt(2.2 * 3.8))


@pytest.mark.parametrize("start_deg", [1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.4])
def test_a_long_pulse_cut_short_by_the_stop_is_no_speed(tmp_path, start_deg):
    """At 3x with little room below the upper stop the long pulses up end in the stop after two thirds of
    their way or more: too far to look like a stop, and all of them alike. Found at seed 11: two such pulses
    agreed, the third, right one was left out for disagreeing, and the table held 0.69 of the tilt speed."""
    from image_guided_ptz.control import _zoom_by
    from image_guided_ptz.stages.zoomcheck import ZOOM_LONG_REPEATS, measure_axis_speeds

    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-45.0, 0.0), start_tilt=-start_deg,
                   pan_zoom_speed_exp=1.0, tilt_zoom_speed_exp=1.0, **STEADY)
    model = _true_model(rig.sim_camera.params)
    for axis in ("pan", "tilt"):  # the levels before are measured: the long pulses keep their 800 ms
        model.speed_scale_axis[axis] = [[z, 1.0 / z] for z in (1.0, 1.8, 2.2, 3.8)]
    # the slack of 3 deg was measured differently up and down: each round ends a little higher
    model.axes["tilt-"].backlash_deg, model.axes["tilt+"].backlash_deg = 2.1, 2.6
    with _session(rig, tmp_path) as s:
        zoom_to_stop(s, -1)
        _zoom_by(s, model, math.log(3.0))
        s.pulse(tilt=1, duration_ms=1600)  # the gears are engaged upward, as after a level: the way down is shorter
        s.settled_frame()
        zoom = rig.sim_camera.true_pose()[2]
        tilt = measure_axis_speeds(s, model, zoom, long_repeats=ZOOM_LONG_REPEATS)["tilt"]
        last = s.pulses[-1].tilt
    if tilt["valid"]:
        assert tilt["factor"] == pytest.approx(1.0 / zoom, rel=0.12), (tilt["factor"] * zoom, tilt["pulses"])
    else:
        assert tilt["invalid"] == "end stop", tilt["invalid"]
        assert last < 0, "the last pulse leads away from the stop"  # with 3 deg of slack the camera need not move yet


@pytest.mark.parametrize("cut", [1, 2])
def test_one_long_pulse_in_the_stop_does_not_cost_the_level(tmp_path, monkeypatch, cut):
    """The level crept up, and the last long pulse up (or the last two) ended in the stop after 60 % of its
    way. Two whole ones are enough for a speed, one is not. Found at seed 4: the level failed at every spot."""
    from image_guided_ptz.control import _zoom_by
    from image_guided_ptz.stages import zoomcheck
    from image_guided_ptz.stages.zoomcheck import ZOOM_LONG_REPEATS, measure_axis_speeds

    rig = _sim_rig(seed=5, start_zoom=1.0, tilt_limits=(-60.0, 0.0), start_tilt=-20.0,
                   pan_zoom_speed_exp=1.0, tilt_zoom_speed_exp=1.0, **STEADY)
    model = _true_model(rig.sim_camera.params)
    for axis in ("pan", "tilt"):
        model.speed_scale_axis[axis] = [[z, 1.0 / z] for z in (1.0, 1.8, 2.2, 3.8)]
    with _session(rig, tmp_path) as s:
        zoom_to_stop(s, -1)
        _zoom_by(s, model, math.log(3.0))
        s.settled_frame()
        zoom, pulse, ups = rig.sim_camera.true_pose()[2], s.pulse, []
        recentre, told = zoomcheck._recentre, []

        def recentred(session, model, axis, *args, last_dir, **kw):
            told.append((axis, last_dir, getattr(session.pulses[-1], axis)))
            return recentre(session, model, axis, *args, last_dir=last_dir, **kw)

        monkeypatch.setattr(zoomcheck, "_recentre", recentred)

        def near_the_stop(*args, **kw):
            clean = kw.get("note", "").startswith("zoomcheck:tilt+1:8") and kw["duration_ms"] > 80
            if clean and len(ups) >= 3 - cut:  # the upper stop is this close, again after backing off
                axis = rig.sim_camera.state.tilt
                short_of = axis.backlash / 2 if axis.end_stop == "motor" else 0.0  # the camera stays that far below
                axis.limits = (axis.limits[0], axis.cam + 0.6 * ups[0] + short_of)
            before = rig.sim_camera.true_pose()[1]
            out = pulse(*args, **kw)
            if clean:
                s.settled_frame()
                ups.append(rig.sim_camera.true_pose()[1] - before)
            return out

        monkeypatch.setattr(s, "pulse", near_the_stop)
        tilt = measure_axis_speeds(s, model, zoom, long_repeats=ZOOM_LONG_REPEATS)["tilt"]
    assert max(ups[3 - cut:]) < 0.75 * ups[0], ups
    # the way back knows where the gears are engaged: after backing off that is down, not up
    assert told and all(last == true for _, last, true in told), told
    assert cut == 2 or ("tilt", -1, -1) in told, told
    if cut == 1:
        assert tilt["valid"], (tilt["invalid"], tilt["pulses"])
        assert tilt["factor"] == pytest.approx(1.0 / zoom, rel=0.12)
        assert sum(bool(r.get("end_stop")) for r in tilt["pulses"] if r["kind"] == "clean") == 1
    else:
        assert tilt["invalid"] == "end stop", tilt
