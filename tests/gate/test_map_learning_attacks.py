"""Attempts to spoil the map or the search through what the camera sees, what lies on the
disk, a second process and the clock. Most come from an independent review that broke the
first version with them."""

from __future__ import annotations

import json
import os
from datetime import timedelta

import cv2
import numpy as np
import pytest

from image_guided_ptz import geometry as geo
from image_guided_ptz import learning as learning_mod
from image_guided_ptz.drivers.simulated import SimWorld, snow_panorama
from image_guided_ptz.learning import Look, MapLearning, Recent
from image_guided_ptz.mapping import KeyframeMap, localize
from image_guided_ptz.vision.align import FeatureAligner

from test_goto_benchmark import sim_map  # noqa: F401
from test_map_learning import (ASIDE, HEAVY, SNOW, SPOT, SPOT_2, SPOT_3, T0, VIEW, _files, _learn, _look, _put,  # noqa: F401
                               _located_look, _unknown_look, data, ml, worlds)


# ---------------------------------------------------------------- on the lens
def dirt(img, share=0.35, seed=5):
    """Drops or dirt on the lens: the same pixels in every picture."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    out, covered = img.copy(), 0
    while covered < share * h * w:
        r = int(rng.integers(12, 34))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        drop = cv2.resize(rng.integers(0, 255, (8, 8, 3), np.uint8), (2 * r, 2 * r), interpolation=cv2.INTER_CUBIC)
        x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(w, x + r), min(h, y + r)
        out[y0:y1, x0:x1] = drop[: y1 - y0, : x1 - x0]
        covered += 4 * r * r
    return out


def burnt_in(at):
    def draw(img):
        img = img.copy()
        for text, y in ((f"2026-01-05 {9 + int(at):02d}:{int(at * 60) % 60:02d}:17 Mon", 26),
                        ("Camera 01 PTZ  Harbor North  1080p 25fps", img.shape[0] - 14)):
            for colour, thick in (((0, 0, 0), 4), ((255, 255, 255), 2)):
                cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, thick, cv2.LINE_AA)
        return img
    return draw


def _teach(ml, world, change):
    """Looks around one spot; in heavy snow measured from a located view just before, until
    the setup map locates the last one itself."""
    heavy = world.params is not None and localize(KeyframeMap.load(ml.data_dir / "map"), FeatureAligner(),
                                                  world.render(*SPOT, 1.0), prior=SPOT).inliers < 15
    out = []
    for n, at in enumerate((0, 1, 2, 3)):
        pose = (SPOT[0] + (0, ASIDE, 0.2, ASIDE)[n], SPOT[1])
        if heavy:
            start = (3.0 + n, -9.0)
            ml._remember(Recent(change(at)(world.render(*start, 1.0)), start, (T0 + timedelta(hours=at)).isoformat()))
            look = (_located_look if n == 3 else _unknown_look)(ml, world, pose, at + 0.1, change=change(at + 0.1))
            out.append(ml.observe(look)["result"])
        else:
            out.append(ml.observe(_look(ml, world, pose, at=at, change=change(at)))["result"])
    return out


def _wrong_answers(ml, world, change):
    aligner, wrong, right = FeatureAligner(), [], 0
    for aside in (0, 3, 6, 12, 18, 24, 37):
        true = (SPOT[0] + aside, SPOT[1])
        image = change(5)(world.render(*true, 1.0))
        for prior in (None, true):
            loc = localize(ml.m, aligner, image, prior=prior)
            if loc.view is None:
                continue
            off = geo.angular_distance((loc.pan, loc.tilt), true)
            right += off <= 2
            if off > 2:
                wrong.append((aside, prior is not None, round(off, 1), loc.inliers, loc.view))
    return wrong, right


def test_a_second_look_in_exactly_the_same_direction_proves_nothing(ml, worlds):
    assert ml.observe(_look(ml, worlds[SNOW]))["result"] == "waiting"
    for at in (1, 2, 3):
        assert ml.observe(_look(ml, worlds[SNOW], at=at))["result"] == "waiting already"
    assert ml.state()["learned"] == [] and ml.state()["waiting"] == 1
    assert ml.observe(_look(ml, worlds[SNOW], (SPOT[0] + ASIDE, SPOT[1]), at=4))["result"] == "learned"


# ------------------------------------------------------ against map and movement
def test_a_learned_view_never_overrides_the_setup_map(ml, worlds):
    """Whatever wrong position a learned view may have: where the setup map answers, that stands."""
    snow, plain = worlds[SNOW], KeyframeMap.load(ml.data_dir / "map")
    _put(ml, snow, SPOT)
    ml._entries[0].pan += 8.0
    ml._save()
    aligner, image = FeatureAligner(), snow.render(*VIEW, 1.0)
    for prior in (None, VIEW):
        was, now = localize(plain, aligner, image, prior=prior), localize(ml.m, aligner, image, prior=prior)
        assert was.success and was.inliers < 100, "a weak match: the learned one has more points"
        assert now.view is None and (now.pan, now.tilt, now.inliers) == (was.pan, was.tilt, was.inliers)
    ml._entries[0].pan -= 8.0
    ml._save()
    assert localize(ml.m, aligner, image).view == "v1", "it may make the same answer more exact"


# ------------------------------------------------------------------- the files
def test_a_damaged_feature_file_never_stops_a_search(ml, data, worlds):  # noqa: F811
    _learn(ml, worlds[SNOW])
    view, aligner = worlds[SNOW].render(*VIEW, 1.0), FeatureAligner()
    path = next((data / "learned").glob("*.npz"))
    whole, rng, unreadable = path.read_bytes(), np.random.default_rng(0), 0
    for _ in range(60):
        raw = bytearray(whole)
        at = int(rng.integers(0, len(raw) - 20))
        raw[at:at + 16] = bytes(rng.integers(0, 256, 16, np.uint8))
        path.write_bytes(bytes(raw))
        ml._features.clear()
        localize(ml.m, aligner, view)
        unreadable += ml.features(ml._entries[0]) is None
    assert unreadable > 30


@pytest.mark.parametrize("field, value", [("pan", None), ("tilt", "x"), ("uses", None), ("last_used_utc", 5),
                                          ("anchor", [0.5]), ("pan", float("nan")), ("taken_utc", "yesterday"), ("id", None),
                                          ("proof", "yes")])
def test_a_field_of_the_wrong_type_never_stops_a_search(ml, data, worlds, field, value):  # noqa: F811
    _learn(ml, worlds[SNOW])
    path = data / "learned" / "learned.json"
    d = json.loads(path.read_text())
    d["learned"][0][field] = value
    path.write_text(json.dumps(d))
    m = KeyframeMap.load(data / "map")
    m.learned = MapLearning(data, m)
    image = worlds[SNOW].render(*VIEW, 1.0)
    assert localize(m, FeatureAligner(), image, prior=VIEW).success and localize(m, FeatureAligner(), image).success
    assert m.learned.state()["enabled"] is False and m.learned.areas() is not None


@pytest.mark.parametrize("key, value", [("areas", {"1,1": {"pan": "x"}}), ("usual", {"a": "b"}), ("history", ["x"]),
                                        ("areas", [1]), ("next", None)])
def test_other_wrong_types_never_stop_a_search(ml, data, worlds, key, value):  # noqa: F811
    ml.set_enabled(True)
    path = data / "learned" / "learned.json"
    d = json.loads(path.read_text())
    d[key] = value
    path.write_text(json.dumps(d))
    other = MapLearning(data)
    assert other.state()["enabled"] is False and other.areas() is not None


def test_a_power_cut_while_saving_leaves_the_old_file(ml, data, worlds, monkeypatch):  # noqa: F811
    name = _learn(ml, worlds[SNOW])

    def cut(fd):
        os.ftruncate(fd, 40)
        raise OSError("power cut")

    monkeypatch.setattr(learning_mod.os, "fsync", cut)
    with pytest.raises(OSError):
        ml.set_enabled(False)
    monkeypatch.undo()
    assert [e["id"] for e in MapLearning(data).state()["learned"]] == [name]


def test_the_new_file_is_on_the_disk_before_it_takes_the_name(ml, monkeypatch):
    """Else some file systems leave an empty learned.json after a power cut."""
    done, fsync, replace = [], os.fsync, os.replace
    monkeypatch.setattr(learning_mod.os, "fsync", lambda fd: (done.append("on disk"), fsync(fd)))
    monkeypatch.setattr(learning_mod.os, "replace", lambda a, b: (done.append("renamed"), replace(a, b)))
    ml.set_enabled(False)
    assert done == ["on disk", "renamed"]


def test_pictures_no_entry_knows_are_counted_and_go_with_undo_all(ml, data, worlds):  # noqa: F811
    """A damaged learned.json forgets the entries, not the pictures on the disk."""
    name = _learn(ml, worlds[SNOW])
    (ml.dir / "notes.txt").write_text("not ours")
    (ml.dir / "holiday.jpg").write_text("not ours")
    ml.path.write_bytes(b"")
    other = MapLearning(data)
    state = other.state()
    assert state["enabled"] is False and state["learned"] == [] and state["bytes"] > 1000
    other.set_enabled(True)
    assert _put(other, worlds[SNOW], SPOT_2, at=5) != name, "the name is taken: that picture still exists"
    assert other.undo_all() and other.state()["bytes"] == 0
    assert {p.name for p in ml.dir.iterdir()} == {"learned.json", "learned.lock", "notes.txt", "holiday.jpg"}


def test_undo_all_also_clears_up_when_the_file_is_gone(ml, data, worlds):  # noqa: F811
    _learn(ml, worlds[SNOW])
    ml.path.unlink()
    other = MapLearning(data)
    assert other.undo_all() == [] and _files(other) == []


def test_forgotten_pictures_make_room_first(ml, worlds, monkeypatch):
    """At the disk limit they go before anything that is in use; one being written now stays."""
    a = _learn(ml, worlds[SNOW])
    old, new = ml.dir / "v900.jpg", ml.dir / "v901.jpg"
    for p in (old, new):
        p.write_bytes(b"x" * 3 * ml._bytes(ml._pictures()))
    os.utime(old, (1.7e9, 1.7e9))
    monkeypatch.setattr(learning_mod, "MAX_BYTES", 4 * ml._bytes(ml.data_dir / f for e in ml._entries for f in e.files()))
    b = _put(ml, worlds[SNOW], SPOT_2, at=5)
    assert {e["id"] for e in ml.state()["learned"]} == {a, b}
    assert not old.exists() and new.exists()


def test_a_new_setup_in_a_folder_that_cannot_be_written_never_stops_a_search(ml, data, worlds, monkeypatch):  # noqa: F811
    _learn(ml, worlds[SNOW])
    file = data / "map" / "map.json"
    d = json.loads(file.read_text())
    d["keyframes"][0]["pan"] += 1.0
    file.write_text(json.dumps(d))

    def denied(path):
        raise PermissionError(13, "read-only", str(path))

    monkeypatch.setattr(learning_mod, "_file_lock", denied)
    m = KeyframeMap.load(data / "map")
    m.learned = MapLearning(data, m)
    for _ in range(2):
        found = localize(m, FeatureAligner(), worlds[SNOW].render(*VIEW, 1.0), prior=VIEW)
        assert found.view is None and m.learned.state()["learned"] == []


# -------------------------------------------------- what was taken back stays away
def test_a_view_taken_back_while_the_next_picture_is_judged_stays_away(ml, data, worlds, monkeypatch):  # noqa: F811
    name = _put(ml, worlds[SNOW], SPOT)
    real = ml._new

    def slow(*a, **k):
        MapLearning(data).undo(name)
        return real(*a, **k)

    monkeypatch.setattr(ml, "_new", slow)
    monkeypatch.setattr(ml, "_matches", lambda *a: 0)
    ml.observe(_look(ml, worlds[HEAVY], (3.0, -9.0), at=1))
    look = _look(ml, worlds[SNOW], (SPOT[0] + ASIDE, SPOT[1]), at=2)
    ml._wait(look, ml.aligner.extract(look.image), (SPOT[0] + ASIDE, SPOT[1]), 30, 2)
    assert ml.state()["waiting"] == 0 and _files(ml) == []


def test_switching_off_while_a_picture_is_judged_keeps_nothing_of_it(ml, data, worlds, monkeypatch):  # noqa: F811
    look, real = _look(ml, worlds[SNOW]), ml._new

    def slow(*a, **k):
        e = real(*a, **k)
        MapLearning(data).set_enabled(False)
        return e

    monkeypatch.setattr(ml, "_new", slow)
    assert ml.observe(look)["result"] == "off"
    assert ml.state()["waiting"] == 0 and _files(ml) == []


def test_undo_all_forgets_what_was_taken_back(ml, worlds):
    ml.undo(_learn(ml, worlds[SNOW]))
    ml.undo_all()
    assert ml.observe(_look(ml, worlds[SNOW], at=5))["result"] == "waiting"


# --------------------------------------------- a large object that was moved
def _moved(base, snowy, centre, size, by):
    """The snowy scene in which a sheltered object, free of snow, stands ``by`` degrees
    beside its place in the setup; where it stood there is something new."""
    def box(lon, lat, w, h):
        x = [int((v - base.lon_range[0]) / base.deg_per_px_x) for v in (lon - w / 2, lon + w / 2)]
        y = [int((base.lat_range[1] - v) / base.deg_per_px_y) for v in (lat + h / 2, lat - h / 2)]
        return slice(*y), slice(*x)

    out = snowy.copy()
    ys, xs = box(*centre, *size)
    obj = base.panorama[ys, xs].copy()
    h, w = obj.shape[:2]
    new = np.random.default_rng(3).integers(90, 170, (h // 24 + 2, w // 24 + 2, 3), np.uint8)
    out[ys, xs] = cv2.resize(new, (w, h), interpolation=cv2.INTER_CUBIC)
    dx = int(by / base.deg_per_px_x)
    out[ys, xs.start + dx:xs.stop + dx] = obj
    return out


@pytest.mark.parametrize("strength,size,by,seed", [(0.25, (20, 16), 5.5, 103), (HEAVY, (20, 16), 5.5, 100),
                                                   (HEAVY, (28, 18), 7.0, 103)])
def test_a_large_object_that_was_moved_teaches_nothing_wrong(ml, worlds, strength, size, by, seed):
    """Every setup view that shows it says the same wrong direction, strongly."""
    base, rng, aligner = worlds[0], np.random.default_rng(seed), FeatureAligner()
    after = SimWorld(base.params, panorama=snow_panorama(base.panorama, strength))
    world = SimWorld(base.params, panorama=_moved(base, after.panorama, (8.0, -11.0), size, by))
    results = []
    for n in range(20):
        true = (8 + by / 2 + rng.uniform(-9, 9), -11 + rng.uniform(-4, 4))
        image, second = world.render(*true, 1.0), world.render(*true, 1.0)
        expected = (true[0] + rng.normal(0, 1.3), true[1] + rng.normal(0, 1.3))
        loc = localize(ml.m, aligner, image, prior=expected, slack_deg=6.0)
        look = Look(image, (T0 + timedelta(hours=n / 2)).isoformat(), expected=expected, slack_deg=6.0, second=second,
                    found=(loc.pan, loc.tilt) if loc.success else None, inliers=loc.inliers if loc.success else 0,
                    view=loc.view if loc.success else None, keyframe=loc.keyframe if loc.success else None, mono=n * 1800.0)
        results.append(ml.observe(look)["result"])
    # the object is gone again, the snow is still there
    for true in ((x, y) for x in (-2, 6, 10, 14, 22) for y in (-15, -10, -6)):
        loc = localize(ml.m, aligner, after.render(*true, 1.0), prior=true)
        assert loc.view is None or geo.angular_distance((loc.pan, loc.tilt), true) < 3.0, (true, results)


# --------------------------------------------------------------- two processes
def test_undo_and_off_from_the_command_line_survive_a_look_judged_meanwhile(ml, data, worlds, monkeypatch):  # noqa: F811
    name = _learn(ml, worlds[SNOW])
    look = _look(ml, worlds[SNOW], at=9)
    real = ml._unfit

    def slow(*a):
        other = MapLearning(data)
        other.undo(name)
        other.set_enabled(False)
        return real(*a)

    monkeypatch.setattr(ml, "_unfit", slow)
    ml.observe(look)
    state = MapLearning(data).state()
    assert state["enabled"] is False and state["learned"] == [] and state["waiting"] == 0
    assert _files(ml) == []


def test_undo_from_the_command_line_just_before_a_use_is_counted(ml, data, worlds, monkeypatch):  # noqa: F811
    name = _put(ml, worlds[HEAVY], SPOT)
    look = _look(ml, worlds[HEAVY], VIEW, at=9)
    assert look.view == name
    real = ml._used

    def late(seen):
        MapLearning(data).undo(name)
        real(seen)

    monkeypatch.setattr(ml, "_used", late)
    ml.observe(look)
    assert ml.state()["learned"] == [] and not (data / "learned" / f"{name}.npz").exists()


def test_undo_while_an_entry_is_being_added_wins(ml, data, worlds, monkeypatch):  # noqa: F811
    ml.observe(_look(ml, worlds[SNOW]))
    real = ml._same_points

    def slow(*a, **k):
        MapLearning(data).undo_all()
        return real(*a, **k)

    monkeypatch.setattr(ml, "_same_points", slow)
    ml.observe(_look(ml, worlds[SNOW], (SPOT[0] + ASIDE, SPOT[1]), at=1))
    assert MapLearning(data).state()["learned"] == []


def test_two_processes_never_use_one_id_twice(ml, data, worlds):  # noqa: F811
    other = MapLearning(data)
    look = _look(ml, worlds[SNOW])
    ids = [o._new("view", look, SPOT, 30, reason="weak match", usual=1).id for o in (ml, other, ml, other)]
    assert len(set(ids)) == 4


def test_a_change_waits_for_the_other_process(ml, data):  # noqa: F811
    import subprocess
    import sys
    import time

    code = ("import sys, time\nfrom pathlib import Path\nfrom image_guided_ptz.learning import _file_lock\n"
            "with _file_lock(Path(sys.argv[1])):\n    print('held', flush=True)\n    time.sleep(1.0)\n")
    p = subprocess.Popen([sys.executable, "-c", code, str(data / "learned" / learning_mod.LOCK_FILE)], stdout=subprocess.PIPE)
    assert p.stdout.readline().strip() == b"held"
    t0 = time.monotonic()
    ml.set_enabled(False)
    assert time.monotonic() - t0 > 0.5
    p.wait(10)


# ------------------------------------------------------------------- the clock
def test_ten_minutes_are_ten_minutes_even_when_the_clock_is_set(ml, worlds):
    """A computer without a battery clock starts in the past and jumps when it goes online."""
    first = _look(ml, worlds[SNOW], at=0)
    first.mono = 1000.0
    assert ml.observe(first)["result"] == "waiting"
    second = _look(ml, worlds[SNOW], (SPOT[0] + ASIDE, SPOT[1]), at=24)
    second.mono = 1020.0
    ml.observe(second)
    assert ml.state()["learned"] == [], "20 seconds later, whatever the wall clock says"
    second.mono = 1700.0
    assert ml.observe(second)["result"] == "learned"


def test_after_a_restart_the_ten_minutes_count_from_the_start(ml, data, worlds, monkeypatch):  # noqa: F811
    ml.observe(_look(ml, worlds[SNOW], at=0))
    monkeypatch.setattr(MapLearning, "clock", staticmethod(lambda: 50.0))
    again = MapLearning(data)
    look = _look(ml, worlds[SNOW], (SPOT[0] + ASIDE, SPOT[1]), at=24)
    look.mono = 80.0
    again.observe(look)
    assert again.state()["learned"] == []
    look.mono = 700.0
    assert again.observe(look)["result"] == "learned"
