from __future__ import annotations

import math
from datetime import datetime

import pytest

from image_guided_ptz.mapping import KeyframeMap
from image_guided_ptz.places import (
    Place,
    PlaceStore,
    due_places,
    in_window,
    parse_window,
    rect_on_image,
    rect_on_overview,
    render_overview,
    seconds_until_due,
    slugify,
    zoom_for_extent,
)

from test_goto_benchmark import sim_map  # noqa: F401 - module-scoped sim map fixture


def _place(slug: str, interval: float | None = 60.0, window=None) -> Place:
    return Place(name=slug, slug=slug, pan=0.0, tilt=0.0, zoom=1.0, reference=f"places/{slug}.jpg",
                 wide_reference=f"places/{slug}_wide.jpg", interval_s=interval, window=window)


def test_slugify():
    assert slugify("Tür Süd") == "tuer-sued"
    assert slugify("  Mast/Spitze #2 ") == "mast-spitze-2"
    for bad in ("", "  ", "///", "../"):
        with pytest.raises(ValueError):
            slugify(bad)


def test_window_parsing_and_wrap():
    assert parse_window("07:30-16:00") == ["07:30", "16:00"]
    assert parse_window("") is None and parse_window(None) is None
    with pytest.raises(ValueError):
        parse_window("25:00-26:00")
    day = datetime(2026, 12, 2, 12, 0)
    assert in_window(["07:30", "16:00"], day)
    assert not in_window(["07:30", "16:00"], day.replace(hour=17))
    assert in_window(["22:00", "02:00"], day.replace(hour=23)) and in_window(["22:00", "02:00"], day.replace(hour=1))
    assert not in_window(["22:00", "02:00"], day)


def test_due_order_and_failed_attempt_counts():
    places = [_place("a", 60), _place("b", 120), _place("c", None), _place("d", 60, ["00:00", "00:01"])]
    st = {"last_attempt": {}, "last_ok": {}}
    noon = datetime(2026, 12, 2, 12, 0)
    assert [p.slug for p in due_places(places, st, 1000.0, noon)] == ["a", "b"]  # c: on demand, d: out of window
    st["last_attempt"] = {"a": 900.0, "b": 700.0}
    # a is 40 s overdue, b 180 s: the longer overdue first
    assert [p.slug for p in due_places(places, st, 1000.0, noon)] == ["b", "a"]
    st["last_attempt"] = {"a": 990.0, "b": 990.0}
    assert due_places(places, st, 1000.0, noon) == []
    assert seconds_until_due(places, st, 1000.0, noon) == pytest.approx(50.0)


def test_store_roundtrip(tmp_path):
    store = PlaceStore(tmp_path)
    store.upsert(_place("a"))
    store.upsert(_place("b"))
    store.upsert(_place("a", 30))
    assert [p.slug for p in store.load()] == ["b", "a"] and store.get("a").interval_s == 30
    store.update("a", dwell_s=3.0, window=["07:00", "09:00"])
    assert store.get("a").dwell_s == 3.0
    with pytest.raises(ValueError):
        store.update("a", pan=5.0)
    store.remove("b")
    assert [p.slug for p in store.load()] == ["a"]
    with pytest.raises(KeyError):
        store.get("b")


def test_zoom_for_extent():
    f, W, H = 1239.0, 800, 448
    hfov = 2 * math.degrees(math.atan(W / 2 / f))
    vfov = 2 * math.degrees(math.atan(H / 2 / f))
    assert zoom_for_extent(hfov, vfov, f, W, H, 8) == pytest.approx(1.0)
    z = zoom_for_extent(hfov / 2.3, vfov / 2.3, f, W, H, 8)
    assert z == pytest.approx(2.3, rel=0.03)
    # a rectangle taller than the frame aspect: the height decides (whole rectangle in view)
    assert zoom_for_extent(hfov / 2.3, vfov / 1.9, f, W, H, 8) == pytest.approx(1.9, rel=0.03)
    assert zoom_for_extent(0.5, 0.5, f, W, H, 7.8) == 7.8


def test_rect_on_image_matches_the_hand_estimate(sim_map):  # noqa: F811
    map_dir, _ = sim_map
    m = KeyframeMap.load(map_dir)
    # a user's rectangle on the home view (fractions measured on a screenshot)
    t = rect_on_image((0.097, 0.336, 0.536, 0.847), (0.0, -8.0), 1.0, m, 10.0)
    assert t.anchor == pytest.approx((0.3165, 0.5915))
    assert t.pan < 0 and t.tilt < -8.0  # left of and below the image centre
    # the zoom at which the whole rectangle fits: by its width ~2.3, by its height ~2.0
    assert 1.8 < t.zoom < 2.1


def test_overview_index_resolves_through_the_source_keyframe(sim_map):  # noqa: F811
    map_dir, _ = sim_map
    m = KeyframeMap.load(map_dir)
    img, index, g = render_overview(m, px_per_deg=6.0)
    assert img.shape[:2] == index.shape == (g.height, g.width)
    assert (index >= 0).mean() > 0.5
    kf = m.keyframes[2]
    x, y = g.pixel(kf.pan, kf.tilt)
    assert index[int(y), int(x)] == kf.id  # a keyframe centre comes from that keyframe
    # rectangle around that centre, a quarter of the frame wide -> zoom ~4 (capped), anchor ~centre
    wpx = m.hfov() / 4 * g.px_per_deg / math.cos(math.radians(kf.tilt))
    hpx = m.vfov() / 4 * g.px_per_deg
    t = rect_on_overview((x - wpx / 2, y - hpx / 2, x + wpx / 2, y + hpx / 2), g, index, m, 10.0)
    assert t.ref_kind == "keyframe" and t.ref_keyframe == kf.id
    assert t.anchor == pytest.approx((0.5, 0.5), abs=0.02)
    assert t.zoom == pytest.approx(4.0, rel=0.08)
    assert (t.pan, t.tilt) == pytest.approx((kf.pan, kf.tilt), abs=0.3)


def _at_pose(m, pan, tilt):
    from image_guided_ptz.places import target_from_pose

    return target_from_pose(m, pan, tilt, 1.0)


def test_the_map_warning_comes_from_the_map_not_from_a_fixed_pan(sim_map):  # noqa: F811
    """It used to warn at every pan below -100 deg, a limit measured on one camera."""
    map_dir, _ = sim_map
    m = KeyframeMap.load(map_dir)
    # the same sound map, turned: its origin (the view the setup started at) lies elsewhere
    for kf in m.keyframes:
        kf.pan -= 130.0
        if kf.dr_pan is not None:
            kf.dr_pan -= 130.0
    kf = m.keyframes[0]
    assert kf.pan < -100
    assert _at_pose(m, kf.pan, kf.tilt).warnings == []


def test_a_target_where_views_were_misplaced_warns(sim_map):  # noqa: F811
    map_dir, _ = sim_map
    m = KeyframeMap.load(map_dir)
    kf = m.keyframes[0]
    assert _at_pose(m, kf.pan, kf.tilt).warnings == []
    far = max(m.keyframes, key=lambda k: abs(k.pan - kf.pan))
    # a view taken next to ``kf`` that the map put 90 deg away
    lost = m.add(m.image(kf), m.features(kf), kf.pan + 90.0, kf.tilt, dr_pan=kf.pan + 1.0, dr_tilt=kf.tilt)
    try:
        near = _at_pose(m, kf.pan, kf.tilt).warnings
        assert len(near) == 1 and "misplaced" in near[0], near
        t = rect_on_image((0.4, 0.4, 0.6, 0.6), (kf.pan, kf.tilt), 1.0, m, 10.0)
        assert len(t.warnings) == 1 and "misplaced" in t.warnings[0], t.warnings
        assert abs(far.pan - kf.pan) > 1.2 * m.hfov()
        assert _at_pose(m, far.pan, far.tilt).warnings == []  # elsewhere the map is sound
    finally:
        (map_dir / lost.image).unlink()  # the map fixture is shared
        (map_dir / lost.features).unlink()


def test_zoom_rounding_note_only_when_a_zoom_was_asked_and_the_place_stayed_wide():
    from image_guided_ptz.stages.places import zoom_rounding_note

    note = zoom_rounding_note(1.087, 1.0)
    assert note is not None and "1.00×" in note and "1.09×" in note and "13 %" in note
    assert zoom_rounding_note(1.0, 1.0) is None  # a wide place was asked for
    assert zoom_rounding_note(1.04, 1.0) is None  # below the zoom gate of creation
    assert zoom_rounding_note(1.9, 1.75) is None  # zoomed, only a little wider
    assert zoom_rounding_note(None, 1.0) is None  # saved from the current view: nothing requested
