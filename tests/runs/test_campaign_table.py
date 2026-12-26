"""The table of the campaign: rates, the comparison that blocks a release, and the check."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))

import campaign  # noqa: E402

from image_guided_ptz import geometry as geo  # noqa: E402

HEAD = {"src": "abc", "cases": campaign.cases_hash()}


def made_up(good, n=200, *, case="demo", model="camera", first=0, variant="normal", violation=None, statement="hit"):
    """``n`` runs; the first ``n - good`` of them miss."""
    return [{"case": case, "model": model, "variant": variant, "seed": first + i, "says": {statement: i >= n - good},
             "violations": [violation] if violation and i == 0 else [], "reasons": [], "numbers": {"pulses": 20.0 + i % 3},
             "limits": {"place.final_zoom": {"n": 2, "near": 1, "least": 0.01 + i / 1000}}} for i in range(n)]


def table(*runs):
    return campaign.make_table([r for part in runs for r in part], HEAD)


def verdicts(new, ref):
    return [e["verdict"] for e in campaign.judge(new, ref)]


def test_a_rate_shows_what_the_number_of_runs_can_show():
    assert campaign.rate(0, 200) == "0/200 (below 1.9 %)"
    assert campaign.rate(200, 200) == "200/200 (above 98.1 %)"
    assert campaign.rate(190, 200) == "190/200 = 95.0 % (91.0 to 97.3)"


@pytest.mark.parametrize("ref, still, blocks, n", [(198, 188, 187, 200), (190, 175, 174, 200), (160, 137, 136, 200),
                                                   (99, 91, 90, 100)])
def test_a_clear_drop_blocks(ref, still, blocks, n):
    old = table(made_up(ref, n))
    assert verdicts(table(made_up(ref, n)), old) == ["ok"]
    assert verdicts(table(made_up(still, n)), old) != ["BLOCK"]
    assert verdicts(table(made_up(blocks, n)), old) == ["BLOCK"]


def test_a_better_rate_never_blocks():
    assert verdicts(table(made_up(200)), table(made_up(150))) == ["ok"]


def test_a_doubtful_case_is_decided_by_its_repetition():
    old, now = table(made_up(198)), made_up(190)
    entry, = campaign.judge(table(now), old)
    assert entry["verdict"] == "doubt" and "seeds 1000-1799" in entry["why"]
    good = made_up(790, 800, first=1000)
    assert verdicts(table(now, good), old) == ["ok"]
    assert verdicts(table(now, made_up(750, 800, first=1000)), old) == ["BLOCK"]
    assert verdicts(table(now, good[:400]), old) == ["doubt"]  # too few
    # a clear drop is not talked away by more runs
    assert verdicts(table(made_up(180), good), old) == ["BLOCK"]


def test_one_violation_blocks_whatever_the_rates_say():
    now = table(made_up(200, violation="the last pulse was never stopped"))
    for ref in (None, table(made_up(100))):
        block = [e for e in campaign.judge(now, ref) if e["verdict"] == "BLOCK"]
        assert len(block) == 1 and "never stopped" in block[0]["why"]
    assert "VIOLATED: demo camera normal seed 0" in campaign.render(now, None)


def test_the_seeds_that_changed_are_named():
    old = made_up(198)
    now = made_up(198)
    now[0]["says"]["hit"], now[7]["says"]["hit"] = True, False
    entry, = campaign.judge(table(now), table(old))
    assert entry["worse"] == [7] and entry["better"] == [0]
    assert "worse 7; better 0" in campaign.render(table(now), table(old))


def test_other_processors_are_counted_apart():
    now = table(made_up(200), made_up(10, 60, variant="threads4"))
    assert [(r["group"], r["k"], r["n"]) for r in now["rows"]] == [("normal", 200, 200), ("other processors", 10, 60)]


def test_what_is_no_longer_measured_blocks():
    assert "BLOCK" in verdicts(table(made_up(200)), table(made_up(200), made_up(50, 50, case="follow")))


def test_changed_cases_cannot_be_compared():
    old = {**table(made_up(200)), "cases": "other"}
    assert verdicts(table(made_up(200)), old) == ["BLOCK"]


def test_the_least_distance_of_all_runs_is_kept():
    limit = table(made_up(200))["limits"]["demo"]["place.final_zoom"]
    assert limit == {"n": 400, "near": 200, "least": 0.01}
    out = {}
    for least in (None, 0.3, None):  # a decision that never had a finite value has no distance
        campaign._add_limits(out, {"x": {"n": 1, "near": 0, "least": least}})
    assert out == {"x": {"n": 3, "near": 0, "least": 0.3}}


def test_a_run_counts_once_and_a_cut_line_is_done_again(tmp_path):
    runs = made_up(3, 3)
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [*runs, runs[0]]) + '{"case": "de')
    (tmp_path / "campaign.json").write_text(json.dumps(HEAD))
    assert campaign.load_table(tmp_path)["runs"] == {"demo/camera/normal": 3}


def test_the_runs_of_another_machine_are_other_processors(tmp_path):
    here, there = tmp_path / "linux", tmp_path / "mac"
    for folder, src in ((here, "abc"), (there, "abc")):
        folder.mkdir()
        (folder / "campaign.json").write_text(json.dumps({**HEAD, "src": src}))
    (here / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in made_up(5, 5)))
    mac = [{**r, "processor": {"system": "Darwin", "machine": "arm64"}} for r in made_up(4, 5)]
    (there / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mac))
    both = campaign.load_table(here, [there])
    assert [(r["group"], r["k"], r["n"]) for r in both["rows"]] == [("normal", 5, 5), ("other processors", 4, 5)]
    (there / "campaign.json").write_text(json.dumps({**HEAD, "src": "else"}))
    with pytest.raises(SystemExit):
        campaign.load_table(here, [there])


def full_campaign():
    """Every planned run, all good."""
    runs = []
    for case, (_, n, release) in campaign.CASES.items():
        if not release:
            continue
        for _, model, variant, seed in campaign.plan([case], campaign.MODELS, None, ["threads4"]):
            says = {what: True for what, share in campaign.STATEMENTS[case].items() if seed < math.ceil(n * share)}
            runs.append({"case": case, "model": model, "variant": variant, "seed": seed, "says": says, "violations": [],
                         "reasons": [], "numbers": {}, "limits": {}})
    return runs


def _release(tmp_path, spoil=None, name="0.9.0", **head):
    """A src/ and the table of a full campaign on it, beside a reference as good as it."""
    src, tables = tmp_path / "src", tmp_path / "tables"
    src.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    (src / "code.py").write_text("x = 1\n")
    good = {"src": campaign.src_hash(src), "cases": campaign.cases_hash(), **head}
    if not (tables / "reference.json").exists():
        (tables / "reference.json").write_text(json.dumps(campaign.make_table(full_campaign(), {**good, "src": "old"})))
    runs = full_campaign()
    if spoil:
        spoil(runs)
    (tables / f"{name}.json").write_text(json.dumps(campaign.make_table(runs, good)))
    return tables, src


def test_check_accepts_a_full_table_of_exactly_this_code(tmp_path):
    tables, src = _release(tmp_path)
    assert campaign.check(tables, src) == ([], [], "0.9.0.json")
    assert campaign.main(["check", "--tables", str(tables), "--src", str(src)]) == 0
    (src / "__pycache__").mkdir()
    (src / "__pycache__" / "code.pyc").write_bytes(b"1")  # what Python leaves there does not count
    assert campaign.check(tables, src)[0] == []
    (src / "code.py").write_text("x = 2\n")
    assert "no table" in campaign.check(tables, src)[0][0]
    assert campaign.main(["check", "--tables", str(tables), "--src", str(src)]) == 1


def test_check_does_not_accept_the_reference_as_the_table(tmp_path):
    tables, src = _release(tmp_path, name="reference")
    assert "no table" in campaign.check(tables, src)[0][0]


def without(runs, **what):
    """Take the runs with these values away."""
    runs[:] = [r for r in runs if any(r[k] != v for k, v in what.items())]


def test_check_refuses_a_violation(tmp_path):
    problems, *_ = campaign.check(*_release(tmp_path, lambda runs: runs[0]["violations"].append("the camera left the map")))
    assert len(problems) == 1 and "left the map" in problems[0]


def test_check_refuses_a_missing_run(tmp_path):
    problems, *_ = campaign.check(*_release(tmp_path, lambda runs: without(runs, case="demo", model="motor", seed=199)))
    assert problems == ["demo motor, normal: 199 of 200 runs"]


def test_check_refuses_a_table_without_another_processor(tmp_path):
    problems, *_ = campaign.check(*_release(tmp_path, lambda runs: without(runs, variant="threads4")))
    assert "demo camera, other processors: 0 of 67 runs" in problems
    released = sum(release for *_, release in campaign.CASES.values())
    assert sum("other processors: 0 of" in p for p in problems) == 2 * released


@pytest.mark.parametrize("left", [0, 3, 31])
@pytest.mark.parametrize("reference", ["full", "with the same gap"])
def test_check_refuses_a_statement_that_lost_its_runs(tmp_path, left, reference):
    """The runs are all there, but most of them end before they say it."""
    what = "the next spot completes the table"

    def silent(runs):
        for r in runs:
            if r["case"] == "spots" and r["variant"] == "normal" and r["seed"] >= left:
                r["says"].pop(what, None)

    if reference != "full":  # the plan notices it without the reference
        _release(tmp_path, silent, name="reference")
    problems, *_ = campaign.check(*_release(tmp_path, silent))
    assert f'spots camera, normal: only {left} runs say "{what}", at least 32 should' in problems


def test_fewer_runs_of_a_statement_than_in_the_reference_block():
    old = table(made_up(200))
    assert verdicts(table(made_up(160, 160)), old) == ["ok"]
    entry, = campaign.judge(table(made_up(159, 159)), old)
    assert entry["verdict"] == "BLOCK" and "159 runs only" in entry["why"]
    other = table(made_up(200), made_up(60, 60, variant="threads4"))
    assert verdicts(old, other) == ["ok", "BLOCK"]


def test_check_compares_with_the_reference_again(tmp_path):
    """A table says nothing about itself: the comparison is made when it is checked."""

    def worse(runs):
        for r in [r for r in runs if (r["case"], r["model"], r["variant"]) == ("demo", "motor", "normal")][:15]:
            r["says"]["hit"] = False

    problems, *_ = campaign.check(*_release(tmp_path, worse))
    assert len(problems) == 1 and problems[0].startswith("BLOCK: demo motor hit clear drop")


def test_check_does_not_pass_without_a_reference(tmp_path):
    tables, src = _release(tmp_path)
    (tables / "reference.json").rename(tmp_path / "away.json")
    assert campaign.check(tables, src)[0] == ["no reference.json: no rate was compared with anything"]


def test_a_case_the_reference_lacks_is_named(tmp_path, capsys):
    tables, src = _release(tmp_path, lambda runs: without(runs, case="demo"), name="reference")
    _release(tmp_path)
    args = ["check", "--tables", str(tables), "--src", str(src)]
    problems, said, _ = campaign.check(tables, src)
    assert len(problems) == 1 and problems[0].startswith("demo: the reference has nothing to compare with") and not said
    assert campaign.main(args) == 1
    # with the reason in the reference it does not stand against the release, but a person has to read the rates
    ref = json.loads((tables / "reference.json").read_text())
    (tables / "reference.json").write_text(json.dumps({**ref, "left_out": {"demo": "always the same run"}}))
    capsys.readouterr()
    assert campaign.main(args) == 0
    out = capsys.readouterr().out
    assert "demo was NOT compared (always the same run)" in out and "hit, camera, normal: 200/200" in out
    assert "Not compared: 1 case(s)" in out


def test_a_case_is_left_out_of_a_reference_only_with_a_reason_and_without_runs(tmp_path):
    (tmp_path / "campaign.json").write_text(json.dumps(HEAD))
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in made_up(5, 5)))
    save = ["table", str(tmp_path), "--save", str(tmp_path / "reference.json"), "--leave-out"]
    for wrong in ("demo=has runs", "home", "nonsense=x"):
        with pytest.raises(SystemExit):
            campaign.main([*save, wrong])
    assert campaign.main([*save, "home=cannot"]) == 0
    assert json.loads((tmp_path / "reference.json").read_text())["left_out"] == {"home": "cannot"}


def test_a_changed_case_is_noticed(tmp_path, monkeypatch):
    text = Path(campaign.__file__).read_text()
    copy = tmp_path / "campaign.py"

    def after(old, new):
        assert text.count(old) >= 1
        copy.write_text(text.replace(old, new, 1))
        return campaign.cases_hash(copy)

    now = campaign.cases_hash()
    assert after("rng.uniform(150.0, 177.5)", "rng.uniform(150.0, 170.0)") != now
    assert after('"demo": (case_demo, 200, True)', '"demo": (case_demo, 100, True)') != now
    assert after("# what was drawn is a pixel", "# that was drawn, a pixel") == now  # a comment
    monkeypatch.setattr(campaign, "MAP_ERROR_MAX_DEG", 60.0)
    assert campaign.cases_hash() != now
    monkeypatch.undo()
    assert after('EASY = {"seed": 3', 'EASY = {"seed": 4') == now  # the runs of tests/runs
    assert after("def wilson(", "def wilson2(") == now  # the table
    tables, src = _release(tmp_path, cases="older")
    assert any("other cases" in p for p in campaign.check(tables, src)[0])


def test_every_release_case_has_its_statements():
    assert set(campaign.STATEMENTS) == {c for c, (*_, release) in campaign.CASES.items() if release}


def test_the_plan_has_every_case_early_and_every_third_seed_on_another_processor():
    runs = campaign.plan(["demo", "home"], campaign.MODELS, list(range(6)), ["a", "b"])
    assert len(runs) == len(set(runs)) == 2 * 2 * (6 + 2)
    assert {r[0] for r in runs[:8]} == {"demo", "home"}
    assert {(r[2], r[3]) for r in runs if r[2] != "normal"} == {("a", 0), ("b", 3)}
    assert campaign.variants_here("arm64") == ["threads4"]
    assert "old_cpu" in campaign.variants_here("x86_64")


def test_the_watch_sees_a_missing_stop_and_a_camera_outside_the_map(tmp_path):
    from types import SimpleNamespace

    def one_view(pan):
        return SimpleNamespace(keyframes=[SimpleNamespace(pan=pan, tilt=-8.0)], hfov=lambda: 4.0, vfov=lambda: 4.0)

    run = campaign.Run(tmp_path, 0)
    rig, watch = run.rig()
    rig.driver.pulse(pan=1, duration_ms=500)
    assert watch.close() == []
    rig, watch = run.rig()
    watch.stay_in(one_view(0.0))
    rig.driver.pulse(pan=1, duration_ms=2000)
    assert ["left the map" in v for v in watch.close()] == [True]
    rig, watch = run.rig()
    rig.sim_camera.start_motion(0.0, 1.0, 0.0, 0.0, 1.0)
    assert watch.close() == ["the last pulse was never stopped"]


def test_arrived_somewhere_else_is_a_violation(tmp_path):
    run = campaign.Run(tmp_path, 0)
    rig, _ = run.rig()
    run.arrived("home", rig, (2.0, -8.0), promised_deg=1.0)
    assert run.violations == []
    run.arrived("home", rig, (4.0, -8.0), promised_deg=1.0)
    assert len(run.violations) == 1 and "4.0 deg off" in run.violations[0]


def test_a_drive_is_judged_by_what_the_map_shows_at_its_goal(tmp_path):
    """Seed 77: the whole map 3.6 deg beside the true direction, the drive ended where the map says."""
    run = campaign.Run(tmp_path, 0)
    views = [SimpleNamespace(id=0, pan=-20.0, tilt=-8.0), SimpleNamespace(id=1, pan=20.0, tilt=-8.0)]
    m = SimpleNamespace(keyframes=views, width=640, height=360, focal_wide_px=360.0)
    run.looked = [(-20.0, -8.0), (23.6, -8.0)]
    assert campaign._as_mapped(run, m, (18.0, -9.0)) == pytest.approx((21.6, -9.0))
    assert campaign._as_mapped(run, m, (-18.0, -9.0)) == pytest.approx((-18.0, -9.0))


def test_a_crash_is_a_violation_and_not_the_end(tmp_path, monkeypatch):
    def broken(run):
        raise KeyError("pose")

    monkeypatch.setitem(campaign.CASES, "demo", (broken, 1, True))
    out = campaign.run_case("demo", 0, tmp_path)
    assert len(out["violations"]) == 1 and out["violations"][0].startswith("crash: KeyError")


def test_an_error_the_package_turned_into_a_text_is_still_a_crash(tmp_path, monkeypatch):
    from image_guided_ptz.stages import places
    from image_guided_ptz.settle import NotSettled

    def case(error):
        def run_it(run):
            try:
                raise error
            except Exception as exc:  # noqa: BLE001 - as PlaceRunner.visit does
                run.refused("visit", places.describe_exception(exc))
        return run_it

    before = places.describe_exception
    for error, crashes in ((IndexError("list index out of range"), 1), (ValueError("not from the package"), 1),
                           (NotSettled("no rest"), 0), (places.PlaceError("no detail there"), 0), (NotSettled(""), 1)):
        monkeypatch.setitem(campaign.CASES, "demo", (case(error), 1, True))
        out = campaign.run_case("demo", 0, tmp_path)
        assert len(out["violations"]) == crashes, (error, out["violations"])
    assert places.describe_exception is before


def test_a_raise_in_the_package_is_a_refusal_and_a_broken_line_is_none():
    from image_guided_ptz.drivers.base import validate_pulse
    from image_guided_ptz.places import slugify

    def error_of(call):
        with pytest.raises(Exception) as caught:
            call()
        return caught.value

    assert campaign.is_refusal(error_of(lambda: slugify("...")))
    assert not campaign.is_refusal(error_of(lambda: slugify(None)))  # breaks on a line without ``raise``
    assert not campaign.is_refusal(error_of(lambda: validate_pulse(1.0, 0.0, 0.0, 99999, 2000)))


def drawn_at_the_edge(noted, looked, camera, clicked_beside=0.0):
    """A place drawn 5 deg left of the middle of one map view; the camera then looks at ``camera``."""
    size, focal = (640, 360), 360.0
    run = campaign.Run(Path("unused"), 0)
    run.looked = [looked]
    view = SimpleNamespace(id=0, pan=noted[0], tilt=noted[1])
    m = SimpleNamespace(width=size[0], height=size[1], keyframes=[view], focal_wide_px=focal)
    rig = SimpleNamespace(sim_camera=SimpleNamespace(true_pose=lambda: (*camera, 1.0),
                                                     params=SimpleNamespace(focal_wide=focal)))
    wish = (noted[0] - 5.0, noted[1])
    u, v = geo.direction_to_pixel(geo.direction(wish[0] + clicked_beside, wish[1]), noted, focal, *size)
    target = {"anchor": (u / size[0], v / size[1]), "ref_keyframe": 0}
    campaign._map_error(run, m)
    _, share = campaign._shows_the_spot(run, rig, m, target, wish, 0.5)
    return run, share


def test_an_error_of_the_map_alone_is_counted_but_no_violation():
    """Seed 11: the map 2.3 deg off, the place shows what was drawn."""
    run, share = drawn_at_the_edge((41.5, -8.0), (43.8, -8.0), camera=(38.8, -8.0))
    assert run.violations == [] and share < 0.001
    assert run.says["map within 1 deg at every view"] is False
    assert run.numbers["map_error_max_deg"] == pytest.approx(2.3, abs=0.03)
    assert run.numbers["place_off_wish_deg"] == pytest.approx(2.3, abs=0.03)


@pytest.mark.parametrize("looked, camera", [
    ((41.5, -8.0), (38.5, -8.0)),  # a true map, the camera 2 deg beside the spot
    ((43.8, -8.0), (36.5, -8.0)),  # the wished direction exactly, but not what was drawn
])
def test_a_place_that_shows_the_wrong_spot_is_a_violation(looked, camera):
    run, _ = drawn_at_the_edge((41.5, -8.0), looked, camera)
    assert len(run.violations) == 1 and run.violations[0].startswith("place: said to be there")


def test_a_spot_the_package_took_beside_the_click_is_a_violation():
    """The camera shows the saved spot exactly, but that is 8 deg beside the drawn one."""
    run, _ = drawn_at_the_edge((41.5, -8.0), (41.5, -8.0), camera=(44.5, -8.0), clicked_beside=8.0)
    assert len(run.violations) == 1 and "beside the drawn one" in run.violations[0]


def test_a_map_far_beside_the_truth_is_a_violation_and_no_rate():
    run = campaign.Run(Path("unused"), 0)
    m = SimpleNamespace(keyframes=[SimpleNamespace(id=0, pan=0.0, tilt=0.0), SimpleNamespace(id=1, pan=30.0, tilt=0.0)])
    run.looked = [(0.0, 0.0), (35.9, 0.0)]
    campaign._map_error(run, m)
    assert run.violations == []
    run.looked = [(0.0, 0.0), (39.0, 0.0)]
    campaign._map_error(run, m)
    assert len(run.violations) == 1 and "9.0 deg beside" in run.violations[0]
