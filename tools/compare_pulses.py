#!/usr/bin/env python3
"""Compare what two test runs did to the camera (``pytest --pulses FILE``), test by test.

    python3 tools/compare_pulses.py mac.jsonl linux.jsonl
    python3 tools/compare_pulses.py --all FOLDER    # files named MODEL-MACHINE: all of one model against each other

Files of a parallel run (FILE.gw0, FILE.gw1, ...) are found by FILE. A shared fixture that
moves the camera has a line of its own.

Different is: the outcome of a test, the number, order, axis or direction of the pulses, the
Stop calls, how a session ended, and a saved place (0.01 deg, zoom 0.001). A pulse whose length
differs is different too, with one exception: pulse lengths are rounded to whole milliseconds,
so the last digit of a processor can turn one. If a test differs only by single milliseconds,
it is listed apart and is no fault of the package; the test's value lies on a rounding step.

Exit code 1 on any difference, with --at-least also on too few tests; 2 with --all if only files are
missing; 0 if there is no difference or only single milliseconds."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

# Only the outcome of these is compared: what they do depends on the load of the machine.
LEFT_OUT = {
    "test_api_listener_busy_pose_and_thread_stop": "a patrol in a thread is stopped at any moment",
    "test_web_page_create_goto_patrol_stop": "requests come from server threads",
    "test_follow_api_starts_when_free_refuses_when_busy_and_goes_home_when_lost": "follows in a thread",
}


def load(name: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(glob.glob(glob.escape(name)) + glob.glob(glob.escape(name) + ".gw*")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                if out.setdefault(e["test"], e) != e:
                    sys.exit(f"{path}: {e['test']} was built differently by two workers of the same run")
    if not out:
        sys.exit(f"nothing in {name}")
    return out


def left_out(test: str) -> str | None:
    return LEFT_OUT.get(test.split("::")[-1].split("[")[0])


def single_ms(a: list, b: list) -> bool:
    """The same pulses and Stop calls, some of them one millisecond apart."""
    return len(a) == len(b) and all(
        x == y or ("stop" not in (x, y) and x[:3] == y[:3] and abs(x[3] - y[3]) == 1) for x, y in zip(a, b))


def differences(a: dict, b: dict) -> tuple[list[str], bool]:
    """What differs, and whether it is nothing but single milliseconds."""
    out = []
    if a["outcome"] != b["outcome"]:
        out.append(f"outcome {a['outcome']} / {b['outcome']}")
    if left_out(a["test"]):
        return out, False
    for key, what in (("ends", "end of session"), ("places", "saved places")):
        if a[key] != b[key]:
            i = next((i for i, (x, y) in enumerate(zip(a[key], b[key])) if x != y), min(len(a[key]), len(b[key])))
            out.append(f"{what} {i + 1}: {a[key][i:i + 1]} / {b[key][i:i + 1]}")
    pa, pb = a["pulses"], b["pulses"]
    only_ms = not out and pa != pb and single_ms(pa, pb)
    if pa != pb:
        i = next((i for i, (x, y) in enumerate(zip(pa, pb)) if x != y), min(len(pa), len(pb)))
        out.append(f"{len(pa)} / {len(pb)} pulses and stops, first difference at {i + 1}: "
                   f"{pa[i] if i < len(pa) else 'end'} / {pb[i] if i < len(pb) else 'end'}")
    return out, only_ms


def compare_all(folder: str, expected: list[str] | None = None, at_least: int = 0) -> int:
    """Every file of an end-stop model against the first one of that model. A missing file is an
    error, but what is there is compared all the same: a machine that never started (GitHub has
    few Macs) then reads differently from two machines that disagree. Ends with 1 when two
    disagree, with 2 when only files are missing. ``expected``: names of the machines.
    ``at_least``: ends with 1 as well when a file has fewer tests; two machines that both ran
    almost nothing agree, and that proves nothing."""
    there = Path(folder)
    names = sorted({str(p).partition(".gw")[0] for p in there.iterdir()}) if there.is_dir() else []
    models: dict[str, list[str]] = {}
    for name in names:
        models.setdefault(Path(name).name.partition("-")[0], []).append(name)
    counts = [len(v) for v in models.values()]
    wanted = {f"{model}-{machine}" for model in ("camera", "motor") for machine in expected or ()}
    absent = sorted(wanted - {Path(n).name for n in names})
    missing = bool(absent) or sorted(models) != ["camera", "motor"] or min(counts) < 2 or min(counts) != max(counts)
    worst = 0
    for first, *others in models.values():
        for other in others:
            print(f"== {Path(first).name} / {Path(other).name}")
            worst = max(worst, compare(first, other))
    for name in names:
        tests = sum(1 for t in load(name).values() if t["outcome"] != "built")  # without the shared fixtures
        if tests < at_least:
            print(f"{Path(name).name}: only {tests} tests, at least {at_least} are expected")
            worst = 1
    if missing:
        print(f"files are missing: {', '.join(absent) or 'compare the list'}; there are {[Path(n).name for n in names]}")
        print("the others DIFFER or are too short" if worst else "nothing is proven about the missing ones; no difference in the others")
        return worst or 2
    return worst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", metavar="FOLDER")
    ap.add_argument("--expect", metavar="NAMES", help="with --all: machines that must be there, for example a,b")
    ap.add_argument("--at-least", metavar="N", type=int, default=0, help="with --all: tests every file must have")
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    if len(args.files) != (0 if args.all else 2):
        ap.error("two files, or --all FOLDER")
    if args.all:
        return compare_all(args.all, args.expect.split(",") if args.expect else None, args.at_least)
    return compare(*args.files)


def compare(name_a: str, name_b: str) -> int:
    a, b = load(name_a), load(name_b)
    both = [t for t in a if t in b]
    different, rounding = 0, []
    for t in both:
        found, only_ms = differences(a[t], b[t])
        if only_ms:
            rounding.append(f"{t}\n  {'; '.join(found)}")
        elif found:
            different += 1
            print(f"{t}\n  {'; '.join(found)}")
    if rounding:
        print(f"-- {len(rounding)} test(s) with single milliseconds on a rounding step, not counted:")
        print("\n".join(rounding))
    only = len(a) + len(b) - 2 * len(both)
    skipped = sorted({t.split("::")[-1] for t in both if left_out(t)})
    if skipped:
        print(f"-- only the outcome compared: {', '.join(f'{t} ({left_out(t)})' for t in skipped)}")
    pulses = sum(x != "stop" for t in both for x in a[t]["pulses"])
    print(f"{len(both)} tests in both ({only} in one only), {pulses} pulses, "
          f"{sum(x == 'stop' for t in both for x in a[t]['pulses'])} stops, {sum(len(a[t]['ends']) for t in both)} sessions, "
          f"{sum(len(a[t]['places']) for t in both)} saved places: "
          + (f"{different} tests differ" if different else "identical" if not only else "no difference"))
    return 1 if different or only else 0


if __name__ == "__main__":
    sys.exit(main())
