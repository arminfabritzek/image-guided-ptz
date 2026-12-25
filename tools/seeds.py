"""Run tests with many seeds of chance: does a test pass, or did it only have luck?

    python tools/seeds.py [TEST ...] [--seeds 0-99] [--models camera,motor] [--jobs 6] [-- PYTEST OPTIONS]

One pytest process per seed and end-stop model, with PTZ_TEST_SEED and PTZ_SIM_END_STOP set, at
low priority. One line per failing (test, seed, model); ends with 1 if there is one. Without a
test: tests/gate. Seed 0 is what every push runs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def failures(report: Path) -> Iterator[tuple[str, str]]:
    """(test, first line of the reason) of a JUnit report."""
    for case in ET.parse(report).iter("testcase"):
        for kind in ("failure", "error"):
            found = case.find(kind)
            if found is not None:
                reason = (found.get("message") or kind).splitlines()[0]
                yield f"{case.get('classname')}::{case.get('name')}", reason[:160]
                break


def run(tests: list[str], seed: int, model: str, options: list[str]) -> tuple[int, list[tuple[str, str]]]:
    """Number of tests that ran, and those that failed."""
    with tempfile.TemporaryDirectory(prefix="igp-seeds-", ignore_cleanup_errors=True) as tmp:
        report = Path(tmp) / "report.xml"
        env = {**os.environ, "PTZ_TEST_SEED": str(seed), "PTZ_TEST_SEED_ASKED": str(seed), "PTZ_SIM_END_STOP": model,
               "OPENBLAS_NUM_THREADS": "1",
               "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))}
        done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}",
                               f"--basetemp={Path(tmp) / 'work'}", *options, *tests],
                              cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        if done.returncode not in (0, 1) or not report.exists():  # nothing found, wrong option, crash
            last = done.stdout.strip().splitlines()[-1:] or ["no output"]
            return 0, [("pytest", f"ended with {done.returncode}: {last[0]}"[:160])]
        return sum(1 for _ in ET.parse(report).iter("testcase")), list(failures(report))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    options = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="*", default=["tests/gate"])
    ap.add_argument("--seeds", type=parse_seeds, default=parse_seeds("0-99"))
    ap.add_argument("--models", default="camera,motor")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    todo = [(seed, model) for seed in args.seeds for model in args.models.split(",")]
    ran = bad = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = {pool.submit(run, args.tests, seed, model, options): (seed, model) for seed, model in todo}
        try:
            for job in as_completed(jobs):
                n, failed = job.result()
                ran, bad = ran + n, bad + len(failed)
                for test, reason in failed:
                    print(f"{test}  seed {jobs[job][0]}  {jobs[job][1]}  {reason}", flush=True)
        except KeyboardInterrupt:
            pool.shutdown(cancel_futures=True)
            raise
    print(f"{len(todo)} runs, {ran} tests, {bad} failed")
    return int(bad > 0)


if __name__ == "__main__":
    if hasattr(os, "nice"):
        os.nice(max(0, 15 - os.nice(0)))
    sys.exit(main())
