#!/usr/bin/env python3
"""Shows that every replay case is red on the code before its repair and green now.

    PYTHONPATH=src python tests/replay/prove.py [--dir FOLDER]

Unpacks ``src/`` as it was before each repair (``git archive``, no checkout, needs the full
history) and runs the case against it. The reason of the red run is printed: it must be the
fault, not a missing function."""

from __future__ import annotations

import argparse
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXED_IN = re.compile(r"^def (test_\w+)\(.*?\n    \"\"\"fixed in ([0-9a-f]{7})\.", re.M | re.S)


def cases() -> list[tuple[str, str]]:
    out = []
    for path in sorted(HERE.glob("test_*.py")):
        text = path.read_text(encoding="utf-8")
        found = FIXED_IN.findall(text)
        if len(found) != len(re.findall(r"^def test_", text, re.M)):
            sys.exit(f"{path.name}: a case does not say in which commit it was fixed")
        out += [(f"{path.name}::{name}", commit) for name, commit in found]
    return out


def run(case: str, src: Path) -> tuple[int, int, str]:
    """(passed, failed, first reason) of one case against a source tree. Without the conftest of
    the suite: old code has no stand-in to switch off."""
    p = subprocess.run([sys.executable, "-m", "pytest", "--noconftest", "-p", "no:cacheprovider", "--tb=line", "-q",
                        str(HERE / case)], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(src)},
                       capture_output=True, text=True)
    text = p.stdout + p.stderr
    n = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|error)", text)}
    why = re.search(r"^E +(.*)$", text, re.M)
    if not n:  # a quiet run prints dots only
        dots = re.search(r"^([.F]+) +\[100%\]$", text, re.M)
        n = {"passed": dots.group(1).count("."), "failed": dots.group(1).count("F")} if dots else {"error": 1}
    return n.get("passed", 0), n.get("failed", 0) + n.get("error", 0), why.group(1)[:110] if why else ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=None, help="where to unpack the old code (default: a new temporary folder)")
    where = ap.parse_args().dir or Path(tempfile.mkdtemp(prefix="igp-replay-"))
    wrong = 0
    print("| Case | Fixed in | Before | Now | Reason before |\n|---|---|---|---|---|")
    for case, commit in cases():
        old = where / commit
        if not (old / "src").is_dir():
            old.mkdir(parents=True, exist_ok=True)
            tar = subprocess.run(["git", "archive", f"{commit}^", "src"], cwd=ROOT, capture_output=True).stdout
            if not tar:
                sys.exit(f"The code before {commit} is not in this repository: the proof needs the history of the "
                         "development repository. The cases themselves run with pytest tests/replay.")
            tarfile.open(fileobj=io.BytesIO(tar)).extractall(old, filter="data")
        ok_old, bad_old, why = run(case, old / "src")
        ok_new, bad_new, _ = run(case, ROOT / "src")
        fault = bad_old > 0 and ok_old == 0 and bad_new == 0 and not re.match(r"(Import|Attribute|Type)Error|tape\.NotRec", why)
        wrong += not fault
        print(f"| `{case.split('::')[1]}` | {commit} | {bad_old} of {ok_old + bad_old} red | "
              f"{ok_new} of {ok_new + bad_new} green | {why.replace('|', '/')} |{'' if fault else ' **NOT PROVEN**'}", flush=True)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
