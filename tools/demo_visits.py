"""The demo of an installed package, a few times: does it work for a new user?

    python tools/demo_visits.py [--seeds 1,2,3]

Runs the command ``image-guided-ptz demo --once`` for each seed of chance, with the package this
Python has installed, and looks at the simulated camera afterwards. The pictures are matched for
real, so a hit is a rate (docs/campaign/README.md, ``demo``) and one run decides nothing:

- a hit, and the camera shows the place: counts;
- a place refused with a reason, or a visit that says "missed": honest, does not count;
- "hit" beside the place, a map far beside the truth, anything that broke (also where the package turns
  it into "missed"), or an end without a reason: ends with 1 at once.

Ends with 0 when at least one visit hit. The rules are those of the campaign (tools/campaign.py)."""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # also with python -I

import campaign  # noqa: E402


def judge(code: int, said: str, wrong: list[str]) -> str:
    """"hit", "honest" or what is wrong. ``wrong``: what the campaign's rules found."""
    if wrong:
        return "; ".join(wrong)
    hit, missed = "visit to Gate: hit" in said, "visit to Gate: missed" in said
    if code == 0 and hit:
        return "hit"
    if code != 0 and (missed and not hit or re.search(r"^image-guided-ptz: \w+: \S", said, re.M)):
        return "honest"
    return f"exit {code} without a hit, a miss or a refusal with a reason"


def visit(seed: int, folder: Path) -> tuple[int, str, campaign.Run]:
    """One run of the command: exit code, what it printed, and the run with what the camera really did."""
    from image_guided_ptz import cli, demo
    from image_guided_ptz.mapping import KeyframeMap
    from image_guided_ptz.places import PlaceStore

    run = campaign.Run(folder, seed)
    rigs: list[Any] = []
    results: list[dict[str, Any]] = []
    make, build, go = demo.sim_rig, demo.build, demo.visit_once

    def kept() -> Any:
        rigs.append(make())
        return rigs[-1]

    def built(data: Path) -> None:
        try:
            build(data)
        except Exception as exc:
            run.violations.append(f"no map: {type(exc).__name__}: {exc}"[:300])
            raise

    def noted(data: Path) -> dict[str, Any]:
        try:
            results.append(go(data))
        except Exception as exc:
            run.crashed(exc)  # the command prints it and ends with 1, whatever it was
            raise
        return results[-1]

    os.environ["PTZ_TEST_SEED"] = str(seed)
    demo.sim_rig, demo.build, demo.visit_once = kept, built, noted
    said = io.StringIO()
    try:
        with (contextlib.redirect_stdout(said), contextlib.redirect_stderr(said), campaign.crashes_seen(run),
              campaign.views_noted(run, lambda: rigs[-1])):
            try:
                code = int(cli.main(["demo", "--once", "--data-dir", str(folder)]) or 0)
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
                print(exc)
            except Exception as exc:  # noqa: BLE001 - a crash is an answer here
                code = 1
                run.crashed(exc)
    finally:
        demo.sim_rig, demo.build, demo.visit_once = make, build, go
    if (folder / "map" / "map.json").exists():
        m = KeyframeMap.load(folder / "map")
        campaign._map_bound(run, m)
        if results and results[-1].get("hit"):
            campaign._visit(run, rigs[-1], m, results[-1], PlaceStore(folder).get("Gate").to_dict())
    return code, said.getvalue(), run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="1,2,3")
    seeds = [int(s) for s in ap.parse_args(argv).seeds.split(",")]
    hits = 0
    with tempfile.TemporaryDirectory(prefix="igp-demo-", ignore_cleanup_errors=True) as tmp:
        for seed in seeds:
            code, said, run = visit(seed, Path(tmp) / str(seed))
            verdict = judge(code, said, run.violations)
            print(f"seed {seed}: {verdict} ({', '.join(f'{k} {v:.2f}' for k, v in run.numbers.items())})")
            print("".join(f"    {line}\n" for line in said.splitlines()), end="", flush=True)
            if verdict not in ("hit", "honest"):
                return 1
            hits += verdict == "hit"
    print(f"{hits} of {len(seeds)} visits hit; one is enough here, the rate is judged by the campaign")
    return int(hits == 0)


if __name__ == "__main__":
    sys.exit(main())
