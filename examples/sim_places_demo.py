"""The places web page on a simulated camera, the same as ``image-guided-ptz demo``.

    python examples/sim_places_demo.py --data-dir data/sim_places --port 8766
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from image_guided_ptz.demo import run_demo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/sim_places")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    return run_demo(Path(args.data_dir), port=args.port)


if __name__ == "__main__":
    raise SystemExit(main())
