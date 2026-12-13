"""Run the full digital-clone pipeline, phase by phase.

    python run_pipeline.py                 # everything (uses cached downloads)
    python run_pipeline.py --reprocess     # also re-clean the raw Enron JSON
    python run_pipeline.py --rebuild-index # also re-chunk + re-embed the textbooks
    python run_pipeline.py --skip-experiments

Phases
  1  scripts/build_style.py   ChatStyleAgent profile   -> data/models/style_profile_kaminski-v.json
  2  scripts/build_rag.py     FAISS index + metadata   -> data/rag/
  -  scripts/experiments.py   dev-set iterations       -> ITERATION_LOG.md
  3-5 scripts/evaluate.py     dev + test evaluation    -> results/eval_{dev,test}.{json,md}
  -  scripts/visualize.py     charts                   -> results/figures/*.png
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(script: str, *args: str) -> None:
    t0 = time.perf_counter()
    print(f"\n=== {script} {' '.join(args)}")
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], check=True, cwd=ROOT)
    print(f"--- done in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--reprocess", action="store_true")
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--skip-experiments", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    run("build_style.py", *(["--reprocess"] if args.reprocess else []))
    index = ROOT / "data" / "rag" / "faiss_index" / "index.faiss"
    run("build_rag.py", *([] if args.rebuild_index or not index.exists() else ["--skip-build"]))
    if not args.skip_experiments:
        run("experiments.py")
    run("evaluate.py", "--set", "dev")
    run("evaluate.py", "--set", "test")
    run("visualize.py")
    print("\nAll phases complete. Try: python chat.py --demo")


if __name__ == "__main__":
    main()
