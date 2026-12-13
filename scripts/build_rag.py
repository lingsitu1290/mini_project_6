"""Phase 2 - RAGAgent: chunk the textbook corpus, build the FAISS index,
time retrieval and spot-check top-5 results.

    python scripts/build_rag.py [--skip-build]
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np

import _bootstrap  # noqa: F401

from digital_clone.agents.rag_agent import RAGAgent
from digital_clone.config import AppConfig
from digital_clone.pipeline import build_index

SPOT_CHECK = [
    "What is TCP/IP?",
    "How do databases work?",
    "What is a deadlock?",
    "How does public key encryption work?",
    "How does virtual memory work?",
]


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-build", action="store_true", help="reuse the existing index")
    args = ap.parse_args(argv)
    cfg = AppConfig.load()
    cfg.paths.ensure()
    t0 = time.perf_counter()
    if args.skip_build:
        rag = RAGAgent(cfg).load()
        stats = json.loads((cfg.paths.rag_dir / "build_stats.json").read_text())
    else:
        rag, stats = build_index(cfg)
    stats["end_to_end_build_s_incl_dataset_load"] = round(time.perf_counter() - t0, 2)
    rag.retrieve("warm up")
    spot, times = [], []
    for q in SPOT_CHECK:
        t = time.perf_counter()
        hits = rag.retrieve(q, k=5)
        times.append((time.perf_counter() - t) * 1000)
        spot.append({"query": q, "top5": [
            {"similarity": round(h.similarity, 3), "topic": h.chunk.source_topic,
             "section": h.chunk.section, "preview": h.chunk.content[:120]} for h in hits]})
    report = {"build": stats, "query_ms_mean": float(np.mean(times)),
              "query_ms_max": float(np.max(times)), "spot_check": spot}
    (cfg.paths.results_dir / "phase2_rag_report.json").write_text(json.dumps(report, indent=2))
    print(f"Phase 2: {stats['n_chunks']} chunks indexed in {stats['total_indexing_s']}s "
          f"(build incl. dataset load {stats['end_to_end_build_s_incl_dataset_load']}s); "
          f"query {report['query_ms_mean']:.1f} ms mean")
    for s in spot:
        print(f"  {s['query']}: " + "; ".join(f"{h['section'][:35]} ({h['similarity']})"
                                            for h in s["top5"][:3]))
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
