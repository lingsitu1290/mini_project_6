"""Phases 3-5 - run a query set through the full clone and record every score
and decision; validate the fallback system; measure reliability.

    python scripts/evaluate.py --set test      # final numbers
    python scripts/evaluate.py --set dev       # tuning set
"""

from __future__ import annotations

import argparse
import json
import logging

import _bootstrap  # noqa: F401

from digital_clone.config import AppConfig
from digital_clone.evaluation import load_queries, reliability_run, run_queries, summarize
from digital_clone.pipeline import make_planner

FALLBACK_CHECKS = [
    {"id": "fb1", "query": "Explain dark matter physics", "type": "low_confidence", "user": "Alex"},
    {"id": "fb2", "query": "Can I schedule a call?", "type": "user_request", "user": "Alex"},
    {"id": "fb3", "query": "What's the weather today?", "type": "out_of_domain", "user": "Alex"},
]


def table(rows: list[dict]) -> str:
    out = ["| id | query | type | expected | style | ground. | conf. | final | decision | reason | ms |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        out.append(f"| {r['id']} | {r['query']} | {r['type']} | {r['expected']} | {r['style']:.2f} | "
                   f"{r['groundedness']:.2f} | {r['confidence']:.2f} | {r['final']:.2f} | "
                   f"**{r['decision']}** | {r['reason'] or '-'} | {r['total_ms']:.0f} |")
    return "\n".join(out)


def explain(r: dict, thr: float) -> str:
    if r["reason"] == "user_request":
        return "booking phrase detected in the query (checked before scoring)"
    if r["reason"] == "system_error":
        return "a component failed"
    c = r["components"]
    if r["decision"] == "deliver":
        return (f"final {r['final']:.2f} >= {thr}: claims supported ({c['support']:.2f}) and on-topic "
                f"(claim relevance {c['claim_relevance']:.2f}), retrieval relevance "
                f"{c['retrieval_relevance']:.2f}")
    weakest = min(("style", r["style"]), ("groundedness", r["groundedness"]),
                  ("confidence", r["confidence"]), key=lambda x: x[1])
    return (f"final {r['final']:.2f} < {thr}: weakest component {weakest[0]} {weakest[1]:.2f} "
            f"(retrieval relevance {c['retrieval_relevance']:.2f}, claim relevance "
            f"{c['claim_relevance']:.2f})")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", default="test", choices=["test", "dev"])
    args = ap.parse_args(argv)
    cfg = AppConfig.load()
    cfg.paths.ensure()
    planner = make_planner(cfg, write_logs=True)
    queries = load_queries(cfg.paths.data_dir / "queries" / f"{args.set}_queries.json")
    rows = run_queries(planner, queries)
    thr = cfg.evaluator.threshold
    for r in rows:
        r["why"] = explain(r, thr)
    summary = summarize(rows, thr)
    fb_rows = run_queries(planner, FALLBACK_CHECKS)
    fallback_validation = [{"trigger_type": q["type"], "query": r["query"],
                            "triggered": r["decision"] == "fallback", "reason": r["reason"],
                            "context_summary_generated": bool(r["context_summary"]),
                            "calendar_link_generated": bool(r["calendar_link"]),
                            "slots": r["n_slots"]}
                           for q, r in zip(FALLBACK_CHECKS, fb_rows)]
    reliability = reliability_run(planner, queries, n=20)
    out = {"set": args.set, "config": json.loads(cfg.model_dump_json(include={"style", "evaluator",
                                                                             "planner", "rag"})),
           "summary": summary, "fallback_validation": fallback_validation,
           "reliability": reliability, "rows": rows}
    path = cfg.paths.results_dir / f"eval_{args.set}.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    md = [f"# Evaluation results ({args.set} set, {len(rows)} queries)", "", table(rows), "",
          "## Why each decision was made", ""]
    md += [f"- **{r['id']}** {r['query']} -> {r['decision']}: {r['why']}" for r in rows]
    (cfg.paths.results_dir / f"eval_{args.set}.md").write_text("\n".join(md) + "\n")
    s = summary
    print(f"[{args.set}] n={s['n_queries']} types={s['n_query_types']} | style delivered "
          f"{s['style_mean_delivered']:.3f} (min {s['style_min_delivered']:.3f}) | ground covered "
          f"{s['groundedness_mean_covered']:.3f} | conf covered {s['confidence_mean_covered']:.3f} | "
          f"final>=thr on covered {100 * s['covered_with_final_above_threshold']:.0f}% | fallback "
          f"{100 * s['fallback_rate']:.1f}% | trigger acc {100 * s['trigger_accuracy']:.1f}% | "
          f"latency {s['latency_ms_mean']:.1f} ms (p95 {s['latency_ms_p95']:.1f}) | reliability "
          f"{100 * reliability['reliability']:.0f}% | recovery {reliability['graceful_recovery']}")
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
