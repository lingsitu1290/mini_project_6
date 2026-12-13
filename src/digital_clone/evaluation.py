"""Batch evaluation of the clone (spec "Evaluation Approach", steps 2-5).

Mirrors the notebook's batch-metrics pattern (task success rate + critic
agreement) on top of real PlannerAgent runs.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .agents.planner_agent import PlannerAgent
from .models import PlannerResult


def load_queries(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text())


def record(q: dict, r: PlannerResult) -> dict:
    e = r.evaluation
    fb = r.fallback
    return {
        "id": q.get("id"), "query": q["query"], "type": q.get("type"), "expected": q.get("expected"),
        "user": q.get("user"),
        "decision": r.decision, "reason": r.trigger_reason,
        "correct": (r.decision == q.get("expected")) if q.get("expected") else None,
        "style": e.style_score if e else None,
        "style_raw": e.components.get("style_raw") if e else None,
        "groundedness": e.groundedness_score if e else None,
        "confidence": e.confidence_score if e else None,
        "final": e.final_score if e else None,
        "hedges": e.hedge_count if e else None,
        "components": e.components if e else {},
        "evaluation_ms": e.evaluation_ms if e else None,
        "n_citations": len(r.citations),
        "response_has_sources": "Sources:" in r.response_text,
        "calendar_link": fb.calendar_link if fb else None,
        "n_slots": len(fb.available_slots) if fb else 0,
        "context_summary": fb.context_summary if fb else None,
        "total_ms": r.total_ms, "timings_ms": r.timings_ms, "reflections": r.reflections,
        "agents": r.agents_invoked, "errors": r.errors,
        "response": r.response_text,
        "retrieval_ms": r.timings_ms.get("retrieve"),
    }


def run_queries(planner: PlannerAgent, queries: list[dict], reset_each: bool = True) -> list[dict]:
    out = []
    for q in queries:
        if reset_each:
            planner.reset()
        out.append(record(q, planner.process(q["query"], user_name=q.get("user"))))
    return out


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def summarize(rows: list[dict], threshold: float) -> dict:
    covered = [r for r in rows if r["expected"] == "deliver"]
    delivered = [r for r in rows if r["decision"] == "deliver"]
    fallbacks = [r for r in rows if r["decision"] == "fallback"]
    lat = np.array([r["total_ms"] for r in rows])
    by_type = defaultdict(lambda: {"n": 0, "fallback": 0, "correct": 0})
    for r in rows:
        t = by_type[r["type"]]
        t["n"] += 1
        t["fallback"] += r["decision"] == "fallback"
        t["correct"] += bool(r["correct"])
    reasons = defaultdict(int)
    for r in fallbacks:
        reasons[r["reason"]] += 1
    # trigger confusion: positive class = fallback
    tp = sum(r["decision"] == "fallback" and r["expected"] == "fallback" for r in rows)
    fp = sum(r["decision"] == "fallback" and r["expected"] == "deliver" for r in rows)
    fn = sum(r["decision"] == "deliver" and r["expected"] == "fallback" for r in rows)
    tn = sum(r["decision"] == "deliver" and r["expected"] == "deliver" for r in rows)
    return {
        "n_queries": len(rows),
        "n_query_types": len(by_type),
        "style_mean_all": _mean(r["style"] for r in rows),
        "style_mean_delivered": _mean(r["style"] for r in delivered),
        "style_min_delivered": min((r["style"] for r in delivered), default=None),
        "style_raw_mean_delivered": _mean(r["style_raw"] for r in delivered),
        "style_share_above_0.90_delivered": _mean(float(r["style"] > 0.90) for r in delivered),
        "groundedness_mean_covered": _mean(r["groundedness"] for r in covered),
        "groundedness_min_covered": min((r["groundedness"] for r in covered), default=None),
        "groundedness_mean_all": _mean(r["groundedness"] for r in rows),
        "confidence_mean_covered": _mean(r["confidence"] for r in covered),
        "final_mean_covered": _mean(r["final"] for r in covered),
        "final_min_covered": min((r["final"] for r in covered if r["final"] is not None), default=None),
        "covered_with_final_above_threshold": _mean(float((r["final"] or 0) >= threshold) for r in covered),
        "fallback_rate": len(fallbacks) / len(rows) if rows else 0.0,
        "fallback_reasons": dict(reasons),
        "trigger_accuracy": (tp + tn) / len(rows) if rows else 0.0,
        "trigger_precision": tp / (tp + fp) if tp + fp else 1.0,
        "trigger_recall": tp / (tp + fn) if tp + fn else 1.0,
        "confusion": {"tp_fallback": tp, "fp_fallback": fp, "fn_fallback": fn, "tn_deliver": tn},
        "citation_coverage_delivered": _mean(float(r["n_citations"] > 0 and r["response_has_sources"])
                                             for r in delivered),
        "booking_link_generation": _mean(float(bool(r["calendar_link"]) and r["n_slots"] > 0)
                                         for r in fallbacks),
        "context_summary_generation": _mean(float(bool(r["context_summary"])) for r in fallbacks),
        "latency_ms_mean": float(lat.mean()) if len(lat) else None,
        "latency_ms_p95": float(np.percentile(lat, 95)) if len(lat) else None,
        "latency_ms_max": float(lat.max()) if len(lat) else None,
        "retrieval_ms_mean": _mean(r["retrieval_ms"] for r in rows),
        "evaluation_ms_max": max((r["evaluation_ms"] for r in rows if r["evaluation_ms"]), default=None),
        "by_type": {k: {**v, "fallback_rate": v["fallback"] / v["n"]} for k, v in by_type.items()},
    }


def reliability_run(planner: PlannerAgent, queries: list[dict], n: int = 20) -> dict:
    """No-crash rate over n queries, then one simulated failure per sub-agent."""
    qs = (queries * (n // max(len(queries), 1) + 1))[:n]
    crashes, ok = 0, 0
    agents_seen: set[str] = set()
    t0 = time.perf_counter()
    for q in qs:
        try:
            r = planner.process(q["query"], q.get("user"), record=False)
            ok += 1
            agents_seen.update(r.agents_invoked)
        except Exception:
            crashes += 1
    failures = {}
    for agent in ("RAGAgent", "ChatStyleAgent", "EvaluatorAgent"):
        planner.simulated_failures = {agent}
        try:
            r = planner.process("What is TCP/IP?", "Alex", record=False)
            failures[agent] = {"decision": r.decision, "reason": r.trigger_reason,
                               "has_booking_link": bool(r.fallback and r.fallback.calendar_link),
                               "errors": r.errors}
        except Exception as exc:  # would be a reliability bug
            failures[agent] = {"crashed": str(exc)}
        finally:
            planner.simulated_failures = set()
    return {
        "queries": n, "completed_without_crash": ok, "crashes": crashes,
        "reliability": ok / n if n else 0.0,
        "agents_seen": sorted(agents_seen),
        "all_five_agents_coordinated": {"ChatStyleAgent", "RAGAgent", "EvaluatorAgent",
                                        "FallbackAgent", "PlannerAgent"} <= agents_seen,
        "simulated_failures": failures,
        "graceful_recovery": all(v.get("reason") == "system_error" and v.get("has_booking_link")
                                 for v in failures.values()),
        "seconds": round(time.perf_counter() - t0, 2),
    }
