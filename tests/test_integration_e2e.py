"""Integration (all five agents through the planner) and end-to-end tests on
the real artifacts: Kaminski's style profile + the 1,644-chunk FAISS index."""

from __future__ import annotations

import json

import pytest

from digital_clone.config import AppConfig
from digital_clone.evaluation import load_queries, reliability_run, run_queries, summarize

pytestmark = pytest.mark.e2e


def test_deliver_path_uses_all_pipeline_agents(planner):
    r = planner.process("What is a primary key in a relational database?", "Omar")
    assert r.decision == "deliver" and r.trigger_reason is None
    assert {"RAGAgent", "ChatStyleAgent", "EvaluatorAgent", "PlannerAgent"} <= set(r.agents_invoked)
    assert r.response_text.startswith("Omar,") and "Sources:" in r.response_text and r.citations
    assert r.evaluation.final_score >= 0.75
    stages = [t["stage"] for t in r.trace]
    for s in ("perceive", "plan", "act", "observe", "critique", "decide"):
        assert s in stages


def test_fallback_paths(planner):
    low = planner.process("Explain dark matter physics", "Alex")
    assert low.decision == "fallback" and low.trigger_reason == "low_confidence"
    assert "FallbackAgent" in low.agents_invoked and low.fallback.calendar_link
    assert low.reflections == 1  # tried broader retrieval first
    book = planner.process("Can I schedule a call?", "Alex")
    assert book.trigger_reason == "user_request" and book.reflections == 0
    assert "Explain dark matter physics" in book.fallback.context_summary  # memory


@pytest.mark.parametrize("agent", ["RAGAgent", "ChatStyleAgent", "EvaluatorAgent"])
def test_component_failure_recovers_gracefully(planner, agent):
    planner.simulated_failures = {agent}
    try:
        r = planner.process("What is TCP/IP?", "Alex", record=False)
    finally:
        planner.simulated_failures = set()
    assert r.decision == "fallback" and r.trigger_reason == "system_error"
    assert any(agent in e for e in r.errors) and r.fallback.calendar_link


def test_planner_never_raises(planner, monkeypatch):
    assert planner.process("   ", record=False).trigger_reason == "system_error"
    import digital_clone.agents.planner_agent as pa

    def boom(*a, **k):
        raise RuntimeError("flow exploded")
    monkeypatch.setattr(pa.CloneFlow, "kickoff", boom)
    r = planner.process("What is TCP/IP?", record=False)
    assert r.decision == "fallback" and "flow exploded" in r.errors[0]


def test_logs_are_written(planner, real_cfg):
    planner.process("What is a mutex?", "Lena")
    for path in (real_cfg.paths.evaluations_dir / "evaluations.jsonl",
                 real_cfg.paths.evaluations_dir / "decisions.jsonl",
                 real_cfg.paths.logs_dir / "performance.jsonl"):
        assert path.exists()
        json.loads(path.read_text().strip().splitlines()[-1])


def test_crewai_agents_and_tools(planner):
    from digital_clone.crew import build_agents, build_crew

    agents = build_agents(planner)
    assert set(agents) == {"ChatStyleAgent", "RAGAgent", "EvaluatorAgent", "FallbackAgent",
                           "PlannerAgent"}
    tool = agents["RAGAgent"].tools[0]
    assert "citations" in json.loads(tool.run(query="What is TCP/IP?"))
    assert "Vince" in agents["ChatStyleAgent"].tools[0].run(query="What is a mutex?", user_name="Al")
    assert "final_score" in agents["EvaluatorAgent"].tools[0].run(query="What is a mutex?")
    assert "cal.com" in agents["FallbackAgent"].tools[0].run(query="call me", reason="bad")
    assert agents["PlannerAgent"].tools[0].run(query="What is a router?")
    crew = build_crew(planner, "What is TCP/IP?", "Al")
    assert len(crew.tasks) == 4


def test_cli_one_shot_and_demo(capsys):
    import chat

    assert chat.main(["-q", "What is a router?", "--name", "Kim"]) == 0
    assert "Kim," in capsys.readouterr().out
    assert chat.main(["--demo", "--no-scores"]) == 0
    out = capsys.readouterr().out
    assert out.count(">>>") == 7


def test_end_to_end_test_set_meets_targets(planner, real_cfg):
    """Spec success metrics on the held-out TEST query set."""
    queries = load_queries(real_cfg.paths.data_dir / "queries" / "test_queries.json")
    rows = run_queries(planner, queries)
    s = summarize(rows, real_cfg.evaluator.threshold)
    assert s["n_query_types"] >= 5
    assert s["style_mean_delivered"] > 0.90
    assert s["groundedness_mean_covered"] > 0.60
    assert s["confidence_mean_covered"] > 0.80
    assert s["covered_with_final_above_threshold"] == 1.0
    assert 0.30 <= s["fallback_rate"] <= 0.40
    assert s["trigger_accuracy"] > 0.90
    assert s["citation_coverage_delivered"] == 1.0
    assert s["booking_link_generation"] == 1.0 and s["context_summary_generation"] == 1.0
    assert s["latency_ms_mean"] < 1000 and s["evaluation_ms_max"] < 500
    rel = reliability_run(planner, queries, n=20)
    assert rel["reliability"] > 0.95 and rel["all_five_agents_coordinated"]
    assert rel["graceful_recovery"]


def test_config_file_matches_iteration_log():
    cfg = AppConfig.load()
    log = (cfg.paths.data_dir.parent / "ITERATION_LOG.md").read_text()
    assert "Final configuration and traceability" in log
    assert log.count("## Iteration Log Entry") >= 3
    for key in ("style.pca_components", "style.z_clip", "style.min_body_sentences",
                "evaluator.relevance_floor", "evaluator.relevance_ceiling"):
        assert f"`{key}`" in log
