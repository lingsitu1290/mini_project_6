"""RAGAgent, EvaluatorAgent, FallbackAgent and the shared agent patterns."""

from datetime import datetime, timezone

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from digital_clone.agents.evaluator_agent import EvaluatorAgent, count_hedges
from digital_clone.agents.fallback_agent import FallbackAgent
from digital_clone.agents.rag_agent import IndexNotBuiltError, RAGAgent, clean_sentence, usable_sentence
from digital_clone.config import AppConfig, EvaluatorConfig
from digital_clone.core.patterns import (
    DualMemory,
    Plan,
    PlanNode,
    RunTrace,
    Stage,
    StopSignal,
    Tool,
    ToolError,
    ToolRegistry,
    reflect,
    topo_sort,
)
from digital_clone.models import StyledResponse

# ---------------------------------------------------------------- RAG


def test_index_build_and_relevant_retrieval(small_rag, cfg):
    assert small_rag.index.ntotal == 5
    hits = small_rag.retrieve("How does TCP deliver data reliably?", k=3)
    assert hits[0].chunk.section == "1.1. TCP/IP"
    assert all(-1.0001 <= h.similarity <= 1.0001 for h in hits)  # normalised -> cosine
    assert [h.rank for h in hits] == [0, 1, 2]
    assert small_rag.retrieve("   ") == []
    assert (cfg.paths.faiss_dir / "index.faiss").exists() and cfg.paths.chunks_metadata.exists()


def test_answer_has_citations_and_hedges_off_topic(small_rag):
    a = small_rag.answer("What is a deadlock?")
    assert not a.hedged and a.sentences and a.citations
    assert all(c.source_topic and c.section for c in a.citations)
    assert {s.citation_marker for s in a.sentences} <= {c.marker for c in a.citations}
    off = small_rag.answer("What is the best lasagna recipe?")
    assert off.hedged and len(off.sentences) <= 2


def test_rag_save_load_and_errors(small_rag, cfg):
    loaded = RAGAgent(cfg).load()
    q = "public key encryption"
    assert loaded.retrieve(q)[0].chunk.chunk_index == small_rag.retrieve(q)[0].chunk.chunk_index
    with pytest.raises(ValueError):
        RAGAgent(cfg).build([])
    other = cfg.model_copy(deep=True)
    other.paths.rag_dir = cfg.paths.rag_dir / "nope"
    with pytest.raises(IndexNotBuiltError):
        RAGAgent(other).load()
    with pytest.raises(IndexNotBuiltError):
        RAGAgent(other).retrieve("x")


def test_sentence_cleaning():
    assert clean_sentence("1. Mutex (Mutual Exclusion): A mutex is a lock.") == "A mutex is a lock."
    assert usable_sentence("A primary key uniquely identifies each row in a table.")
    assert not usable_sentence("In this section, we will learn about keys and tables.")
    assert not usable_sentence("too short.")

# ---------------------------------------------------------- Evaluator


def _styled(text: str) -> StyledResponse:
    return StyledResponse(text=text + "\n\nSources:\n[1] x", body_sentences=[])


def test_weights_must_sum_to_one():
    with pytest.raises(ValidationError):
        EvaluatorConfig(style_weight=0.5, groundedness_weight=0.4, confidence_weight=0.2)
    with pytest.raises(ValidationError):
        EvaluatorConfig(relevance_floor=0.8, relevance_ceiling=0.5)


def test_evaluation_scores_and_formula(style_agent, small_rag, cfg):
    ev_agent = EvaluatorAgent(cfg, style_agent, small_rag.embedder, small_rag.chunk_embedding)
    ans = small_rag.answer("What is a deadlock?")
    styled = style_agent.apply_style(ans, "Shirley")
    ev = ev_agent.evaluate("What is a deadlock?", styled, ans)
    w = ev.weights
    assert ev.final_score == pytest.approx(w["style"] * ev.style_score + w["groundedness"]
                                           * ev.groundedness_score + w["confidence"]
                                           * ev.confidence_score)
    for v in (ev.style_score, ev.groundedness_score, ev.confidence_score, ev.final_score):
        assert 0 <= v <= 1
    assert ev.decision == ("deliver" if ev.final_score >= cfg.evaluator.threshold else "fallback")
    assert ev.evaluation_ms < 500
    off = small_rag.answer("Who won the World Series?")
    ev_off = ev_agent.evaluate("Who won the World Series?", style_agent.apply_style(off), off)
    assert ev_off.groundedness_score < ev.groundedness_score
    assert ev_off.confidence_score < ev.confidence_score
    ev_agent.log(ev, cfg.paths.evaluations_dir / "e.jsonl")
    assert (cfg.paths.evaluations_dir / "e.jsonl").read_text().count("\n") == 1


def test_claim_extraction_excludes_style_lines(style_agent, small_rag, cfg):
    ev_agent = EvaluatorAgent(cfg, style_agent, small_rag.embedder)
    claims = ev_agent.claim_sentences(_styled(
        "Shirley,\n\nTCP provides reliable delivery of bytes. [1]\nOk.\n\nVince"))
    assert claims == ["TCP provides reliable delivery of bytes."]
    assert ev_agent.calibrate(np.array([0.0, 1.0])).tolist() == [0.0, 1.0]
    g, _ = ev_agent.groundedness(np.zeros(384, dtype=np.float32), [], small_rag.answer("tcp"))
    assert g == 0.0


def test_hedge_counting():
    phrases = AppConfig().fallback.hedging_phrases
    assert count_hedges("I'm not sure, it might be X. Possibly Y.", phrases) == 3
    assert count_hedges("TCP is reliable.", phrases) == 0

# ----------------------------------------------------------- Fallback


class _Ev(BaseModel):
    final_score: float
    threshold: float = 0.75
    hedge_count: int = 0
    style_score: float = 0.9
    groundedness_score: float = 0.1
    confidence_score: float = 0.1


@pytest.fixture
def fallback(cfg):
    fixed = datetime(2026, 11, 20, 18, 0, tzinfo=timezone.utc)  # a Friday
    return FallbackAgent(cfg, clock=lambda: fixed)


def test_booking_detection(fallback):
    for q in ["Can I schedule a call?", "I'd like to talk to someone directly",
              "Could we hop on a call?", "Can we set up a meeting next week?",
              "I would rather speak with a real person."]:
        assert fallback.is_booking_request(q), q
    for q in ["How does the OS schedule processes on the CPU?", "What is CPU scheduling time?",
              "How do phones connect to a network?", "What is TCP/IP?"]:
        assert not fallback.is_booking_request(q), q


def test_trigger_priority(fallback):
    ok, low, hedgy = _Ev(final_score=0.9), _Ev(final_score=0.5), _Ev(final_score=0.9, hedge_count=4)
    assert fallback.decide("Can I schedule a call?", ok, "boom") == "system_error"
    assert fallback.decide("Can I schedule a call?", ok) == "user_request"
    assert fallback.decide("What is TCP?", low) == "low_confidence"
    assert fallback.decide("What is TCP?", hedgy) == "high_uncertainty"
    assert fallback.decide("What is TCP?", ok) is None
    assert fallback.decide("What is TCP?", None) == "system_error"


def test_slots_are_future_business_hours(fallback, cfg):
    slots = fallback.available_slots()
    assert len(slots) == cfg.fallback.n_slots
    now = datetime(2026, 11, 20, 18, 0, tzinfo=timezone.utc)
    for s in slots:
        assert s.start > now and s.start.weekday() < 5
        assert cfg.fallback.working_hours[0] <= s.start.hour < cfg.fallback.working_hours[1]
        assert s.booking_link.startswith(cfg.fallback.calendar_base_url)
    assert slots[0].start.weekday() == 0  # Friday evening -> Monday


def test_fallback_message_has_summary_link_and_slots(fallback, cfg):
    from digital_clone.models import ConversationTurn

    hist = [ConversationTurn(role="user", text="What is TCP?"),
            ConversationTurn(role="user", text="Explain dark matter")]
    fb = fallback.build("Explain dark matter", "low_confidence", _Ev(final_score=0.3), hist,
                        user_name="Alex")
    assert fb.message.startswith("Alex,") and fb.calendar_link in fb.message
    assert "What is TCP?" in fb.context_summary and "0.30 < 0.75" in fb.context_summary
    assert len(fb.available_slots) == cfg.fallback.n_slots
    err = fallback.build("x", "system_error", error="RAG down")
    assert "RAG down" in err.context_summary
    fallback.log(fb, cfg.paths.fallback_logs_dir / "f.jsonl")
    assert (cfg.paths.fallback_logs_dir / "f.jsonl").exists()

# ------------------------------------------------------------ Patterns


def test_plan_topo_sort_and_cycle_detection():
    assert topo_sort({"a": set(), "b": {"a"}, "c": {"b"}}) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        topo_sort({"a": {"b"}, "b": {"a"}})
    with pytest.raises(ValueError):
        Plan([PlanNode("a", "X", {"missing"}, lambda s: True)])
    plan = Plan([PlanNode("b", "X", {"a"}, lambda s: s > 1), PlanNode("a", "X", set(), lambda s: True)])
    assert plan.order == ["a", "b"] and plan.check("b", 2) and not plan.check("b", 0)


def test_tool_registry_validates_and_tracks():
    class Args(BaseModel):
        x: int

    reg = ToolRegistry([Tool("double", "x*2", Args, lambda a: a.x * 2)])
    assert reg.call("double", {"x": 3}) == 6
    with pytest.raises(ToolError):
        reg.call("double", {"x": "not a number"})
    with pytest.raises(ToolError):
        reg.call("missing", {})
    assert reg.success_rate("double") == 0.5 and reg.success_rate() == 0.5


def test_memory_reflection_and_trace():
    mem = DualMemory(short_window=2)
    mem.record("user", "a", tags=("question",))
    mem.record("clone", "b")
    mem.record("user", "c", tags=("question",))
    assert [e.text for e in mem.recent()] == ["b", "c"]
    assert [e.text for e in mem.recall("question")] == ["a", "c"]
    mem.clear()
    assert mem.recent() == []
    res = reflect(lambda i: i, lambda o: [0.2, 0.9][o], target=0.8, max_iterations=3)
    assert res.output == 1 and res.stop == StopSignal.SUCCESS and res.iterations == 2
    res2 = reflect(lambda i: i, lambda o: 0.1 * o, target=0.9, max_iterations=2)
    assert res2.stop == StopSignal.STEP_LIMIT and res2.output == 1
    t = RunTrace()
    t.log(Stage.ACT, "A", "did it", 1.234)
    assert t.as_list() == [{"stage": "act", "agent": "A", "detail": "did it", "ms": 1.23}]
