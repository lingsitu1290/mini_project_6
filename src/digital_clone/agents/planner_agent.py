"""Phase 5 - PlannerAgent: orchestrates the four sub-agents with a CrewAI Flow.

    perceive  -> booking intent, user name, conversation memory
    plan      -> validated DAG: retrieve -> style -> evaluate -> decide
    act       -> each step is a schema-validated tool call into one sub-agent
    observe   -> each step's acceptance test must pass, else system_error
    critique  -> EvaluatorAgent scores; on low confidence one reflection retry
                 with broader retrieval (stop rule: max_reflections)
    decide    -> FallbackAgent.decide: deliver | fallback

The Flow is deterministic (no LLM call), so end-to-end latency stays far
below 1 s. Every exception is captured and routed to the fallback with
reason ``system_error``; if the Flow itself breaks, a static fallback is
returned, so ``process`` never raises.
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np
from crewai.flow.flow import Flow, listen, router, start
from pydantic import BaseModel, ConfigDict

from ..config import AppConfig
from ..core.patterns import (
    DualMemory,
    Plan,
    PlanNode,
    RunTrace,
    Stage,
    Tool,
    ToolRegistry,
    reflect,
)
from ..models import ConversationTurn, EvaluationResult, PlannerResult, RAGAnswer, StyledResponse
from .evaluator_agent import EvaluatorAgent
from .fallback_agent import FallbackAgent
from .rag_agent import RAGAgent
from .style_agent import ChatStyleAgent

log = logging.getLogger(__name__)


# ------------------------------------------------------------ tool schemas
class _Args(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)


class RetrieveArgs(_Args):
    query: str
    top_k: int
    query_emb: np.ndarray


class StyleArgs(_Args):
    answer: RAGAnswer
    user_name: str | None = None


class EvaluateArgs(_Args):
    query: str
    styled: StyledResponse
    answer: RAGAnswer
    query_emb: np.ndarray


def build_plan() -> Plan:
    """The pipeline as a DAG with an acceptance test per step (notebook 3.2)."""
    return Plan([
        PlanNode("retrieve", RAGAgent.name, set(),
                 lambda s: s.answer is not None and len(s.answer.citations) > 0,
                 "retrieve top-k chunks and extract a cited neutral answer"),
        PlanNode("style", ChatStyleAgent.name, {"retrieve"},
                 lambda s: s.styled is not None and bool(s.styled.text.strip()),
                 "rewrite the answer in the employee's voice"),
        PlanNode("evaluate", EvaluatorAgent.name, {"style"},
                 lambda s: s.evaluation is not None
                 and all(0 <= v <= 1 for v in (s.evaluation.style_score,
                                               s.evaluation.groundedness_score,
                                               s.evaluation.confidence_score)),
                 "score style, groundedness and confidence"),
        PlanNode("decide", FallbackAgent.name, {"evaluate"}, lambda s: True,
                 "deliver or hand off to a call"),
    ])


class CloneState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    query: str = ""
    user_name: str | None = None
    query_emb: np.ndarray | None = None
    answer: RAGAnswer | None = None
    styled: StyledResponse | None = None
    evaluation: EvaluationResult | None = None
    reflections: int = 0
    errors: list[str] = []
    timings: dict[str, float] = {}
    agents: list[str] = []
    result: PlannerResult | None = None


class CloneFlow(Flow[CloneState]):
    def __init__(self, planner: "PlannerAgent", trace: RunTrace):
        super().__init__(suppress_flow_events=True)
        self.planner = planner
        self.trace = trace
        self._reason = None

    def _step(self, name: str, fn) -> None:
        """act + observe for one plan node."""
        if self.state.errors:
            return
        node = self.planner.plan.nodes[name]
        t0 = time.perf_counter()
        try:
            self.planner._maybe_fail(node.agent)
            fn()
            if not self.planner.plan.check(name, self.state):
                raise RuntimeError(f"acceptance test failed for step '{name}'")
            self.state.agents.append(node.agent)
            ms = (time.perf_counter() - t0) * 1000
            self.trace.log(Stage.ACT, node.agent, f"{name}: ok", ms)
            self.trace.log(Stage.OBSERVE, node.agent, f"{name}: acceptance passed")
        except Exception as exc:
            log.warning("%s failed: %s", node.agent, exc)
            self.state.errors.append(f"{node.agent}: {type(exc).__name__}: {exc}")
            self.trace.log(Stage.OBSERVE, node.agent, f"{name}: FAILED {exc}")
        finally:
            self.state.timings[name] = (time.perf_counter() - t0) * 1000

    def _run_pipeline(self, top_k: int) -> None:
        tools, s = self.planner.tools, self.state
        s.answer = tools.call("retrieve_knowledge", RetrieveArgs(
            query=s.query, top_k=top_k, query_emb=s.query_emb))
        s.styled = tools.call("apply_style", StyleArgs(answer=s.answer, user_name=s.user_name))
        s.evaluation = tools.call("evaluate_response", EvaluateArgs(
            query=s.query, styled=s.styled, answer=s.answer, query_emb=s.query_emb))

    @start()
    def retrieve(self):
        p, s = self.planner, self.state

        def run():
            s.query_emb = p.rag.embed_query(s.query)
            s.answer = p.tools.call("retrieve_knowledge", RetrieveArgs(
                query=s.query, top_k=p.cfg.rag.top_k, query_emb=s.query_emb))
        self._step("retrieve", run)

    @listen(retrieve)
    def style(self):
        s, p = self.state, self.planner
        self._step("style", lambda: setattr(s, "styled", p.tools.call(
            "apply_style", StyleArgs(answer=s.answer, user_name=s.user_name))))

    @listen(style)
    def evaluate(self):
        s, p = self.state, self.planner
        self._step("evaluate", lambda: setattr(s, "evaluation", p.tools.call(
            "evaluate_response", EvaluateArgs(query=s.query, styled=s.styled, answer=s.answer,
                                              query_emb=s.query_emb))))
        if s.errors or s.evaluation is None:
            return
        self.trace.log(Stage.CRITIQUE, EvaluatorAgent.name,
                       f"style={s.evaluation.style_score:.2f} ground={s.evaluation.groundedness_score:.2f} "
                       f"conf={s.evaluation.confidence_score:.2f} final={s.evaluation.final_score:.2f}")
        # Reflection: one retry with broader retrieval if the score is just low
        # (not for booking requests - those are handed off regardless).
        if (s.evaluation.decision == "fallback" and p.cfg.planner.max_reflections > 0
                and not p.fallback.is_booking_request(s.query)):
            first = (s.answer, s.styled, s.evaluation)

            def generate(attempt: int):
                if attempt == 0:
                    return first
                self._run_pipeline(p.cfg.rag.top_k * p.cfg.planner.reflection_k_multiplier)
                return (s.answer, s.styled, s.evaluation)

            t0 = time.perf_counter()
            try:
                res = reflect(generate, lambda out: out[2].final_score,
                              target=s.evaluation.threshold,
                              max_iterations=1 + p.cfg.planner.max_reflections)
                s.answer, s.styled, s.evaluation = res.output
                s.reflections = res.iterations - 1
                self.trace.log(Stage.CRITIQUE, self.planner.name,
                               f"reflection: scores {[round(h, 3) for h in res.history]} -> "
                               f"{res.stop.value}", (time.perf_counter() - t0) * 1000)
            except Exception as exc:  # keep the first evaluation
                s.answer, s.styled, s.evaluation = first
                self.trace.log(Stage.CRITIQUE, self.planner.name, f"reflection failed: {exc}")
            s.timings["reflection"] = (time.perf_counter() - t0) * 1000

    @router(evaluate)
    def decide(self):
        s = self.state
        self._reason = self.planner.fallback.decide(
            s.query, s.evaluation, "; ".join(s.errors) if s.errors else None)
        route = "fallback" if self._reason else "deliver"
        self.trace.log(Stage.DECIDE, self.planner.name,
                       f"{route}" + (f" ({self._reason})" if self._reason else ""))
        return route

    @listen("deliver")
    def deliver_response(self):
        s = self.state
        s.result = PlannerResult(
            query=s.query, decision="deliver", response_text=s.styled.text,
            evaluation=s.evaluation, citations=s.answer.citations if s.answer else [],
            errors=s.errors, agents_invoked=s.agents + [self.planner.name])

    @listen("fallback")
    def handoff(self):
        s, p = self.state, self.planner
        t0 = time.perf_counter()
        fb = p.fallback.build(
            s.query, self._reason, s.evaluation, p.conversation(),
            s.answer.citations if s.answer else None, s.user_name,
            "; ".join(s.errors) if s.errors else None)
        s.timings["fallback"] = (time.perf_counter() - t0) * 1000
        self.trace.log(Stage.ACT, p.fallback.name, f"booking message ({self._reason})",
                       s.timings["fallback"])
        s.result = PlannerResult(
            query=s.query, decision="fallback", response_text=fb.message,
            trigger_reason=self._reason, evaluation=s.evaluation, fallback=fb,
            citations=s.answer.citations if s.answer else [], errors=s.errors,
            agents_invoked=s.agents + [p.fallback.name, p.name])


class PlannerAgent:
    name = "PlannerAgent"

    def __init__(self, cfg: AppConfig, style: ChatStyleAgent, rag: RAGAgent,
                 evaluator: EvaluatorAgent | None = None, fallback: FallbackAgent | None = None,
                 write_logs: bool = True):
        self.cfg = cfg
        self.style = style
        self.rag = rag
        self.evaluator = evaluator or EvaluatorAgent(cfg, style, rag.embedder, rag.chunk_embedding)
        self.fallback = fallback or FallbackAgent(cfg, style)
        self.plan = build_plan()
        self.tools = ToolRegistry([
            Tool("retrieve_knowledge", "Semantic search + cited extractive answer", RetrieveArgs,
                 lambda a: self.rag.answer(a.query, self.rag.retrieve(a.query, a.top_k, a.query_emb),
                                           a.query_emb)),
            Tool("apply_style", "Rewrite an answer in the employee's style", StyleArgs,
                 lambda a: self.style.apply_style(a.answer, a.user_name)),
            Tool("evaluate_response", "Score style, groundedness and confidence", EvaluateArgs,
                 lambda a: self.evaluator.evaluate(a.query, a.styled, a.answer, a.query_emb)),
        ])
        self.memory = DualMemory(short_window=2 * cfg.fallback.summary_max_turns)
        self.user_name: str | None = None
        self.simulated_failures: set[str] = set()
        self.write_logs = write_logs

    @property
    def agents(self) -> dict[str, object]:
        return {a.name: a for a in (self.style, self.rag, self.evaluator, self.fallback, self)}

    @classmethod
    def from_artifacts(cls, cfg: AppConfig | None = None, **kw) -> "PlannerAgent":
        cfg = cfg or AppConfig.load()
        planner = cls(cfg, ChatStyleAgent.load(cfg), RAGAgent(cfg).load(), **kw)
        planner.warmup()
        return planner

    def warmup(self) -> None:
        """The first Flow kickoff and first embedding call are slow; pay that once."""
        self.process("What is a network protocol?", record=False)

    def _maybe_fail(self, agent_name: str) -> None:
        if agent_name in self.simulated_failures:
            raise RuntimeError(f"simulated failure in {agent_name}")

    def conversation(self) -> list[ConversationTurn]:
        return [ConversationTurn(role=e.role, text=e.text) for e in self.memory.recent()]

    def reset(self) -> None:
        self.memory.clear()

    def process(self, query: str, user_name: str | None = None, record: bool = True) -> PlannerResult:
        t0 = time.perf_counter()
        trace = RunTrace()
        user_name = user_name or self.user_name
        trace.log(Stage.PERCEIVE, self.name,
                  f"query={query[:60]!r} user={user_name or '-'} "
                  f"booking_intent={self.fallback.is_booking_request(query)}")
        trace.log(Stage.PLAN, self.name, " -> ".join(self.plan.order))
        if record:
            self.memory.record("user", query, tags=("question",))
        try:
            if not query or not query.strip():
                raise ValueError("empty query")
            flow = CloneFlow(self, trace)
            flow.state.query = query
            flow.state.user_name = user_name
            flow.kickoff()
            result = flow.state.result
            if result is None:
                raise RuntimeError("flow ended without a result")
            result.timings_ms = dict(flow.state.timings)
            result.reflections = flow.state.reflections
        except Exception as exc:  # last line of defence: never raise to the caller
            log.warning("planner flow failed: %s", exc)
            result = self._static_fallback(query, user_name, exc)
        result.total_ms = (time.perf_counter() - t0) * 1000
        result.trace = trace.as_list()
        if record:
            self.memory.record("clone", result.response_text)
            if self.write_logs:
                self._log(result)
        return result

    def _static_fallback(self, query: str, user_name: str | None, exc: Exception) -> PlannerResult:
        fb = None
        try:
            fb = self.fallback.build(query or "(empty message)", "system_error", None,
                                     self.conversation(), None, user_name, str(exc))
            text = fb.message
        except Exception:
            text = ("Sorry, I cannot answer right now. Please book a call: "
                    f"{self.cfg.fallback.calendar_base_url}")
        return PlannerResult(query=query, decision="fallback", response_text=text,
                             trigger_reason="system_error", fallback=fb,
                             errors=[f"{self.name}: {type(exc).__name__}: {exc}"],
                             agents_invoked=[self.name])

    def _log(self, r: PlannerResult) -> None:
        paths = self.cfg.paths
        try:
            if r.evaluation:
                EvaluatorAgent.log(r.evaluation, paths.evaluations_dir / "evaluations.jsonl")
            paths.evaluations_dir.mkdir(parents=True, exist_ok=True)
            with (paths.evaluations_dir / "decisions.jsonl").open("a") as f:
                ev = r.evaluation
                f.write(json.dumps({
                    "query": r.query, "decision": r.decision, "reason": r.trigger_reason,
                    "final": ev.final_score if ev else None,
                    "style": ev.style_score if ev else None,
                    "groundedness": ev.groundedness_score if ev else None,
                    "confidence": ev.confidence_score if ev else None,
                    "threshold": ev.threshold if ev else None,
                    "reflections": r.reflections, "errors": r.errors}) + "\n")
            if r.fallback:
                FallbackAgent.log(r.fallback, paths.fallback_logs_dir / "fallbacks.jsonl")
            paths.logs_dir.mkdir(parents=True, exist_ok=True)
            with (paths.logs_dir / "performance.jsonl").open("a") as f:
                f.write(json.dumps({"query": r.query, "decision": r.decision,
                                    "reason": r.trigger_reason, "total_ms": round(r.total_ms, 2),
                                    "timings_ms": {k: round(v, 2) for k, v in r.timings_ms.items()},
                                    "errors": r.errors}) + "\n")
        except OSError as exc:
            log.warning("could not write logs: %s", exc)
