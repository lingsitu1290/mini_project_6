"""Agent building blocks shared by the five agents.

Adapted from the course notebook "Agents & Multi-Agent Architectures"
(perceive -> plan -> act -> observe loop, stop signals, schema-validated tool
calls, dual memory, plan DAG with acceptance tests, critic) and from the
AI-Agent-Design-Patterns repo (Tool / ToolRegistry, Planning Step/Task,
Reflection loop). Pure Python, deterministic, unit-testable.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Generic, TypeVar

from pydantic import BaseModel, ValidationError

# --------------------------------------------------------------------------
# Trace: every stage transition is logged so a decision can be replayed
# --------------------------------------------------------------------------


class Stage(str, Enum):
    PERCEIVE = "perceive"
    PLAN = "plan"
    ACT = "act"
    OBSERVE = "observe"
    CRITIQUE = "critique"
    DECIDE = "decide"


@dataclass
class LoopLogEntry:
    stage: Stage
    agent: str
    detail: str
    ms: float = 0.0

    def as_dict(self) -> dict:
        return {"stage": self.stage.value, "agent": self.agent, "detail": self.detail,
                "ms": round(self.ms, 2)}


@dataclass
class RunTrace:
    entries: list[LoopLogEntry] = field(default_factory=list)

    def log(self, stage: Stage, agent: str, detail: str, ms: float = 0.0) -> None:
        self.entries.append(LoopLogEntry(stage, agent, detail, ms))

    def as_list(self) -> list[dict]:
        return [e.as_dict() for e in self.entries]


class StopSignal(str, Enum):
    """Why a loop ended (notebook Topic 1.2)."""

    SUCCESS = "success"
    STEP_LIMIT = "step_limit"
    LOW_CONFIDENCE = "low_confidence"
    ERROR = "error"


# --------------------------------------------------------------------------
# Tool use with schema validation (notebook Topic 2.1, patterns repo Tool)
# --------------------------------------------------------------------------

In = TypeVar("In", bound=BaseModel)


class ToolError(RuntimeError):
    pass


@dataclass
class Tool(Generic[In]):
    name: str
    description: str
    input_model: type[BaseModel]
    function: Callable[[Any], Any]

    def __call__(self, payload: dict | BaseModel) -> Any:
        try:
            req = payload if isinstance(payload, self.input_model) else self.input_model(**payload)
        except ValidationError as exc:
            raise ToolError(f"invalid arguments for {self.name}: {exc}") from exc
        return self.function(req)


@dataclass
class ToolCallRecord:
    tool: str
    success: bool
    ms: float
    error: str | None = None


class ToolRegistry:
    """Dispatches validated calls and keeps per-tool reliability stats."""

    def __init__(self, tools: list[Tool] | None = None):
        self.tools: dict[str, Tool] = {t.name: t for t in (tools or [])}
        self.calls: list[ToolCallRecord] = []

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def call(self, name: str, payload: dict | BaseModel) -> Any:
        if name not in self.tools:
            raise ToolError(f"unknown tool {name}")
        t0 = time.perf_counter()
        try:
            out = self.tools[name](payload)
            self.calls.append(ToolCallRecord(name, True, (time.perf_counter() - t0) * 1000))
            return out
        except Exception as exc:
            self.calls.append(ToolCallRecord(name, False, (time.perf_counter() - t0) * 1000,
                                             f"{type(exc).__name__}: {exc}"))
            raise

    def success_rate(self, name: str | None = None) -> float:
        calls = [c for c in self.calls if name is None or c.tool == name]
        return sum(c.success for c in calls) / len(calls) if calls else 1.0


# --------------------------------------------------------------------------
# Memory (notebook Topic 3.1): short-term rolling window + long-term notes
# --------------------------------------------------------------------------


@dataclass
class MemoryEvent:
    step: int
    role: str
    text: str
    tags: tuple[str, ...] = ()


class DualMemory:
    def __init__(self, short_window: int = 6, promote: Callable[[MemoryEvent], bool] | None = None):
        self.short_term: Deque[MemoryEvent] = deque(maxlen=short_window)
        self.long_term: list[MemoryEvent] = []
        self._promote = promote or (lambda e: bool(e.tags))
        self._step = 0

    def record(self, role: str, text: str, tags: tuple[str, ...] = ()) -> MemoryEvent:
        self._step += 1
        ev = MemoryEvent(self._step, role, text, tags)
        self.short_term.append(ev)
        if self._promote(ev):
            self.long_term.append(ev)
        return ev

    def recent(self, role: str | None = None) -> list[MemoryEvent]:
        return [e for e in self.short_term if role is None or e.role == role]

    def recall(self, tag: str) -> list[MemoryEvent]:
        return [e for e in self.long_term if tag in e.tags]

    def clear(self) -> None:
        self.short_term.clear()
        self.long_term.clear()
        self._step = 0


# --------------------------------------------------------------------------
# Planning (notebook Topic 3.2, patterns repo Step/Task): DAG + acceptance
# --------------------------------------------------------------------------


@dataclass
class PlanNode:
    name: str
    agent: str
    depends_on: set[str]
    acceptance: Callable[[Any], bool]
    description: str = ""


def topo_sort(dag: dict[str, set[str]]) -> list[str]:
    remaining = {n: set(d) for n, d in dag.items()}
    order: list[str] = []
    while remaining:
        ready = sorted(n for n, d in remaining.items() if not d)
        if not ready:
            raise ValueError("cycle detected in plan")
        node = ready[0]
        order.append(node)
        remaining.pop(node)
        for deps in remaining.values():
            deps.discard(node)
    return order


class Plan:
    def __init__(self, nodes: list[PlanNode]):
        self.nodes = {n.name: n for n in nodes}
        for n in nodes:
            unknown = n.depends_on - set(self.nodes)
            if unknown:
                raise ValueError(f"{n.name} depends on unknown steps {unknown}")
        self.order = topo_sort({n.name: n.depends_on for n in nodes})

    def check(self, step: str, state: Any) -> bool:
        return bool(self.nodes[step].acceptance(state))


# --------------------------------------------------------------------------
# Reflection (patterns repo ReflectionAgent, notebook Topic 3.3 critic)
# --------------------------------------------------------------------------

T = TypeVar("T")


@dataclass
class ReflectionResult(Generic[T]):
    output: T
    score: float
    iterations: int
    stop: StopSignal
    history: list[float]


def reflect(generate: Callable[[int], T], critique: Callable[[T], float], target: float,
            max_iterations: int = 2) -> ReflectionResult[T]:
    """generate(attempt) -> output; critique(output) -> score in [0, 1].
    Keeps the best attempt; stops at the target score or the iteration cap."""
    best, best_score, history = None, -1.0, []
    for attempt in range(max_iterations):
        out = generate(attempt)
        score = critique(out)
        history.append(score)
        if score > best_score:
            best, best_score = out, score
        if score >= target:
            return ReflectionResult(best, best_score, attempt + 1, StopSignal.SUCCESS, history)
    return ReflectionResult(best, best_score, max_iterations, StopSignal.STEP_LIMIT, history)
