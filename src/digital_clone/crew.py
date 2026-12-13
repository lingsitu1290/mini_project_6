"""CrewAI view of the five agents.

The production path is the deterministic ``CloneFlow`` (a CrewAI Flow) inside
PlannerAgent: it needs no LLM and answers in ~20 ms. This module exposes the
same agents as CrewAI ``Agent`` objects whose tools call the real
implementations, so an LLM-driven Crew can use them as well
(``python chat.py --crew-llm`` when an OpenAI/Anthropic key is configured).
"""

from __future__ import annotations

import json
import os

from crewai import Agent, Crew, Process, Task
from crewai.tools import BaseTool
from pydantic import Field

from .agents.planner_agent import PlannerAgent


class _PlannerTool(BaseTool):
    planner: PlannerAgent = Field(exclude=True)

    model_config = {"arbitrary_types_allowed": True}


class RetrieveKnowledgeTool(_PlannerTool):
    name: str = "retrieve_knowledge"
    description: str = "Search the computer-systems textbooks and return a cited, neutral answer."

    def _run(self, query: str) -> str:
        ans = self.planner.rag.answer(query)
        return json.dumps({"answer": ans.text, "hedged": ans.hedged,
                           "citations": [c.render() for c in ans.citations]})


class ApplyStyleTool(_PlannerTool):
    name: str = "apply_employee_style"
    description: str = "Rewrite the knowledge-base answer to a query in the employee's email style."

    def _run(self, query: str, user_name: str = "") -> str:
        styled = self.planner.style.apply_style(self.planner.rag.answer(query), user_name or None)
        return styled.text


class EvaluateResponseTool(_PlannerTool):
    name: str = "evaluate_response"
    description: str = "Score a query's styled answer for style, groundedness and confidence."

    def _run(self, query: str) -> str:
        p = self.planner
        ans = p.rag.answer(query)
        ev = p.evaluator.evaluate(query, p.style.apply_style(ans), ans)
        return ev.model_dump_json(include={"style_score", "groundedness_score", "confidence_score",
                                           "final_score", "decision"})


class BookCallTool(_PlannerTool):
    name: str = "book_call"
    description: str = "Create a calendar booking message with a context summary for the user."

    def _run(self, query: str, reason: str = "user_request") -> str:
        reason = reason if reason in ("system_error", "user_request", "low_confidence",
                                      "high_uncertainty") else "user_request"
        return self.planner.fallback.build(query, reason, history=self.planner.conversation()).message


class AnswerAsCloneTool(_PlannerTool):
    name: str = "answer_as_clone"
    description: str = "Run the full digital-clone pipeline (retrieve, style, evaluate, deliver or book)."

    def _run(self, query: str, user_name: str = "") -> str:
        return self.planner.process(query, user_name or None).response_text


def default_llm() -> str | None:
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic/claude-haiku-5-5"
    if os.getenv("OPENAI_API_KEY"):
        return "openai/gpt-4o-mini"
    return None


def build_agents(planner: PlannerAgent, llm: str | None = None) -> dict[str, Agent]:
    llm = llm or default_llm() or "openai/gpt-4o-mini"  # constructing needs no key
    emp = planner.cfg.employee.display_name
    common = {"llm": llm, "allow_delegation": False, "verbose": False}
    return {
        "ChatStyleAgent": Agent(
            role="Communication Style Specialist",
            goal=f"Write every answer exactly the way {emp} writes email",
            backstory=f"Learned {emp}'s style from {planner.style.profile.n_emails} of his sent emails.",
            tools=[ApplyStyleTool(planner=planner)], **common),
        "RAGAgent": Agent(
            role="Knowledge Retrieval Specialist",
            goal="Find the textbook passages that answer the question and cite them",
            backstory="Maintains a FAISS index over computer-systems textbooks.",
            tools=[RetrieveKnowledgeTool(planner=planner)], **common),
        "EvaluatorAgent": Agent(
            role="Quality Evaluator",
            goal="Score style, groundedness and confidence and decide deliver vs. fallback",
            backstory="Applies FinalScore = 0.4*style + 0.4*groundedness + 0.2*confidence.",
            tools=[EvaluateResponseTool(planner=planner)], **common),
        "FallbackAgent": Agent(
            role="Scheduling Assistant",
            goal="Offer a call with a useful summary whenever the clone should not answer",
            backstory="Knows the employee's calendar and working hours.",
            tools=[BookCallTool(planner=planner)], **common),
        "PlannerAgent": Agent(
            role="Digital Clone Orchestrator",
            goal="Route each user message through retrieval, styling, evaluation and fallback",
            backstory="Coordinates the four specialist agents.",
            tools=[AnswerAsCloneTool(planner=planner)], **common),
    }


def build_crew(planner: PlannerAgent, query: str, user_name: str | None = None,
               llm: str | None = None) -> Crew:
    """Sequential LLM crew: retrieve -> style -> evaluate -> deliver/book."""
    a = build_agents(planner, llm)
    t1 = Task(description=f"Retrieve and cite knowledge for: {query}",
              expected_output="Neutral answer with citations", agent=a["RAGAgent"])
    t2 = Task(description=f"Rewrite the answer to '{query}' in the employee's style for "
                          f"{user_name or 'the user'}.",
              expected_output="Styled email reply", agent=a["ChatStyleAgent"], context=[t1])
    t3 = Task(description=f"Evaluate the styled answer to '{query}'.",
              expected_output="JSON scores and decision", agent=a["EvaluatorAgent"], context=[t2])
    t4 = Task(description="If the decision is fallback, produce a booking message; otherwise "
                          "return the styled answer unchanged.",
              expected_output="Final message to the user", agent=a["FallbackAgent"], context=[t2, t3])
    return Crew(agents=list(a.values())[:4], tasks=[t1, t2, t3, t4], process=Process.sequential,
                verbose=False)
