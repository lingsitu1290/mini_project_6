"""Phase 4 - FallbackAgent: hand the conversation to the real person.

Trigger priority (first match wins):
  1. system_error      - any component failed
  2. user_request      - the user asked for a call / a human
  3. low_confidence    - final score below the threshold
  4. high_uncertainty  - passing score but too many hedging phrases
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from ..config import AppConfig
from ..models import (
    CalendarSlot,
    Citation,
    ConversationTurn,
    EvaluationResult,
    FallbackResponse,
    TriggerReason,
)

log = logging.getLogger(__name__)

# Deliberately narrow: "schedule", "time" and "process" are CPU-scheduling
# vocabulary in this knowledge base, so "How does the OS schedule CPU time?"
# must NOT be read as a booking request.
_BOOKING_RE = re.compile(
    r"\b(schedule|book|set up|arrange|organi[sz]e)\s+(a |an |some )?(quick |short |brief )?"
    r"(call|meeting|chat|appointment|video call|phone call|time with)\b"
    r"|\b(talk|speak|chat)\s+(to|with)\s+(someone|somebody|a human|a person|a real person|"
    r"you directly|you in person|you live|vince)\b"
    r"|\b(can|could|shall) we (meet|talk|chat|have a call)\b"
    r"|\b(get|hop|jump) on a (call|phone call|zoom)\b",
    re.I,
)

_REASON_TEXT = {
    "system_error": "part of my system ran into a problem while preparing an answer",
    "user_request": "you asked to talk directly",
    "low_confidence": "I am not confident my reference material answers this well enough",
    "high_uncertainty": "my draft answer contained too many qualifications to be useful",
}


class FallbackAgent:
    name = "FallbackAgent"

    def __init__(self, cfg: AppConfig, style_agent=None,
                 clock: Callable[[], datetime] | None = None):
        self.cfg = cfg
        self.style_agent = style_agent
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    # --------------------------------------------------------------- triggers
    def is_booking_request(self, query: str) -> bool:
        low = " ".join(query.lower().split())
        return any(p in low for p in self.cfg.fallback.booking_phrases) or bool(_BOOKING_RE.search(low))

    def decide(self, query: str, evaluation: EvaluationResult | None,
               system_error: str | None = None) -> TriggerReason | None:
        """None means deliver the response."""
        if system_error:
            return "system_error"
        if self.is_booking_request(query):
            return "user_request"
        if evaluation is None:
            return "system_error"
        if evaluation.final_score < evaluation.threshold:
            return "low_confidence"
        if evaluation.hedge_count > self.cfg.fallback.max_hedges_before_fallback:
            return "high_uncertainty"
        return None

    # --------------------------------------------------------------- calendar
    def available_slots(self, now: datetime | None = None) -> list[CalendarSlot]:
        """Next ``n_slots`` working-hour slots (10:00 and 14:00 local, weekdays),
        starting the next business day."""
        fb = self.cfg.fallback
        tz = ZoneInfo(fb.timezone)
        local = (now or self.clock()).astimezone(tz)
        start_h, end_h = fb.working_hours
        hours = [h for h in (10, 14) if start_h <= h and h + fb.meeting_minutes / 60 <= end_h]
        slots: list[CalendarSlot] = []
        day = local.date() + timedelta(days=1)
        while len(slots) < fb.n_slots:
            if day.weekday() < 5:
                for h in hours:
                    s = datetime.combine(day, dtime(h, 0), tzinfo=tz)
                    e = s + timedelta(minutes=fb.meeting_minutes)
                    slots.append(CalendarSlot(start=s, end=e, booking_link=self.slot_link(s)))
                    if len(slots) == fb.n_slots:
                        break
            day += timedelta(days=1)
        return slots

    def calendar_link(self, reference: str | None = None) -> str:
        fb = self.cfg.fallback
        base = f"{fb.calendar_base_url}/{fb.meeting_minutes}min"
        return f"{base}?{urlencode({'ref': reference})}" if reference else base

    def slot_link(self, start: datetime) -> str:
        fb = self.cfg.fallback
        q = urlencode({"date": start.date().isoformat(), "slot": start.isoformat()})
        return f"{fb.calendar_base_url}/{fb.meeting_minutes}min?{q}"

    # ---------------------------------------------------------------- summary
    def summarize_context(self, query: str, reason: TriggerReason,
                          evaluation: EvaluationResult | None,
                          history: list[ConversationTurn] | None = None,
                          citations: list[Citation] | None = None,
                          error: str | None = None) -> str:
        fb = self.cfg.fallback
        lines = [f"Question: \"{query.strip()}\""]
        earlier = [t.text for t in (history or []) if t.role == "user" and t.text.strip() != query.strip()]
        if earlier:
            recent = earlier[-(fb.summary_max_turns - 1):]
            lines.append("Earlier in this conversation: " + "; ".join(f"\"{t[:80]}\"" for t in recent))
        if citations:
            best = max(citations, key=lambda c: c.similarity)
            lines.append(f"Closest reference material: {best.source_topic} - {best.section} "
                         f"(similarity {best.similarity:.2f})")
        else:
            lines.append("Closest reference material: none found")
        why = _REASON_TEXT[reason]
        if reason == "low_confidence" and evaluation is not None:
            why += (f" (final score {evaluation.final_score:.2f} < {evaluation.threshold:.2f}: "
                    f"style {evaluation.style_score:.2f}, groundedness "
                    f"{evaluation.groundedness_score:.2f}, confidence {evaluation.confidence_score:.2f})")
        elif reason == "high_uncertainty" and evaluation is not None:
            why += f" ({evaluation.hedge_count} hedging phrases)"
        elif reason == "system_error" and error:
            why += f" ({error[:120]})"
        lines.append(f"Why a call: {why}.")
        return "\n".join(lines)

    # ---------------------------------------------------------------- message
    def build(self, query: str, reason: TriggerReason, evaluation: EvaluationResult | None = None,
              history: list[ConversationTurn] | None = None, citations: list[Citation] | None = None,
              user_name: str | None = None, error: str | None = None) -> FallbackResponse:
        fb = self.cfg.fallback
        summary = self.summarize_context(query, reason, evaluation, history, citations, error)
        ref = hashlib.sha1(f"{query}|{self.clock().isoformat()}".encode()).hexdigest()[:10]
        link = self.calendar_link(ref)
        slots = self.available_slots()
        slot_lines = "\n".join(f"- {s.start.strftime('%a %b %d, %I:%M %p %Z')}: {s.booking_link}"
                               for s in slots)
        ack = {
            "user_request": "I shall be glad to talk.",
            "system_error": "I could not put together a reliable answer right now.",
            "low_confidence": "I would rather not guess on this one.",
            "high_uncertainty": "I would rather not give you a half answer.",
        }[reason]
        body = [
            f"{ack} {_REASON_TEXT[reason][0].upper()}{_REASON_TEXT[reason][1:]}, "
            f"so let us set up a {fb.meeting_minutes}-minute call.",
            "",
            "What I will bring to the call:",
            summary,
            "",
            f"Book any open time here: {link}",
            "Next available slots:",
            slot_lines,
            "",
            "On the call we shall go through your question and I will follow up in writing "
            "with anything I need to check.",
        ]
        greeting, signoff = self._frame(user_name)
        parts = ([greeting] if greeting else []) + ["\n".join(body)] + ([signoff] if signoff else [])
        message = "\n\n".join(parts)
        return FallbackResponse(
            trigger_reason=reason, context_summary=summary, calendar_link=link,
            available_slots=slots, message=message, query=query,
            final_score=evaluation.final_score if evaluation else None,
        )

    def _frame(self, user_name: str | None) -> tuple[str | None, str | None]:
        """Greeting / sign-off in the employee's style (plain if no profile)."""
        try:
            if self.style_agent is not None and self.style_agent.profile is not None:
                greeting = self.style_agent.greeting_options(user_name)[0]
                return greeting, self.style_agent.signoff()
        except Exception as exc:  # the fallback path must never fail on styling
            log.warning("fallback styling failed: %s", exc)
        return (f"{user_name}," if user_name else "Hello,"), self.cfg.employee.first_name

    @staticmethod
    def log(resp: FallbackResponse, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(json.loads(resp.model_dump_json())) + "\n")
