"""Pydantic data models shared by all five agents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EmailMessage(BaseModel):
    """One parsed, cleaned Enron email."""

    id: str
    sender: str
    recipients: list[str] = []
    subject: str = ""
    body: str
    timestamp: datetime | None = None
    folder: str = ""
    mailbox: str = ""

    @field_validator("body")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("email body is empty after cleaning")
        return v


class StyleHistoryPoint(BaseModel):
    batch_index: int
    n_emails: int
    period_start: datetime | None = None
    period_end: datetime | None = None
    drift: float | None = None  # 1 - cosine(previous profile, new profile)
    batch_similarity: float | None = None  # cosine(batch centroid, previous profile)


class StyleProfile(BaseModel):
    """Learned communication style of one employee.

    ``style_features`` holds the 11+ human-readable features; ``style_vector``
    is the Standard Scaler + PCA representation the style score compares with.
    The scaler/PCA parameters are stored inline so the profile is a single
    portable JSON file (no pickles).
    """

    employee_name: str
    mailbox: str
    style_features: dict[str, Any]
    feature_names: list[str]
    feature_means: list[float]  # raw (unscaled) per-feature means, EMA-updated
    style_vector: list[float]
    scaler_mean: list[float]
    scaler_scale: list[float]
    pca_mean: list[float]
    pca_components: list[list[float]]
    pca_explained_variance_ratio: list[float]
    alpha: float
    z_clip: float = 5.0
    topic_neutral_features: list[str] = []
    n_emails: int
    n_batches: int
    greeting_counts: dict[str, int] = {}
    signoff_counts: dict[str, int] = {}
    common_phrases: list[str] = []
    history: list[StyleHistoryPoint] = []
    last_updated: datetime = Field(default_factory=_utcnow)


class KnowledgeChunk(BaseModel):
    content: str
    source_topic: str
    source_field: str
    section: str = ""
    chunk_index: int
    embedding: list[float] | None = None


class RetrievedChunk(BaseModel):
    chunk: KnowledgeChunk
    similarity: float
    rank: int


class Citation(BaseModel):
    marker: int
    source_topic: str
    section: str
    chunk_index: int
    similarity: float

    def render(self) -> str:
        return f"[{self.marker}] {self.source_topic} - {self.section} (chunk #{self.chunk_index})"


class EvidenceSentence(BaseModel):
    text: str
    chunk_index: int
    citation_marker: int
    query_similarity: float


class RAGAnswer(BaseModel):
    """Neutral, factual answer assembled from retrieved chunks."""

    query: str
    sentences: list[EvidenceSentence]
    hedged: bool = False
    citations: list[Citation]
    retrieved: list[RetrievedChunk]
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0

    @property
    def text(self) -> str:
        return " ".join(f"{s.text} [{s.citation_marker}]" for s in self.sentences)


class StyledResponse(BaseModel):
    text: str  # full message as delivered (greeting + body + closing + sign-off + sources)
    body_sentences: list[str]
    greeting: str | None = None
    opener: str | None = None
    closing: str | None = None
    signoff: str | None = None
    style_score: float = 0.0
    candidates_considered: int = 1

    @property
    def message_without_sources(self) -> str:
        return self.text.split("\n\nSources:")[0]


Decision = Literal["deliver", "fallback"]


class EvaluationResult(BaseModel):
    query: str
    response: str
    style_score: float = Field(ge=0, le=1)
    groundedness_score: float = Field(ge=0, le=1)
    confidence_score: float = Field(ge=0, le=1)
    final_score: float = Field(ge=0, le=1)
    decision: Decision
    threshold: float
    weights: dict[str, float]
    hedge_count: int = 0
    components: dict[str, float] = {}
    evaluation_ms: float = 0.0
    timestamp: datetime = Field(default_factory=_utcnow)


TriggerReason = Literal["system_error", "user_request", "low_confidence", "high_uncertainty"]


class CalendarSlot(BaseModel):
    start: datetime
    end: datetime
    booking_link: str


class FallbackResponse(BaseModel):
    trigger_reason: TriggerReason
    context_summary: str
    calendar_link: str
    available_slots: list[CalendarSlot]
    message: str
    query: str
    final_score: float | None = None
    timestamp: datetime = Field(default_factory=_utcnow)


class ConversationTurn(BaseModel):
    role: Literal["user", "clone"]
    text: str
    timestamp: datetime = Field(default_factory=_utcnow)


class PlannerResult(BaseModel):
    """Everything the planner knows about one processed query."""

    query: str
    decision: Decision
    response_text: str
    trigger_reason: TriggerReason | None = None
    evaluation: EvaluationResult | None = None
    fallback: FallbackResponse | None = None
    citations: list[Citation] = []
    timings_ms: dict[str, float] = {}
    total_ms: float = 0.0
    errors: list[str] = []
    agents_invoked: list[str] = []
    reflections: int = 0
    trace: list[dict] = []
