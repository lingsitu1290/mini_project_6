"""Central, file-backed configuration.

Every tunable number in the system lives here so that nothing is hard-coded
inside an agent. ``config/default.json`` overrides these defaults; every change
to a threshold or weight there must have a matching ITERATION_LOG.md entry.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.json"

# CrewAI ships telemetry/tracing that phones home and can prompt interactively.
# The clone must run offline and non-interactively, so disable both up front.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class PathsConfig(BaseModel):
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    emails_dir: Path = PROJECT_ROOT / "data" / "emails"
    models_dir: Path = PROJECT_ROOT / "data" / "models"
    rag_dir: Path = PROJECT_ROOT / "data" / "rag"
    evaluations_dir: Path = PROJECT_ROOT / "data" / "evaluations"
    fallback_logs_dir: Path = PROJECT_ROOT / "data" / "fallback_logs"
    logs_dir: Path = PROJECT_ROOT / "data" / "logs"
    results_dir: Path = PROJECT_ROOT / "results"

    @property
    def faiss_dir(self) -> Path:
        return self.rag_dir / "faiss_index"

    @property
    def chunks_metadata(self) -> Path:
        return self.rag_dir / "chunks_metadata.json"

    @property
    def figures_dir(self) -> Path:
        return self.results_dir / "figures"

    def ensure(self) -> None:
        for p in (
            self.data_dir, self.raw_dir, self.emails_dir, self.models_dir,
            self.rag_dir, self.faiss_dir, self.evaluations_dir,
            self.fallback_logs_dir, self.logs_dir, self.results_dir,
            self.figures_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


class EmployeeConfig(BaseModel):
    mailbox: str = "kaminski-v"
    display_name: str = "Vince Kaminski"
    first_name: str = "Vince"
    # Lower-case substrings that must appear in the From field for an email to
    # count as written by the employee (sent folders also contain forwards
    # stored on behalf of assistants).
    sender_patterns: list[str] = ["kaminski"]
    # Other employees' sent mail defines the "average Enron writer" that the
    # Standard Scaler + PCA space is centred on (see ChatStyleAgent docstring).
    background_mailboxes: list[str] = [
        "allen-p", "beck-s", "love-p", "shankman-j",
        "white-s", "mcconnell-m", "lenhart-m", "arnold-j",
    ]
    max_background_per_mailbox: int = 300
    hf_repo: str = "enronarchive/mail"


class StyleConfig(BaseModel):
    alpha: float = Field(0.3, gt=0, le=1)
    batch_size: int = Field(50, ge=10)
    pca_components: int = Field(8, ge=2)
    # Standardised features are winsorised to [-z_clip, z_clip] before PCA.
    z_clip: float = Field(5.0, gt=0)
    # Features whose value in an answer is fixed by the retrieved textbook
    # sentences (the facts), not by the writer. When *any* text is scored they
    # are set to the profile value, so the style score compares manner only.
    # All features are still extracted, scaled and PCA-projected.
    topic_neutral_features: list[str] = []
    min_words: int = 5
    max_words: int = 400
    holdout_fraction: float = Field(0.15, ge=0, lt=0.5)
    n_common_phrases: int = 10
    # Style application searches over this many body-sentence counts and keeps
    # the candidate with the highest style score.
    min_body_sentences: int = 2
    max_body_sentences: int = 5
    # Candidate selection keeps the longest styled answer that reaches this score.
    style_target: float = Field(0.90, ge=0, le=1)
    max_sentence_words: int = 18


class RAGConfig(BaseModel):
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    dataset: str = "open-phi/textbooks"
    field: str = "computer_science"
    topics: list[str] = [
        "Computer Networking: A Top-Down Approach",
        "Introduction to Database Systems",
        "Introduction to Operating Systems",
        "Distributed Systems",
        "Computer Security",
    ]
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    # Sentences pulled from retrieved chunks into the neutral answer.
    answer_sentences: int = 4
    # Below this query-sentence cosine a sentence is not used as evidence; if
    # nothing clears it the answer is explicitly hedged.
    min_sentence_similarity: float = 0.30
    anaphora_penalty: float = 0.08
    hedge_preamble: str = ("I am not sure our reference material covers this directly; "
                           "the closest thing I found might be the following.")
    no_answer_text: str = "I do not have material on this topic."


class EvaluatorConfig(BaseModel):
    style_weight: float = 0.4
    groundedness_weight: float = 0.4
    confidence_weight: float = 0.2
    threshold: float = 0.75
    # Raw MiniLM cosine similarities are mapped linearly onto [0, 1] between
    # these two anchors (see ITERATION_LOG.md for how they were chosen).
    relevance_floor: float = 0.15
    relevance_ceiling: float = 0.55
    expected_length_words: int = 60
    hedge_penalty: float = 0.15
    max_hedge_penalty: float = 0.5
    # Confidence = a*relevance + b*completeness + c*agreement - hedge penalty
    confidence_relevance_weight: float = 0.5
    confidence_completeness_weight: float = 0.3
    confidence_agreement_weight: float = 0.2

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> "EvaluatorConfig":
        total = self.style_weight + self.groundedness_weight + self.confidence_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"evaluation weights must sum to 1.0, got {total:.4f}")
        conf = (self.confidence_relevance_weight + self.confidence_completeness_weight
                + self.confidence_agreement_weight)
        if abs(conf - 1.0) > 1e-6:
            raise ValueError(f"confidence weights must sum to 1.0, got {conf:.4f}")
        if not self.relevance_floor < self.relevance_ceiling:
            raise ValueError("relevance_floor must be < relevance_ceiling")
        return self


HEDGING_PHRASES_DEFAULT = [
    "i'm not sure", "i am not sure", "not certain", "might be", "may be",
    "possibly", "i think", "perhaps", "i guess", "unclear", "it seems",
    "i don't know", "i do not know", "hard to say", "probably",
]

BOOKING_PHRASES_DEFAULT = [
    "schedule a call", "schedule a meeting", "set up a call", "set up a meeting",
    "book a call", "book a meeting", "book time", "talk to someone",
    "speak to someone", "speak with someone", "talk to a human", "speak to a human",
    "talk to you directly", "speak with you directly", "talk directly",
    "meet with you", "get on a call", "hop on a call", "phone call",
    "can we meet", "set up a time", "calendar",
]


class FallbackConfig(BaseModel):
    booking_phrases: list[str] = BOOKING_PHRASES_DEFAULT
    hedging_phrases: list[str] = HEDGING_PHRASES_DEFAULT
    max_hedges_before_fallback: int = 3
    calendar_base_url: str = "https://cal.com/vince-kaminski-clone"
    meeting_minutes: int = 30
    timezone: str = "America/Chicago"
    working_hours: tuple[int, int] = (9, 17)
    n_slots: int = 5
    summary_max_turns: int = 5

    @field_validator("booking_phrases", "hedging_phrases")
    @classmethod
    def _lower(cls, v: list[str]) -> list[str]:
        return [p.lower() for p in v]


class PlannerConfig(BaseModel):
    # Reflection: on a low score, retry once with top_k * multiplier chunks.
    max_reflections: int = Field(1, ge=0, le=3)
    reflection_k_multiplier: int = Field(2, ge=1)


class AppConfig(BaseModel):
    paths: PathsConfig = PathsConfig()
    employee: EmployeeConfig = EmployeeConfig()
    style: StyleConfig = StyleConfig()
    rag: RAGConfig = RAGConfig()
    evaluator: EvaluatorConfig = EvaluatorConfig()
    fallback: FallbackConfig = FallbackConfig()
    planner: PlannerConfig = PlannerConfig()
    seed: int = 42

    @classmethod
    def load(cls, path: Path | str | None = None, **overrides: Any) -> "AppConfig":
        """Load defaults, then the JSON file (if any), then keyword overrides.

        ``overrides`` are nested dicts, e.g. ``evaluator={"threshold": 0.7}``.
        """
        data: dict[str, Any] = {}
        path = Path(path) if path else DEFAULT_CONFIG_PATH
        if path.exists():
            data = json.loads(path.read_text())
        for section, values in overrides.items():
            if isinstance(values, dict):
                data.setdefault(section, {}).update(values)
            else:
                data[section] = values
        return cls.model_validate(data)
