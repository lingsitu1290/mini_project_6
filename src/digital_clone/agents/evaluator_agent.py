"""Phase 3 - EvaluatorAgent: score every response before it is delivered.

FinalScore = w_s * Style + w_g * Groundedness + w_c * Confidence
(default 0.4 / 0.4 / 0.2, configurable, validated to sum to 1)

Style        - ChatStyleAgent.style_score on the message (sources block removed).
Groundedness - for each *claim* sentence of the message (greeting, opener,
               closing and sign-off lines carry no facts and are excluded):
                 support   = max(semantic, lexical) support by a retrieved chunk
                 relevance = calibrated cosine(query, claim)
               groundedness = mean(support * relevance). A claim copied from an
               irrelevant chunk is "supported" but does not answer the
               question, so it does not count as grounded *for this query*.
Confidence   - a * retrieval relevance (calibrated mean top-k similarity)
             + b * completeness (message length vs the employee's typical length)
             + c * corroboration (share of top-k chunks that are individually relevant)
             - hedge penalty (0.15 per hedging phrase, capped at 0.5)
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import numpy as np

from ..config import AppConfig
from ..embeddings import Embedder
from ..models import EvaluationResult, RAGAnswer, StyledResponse
from ..text_utils import split_sentences, words
from .style_agent import ChatStyleAgent
from .style_features import SIGNOFF_PHRASE_RE, detect_greeting

log = logging.getLogger(__name__)

_MARKER_RE = re.compile(r"\s*\[\d+\]")
_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "and", "or", "for", "is", "are", "be", "it",
    "this", "that", "with", "at", "as", "by", "from", "was", "were", "which", "can", "its",
    "their", "these", "those", "such", "into", "also", "used", "use", "each", "other",
}


def count_hedges(text: str, phrases: list[str]) -> int:
    low = " " + " ".join(text.lower().split()) + " "
    return sum(low.count(p) for p in phrases)


class EvaluatorAgent:
    name = "EvaluatorAgent"

    def __init__(self, cfg: AppConfig, style_agent: ChatStyleAgent, embedder: Embedder,
                 chunk_embedding=None):
        """``chunk_embedding(chunk_index) -> np.ndarray`` comes from the RAG index."""
        self.cfg = cfg
        self.style_agent = style_agent
        self.embedder = embedder
        self.chunk_embedding = chunk_embedding

    @property
    def weights(self) -> dict[str, float]:
        e = self.cfg.evaluator
        return {"style": e.style_weight, "groundedness": e.groundedness_weight,
                "confidence": e.confidence_weight}

    def calibrate(self, sim: float | np.ndarray) -> float | np.ndarray:
        e = self.cfg.evaluator
        return np.clip((np.asarray(sim) - e.relevance_floor)
                       / (e.relevance_ceiling - e.relevance_floor), 0.0, 1.0)

    # ------------------------------------------------------------- components
    def claim_sentences(self, styled: StyledResponse) -> list[str]:
        """Factual sentences of the message, found independently of how the
        style agent built it: style-only lines (greeting, learned openers and
        closings, sign-off) are removed."""
        msg = styled.message_without_sources
        prof = self.style_agent.profile
        style_lines = set()
        if prof is not None:
            style_lines = {s.lower() for s in prof.style_features.get("opening_lines", [])
                           + prof.style_features.get("closing_lines", [])}
        lines = [ln.strip() for ln in msg.split("\n") if ln.strip()]
        if lines and detect_greeting(msg):
            lines = lines[1:]
        sig = {s.lower() for s in self.style_agent.signature_names}
        while lines and (lines[-1].strip(",.!").lower() in sig or SIGNOFF_PHRASE_RE.match(lines[-1])):
            lines.pop()
        claims = []
        for s in split_sentences("\n\n".join(lines)):
            plain = _MARKER_RE.sub("", s).strip()
            if plain.lower() in style_lines or len(words(plain)) < 4:
                continue
            claims.append(plain)
        return claims

    def groundedness(self, query_emb: np.ndarray, claims: list[str],
                     answer: RAGAnswer) -> tuple[float, dict]:
        if not claims or not answer.retrieved:
            return 0.0, {"n_claims": len(claims), "support": 0.0, "claim_relevance": 0.0}
        C = self.embedder.encode(claims)
        if self.chunk_embedding is not None:
            K = np.vstack([self.chunk_embedding(r.chunk.chunk_index) for r in answer.retrieved])
        else:
            K = self.embedder.encode([r.chunk.content for r in answer.retrieved])
        sem = (C @ K.T).max(axis=1)  # semantic support by the best chunk
        context = set()
        for r in answer.retrieved:
            context.update(w.lower() for w in words(r.chunk.content))
        lex = []
        for c in claims:
            content = [w.lower() for w in words(c) if w.lower() not in _STOP]
            lex.append(sum(w in context for w in content) / max(len(content), 1))
        support = np.maximum(np.clip(sem, 0, 1), np.array(lex))
        relevance = self.calibrate(C @ query_emb)
        per_claim = support * relevance
        return float(per_claim.mean()), {
            "n_claims": len(claims), "support": float(support.mean()),
            "claim_relevance": float(relevance.mean()),
        }

    def confidence(self, message: str, answer: RAGAnswer) -> tuple[float, dict]:
        e = self.cfg.evaluator
        sims = np.array([r.similarity for r in answer.retrieved]) if answer.retrieved else np.zeros(1)
        relevance = float(self.calibrate(sims.mean()))
        prof = self.style_agent.profile
        expected = e.expected_length_words
        if prof is not None:
            expected = prof.style_features.get("average_message_length", expected) or expected
        completeness = float(np.clip(len(words(message)) / expected, 0.0, 1.0))
        corroboration = float((self.calibrate(sims) >= 0.5).mean())
        hedges = count_hedges(message, self.cfg.fallback.hedging_phrases)
        penalty = min(hedges * e.hedge_penalty, e.max_hedge_penalty)
        conf = (e.confidence_relevance_weight * relevance
                + e.confidence_completeness_weight * completeness
                + e.confidence_agreement_weight * corroboration - penalty)
        return float(np.clip(conf, 0.0, 1.0)), {
            "retrieval_relevance": relevance, "completeness": completeness,
            "corroboration": corroboration, "hedge_count": hedges, "hedge_penalty": penalty,
            "expected_length_words": float(expected),
        }

    # ------------------------------------------------------------------ main
    def evaluate(self, query: str, styled: StyledResponse, answer: RAGAnswer,
                 query_emb: np.ndarray | None = None) -> EvaluationResult:
        t0 = time.perf_counter()
        e = self.cfg.evaluator
        q = query_emb if query_emb is not None else self.embedder.encode_one(query)
        message = styled.message_without_sources
        style = self.style_agent.style_score(message)
        style_raw = self.style_agent.style_score(message, topic_neutral=False)
        claims = self.claim_sentences(styled)
        ground, gdet = self.groundedness(q, claims, answer)
        conf, cdet = self.confidence(message, answer)
        final = e.style_weight * style + e.groundedness_weight * ground + e.confidence_weight * conf
        final = float(np.clip(final, 0.0, 1.0))
        decision = "deliver" if final >= e.threshold else "fallback"
        comps = {"style_raw": style_raw, **gdet, **{k: float(v) for k, v in cdet.items()}}
        return EvaluationResult(
            query=query, response=styled.text, style_score=style, groundedness_score=ground,
            confidence_score=conf, final_score=final, decision=decision, threshold=e.threshold,
            weights=self.weights, hedge_count=int(cdet["hedge_count"]), components=comps,
            evaluation_ms=(time.perf_counter() - t0) * 1000,
        )

    @staticmethod
    def log(result: EvaluationResult, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(json.loads(result.model_dump_json())) + "\n")
