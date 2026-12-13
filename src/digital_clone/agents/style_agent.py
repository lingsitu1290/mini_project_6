"""Phase 1 - ChatStyleAgent: learn and apply one employee's writing style.

Design
------
Each email becomes a 17-dim numeric feature vector (``style_features.py``).
A Standard Scaler and an (Incremental) PCA are fitted on a *population* of
writers: the employee's training emails plus other Enron employees' sent mail.
That makes the origin of the PCA space "the average Enron writer", so the
employee's centroid points in a meaningful direction (what makes *this*
person's writing different). If the scaler were fitted on the employee alone
(as in the spec's pseudocode, ``fit_transform`` per batch) every centroid
would collapse to ~0 and cosine similarity would be undefined.

The style profile vector is learned **incrementally** - batches of 50 emails
in chronological order, ``profile = (1 - a) * profile + a * batch_centroid``
(a = 0.3). ``update()`` applies the same rule to new emails without refitting
the scaler/PCA or revisiting old emails.

Style score of any text = cosine(PCA(scale(features(text))), profile), clipped
to [0, 1].
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler

from ..config import AppConfig
from ..models import EmailMessage, RAGAnswer, StyleHistoryPoint, StyledResponse, StyleProfile
from ..text_utils import split_sentences, word_count
from .style_features import (
    FEATURE_NAMES,
    detect_greeting,
    detect_signoffs,
    ema_merge,
    feature_matrix,
    feature_vector,
    learn_closing_lines,
    learn_common_phrases,
    learn_opening_lines,
    summarize_emails,
)

log = logging.getLogger(__name__)

# Learned openers/closings are only used when they make sense in a reply to a
# question ("Thanks for your message." yes; "No problem.", "Congratulations.",
# "Well deserved." no - they answer requests or news, not questions). The *wording* still comes from the employee's own emails.
REPLY_OPENER_RE = re.compile(r"^(thanks|thank you|sorry for a delay)", re.I)
REPLY_CLOSING_RE = re.compile(r"let me know|please|thanks|glad|call|talk|questions", re.I)

_CONTRACTIONS = {
    "it's": "it is", "don't": "do not", "doesn't": "does not", "can't": "cannot",
    "won't": "will not", "isn't": "is not", "aren't": "are not", "that's": "that is",
    "there's": "there is", "you're": "you are", "we're": "we are", "they're": "they are",
    "let's": "let us", "i'm": "I am", "wasn't": "was not", "didn't": "did not",
}


def simplify_sentence(sentence: str, max_words: int = 18) -> list[str]:
    """Rule-based sentence shortening toward the employee's short sentences.

    Splits on ';' and on clause boundaries (", while", ", whereas", ", which
    means", ", and"), drops long parentheticals and expands contractions. The
    facts are unchanged - only sentence boundaries move.
    """
    s = re.sub(r"\s*\((?:[^()]*\s){3,}[^()]*\)", "", sentence)  # (long parenthetical)
    for c, full in _CONTRACTIONS.items():
        s = re.sub(rf"\b{re.escape(c)}\b", full, s, flags=re.I)
    if word_count(s) <= max_words:
        return [s.strip()]
    parts = re.split(r";\s+|,\s+(?=(?:while|whereas|which means|and|but|so)\s)", s)
    out = []
    for part in parts:
        part = re.sub(r"^(while|whereas|and|but|so)\s+", "", part.strip(), flags=re.I)
        part = re.sub(r"^which means", "This means", part, flags=re.I)
        if not part:
            continue
        part = part[0].upper() + part[1:]
        if part[-1] not in ".!?":
            part += "."
        out.append(part)
    # never return fragments too short to be sentences
    merged: list[str] = []
    for part in out:
        if merged and word_count(part) < 4:
            merged[-1] = merged[-1].rstrip(".") + ", " + part[0].lower() + part[1:]
        else:
            merged.append(part)
    return merged or [s.strip()]

def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


class StyleNotLearnedError(RuntimeError):
    pass


class ChatStyleAgent:
    """Learns communication style from emails and re-writes answers in it."""

    name = "ChatStyleAgent"

    def __init__(self, cfg: AppConfig, profile: StyleProfile | None = None):
        self.cfg = cfg
        self.profile = profile
        self._arrays()

    # ------------------------------------------------------------------ utils
    @property
    def signature_names(self) -> list[str]:
        emp = self.cfg.employee
        return [emp.first_name, emp.display_name]

    def _arrays(self) -> None:
        p = self.profile
        if p is None:
            return
        self._scaler_mean = np.array(p.scaler_mean)
        self._scaler_scale = np.array(p.scaler_scale)
        self._pca_mean = np.array(p.pca_mean)
        self._components = np.array(p.pca_components)
        self._profile_vec = np.array(p.style_vector)

    def _require(self) -> StyleProfile:
        if self.profile is None:
            raise StyleNotLearnedError("style profile not learned yet - run fit() or load()")
        return self.profile

    def project(self, X: np.ndarray) -> np.ndarray:
        """Standard Scaler + PCA transform using the stored parameters."""
        self._require()
        c = self.profile.z_clip
        Z = np.clip((X - self._scaler_mean) / self._scaler_scale, -c, c)
        return (Z - self._pca_mean) @ self._components.T

    def _neutralize(self, X: np.ndarray) -> np.ndarray:
        p = self._require()
        X = X.copy()
        for name in p.topic_neutral_features:
            i = FEATURE_NAMES.index(name)
            X[:, i] = p.feature_means[i]
        return X

    def vectorize(self, text: str, topic_neutral: bool = True) -> np.ndarray:
        p = self._require()
        x = feature_vector(text, p.common_phrases, self.signature_names)[None, :]
        return self.project(self._neutralize(x) if topic_neutral else x)[0]

    def style_score(self, text: str, topic_neutral: bool = True) -> float:
        """Cosine similarity between the text's style vector and the profile, in [0, 1]."""
        self._require()
        return float(np.clip(_cos(self.vectorize(text, topic_neutral), self._profile_vec), 0.0, 1.0))

    def style_scores(self, texts: list[str], topic_neutral: bool = True) -> np.ndarray:
        p = self._require()
        X = feature_matrix(texts, p.common_phrases, self.signature_names)
        V = self.project(self._neutralize(X) if topic_neutral else X)
        norms = np.linalg.norm(V, axis=1) * np.linalg.norm(self._profile_vec)
        sims = (V @ self._profile_vec) / np.where(norms == 0, 1, norms)
        return np.clip(sims, 0.0, 1.0)

    # --------------------------------------------------------------- learning
    def fit(self, emails: list[EmailMessage], background: list[EmailMessage]) -> StyleProfile:
        """Learn the projection on the population, then the profile incrementally."""
        if len(emails) < self.cfg.style.batch_size:
            raise ValueError(f"need at least {self.cfg.style.batch_size} emails, got {len(emails)}")
        t0 = time.perf_counter()
        sc = self.cfg.style
        emp_texts = [e.body for e in emails]
        bg_texts = [e.body for e in background]
        sig = self.signature_names

        phrases = learn_common_phrases(emp_texts, bg_texts, sc.n_common_phrases,
                                       exclude_names=[self.cfg.employee.display_name])
        closings = learn_closing_lines(emp_texts, sig, top_n=10)
        openers = learn_opening_lines(emp_texts, top_n=10)
        X_emp = feature_matrix(emp_texts, phrases, sig)
        X_bg = feature_matrix(bg_texts, phrases, sig)

        # 1) projection fitted on the population, streamed in batches
        population = np.vstack([X_emp, X_bg]) if len(X_bg) else X_emp
        order = np.random.default_rng(self.cfg.seed).permutation(len(population))
        population = population[order]
        scaler = StandardScaler()
        for chunk in _batches(population, 256):
            scaler.partial_fit(chunk)
        scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
        n_comp = min(sc.pca_components, population.shape[1])
        ipca = IncrementalPCA(n_components=n_comp)
        Zpop = np.clip((population - scaler.mean_) / scale, -sc.z_clip, sc.z_clip)
        for chunk in _batches(Zpop, max(256, n_comp)):
            if len(chunk) >= n_comp:
                ipca.partial_fit(chunk)

        self.profile = StyleProfile(
            employee_name=self.cfg.employee.display_name,
            mailbox=self.cfg.employee.mailbox,
            style_features={},
            feature_names=list(FEATURE_NAMES),
            feature_means=[0.0] * len(FEATURE_NAMES),
            style_vector=[0.0] * n_comp,
            scaler_mean=scaler.mean_.tolist(),
            scaler_scale=scale.tolist(),
            pca_mean=ipca.mean_.tolist(),
            pca_components=ipca.components_.tolist(),
            pca_explained_variance_ratio=ipca.explained_variance_ratio_.tolist(),
            alpha=sc.alpha,
            z_clip=sc.z_clip,
            topic_neutral_features=list(sc.topic_neutral_features),
            n_emails=0,
            n_batches=0,
            common_phrases=phrases,
        )
        self.profile.style_features["closing_lines"] = closings
        self.profile.style_features["opening_lines"] = openers
        self._arrays()
        self._initialised = False

        # 2) the profile itself, learned incrementally over chronological batches
        self.update(emails, _X=X_emp)
        log.info("style profile fitted on %d emails in %.1fs", len(emails), time.perf_counter() - t0)
        return self.profile

    def update(self, new_emails: list[EmailMessage], _X: np.ndarray | None = None) -> StyleProfile:
        """Incremental update: EMA over batches of new emails. No refit of the
        scaler/PCA and no pass over previously seen emails."""
        p = self._require()
        if not new_emails:
            return p
        sc = self.cfg.style
        alpha = p.alpha
        sig = self.signature_names
        X = _X if _X is not None else feature_matrix([e.body for e in new_emails],
                                                     p.common_phrases, sig)
        V = self.project(X)
        profile_vec = self._profile_vec.copy()
        feat_means = np.array(p.feature_means)
        frozen = ("closing_lines", "opening_lines")
        summary = {k: v for k, v in p.style_features.items() if k not in frozen}
        closings = p.style_features.get("closing_lines", [])
        openers = p.style_features.get("opening_lines", [])
        greet = Counter(p.greeting_counts)
        sign = Counter(p.signoff_counts)
        first = p.n_batches == 0

        for start in range(0, len(new_emails), sc.batch_size):
            batch = new_emails[start:start + sc.batch_size]
            Vb, Xb = V[start:start + sc.batch_size], X[start:start + sc.batch_size]
            centroid = Vb.mean(axis=0)
            batch_summary = summarize_emails([e.body for e in batch], p.common_phrases, sig)
            for e in batch:
                greet[detect_greeting(e.body) or "none"] += 1
                for s in detect_signoffs(e.body, sig) or ["none"]:
                    sign[s] += 1
            if first:
                new_vec, feat_means, summary = centroid, Xb.mean(axis=0), batch_summary
                drift = batch_sim = None
                first = False
            else:
                new_vec = (1 - alpha) * profile_vec + alpha * centroid
                feat_means = (1 - alpha) * feat_means + alpha * Xb.mean(axis=0)
                summary = ema_merge(summary, batch_summary, alpha)
                batch_sim = _cos(centroid, profile_vec)
                drift = 1.0 - _cos(new_vec, profile_vec)
            profile_vec = new_vec
            ts = [e.timestamp for e in batch if e.timestamp]
            p.history.append(StyleHistoryPoint(
                batch_index=p.n_batches, n_emails=len(batch),
                period_start=min(ts) if ts else None, period_end=max(ts) if ts else None,
                drift=drift, batch_similarity=batch_sim,
            ))
            p.n_batches += 1
            p.n_emails += len(batch)

        summary["common_phrases"] = p.common_phrases
        summary["closing_lines"] = closings
        summary["opening_lines"] = openers
        p.style_features = summary
        p.style_vector = profile_vec.tolist()
        p.feature_means = feat_means.tolist()
        p.greeting_counts = dict(greet)
        p.signoff_counts = dict(sign)
        p.last_updated = datetime.now(timezone.utc)
        self._arrays()
        return p

    # ------------------------------------------------------------ validation
    def validate(self, holdout: list[EmailMessage], others: list[EmailMessage],
                 topic_neutral: bool = True) -> dict:
        """Does the profile recognise unseen emails by the employee vs. others?"""
        from sklearn.metrics import roc_auc_score

        own = (self.style_scores([e.body for e in holdout], topic_neutral) if holdout
               else np.array([]))
        oth = (self.style_scores([e.body for e in others], topic_neutral) if others
               else np.array([]))
        out = {
            "holdout_n": len(own), "others_n": len(oth),
            "holdout_mean": float(own.mean()) if len(own) else None,
            "holdout_median": float(np.median(own)) if len(own) else None,
            "others_mean": float(oth.mean()) if len(oth) else None,
            "others_median": float(np.median(oth)) if len(oth) else None,
        }
        if len(own) and len(oth):
            y = np.r_[np.ones(len(own)), np.zeros(len(oth))]
            out["auc"] = float(roc_auc_score(y, np.r_[own, oth]))
        if len(own):
            # Aggregate check: the centroid of unseen emails vs the profile.
            p = self._require()
            Vh = self.project(feature_matrix([e.body for e in holdout], p.common_phrases,
                                             self.signature_names))
            out["holdout_centroid_similarity"] = _cos(Vh.mean(axis=0), self._profile_vec)
        if len(oth):
            Vo = self.project(feature_matrix([e.body for e in others], self._require().common_phrases,
                                             self.signature_names))
            out["others_centroid_similarity"] = _cos(Vo.mean(axis=0), self._profile_vec)
        return out

    # ------------------------------------------------------- style application
    def greeting_options(self, user_name: str | None) -> list[str | None]:
        p = self._require()
        counts = Counter(p.greeting_counts)
        counts.pop("none", None)
        if not counts:
            return [None]
        top = counts.most_common(1)[0][0]
        if top == "Name,":
            opts: list[str | None] = [f"{user_name.strip()}," if user_name else "Hello,"]
        else:
            opts = [f"{top} {user_name.strip()}," if user_name else f"{top},"]
        if p.greeting_counts.get("none", 0) / max(sum(p.greeting_counts.values()), 1) > 0.25:
            opts.append(None)
        return opts

    def signoff(self) -> str | None:
        p = self._require()
        counts = Counter(p.signoff_counts)
        counts.pop("none", None)
        counts.pop("Name", None)
        return counts.most_common(1)[0][0] if counts else None

    def closing_options(self, n: int = 2) -> list[str | None]:
        closings = self._require().style_features.get("closing_lines", [])
        return [None] + [c for c in closings if REPLY_CLOSING_RE.search(c)][:n]

    def opener_options(self, n: int = 2) -> list[str | None]:
        openers = self._require().style_features.get("opening_lines", [])
        return [None] + [o for o in openers if REPLY_OPENER_RE.match(o)][:n]

    @staticmethod
    def compose(greeting: str | None, body: list[str], closing: str | None,
                signoff: str | None, opener: str | None = None) -> str:
        parts = []
        if greeting:
            parts.append(greeting)
        parts.append("\n".join(([opener] if opener else []) + body))
        if closing:
            parts.append(closing)
        if signoff:
            parts.append(signoff)
        return "\n\n".join(parts)

    def style_text(self, body: list[str], user_name: str | None = None,
                   min_sentences: int | None = None) -> tuple[str, float, dict, int]:
        """Pick greeting / number of sentences / closing to best match the profile.

        Policy: among candidates whose style score reaches ``style_target``,
        keep the one with the *most* content; otherwise the best-scoring one.
        """
        sc = self.cfg.style
        lo = min(min_sentences if min_sentences is not None else sc.min_body_sentences, len(body))
        hi = min(sc.max_body_sentences, len(body))
        lo = max(lo, 1)
        signoff = self.signoff()
        cands = []
        for k in range(lo, hi + 1):
            for g in self.greeting_options(user_name):
                for o in self.opener_options():
                    for c in self.closing_options():
                        cands.append((g, o, body[:k], c))
        texts = [self.compose(g, b, c, signoff, o) for g, o, b, c in cands]
        scores = self.style_scores(texts)
        target = sc.style_target
        ok = [i for i, s in enumerate(scores) if s >= target]
        if ok:
            best = max(ok, key=lambda i: (len(cands[i][2]), scores[i]))
        else:
            best = int(np.argmax(scores))
        g, o, b, c = cands[best]
        return texts[best], float(scores[best]), {"greeting": g, "opener": o, "closing": c,
                                                  "signoff": signoff, "body": b}, len(cands)

    def apply_style(self, answer: RAGAnswer, user_name: str | None = None) -> StyledResponse:
        body = []
        for s in answer.sentences:
            pieces = simplify_sentence(s.text, self.cfg.style.max_sentence_words)
            body.append(" ".join(pieces[:-1] + [f"{pieces[-1]} [{s.citation_marker}]"]))
        if answer.hedged:
            body = [self.cfg.rag.hedge_preamble] + body
        if not body:
            body = [self.cfg.rag.no_answer_text]
        min_k = self.cfg.style.min_body_sentences + (1 if answer.hedged else 0)
        text, score, parts, n = self.style_text(body, user_name, min_sentences=min_k)
        markers = sorted({s.citation_marker for s in answer.sentences
                          if f"[{s.citation_marker}]" in "\n".join(parts["body"])})
        cites = [c for c in answer.citations if c.marker in markers] or answer.citations[:1]
        sources = "\n".join(c.render() for c in cites)
        full = f"{text}\n\nSources:\n{sources}" if sources else text
        return StyledResponse(text=full, body_sentences=parts["body"], greeting=parts["greeting"],
                              opener=parts["opener"], closing=parts["closing"], signoff=parts["signoff"],
                              style_score=score, candidates_considered=n)

    # ----------------------------------------------------------- persistence
    def default_path(self) -> Path:
        return self.cfg.paths.models_dir / f"style_profile_{self.cfg.employee.mailbox}.json"

    def save(self, path: Path | None = None) -> Path:
        p = self._require()
        path = path or self.default_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(p.model_dump_json(indent=2))
        return path

    @classmethod
    def load(cls, cfg: AppConfig, path: Path | None = None) -> "ChatStyleAgent":
        agent = cls(cfg)
        path = path or agent.default_path()
        if not path.exists():
            raise StyleNotLearnedError(f"no style profile at {path}")
        agent.profile = StyleProfile.model_validate(json.loads(path.read_text()))
        agent._arrays()
        return agent


def split_holdout(emails: list[EmailMessage], fraction: float, seed: int
                  ) -> tuple[list[EmailMessage], list[EmailMessage]]:
    """Random held-out set; the training part keeps chronological order."""
    idx = list(range(len(emails)))
    random.Random(seed).shuffle(idx)
    n_hold = int(len(emails) * fraction)
    hold = set(idx[:n_hold])
    train = [e for i, e in enumerate(emails) if i not in hold]
    holdout = [e for i, e in enumerate(emails) if i in hold]
    return train, holdout
