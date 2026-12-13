"""Phase 2 - RAGAgent: textbook knowledge base, FAISS search, cited answers.

Index: ``IndexFlatIP`` over L2-normalised all-MiniLM-L6-v2 embeddings, i.e.
exact cosine search (fine at a few thousand chunks).

Answers are *extractive*: the most query-relevant sentences of the top-k
chunks, each tagged with a citation marker. Sentence embeddings are computed
once at index-build time so a query only needs one embedding call, which
keeps the end-to-end budget under 1 s without an LLM.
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
from ..models import Citation, EvidenceSentence, KnowledgeChunk, RAGAnswer, RetrievedChunk
from ..text_utils import split_sentences, word_count

log = logging.getLogger(__name__)

# Textbook "meta" sentences carry no facts ("In this section, we will ...").
_META_RE = re.compile(
    r"^(in this (section|chapter|textbook|course)|we will|we'll|let's|let us|now that|"
    r"in the (next|previous|following) (section|chapter)|by the end of|to summarize|"
    r"for example, let's|consider the following|here's|here is)", re.I)


_ENUM_RE = re.compile(r"^(\d+(\.\d+)*\.|[-*\u2022])\s+")
# "Primary Key: A primary key is ..." -> "A primary key is ..."
_LABEL_RE = re.compile(r"^[A-Z][\w /().'-]{0,60}:\s+(?=[A-Z])")
# Sentences opening with a pronoun usually depend on a previous sentence.
_ANAPHORA_RE = re.compile(r"^(it|this|that|they|these|those|its|such|he|she|for example|"
                          r"for instance|in this case|similarly|however|additionally|also)\b", re.I)


def clean_sentence(s: str) -> str:
    s = _ENUM_RE.sub("", s.strip())
    return _LABEL_RE.sub("", s).strip()


def usable_sentence(s: str) -> bool:
    n = word_count(s)
    return (6 <= n <= 45 and s[0].isupper() and s.rstrip()[-1:] in ".!?"
            and not _META_RE.match(s) and not s.rstrip().endswith(":")
            and "?" not in s)


class IndexNotBuiltError(RuntimeError):
    pass


class RAGAgent:
    name = "RAGAgent"

    def __init__(self, cfg: AppConfig, embedder: Embedder | None = None):
        self.cfg = cfg
        self.embedder = embedder or Embedder(cfg.rag.embedding_model)
        self.index = None
        self.chunks: list[KnowledgeChunk] = []
        self.sent_texts: list[str] = []
        self.sent_chunk: np.ndarray = np.zeros(0, dtype=np.int64)
        self.sent_emb: np.ndarray | None = None
        self._chunk_sent_ids: dict[int, list[int]] = {}

    # ------------------------------------------------------------------ build
    @property
    def index_path(self) -> Path:
        return self.cfg.paths.faiss_dir / "index.faiss"

    def build(self, chunks: list[KnowledgeChunk]) -> dict:
        """Embed + index chunks and their sentences, persist everything."""
        import faiss

        if not chunks:
            raise ValueError("no chunks to index")
        t0 = time.perf_counter()
        emb = self.embedder.encode([c.content for c in chunks], show_progress=False)
        t_embed = time.perf_counter() - t0
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        sent_texts, sent_chunk = [], []
        for c in chunks:
            for s in split_sentences(c.content):
                s = clean_sentence(s)
                if s and usable_sentence(s):
                    sent_texts.append(s)
                    sent_chunk.append(c.chunk_index)
        t1 = time.perf_counter()
        sent_emb = self.embedder.encode(sent_texts)
        t_sent = time.perf_counter() - t1
        self.index, self.chunks = index, chunks
        self.sent_texts, self.sent_chunk, self.sent_emb = sent_texts, np.array(sent_chunk), sent_emb
        self._index_sentences()
        self.save()
        total = time.perf_counter() - t0
        stats = {
            "n_chunks": len(chunks), "n_sentences": len(sent_texts), "dim": int(emb.shape[1]),
            "chunk_embedding_s": round(t_embed, 2), "sentence_embedding_s": round(t_sent, 2),
            "total_indexing_s": round(total, 2),
            "topics": sorted({c.source_topic for c in chunks}),
            "chunks_per_topic": {t: sum(1 for c in chunks if c.source_topic == t)
                                 for t in sorted({c.source_topic for c in chunks})},
            "chunk_size": self.cfg.rag.chunk_size, "chunk_overlap": self.cfg.rag.chunk_overlap,
        }
        (self.cfg.paths.rag_dir / "build_stats.json").write_text(json.dumps(stats, indent=2))
        return stats

    def _index_sentences(self) -> None:
        self._chunk_sent_ids = {}
        for i, ci in enumerate(self.sent_chunk.tolist()):
            self._chunk_sent_ids.setdefault(ci, []).append(i)

    def save(self) -> None:
        import faiss

        self.cfg.paths.faiss_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        meta = [c.model_dump(exclude={"embedding"}) for c in self.chunks]
        self.cfg.paths.chunks_metadata.write_text(json.dumps(meta))
        np.save(self.cfg.paths.faiss_dir / "sentence_embeddings.npy", self.sent_emb)
        (self.cfg.paths.faiss_dir / "sentences.json").write_text(
            json.dumps({"text": self.sent_texts, "chunk": self.sent_chunk.tolist()}))

    def load(self) -> "RAGAgent":
        import faiss

        if not self.index_path.exists() or not self.cfg.paths.chunks_metadata.exists():
            raise IndexNotBuiltError(f"FAISS index not found under {self.cfg.paths.rag_dir}")
        self.index = faiss.read_index(str(self.index_path))
        self.chunks = [KnowledgeChunk.model_validate(c)
                       for c in json.loads(self.cfg.paths.chunks_metadata.read_text())]
        sents = json.loads((self.cfg.paths.faiss_dir / "sentences.json").read_text())
        self.sent_texts, self.sent_chunk = sents["text"], np.array(sents["chunk"], dtype=np.int64)
        self.sent_emb = np.load(self.cfg.paths.faiss_dir / "sentence_embeddings.npy")
        self._index_sentences()
        return self

    @property
    def ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    def chunk_embedding(self, chunk_index: int) -> np.ndarray:
        return self.index.reconstruct(int(chunk_index))

    # --------------------------------------------------------------- retrieve
    def embed_query(self, query: str) -> np.ndarray:
        return self.embedder.encode_one(query)

    def retrieve(self, query: str, k: int | None = None,
                 query_emb: np.ndarray | None = None) -> list[RetrievedChunk]:
        if not self.ready:
            raise IndexNotBuiltError("index not loaded")
        if not query or not query.strip():
            return []
        k = k or self.cfg.rag.top_k
        q = query_emb if query_emb is not None else self.embed_query(query)
        scores, ids = self.index.search(q[None, :].astype(np.float32), k)
        return [RetrievedChunk(chunk=self.chunks[i], similarity=float(s), rank=r)
                for r, (s, i) in enumerate(zip(scores[0], ids[0])) if i >= 0]

    # ----------------------------------------------------------------- answer
    def answer(self, query: str, retrieved: list[RetrievedChunk] | None = None,
               query_emb: np.ndarray | None = None) -> RAGAnswer:
        """Neutral extractive answer with citations."""
        t0 = time.perf_counter()
        q = query_emb if query_emb is not None else self.embed_query(query)
        if retrieved is None:
            retrieved = self.retrieve(query, query_emb=q)
        t1 = time.perf_counter()
        rc = self.cfg.rag
        cand: list[tuple[float, int, int]] = []  # (score, sentence id, rank)
        for r in retrieved:
            for sid in self._chunk_sent_ids.get(r.chunk.chunk_index, []):
                score = float(self.sent_emb[sid] @ q)
                if _ANAPHORA_RE.match(self.sent_texts[sid]):
                    score -= rc.anaphora_penalty  # unresolved "It ..." reads badly on its own
                cand.append((score, sid, r.rank))
        cand.sort(key=lambda x: -x[0])
        chosen: list[tuple[float, int]] = []
        for score, sid, _ in cand:
            if len(chosen) >= rc.answer_sentences:
                break
            if any(float(self.sent_emb[sid] @ self.sent_emb[o]) > 0.9 for _, o in chosen):
                continue  # near-duplicate (chunk overlap repeats sentences)
            chosen.append((score, sid))
        relevant = [c for c in chosen if c[0] >= rc.min_sentence_similarity]
        hedged = len(relevant) == 0
        use = relevant if relevant else chosen[:2]

        markers: dict[int, int] = {}
        sentences = []
        for score, sid in use:
            ci = int(self.sent_chunk[sid])
            markers.setdefault(ci, len(markers) + 1)
            sentences.append(EvidenceSentence(text=self.sent_texts[sid], chunk_index=ci,
                                              citation_marker=markers[ci], query_similarity=score))
        by_index = {r.chunk.chunk_index: r for r in retrieved}
        citations = [Citation(marker=m, source_topic=by_index[ci].chunk.source_topic,
                              section=by_index[ci].chunk.section, chunk_index=ci,
                              similarity=by_index[ci].similarity)
                     for ci, m in markers.items()]
        t2 = time.perf_counter()
        return RAGAnswer(query=query, sentences=sentences, hedged=hedged, citations=citations,
                         retrieved=retrieved, retrieval_ms=(t1 - t0) * 1000,
                         generation_ms=(t2 - t1) * 1000)
