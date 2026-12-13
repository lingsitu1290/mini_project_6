"""Load the open-phi/textbooks corpus and split it into section-aware chunks."""

from __future__ import annotations

import logging
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import AppConfig
from ..models import KnowledgeChunk
from ..text_utils import clean_markdown

log = logging.getLogger(__name__)

_SECTION_RE = re.compile(r"^#\s+(\d+(?:\.\d+)*\.?\s+.+)$")
_SKIP_HEADING_RE = re.compile(r"^#{1,6}\s*(exercise|solution|exercises|answer)s?\b", re.I)
_ANY_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")


def load_textbooks(cfg: AppConfig) -> list[dict]:  # pragma: no cover (network/HF download)
    """Rows of the HF dataset for the configured field + topics."""
    from datasets import load_dataset

    ds = load_dataset(cfg.rag.dataset, split="train", cache_dir=str(cfg.paths.raw_dir / "hf_cache"))
    topics = set(cfg.rag.topics)
    rows = ds.filter(lambda r: r["field"] == cfg.rag.field and r["topic"] in topics)
    out = [dict(r) for r in rows]
    missing = topics - {r["topic"] for r in out}
    if missing:
        log.warning("topics not found in %s: %s", cfg.rag.dataset, sorted(missing))
    return out


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """(section title, prose) pairs. Exercise/solution blocks are dropped -
    they are questions and worked answers, not reference material."""
    sections: list[tuple[str, list[str]]] = []
    title, buf, skipping = "Introduction", [], False
    in_code = False
    for line in markdown.split("\n"):
        if line.strip().startswith("```"):
            in_code = not in_code
            if not skipping:
                buf.append(line)
            continue
        if not in_code and _SECTION_RE.match(line):
            sections.append((title, buf))
            title, buf, skipping = _SECTION_RE.match(line).group(1).strip(), [], False
            continue
        if not in_code and _SKIP_HEADING_RE.match(line):
            skipping = True
            continue
        if not in_code and skipping and _ANY_HEADING_RE.match(line) and line.startswith("# "):
            skipping = False
        if not skipping:
            buf.append(line)
    sections.append((title, buf))
    out = []
    for t, lines in sections:
        text = clean_markdown("\n".join(lines))
        if len(text) > 80:
            out.append((t, text))
    return out


def chunk_textbooks(rows: list[dict], cfg: AppConfig) -> list[KnowledgeChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.rag.chunk_size,
        chunk_overlap=cfg.rag.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[KnowledgeChunk] = []
    for row in rows:
        for section, text in split_sections(row["markdown"]):
            for piece in splitter.split_text(text):
                piece = piece.strip()
                if len(piece) < 50:
                    continue
                chunks.append(KnowledgeChunk(
                    content=piece,
                    source_topic=row["topic"],
                    source_field=row["field"],
                    section=section,
                    chunk_index=len(chunks),
                ))
    return chunks
