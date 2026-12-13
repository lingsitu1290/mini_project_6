"""Build helpers shared by the scripts, experiments and tests."""

from __future__ import annotations

import logging

from .agents.planner_agent import PlannerAgent
from .agents.rag_agent import RAGAgent
from .agents.style_agent import ChatStyleAgent, split_holdout
from .config import AppConfig
from .data.enron_loader import load_emails
from .data.textbook_loader import chunk_textbooks, load_textbooks

log = logging.getLogger(__name__)


def load_email_splits(cfg: AppConfig):
    emails = load_emails(cfg.paths.emails_dir / f"{cfg.employee.mailbox}_sent.jsonl")
    background = load_emails(cfg.paths.emails_dir / "background_sent.jsonl")
    train, holdout = split_holdout(emails, cfg.style.holdout_fraction, cfg.seed)
    bg_train, bg_holdout = split_holdout(background, cfg.style.holdout_fraction, cfg.seed)
    return train, holdout, bg_train, bg_holdout


def fit_style_agent(cfg: AppConfig, splits=None, incremental_fraction: float = 0.8
                    ) -> tuple[ChatStyleAgent, dict]:
    """Fit on the first part of the chronological training stream, then
    ``update()`` with the rest (incremental learning, no refit)."""
    train, holdout, bg_train, bg_holdout = splits or load_email_splits(cfg)
    agent = ChatStyleAgent(cfg)
    cut = int(len(train) * incremental_fraction)
    agent.fit(train[:cut], bg_train)
    agent.update(train[cut:])
    return agent, agent.validate(holdout, bg_holdout)


def build_index(cfg: AppConfig) -> tuple[RAGAgent, dict]:
    rows = load_textbooks(cfg)
    chunks = chunk_textbooks(rows, cfg)
    rag = RAGAgent(cfg)
    stats = rag.build(chunks)
    return rag, stats


def make_planner(cfg: AppConfig, style: ChatStyleAgent | None = None, rag: RAGAgent | None = None,
                 write_logs: bool = False) -> PlannerAgent:
    style = style or ChatStyleAgent.load(cfg)
    rag = rag or RAGAgent(cfg).load()
    planner = PlannerAgent(cfg, style, rag, write_logs=write_logs)
    planner.warmup()
    return planner
