"""Shared fixtures.

Unit tests use small synthetic data (fast, deterministic). Integration and
end-to-end tests use the real artifacts built by ``run_pipeline.py`` and are
skipped with a clear message if those are missing.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from digital_clone.config import AppConfig, PathsConfig
from digital_clone.models import EmailMessage, KnowledgeChunk

ROOT = Path(__file__).resolve().parents[1]


def tmp_paths(tmp: Path) -> PathsConfig:
    d = tmp / "data"
    return PathsConfig(data_dir=d, raw_dir=d / "raw", emails_dir=d / "emails",
                       models_dir=d / "models", rag_dir=d / "rag",
                       evaluations_dir=d / "evaluations", fallback_logs_dir=d / "fallback_logs",
                       logs_dir=d / "logs", results_dir=tmp / "results")


@pytest.fixture
def cfg(tmp_path) -> AppConfig:
    c = AppConfig.load()
    c.paths = tmp_paths(tmp_path)
    c.paths.ensure()
    return c


_NAMES = ["Shirley", "Stinson", "Vasant", "Maureen", "Kevin", "Grant", "Tanya", "Mike"]
_KAMINSKI_BODIES = [
    "I shall be glad to join you for lunch on {d}.",
    "Thanks for your message. I shall send you the paper tomorrow.",
    "Please, let me know what you think about the model.",
    "We shall meet with the group on {d}. What about the morning?",
    "Thanks a lot. I shall take a look at the presentation tonight.",
    "My group will review the volatility curves. Please, let me know.",
]
_OTHER_BODIES = [
    "hey guys!! can't make it today... ok?",
    "Great job!!! We're gonna crush the numbers this quarter - thanks everyone!",
    "lol that's awesome... let's grab drinks later!",
    "FYI - the deal didn't close. Call me asap!!",
    "Sure thing, I'll check it out. Cool stuff!",
    "Don't forget the meeting tmrw... it's at 3!!",
]


def _emails(templates, n, sender, kaminski: bool, seed: int) -> list[EmailMessage]:
    rng = random.Random(seed)
    start = datetime(2000, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        body = rng.choice(templates).format(d=rng.choice(["Monday", "Tuesday", "Friday"]))
        if kaminski:
            body = f"{rng.choice(_NAMES)},\n\n{body}\n\nVince"
        out.append(EmailMessage(id=f"{sender}-{i}", sender=sender, recipients=["x@enron.com"],
                                subject="s", body=body, timestamp=start + timedelta(days=i),
                                folder=f"{sender}_000/{sender}/Sent", mailbox=sender))
    return out


@pytest.fixture(scope="session")
def kaminski_emails() -> list[EmailMessage]:
    return _emails(_KAMINSKI_BODIES, 150, "kaminski-v", True, 1)


@pytest.fixture(scope="session")
def other_emails() -> list[EmailMessage]:
    return _emails(_OTHER_BODIES, 150, "allen-p", False, 2)


@pytest.fixture
def style_agent(cfg, kaminski_emails, other_emails):
    from digital_clone.agents.style_agent import ChatStyleAgent

    agent = ChatStyleAgent(cfg)
    agent.fit(kaminski_emails[:100], other_emails[:100])
    return agent


@pytest.fixture(scope="session")
def small_chunks() -> list[KnowledgeChunk]:
    texts = [
        ("Networking", "1.1. TCP/IP", "TCP/IP is a suite of protocols used to connect devices on the "
         "internet. TCP provides reliable delivery of a byte stream between applications. IP handles "
         "addressing and routing of packets between networks."),
        ("Networking", "1.2. UDP", "UDP is a connectionless transport protocol. It does not guarantee "
         "delivery or ordering of datagrams. Applications such as video streaming use UDP for speed."),
        ("Databases", "2.1. Transactions", "A transaction is a sequence of database operations treated "
         "as a single unit of work. Atomicity means either all operations complete or none of them do. "
         "Databases use logs to roll back incomplete transactions."),
        ("Operating Systems", "3.1. Deadlocks", "A deadlock occurs when two or more processes wait "
         "forever for resources held by each other. Deadlock prevention breaks one of the four "
         "necessary conditions such as circular wait."),
        ("Security", "4.1. Encryption", "Public key encryption uses a pair of keys. The public key "
         "encrypts data and the private key decrypts it. Only the owner of the private key can read "
         "the message."),
    ]
    return [KnowledgeChunk(content=c, source_topic=t, source_field="computer_science", section=s,
                           chunk_index=i) for i, (t, s, c) in enumerate(texts)]


@pytest.fixture
def small_rag(cfg, small_chunks):
    from digital_clone.agents.rag_agent import RAGAgent

    rag = RAGAgent(cfg)
    rag.build(small_chunks)
    return rag


def _artifacts_ok(c: AppConfig) -> bool:
    return ((c.paths.models_dir / f"style_profile_{c.employee.mailbox}.json").exists()
            and (c.paths.faiss_dir / "index.faiss").exists())


@pytest.fixture(scope="session")
def real_cfg(tmp_path_factory) -> AppConfig:
    c = AppConfig.load()
    if not _artifacts_ok(c):
        pytest.skip("built artifacts missing - run `python run_pipeline.py` first")
    # write logs to a temp dir, read artifacts from the real one
    tmp = tmp_path_factory.mktemp("logs")
    c.paths.evaluations_dir = tmp / "evaluations"
    c.paths.fallback_logs_dir = tmp / "fallback_logs"
    c.paths.logs_dir = tmp / "logs"
    return c


@pytest.fixture(scope="session")
def planner(real_cfg):
    from digital_clone.pipeline import make_planner

    return make_planner(real_cfg, write_logs=True)
