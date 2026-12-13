"""Load, filter and clean Enron sent mail from the HuggingFace mirror.

Source: https://huggingface.co/datasets/enronarchive/mail - one folder per
mailbox holding ``index*.json`` files of the form ``{"emails": [...], ...}``.
They are downloaded with ``huggingface_hub`` and parsed with HuggingFace
``datasets`` (``load_dataset("json", field="emails")``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from ..config import AppConfig
from ..models import EmailMessage
from ..text_utils import (html_to_text, is_auto_reply, strip_quoted, truncate_after_signature,
                          word_count)

log = logging.getLogger(__name__)

# Exact sent-folder names. A loose /sent/ regex also matches "Pre-sent-ations".
SENT_FOLDER_RE = re.compile(r"/(?:'?sent(?: items| mail)?|_sent_mail|sent_items)$", re.I)


def download_mailbox(mailbox: str, cfg: AppConfig) -> list[Path]:  # pragma: no cover (network)
    """Download every ``index*.json`` part of a mailbox (cached on disk)."""
    from huggingface_hub import HfApi, hf_hub_download

    local_dir = cfg.paths.raw_dir / "enron"
    target = local_dir / "mail" / mailbox
    existing = sorted(target.glob("index*.json"))
    if existing:
        return existing
    api = HfApi()
    files = [
        f.path for f in api.list_repo_tree(cfg.employee.hf_repo, path_in_repo=f"mail/{mailbox}",
                                           repo_type="dataset")
        if f.path.rsplit("/", 1)[-1].startswith("index") and f.path.endswith(".json")
    ]
    paths = []
    for f in sorted(files):
        log.info("downloading %s", f)
        paths.append(Path(hf_hub_download(cfg.employee.hf_repo, f, repo_type="dataset",
                                          local_dir=str(local_dir))))
    return paths


def load_raw_mailbox(paths: list[Path], cache_dir: Path) -> Iterable[dict]:  # pragma: no cover
    from datasets import load_dataset

    ds = load_dataset("json", data_files=[str(p) for p in paths], field="emails",
                      split="train", cache_dir=str(cache_dir))
    return ds


def _parse_date(value: str | datetime | None) -> datetime | None:
    """HF ``datasets`` may already have parsed the ISO string to a datetime."""
    if not value:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def clean_email(record: dict, mailbox: str, sender_patterns: list[str] | None,
                min_words: int, max_words: int,
                signature_names: list[str] | None = None) -> tuple[EmailMessage | None, str]:
    """Return (EmailMessage, "ok") or (None, rejection_reason)."""
    folder = record.get("folder") or ""
    if not SENT_FOLDER_RE.search(folder):
        return None, "not_sent_folder"
    # Sent folders of *other* users nested inside this mailbox (e.g. a
    # colleague's archive under Deleted Items) are not this person's writing.
    if folder.count("/") > 2 and f"/{mailbox}/" not in folder:
        return None, "foreign_sent_folder"
    sender = record.get("from") or {}
    sender_str = f"{sender.get('name', '')} <{sender.get('email', '')}>".strip()
    if sender_patterns and not any(p in sender_str.lower() for p in sender_patterns):
        return None, "other_sender"
    subject = record.get("subject") or ""
    text = strip_quoted(html_to_text(record.get("body") or ""))
    text = truncate_after_signature(text, signature_names or [])
    text = text.lstrip("^").strip()
    if not text:
        return None, "empty_after_stripping_quotes"
    if subject.lower().startswith(("fw:", "fwd:")) and word_count(text) < min_words:
        return None, "pure_forward"
    if is_auto_reply(subject, text):
        return None, "auto_reply"
    n = word_count(re.sub(r"\S*(https?://|www\.)\S+", " ", text))  # URL-only mails are not prose
    if n < min_words:
        return None, "too_short"
    if n > max_words:
        return None, "too_long"
    recipients = [r.get("email") or r.get("name") or "" for r in (record.get("to") or [])]
    return EmailMessage(
        id=record.get("id") or hashlib.md5(text.encode()).hexdigest(),
        sender=sender_str,
        recipients=[r for r in recipients if r],
        subject=subject,
        body=text,
        timestamp=_parse_date(record.get("date")),
        folder=folder,
        mailbox=mailbox,
    ), "ok"


def extract_sent_emails(records: Iterable[dict], mailbox: str, sender_patterns: list[str] | None,
                        min_words: int, max_words: int,
                        signature_names: list[str] | None = None) -> tuple[list[EmailMessage], Counter]:
    """Filter + clean + de-duplicate. The same message is often stored in both
    ``Sent`` and ``'sent mail``, so de-duplication is on the normalised body."""
    stats: Counter = Counter()
    seen: set[str] = set()
    out: list[EmailMessage] = []
    for rec in records:
        msg, reason = clean_email(rec, mailbox, sender_patterns, min_words, max_words,
                                  signature_names)
        stats[reason] += 1
        if msg is None:
            continue
        key = hashlib.md5(" ".join(msg.body.lower().split()).encode()).hexdigest()
        if key in seen:
            stats["duplicate"] += 1
            stats["ok"] -= 1
            continue
        seen.add(key)
        out.append(msg)
    out.sort(key=lambda m: (m.timestamp is None,
                            m.timestamp or datetime.min.replace(tzinfo=timezone.utc)))
    return out, stats


def save_emails(emails: list[EmailMessage], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for e in emails:
            f.write(e.model_dump_json() + "\n")


def load_emails(path: Path) -> list[EmailMessage]:
    with path.open() as f:
        return [EmailMessage.model_validate_json(line) for line in f if line.strip()]


def prepare_employee_emails(cfg: AppConfig) -> tuple[list[EmailMessage], dict]:  # pragma: no cover
    """Download (if needed), clean and persist the chosen employee's sent mail."""
    emp = cfg.employee
    out_path = cfg.paths.emails_dir / f"{emp.mailbox}_sent.jsonl"
    paths = download_mailbox(emp.mailbox, cfg)
    records = load_raw_mailbox(paths, cfg.paths.raw_dir / "hf_cache")
    emails, stats = extract_sent_emails(records, emp.mailbox, emp.sender_patterns,
                                        cfg.style.min_words, cfg.style.max_words,
                                        [emp.first_name, emp.display_name])
    save_emails(emails, out_path)
    report = {"mailbox": emp.mailbox, "raw_records": len(records), "kept": len(emails),
              "filter_stats": dict(stats), "path": str(out_path)}
    log.info("employee %s: kept %d sent emails", emp.mailbox, len(emails))
    return emails, report


def prepare_background_emails(cfg: AppConfig) -> tuple[list[EmailMessage], dict]:  # pragma: no cover
    """Sent mail from other employees: the population the style space is centred on."""
    emp = cfg.employee
    out_path = cfg.paths.emails_dir / "background_sent.jsonl"
    rng = random.Random(cfg.seed)
    all_emails: list[EmailMessage] = []
    report: dict = {}
    for mb in emp.background_mailboxes:
        try:
            paths = download_mailbox(mb, cfg)
            records = load_raw_mailbox(paths, cfg.paths.raw_dir / "hf_cache")
        except Exception as exc:  # one bad mailbox should not sink the build
            log.warning("skipping background mailbox %s: %s", mb, exc)
            report[mb] = {"error": str(exc)}
            continue
        surname = mb.split("-")[0]
        emails, stats = extract_sent_emails(records, mb, [surname], cfg.style.min_words,
                                            cfg.style.max_words)
        if len(emails) > emp.max_background_per_mailbox:
            emails = rng.sample(emails, emp.max_background_per_mailbox)
        all_emails.extend(emails)
        report[mb] = {"kept": len(emails), "filter_stats": dict(stats)}
    save_emails(all_emails, out_path)
    (cfg.paths.emails_dir / "background_report.json").write_text(json.dumps(report, indent=2))
    return all_emails, report
