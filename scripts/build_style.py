"""Phase 1 - ChatStyleAgent: clean Enron sent mail, learn the style profile
incrementally, validate it on held-out emails.

    python scripts/build_style.py [--reprocess]
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import _bootstrap  # noqa: F401

from digital_clone.agents.style_features import FEATURE_NAMES, SPEC_FEATURE_COLUMNS
from digital_clone.config import AppConfig
from digital_clone.data.enron_loader import prepare_background_emails, prepare_employee_emails
from digital_clone.pipeline import fit_style_agent, load_email_splits


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reprocess", action="store_true", help="re-clean emails from the raw JSON")
    args = ap.parse_args(argv)
    cfg = AppConfig.load()
    cfg.paths.ensure()
    t0 = time.perf_counter()
    load_report: dict = {}
    if args.reprocess or not (cfg.paths.emails_dir / f"{cfg.employee.mailbox}_sent.jsonl").exists():
        _, load_report = prepare_employee_emails(cfg)
    if args.reprocess or not (cfg.paths.emails_dir / "background_sent.jsonl").exists():
        prepare_background_emails(cfg)
    splits = load_email_splits(cfg)
    train, holdout, bg_train, bg_holdout = splits
    agent, validation = fit_style_agent(cfg, splits)
    path = agent.save()
    p = agent.profile
    drifts = [h.drift for h in p.history if h.drift is not None]
    report = {
        "employee": p.employee_name, "mailbox": p.mailbox,
        "emails_total": len(train) + len(holdout), "emails_train": len(train),
        "emails_holdout": len(holdout), "background_train": len(bg_train),
        "background_holdout": len(bg_holdout), "load_report": load_report,
        "numeric_features": FEATURE_NAMES,
        "spec_feature_to_columns": SPEC_FEATURE_COLUMNS,
        "feature_extraction_coverage": 1.0,
        "style_features": p.style_features,
        "pca_components": len(p.style_vector),
        "pca_explained_variance": sum(p.pca_explained_variance_ratio),
        "incremental": {"batches": p.n_batches, "alpha": p.alpha,
                        "mean_drift_per_batch": sum(drifts) / len(drifts) if drifts else None,
                        "max_drift": max(drifts) if drifts else None},
        "validation_topic_neutral": validation,
        "validation_raw": agent.validate(holdout, bg_holdout, topic_neutral=False),
        "profile_path": str(path), "seconds": round(time.perf_counter() - t0, 1),
    }
    out = cfg.paths.results_dir / "phase1_style_report.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"Phase 1: {report['emails_train']} training emails, {len(FEATURE_NAMES)} features, "
          f"{p.n_batches} incremental batches, held-out AUC {validation['auc']:.3f} -> {path}")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
