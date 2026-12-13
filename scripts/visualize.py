"""Generate the required PNG charts from results/eval_test.json + the style profile.

    python scripts/visualize.py [--set test]
"""

from __future__ import annotations

import argparse
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

import _bootstrap  # noqa: F401,E402

from digital_clone.agents.style_agent import ChatStyleAgent  # noqa: E402
from digital_clone.agents.style_features import FEATURE_NAMES, feature_matrix  # noqa: E402
from digital_clone.config import AppConfig  # noqa: E402
from digital_clone.pipeline import load_email_splits  # noqa: E402

PALETTE = sns.color_palette("Set2")
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
                     "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                     "axes.grid": True, "grid.alpha": 0.35, "figure.dpi": 110})

PRETTY = {
    "log_word_count": "Message length", "has_greeting": "Greeting", "has_signoff": "Sign-off",
    "ellipsis_rate": "Ellipsis", "exclamation_rate": "Exclamation", "dash_rate": "Dashes",
    "capitalization_ratio": "Capitalization", "question_count": "Questions",
    "vocabulary_richness": "Vocabulary richness", "common_phrase_rate": "Common phrases",
    "reasoning_rate": "Reasoning connectors", "sentiment_pos": "Positive sentiment",
    "sentiment_neg": "Negative sentiment", "formality": "Formality",
    "technical_rate": "Technical terms", "avg_sentence_length": "Sentence length",
    "contraction_rate": "Contractions",
}


def radar(cfg, agent, splits, out):
    """Feature means scaled to [0, 1] by the 95th percentile of all real emails
    (Kaminski + 8 colleagues), so binary and rate features are comparable."""
    _, holdout, bg_train, bg_holdout = splits
    p = agent.profile
    sig = agent.signature_names
    B = feature_matrix([e.body for e in bg_train + bg_holdout], p.common_phrases, sig)
    E = feature_matrix([e.body for e in holdout], p.common_phrases, sig)
    pooled = np.vstack([B, E])
    emp_m, bg_m = E.mean(axis=0), B.mean(axis=0)
    scale = np.maximum.reduce([np.percentile(pooled, 95, axis=0), emp_m, bg_m])
    scale[scale == 0] = 1.0
    emp, ref = np.clip(emp_m / scale, 0, 1), np.clip(bg_m / scale, 0, 1)
    labels = [PRETTY[f] for f in FEATURE_NAMES]
    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    ang += ang[:1]
    fig, ax = plt.subplots(figsize=(10, 10.5), subplot_kw={"polar": True})
    for vals, name, col in ((emp, f"{p.employee_name} (held-out emails)", PALETTE[1]),
                            (ref, "Average of 8 other Enron employees", PALETTE[2])):
        v = vals.tolist() + vals[:1].tolist()
        ax.plot(ang, v, color=col, linewidth=2, label=name)
        ax.fill(ang, v, color=col, alpha=0.2)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=10)
    ax.set_rlabel_position(250)
    fig.suptitle(f"{p.employee_name}'s 17 style features vs. other Enron writers\n"
                 "(mean per email, scaled to [0, 1] by the 95th percentile of all emails)",
                 fontsize=13, y=0.98)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(out / "style_feature_radar.png")
    plt.close(fig)


def style_hist(rows, agent, splits, out):
    _, holdout, _, bg_holdout = splits
    clone = [r["style"] for r in rows if r["decision"] == "deliver"]
    own = agent.style_scores([e.body for e in holdout])
    oth = agent.style_scores([e.body for e in bg_holdout])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bins = np.linspace(0, 1, 21)
    ax.hist(oth, bins=bins, density=True, alpha=0.55, color=PALETTE[2],
            label=f"Other employees' real emails (n={len(oth)})")
    ax.hist(own, bins=bins, density=True, alpha=0.55, color=PALETTE[1],
            label=f"Kaminski's held-out real emails (n={len(own)})")
    ax.hist(clone, bins=bins, density=True, alpha=0.8, color=PALETTE[0],
            label=f"Clone answers on test queries (n={len(clone)}, mean {np.mean(clone):.2f})")
    ax.axvline(0.90, color="black", linestyle="--", label="Target 0.90")
    ax.set_xlabel("Style score (cosine similarity to learned profile, topic-neutral)")
    ax.set_ylabel("Density")
    ax.set_title("Clone answers score consistently high on Kaminski's style profile,\n"
                 "while other employees' emails score near zero")
    ax.legend(loc="upper center")
    fig.tight_layout()
    fig.savefig(out / "style_score_distribution.png")
    plt.close(fig)


def ground_hist(rows, out):
    cov = [r["groundedness"] for r in rows if r["expected"] == "deliver"]
    unc = [r["groundedness"] for r in rows if r["expected"] != "deliver"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bins = np.linspace(0, 1, 21)
    ax.hist(cov, bins=bins, alpha=0.8, color=PALETTE[0],
            label=f"Topic covered by knowledge base (n={len(cov)}, mean {np.mean(cov):.2f})")
    ax.hist(unc, bins=bins, alpha=0.7, color=PALETTE[1],
            label=f"Not covered / booking / ambiguous (n={len(unc)}, mean {np.mean(unc):.2f})")
    ax.axvline(0.60, color="black", linestyle="--", label="Target 0.60")
    ax.set_xlabel("Groundedness score (claim support x query relevance)")
    ax.set_ylabel("Number of test queries")
    ax.set_title("Groundedness separates questions the textbooks answer from those they do not")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "groundedness_distribution.png")
    plt.close(fig)


def breakdown(rows, cfg, out):
    e = cfg.evaluator
    rows = sorted(rows, key=lambda r: -r["final"])
    x = np.arange(len(rows))
    s = np.array([e.style_weight * r["style"] for r in rows])
    g = np.array([e.groundedness_weight * r["groundedness"] for r in rows])
    c = np.array([e.confidence_weight * r["confidence"] for r in rows])
    fig, ax = plt.subplots(figsize=(15, 6.5))
    ax.bar(x, s, color=PALETTE[0], label=f"{e.style_weight} x Style")
    ax.bar(x, g, bottom=s, color=PALETTE[1], label=f"{e.groundedness_weight} x Groundedness")
    ax.bar(x, c, bottom=s + g, color=PALETTE[2], label=f"{e.confidence_weight} x Confidence")
    ax.axhline(e.threshold, color="black", linestyle="--", label=f"Threshold {e.threshold}")
    for i, r in enumerate(rows):
        ax.text(i, r["final"] + 0.01, "D" if r["decision"] == "deliver" else "F", ha="center",
                fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['id']} {r['query'][:28]}" for r in rows], rotation=70, ha="right",
                       fontsize=10)
    ax.set_ylabel("Final score (stacked weighted components)")
    ax.set_ylim(0, 1.08)
    ax.set_title("Final score breakdown per test query (D = delivered, F = fallback): "
                 "covered topics clear 0.75, the rest fall back")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "final_score_breakdown.png")
    plt.close(fig)


def fallback_by_type(summary, out):
    bt = summary["by_type"]
    order = sorted(bt, key=lambda k: -bt[k]["fallback_rate"])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    vals = [100 * bt[k]["fallback_rate"] for k in order]
    bars = ax.bar(order, vals, color=sns.color_palette("Set2", len(order)))
    for b, k in zip(bars, order):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                f"{bt[k]['fallback']}/{bt[k]['n']}", ha="center", fontsize=10)
    ax.set_ylabel("Fallback rate (%)")
    ax.set_xlabel("Query type")
    ax.set_ylim(0, 112)
    ax.set_title(f"Fallback rate by query type (overall {100 * summary['fallback_rate']:.1f}%)\n"
                 "only out-of-scope, booking and ambiguous queries are handed off")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out / "fallback_rate_by_query_type.png")
    plt.close(fig)


def latency(rows, out):
    ms = np.array([r["total_ms"] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bins = np.logspace(np.log10(max(ms.min() * 0.8, 1)), np.log10(1500), 30)
    ax.hist(ms, bins=bins, color=PALETTE[0], label=f"Test queries (n={len(ms)})")
    ax.axvline(1000, color="black", linestyle="--", label="Target < 1 s (1000 ms)")
    ax.axvline(ms.mean(), color=PALETTE[1], linewidth=2, label=f"Mean {ms.mean():.1f} ms")
    ax.set_xscale("log")
    ax.set_xlabel("End-to-end latency per query (ms, log scale)")
    ax.set_ylabel("Number of queries")
    ax.set_title(f"End-to-end latency: every query finishes well under 1 s "
                 f"(max {ms.max():.0f} ms, warm model)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "latency_distribution.png")
    plt.close(fig)


def evolution(agent, out):
    h = [x for x in agent.profile.history if x.drift is not None]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot([x.batch_index for x in h], [x.batch_similarity for x in h], marker="o",
            color=PALETTE[0], label="Batch centroid vs. current profile (cosine)")
    ax.plot([x.batch_index for x in h], [x.drift for x in h], marker="s", color=PALETTE[1],
            label="Profile drift after update (1 - cosine)")
    ax.set_xlabel(f"Batch of {agent.cfg.style.batch_size} emails (chronological)")
    ax.set_ylabel("Value")
    ax.set_title(f"Incremental style learning (alpha={agent.profile.alpha}): the profile "
                 "stabilises as batches arrive")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "style_evolution.png")
    plt.close(fig)


def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", default="test")
    args = ap.parse_args(argv)
    cfg = AppConfig.load()
    out = cfg.paths.figures_dir
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((cfg.paths.results_dir / f"eval_{args.set}.json").read_text())
    rows, summary = data["rows"], data["summary"]
    agent = ChatStyleAgent.load(cfg)
    splits = load_email_splits(cfg)
    radar(cfg, agent, splits, out)
    style_hist(rows, agent, splits, out)
    ground_hist(rows, out)
    breakdown(rows, cfg, out)
    fallback_by_type(summary, out)
    latency(rows, out)
    evolution(agent, out)
    files = sorted(p.name for p in out.glob("*.png"))
    print("figures:", ", ".join(files))
    return files


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
