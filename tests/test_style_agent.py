"""ChatStyleAgent: feature extraction, Scaler+PCA, incremental learning, style application."""

import math

import numpy as np
import pytest

from digital_clone.agents.style_agent import ChatStyleAgent, StyleNotLearnedError, simplify_sentence
from digital_clone.agents.style_features import (
    FEATURE_NAMES,
    SPEC_FEATURE_COLUMNS,
    detect_greeting,
    detect_signoffs,
    ema_merge,
    extract_raw_features,
    learn_closing_lines,
    learn_common_phrases,
    learn_opening_lines,
    mattr,
    summarize_emails,
)
from digital_clone.models import Citation, EvidenceSentence, RAGAnswer

KAMINSKI = "Shirley,\n\nI shall be glad to join you. What about Monday?\n\nVince"
OTHER = "hey guys!! can't make it today... ok? lol"


def test_feature_vector_covers_all_spec_features():
    f = extract_raw_features(KAMINSKI, ["i shall"], ["Vince"])
    assert set(f) == set(FEATURE_NAMES) and len(f) >= 11
    assert all(math.isfinite(v) for v in f.values())
    cols = {c for cs in SPEC_FEATURE_COLUMNS.values() for c in cs}
    assert len(SPEC_FEATURE_COLUMNS) == 11 and cols <= set(FEATURE_NAMES)
    assert f["has_greeting"] == 1 and f["has_signoff"] == 1 and f["question_count"] == 1
    g = extract_raw_features(OTHER)
    assert g["exclamation_rate"] > 0 and g["ellipsis_rate"] > 0 and g["contraction_rate"] > 0
    assert g["formality"] < f["formality"]


def test_greeting_and_signoff_detection():
    assert detect_greeting(KAMINSKI) == "Name,"
    assert detect_greeting("Hi Tom,\nok") == "Hi"
    assert detect_greeting("no greeting here") is None
    assert detect_signoffs(KAMINSKI, ["Vince"]) == ["Vince"]
    assert detect_signoffs("Tom,\n\nOk.\n\nThanks,\nPhillip", []) == ["Thanks", "Name"]
    assert detect_signoffs("Where? I am in a meeting. Vince", ["Vince"]) == ["Vince"]


def test_phrase_and_line_learning():
    emp = ["Tom,\n\nI shall call.\n\nThanks for your message.\n\nVince"] * 5 + \
          ["Ann,\n\nThanks for your message.\nI shall be there.\n\nVince"] * 5
    bg = ["see you there"] * 10
    phrases = learn_common_phrases(emp, bg, top_n=5, exclude_names=["Vince"])
    assert "i shall" in phrases and not any("vince" in p for p in phrases)
    assert "Thanks for your message." in learn_closing_lines(emp, ["Vince"], min_count=3)
    assert "Thanks for your message." in learn_opening_lines(emp, min_count=3)
    assert 0 < mattr("a b c d a b".split(), window=3) <= 1 and mattr([]) == 0


def test_summary_has_all_eleven_features():
    s = summarize_emails([KAMINSKI, OTHER], ["i shall"], ["Vince"])
    for key in ("average_message_length", "greeting_patterns", "signoff_patterns",
                "punctuation_patterns", "capitalization_ratio", "question_frequency",
                "vocabulary_richness", "common_phrases", "reasoning_patterns",
                "sentiment_distribution", "formality_level", "technical_terminology"):
        assert key in s
    assert abs(sum(s["sentiment_distribution"].values()) - 1) < 1e-9


def test_ema_merge():
    out = ema_merge({"a": 1.0, "d": {"x": 0.0}}, {"a": 0.0, "d": {"x": 1.0}, "b": 1.0}, 0.3)
    assert out["a"] == pytest.approx(0.7) and out["d"]["x"] == pytest.approx(0.3)
    assert out["b"] == pytest.approx(0.3)
    assert ema_merge(["keep"], ["new"], 0.3) == ["keep"]


def test_fit_scaler_pca_and_discrimination(style_agent, kaminski_emails, other_emails):
    p = style_agent.profile
    assert len(p.style_vector) == style_agent.cfg.style.pca_components
    assert len(p.scaler_mean) == len(FEATURE_NAMES)
    assert p.n_emails == 100 and p.n_batches == 2
    own = style_agent.style_scores([e.body for e in kaminski_emails[100:]])
    oth = style_agent.style_scores([e.body for e in other_emails[100:]])
    assert own.mean() > 0.8 and oth.mean() < 0.2
    v = style_agent.validate(kaminski_emails[100:], other_emails[100:])
    assert v["auc"] > 0.95


def test_incremental_update_does_not_refit(style_agent, kaminski_emails):
    p = style_agent.profile
    scaler, comps = list(p.scaler_mean), [list(r) for r in p.pca_components]
    before = np.array(p.style_vector)
    style_agent.update(kaminski_emails[100:150])
    after = np.array(style_agent.profile.style_vector)
    assert style_agent.profile.scaler_mean == scaler  # projection untouched
    assert style_agent.profile.pca_components == comps
    assert style_agent.profile.n_batches == 3 and style_agent.profile.n_emails == 150
    centroid = style_agent.project(np.array([
        [extract_raw_features(e.body, p.common_phrases, style_agent.signature_names)[f]
         for f in FEATURE_NAMES] for e in kaminski_emails[100:150]])).mean(axis=0)
    expected = (1 - p.alpha) * before + p.alpha * centroid  # EMA rule
    assert np.allclose(after, expected, atol=1e-9)
    assert style_agent.profile.history[-1].drift is not None
    assert style_agent.update([]) is style_agent.profile


def test_fit_requires_enough_emails(cfg, kaminski_emails):
    with pytest.raises(ValueError):
        ChatStyleAgent(cfg).fit(kaminski_emails[:10], [])


def test_save_load_roundtrip_and_unlearned(style_agent, cfg):
    path = style_agent.save()
    loaded = ChatStyleAgent.load(cfg, path)
    assert loaded.style_score(KAMINSKI) == pytest.approx(style_agent.style_score(KAMINSKI))
    with pytest.raises(StyleNotLearnedError):
        ChatStyleAgent(cfg).style_score("x")
    with pytest.raises(StyleNotLearnedError):
        ChatStyleAgent.load(cfg, cfg.paths.models_dir / "missing.json")


def test_topic_neutral_scoring_ignores_topic_features(style_agent):
    style_agent.profile.topic_neutral_features = ["technical_rate"]
    jargon = "Shirley,\n\nTCP IP protocol network packet router kernel cache.\n\nVince"
    assert style_agent.style_score(jargon) >= style_agent.style_score(jargon, topic_neutral=False)


def test_simplify_sentence():
    parts = simplify_sentence("TCP is reliable and ordered; UDP is fast, while IP routes packets "
                              "(which is the network layer job) and it's simple.", max_words=8)
    assert len(parts) >= 2 and all(p[0].isupper() and p.endswith(".") for p in parts)
    assert "it is" in " ".join(parts) and "network layer job" not in " ".join(parts)
    assert simplify_sentence("Short one.") == ["Short one."]


def test_apply_style_adds_voice_and_sources(style_agent):
    ans = RAGAnswer(query="q", sentences=[
        EvidenceSentence(text="TCP provides reliable delivery.", chunk_index=0, citation_marker=1,
                         query_similarity=0.8),
        EvidenceSentence(text="IP routes packets between networks.", chunk_index=1,
                         citation_marker=2, query_similarity=0.7)],
        citations=[Citation(marker=1, source_topic="Net", section="1.1", chunk_index=0, similarity=0.8),
                   Citation(marker=2, source_topic="Net", section="1.2", chunk_index=1, similarity=0.7)],
        retrieved=[])
    r = style_agent.apply_style(ans, "Alex")
    assert r.text.startswith("Alex,") and "\n\nVince" in r.text and "Sources:" in r.text
    assert r.signoff == "Vince" and 0 <= r.style_score <= 1 and r.candidates_considered > 1
    hedged = ans.model_copy(update={"hedged": True})
    assert style_agent.cfg.rag.hedge_preamble in style_agent.apply_style(hedged).text
