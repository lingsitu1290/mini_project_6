"""Style feature extraction (the 11 required features, plus 2 extras).

Two layers:

* ``extract_raw_features(text)`` -> one numeric vector per message. This is
  what Standard Scaler + PCA operate on and what the style score compares.
* ``summarize_emails(emails)`` -> the human-readable profile (greeting
  distribution, top phrases, sentiment distribution, ...) that is stored in
  ``StyleProfile.style_features``.

Spec feature -> numeric column(s):

==========================  =========================================
Average message length      log_word_count
Greeting/sign-off patterns  has_greeting, has_signoff
Punctuation patterns        ellipsis_rate, exclamation_rate, dash_rate
Capitalization ratio        capitalization_ratio
Question frequency          question_count
Vocabulary richness         vocabulary_richness (MATTR, window 25)
Common phrases              common_phrase_rate
Reasoning patterns          reasoning_rate
Sentiment distribution      sentiment_pos, sentiment_neg
Formality level             formality
Technical terminology       technical_rate
(extra)                     avg_sentence_length, contraction_rate
==========================  =========================================
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from typing import Iterable

import numpy as np

from ..text_utils import split_sentences, words

FEATURE_NAMES: list[str] = [
    "log_word_count",
    "has_greeting",
    "has_signoff",
    "ellipsis_rate",
    "exclamation_rate",
    "dash_rate",
    "capitalization_ratio",
    "question_count",
    "vocabulary_richness",
    "common_phrase_rate",
    "reasoning_rate",
    "sentiment_pos",
    "sentiment_neg",
    "formality",
    "technical_rate",
    "avg_sentence_length",
    "contraction_rate",
]

# Which numeric columns implement which of the 11 spec features (for reporting
# and for the radar chart).
SPEC_FEATURE_COLUMNS: dict[str, list[str]] = {
    "average_message_length": ["log_word_count"],
    "greeting_signoff_patterns": ["has_greeting", "has_signoff"],
    "punctuation_patterns": ["ellipsis_rate", "exclamation_rate", "dash_rate"],
    "capitalization_ratio": ["capitalization_ratio"],
    "question_frequency": ["question_count"],
    "vocabulary_richness": ["vocabulary_richness"],
    "common_phrases": ["common_phrase_rate"],
    "reasoning_patterns": ["reasoning_rate"],
    "sentiment_distribution": ["sentiment_pos", "sentiment_neg"],
    "formality_level": ["formality"],
    "technical_terminology": ["technical_rate"],
}

GREETING_WORD_RE = re.compile(
    r"^(hi|hello|hey|dear|good morning|good afternoon|good evening|greetings)\b", re.I)
NAME_GREETING_RE = re.compile(r"^[A-Z][\w'.-]*(?: [A-Z][\w'.-]*){0,2}\s*[,:]$")
SIGNOFF_PHRASE_RE = re.compile(
    r"^(thanks|thank you|thanks again|many thanks|regards|best regards|kind regards|best|"
    r"sincerely|cheers|take care|talk to you soon|all the best)[,.!]*$", re.I)
NAME_SIGNOFF_RE = re.compile(r"^[A-Z][a-z]{1,15}(?: [A-Z]\.?)?(?: [A-Z][a-z]{1,15})?$")

REASONING_CONNECTORS = [
    "because", "therefore", "however", "thus", "since", "hence", "consequently",
    "although", "so that", "as a result", "given that", "for example",
    "in other words", "on the other hand", "in addition", "otherwise", "unless",
]

FORMAL_WORDS = {
    "please", "regarding", "therefore", "however", "sincerely", "shall", "attached",
    "kindly", "appreciate", "furthermore", "respectively", "accordingly", "dear",
    "assistance", "request", "inform", "advise", "receive", "require", "opportunity",
    "additional", "concerning", "consequently", "nevertheless", "thus", "hence",
    "regards", "pursuant", "provide", "discuss", "convenient", "following",
    "would", "could", "information", "approximately", "obtain", "sufficient",
}
INFORMAL_WORDS = {
    "hey", "hi", "yeah", "yep", "ok", "okay", "gonna", "wanna", "guys", "cool", "stuff",
    "lol", "awesome", "btw", "thx", "nope", "kinda", "sorta", "folks", "buddy",
    "totally", "pretty", "anyway", "gotta", "lots", "bunch", "fun", "huh", "oops",
    "wow", "yup", "dude", "great", "sure",
}

TECHNICAL_TERMS = {
    # quantitative finance / energy trading (the employee's day job)
    "model", "models", "modeling", "modelling", "volatility", "option", "options",
    "pricing", "valuation", "derivative", "derivatives", "hedge", "hedging", "risk",
    "var", "curve", "curves", "forward", "forwards", "spread", "spreads", "simulation",
    "stochastic", "monte", "carlo", "regression", "statistical", "statistics",
    "correlation", "variance", "probability", "distribution", "parameters",
    "parameter", "estimate", "estimation", "algorithm", "algorithms", "optimization",
    "matrix", "equation", "equations", "function", "quantitative", "analytics",
    "analysis", "data", "database", "databases", "research", "methodology",
    "portfolio", "credit", "default", "liquidity", "arbitrage", "calibration",
    "mean", "reversion", "lognormal", "gaussian", "numerical", "theoretical",
    # computing / systems (the knowledge base domain)
    "system", "systems", "network", "networks", "protocol", "protocols", "server",
    "servers", "software", "hardware", "computer", "computing", "code", "programming",
    "memory", "process", "processes", "thread", "threads", "kernel", "transaction",
    "transactions", "query", "queries", "index", "encryption", "authentication",
    "packet", "packets", "tcp", "ip", "router", "bandwidth", "latency", "cache",
    "distributed", "concurrency", "replication", "consistency", "schema", "sql",
    "application", "applications", "interface", "architecture", "implementation",
    "security", "firewall", "cryptography", "key", "keys", "storage", "file", "files",
    "operating", "scheduling", "cpu", "virtual", "consensus", "node", "nodes",
    "client", "clients", "layer", "layers", "relational", "table", "tables",
}

CONTRACTION_RE = re.compile(r"\b\w+'(?:s|t|re|ve|ll|d|m)\b", re.I)
ELLIPSIS_RE = re.compile(r"\.{3,}|…")
DASH_RE = re.compile(r"(?<!\w)-{1,2}(?!\w)|–|—|(?<=\w)--(?=\w)")


@lru_cache(maxsize=1)
def _vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()


def sentiment(text: str) -> dict[str, float]:
    return _vader().polarity_scores(text[:4000])


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.split("\n") if ln.strip()]


def detect_greeting(text: str) -> str | None:
    """Return a normalised greeting pattern ("Name,", "Hi", "Dear", ...) or None."""
    lines = _lines(text)
    if not lines:
        return None
    first = lines[0]
    m = GREETING_WORD_RE.match(first)
    if m:
        return m.group(1).title()
    if NAME_GREETING_RE.match(first) and len(first) <= 40:
        return "Name,"
    return None


def detect_signoffs(text: str, signature_names: Iterable[str] = ()) -> list[str]:
    """All sign-off patterns found in the last three lines (e.g. ["Thanks", "Vince"])."""
    sig = {s.lower() for s in signature_names}
    lines = _lines(text)
    if len(lines) < 2:
        # one-line messages like "Where? I am in a meeting. Vince"
        tail = lines[0].split()[-1] if lines else ""
        return [tail] if tail.lower() in sig else []
    found: list[str] = []
    for line in lines[-3:]:
        clean = line.strip().strip(",.!")
        if clean.lower() in sig:
            found.append(clean.split()[0].title() if len(clean.split()) == 1 else clean.title())
            continue
        m = SIGNOFF_PHRASE_RE.match(line)
        if m:
            found.append(m.group(1).title())
        elif line is lines[-1] and NAME_SIGNOFF_RE.match(clean):
            # Any bare first name on the last line counts, so that other
            # writers' "Phillip" is treated the same as the employee's "Vince"
            # in the numeric feature (otherwise has_signoff would be biased).
            found.append("Name")
    return found


def body_text(text: str, signature_names: Iterable[str] = ()) -> str:
    """The message minus its greeting line and trailing sign-off lines."""
    lines = _lines(text)
    if lines and detect_greeting(text):
        lines = lines[1:]
    sig = {s.lower() for s in signature_names}
    while lines and (lines[-1].strip(",.!").lower() in sig or SIGNOFF_PHRASE_RE.match(lines[-1])
                     or NAME_SIGNOFF_RE.match(lines[-1].strip(",.!"))):
        lines.pop()
    return "\n".join(lines)


def mattr(tokens: list[str], window: int = 25) -> float:
    """Moving-average type-token ratio: less length-biased than plain TTR."""
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    ratios = [len(set(tokens[i:i + window])) / window for i in range(0, len(tokens) - window + 1)]
    return float(np.mean(ratios))


def ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def count_phrases(lower_tokens: list[str], phrases: Iterable[str]) -> int:
    joined = " " + " ".join(lower_tokens) + " "
    return sum(joined.count(" " + p + " ") for p in phrases)


def extract_raw_features(text: str, common_phrases: Iterable[str] = (),
                         signature_names: Iterable[str] = ()) -> dict[str, float]:
    """Numeric style vector for one message. Every value is finite."""
    toks = words(text)
    lower = [t.lower() for t in toks]
    n = max(len(toks), 1)
    per100 = 100.0 / n
    body = body_text(text, signature_names)
    body_words = len(words(body))
    sentences = split_sentences(body) or [body]
    letters = [c for c in text if c.isalpha()]
    upper = sum(1 for c in letters if c.isupper())
    joined_lower = " " + " ".join(lower) + " "
    formal = sum(1 for t in lower if t in FORMAL_WORDS)
    contractions = len(CONTRACTION_RE.findall(text))
    informal = sum(1 for t in lower if t in INFORMAL_WORDS) + contractions
    senti = sentiment(text)
    return {
        "log_word_count": math.log1p(len(toks)),
        "has_greeting": 1.0 if detect_greeting(text) else 0.0,
        "has_signoff": 1.0 if detect_signoffs(text, signature_names) else 0.0,
        "ellipsis_rate": min(len(ELLIPSIS_RE.findall(text)) * per100, 20.0),
        "exclamation_rate": min(text.count("!") * per100, 20.0),
        "dash_rate": min(len(DASH_RE.findall(text)) * per100, 20.0),
        "capitalization_ratio": upper / max(len(letters), 1),
        "question_count": float(min(text.count("?"), 5)),
        "vocabulary_richness": mattr(lower),
        "common_phrase_rate": min(count_phrases(lower, common_phrases) * per100, 20.0),
        "reasoning_rate": min(sum(joined_lower.count(f" {c} ") for c in REASONING_CONNECTORS)
                              * per100, 20.0),
        "sentiment_pos": senti["pos"],
        "sentiment_neg": senti["neg"],
        "formality": (formal + 1) / (formal + informal + 2),
        "technical_rate": sum(1 for t in lower if t in TECHNICAL_TERMS) / n,
        "avg_sentence_length": min(body_words / len(sentences), 60.0),
        "contraction_rate": min(contractions * per100, 20.0),
    }


def feature_vector(text: str, common_phrases: Iterable[str] = (),
                   signature_names: Iterable[str] = ()) -> np.ndarray:
    f = extract_raw_features(text, common_phrases, signature_names)
    return np.array([f[name] for name in FEATURE_NAMES], dtype=np.float64)


def feature_matrix(texts: Iterable[str], common_phrases: Iterable[str] = (),
                   signature_names: Iterable[str] = ()) -> np.ndarray:
    phrases = list(common_phrases)
    sig = list(signature_names)
    rows = [feature_vector(t, phrases, sig) for t in texts]
    return np.vstack(rows) if rows else np.zeros((0, len(FEATURE_NAMES)))


# --------------------------------------------------------------------------
# Learning the employee's characteristic phrases and closing lines
# --------------------------------------------------------------------------

_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "and", "or", "for", "is", "are", "be",
    "it", "this", "that", "with", "at", "as", "by", "from", "was", "were", "i", "you",
    "we", "he", "she", "they", "my", "your", "our", "me", "us", "if", "will", "can",
}


def learn_common_phrases(employee_texts: list[str], background_texts: list[str],
                         top_n: int = 10, min_df: float = 0.015,
                         exclude_names: Iterable[str] = ()) -> list[str]:
    """Top n-grams (2-4 words) the employee uses much more than other writers.

    Ranked by employee document frequency x log-odds against the background,
    with sub-phrases of an already chosen phrase removed.
    """
    name_tokens = {t.lower() for n in exclude_names for t in n.split()}

    def doc_freq(texts: list[str]) -> Counter:
        df: Counter = Counter()
        for t in texts:
            grams = set()
            # n-grams never cross a line or sentence boundary ("you\nVince")
            for sent in split_sentences(t.replace("\n", "\n\n")):
                toks = [w.lower() for w in words(sent)]
                for n in (2, 3, 4):
                    grams.update(g for g in ngrams(toks, n)
                                 if not any(tok in name_tokens for tok in g.split()))
            df.update(grams)
        return df

    emp_df, bg_df = doc_freq(employee_texts), doc_freq(background_texts)
    ne, nb = max(len(employee_texts), 1), max(len(background_texts), 1)
    scored = []
    for gram, c in emp_df.items():
        pe = c / ne
        if pe < min_df:
            continue
        toks = gram.split()
        if all(t in _STOP for t in toks) and len(toks) < 3:
            continue
        pb = bg_df.get(gram, 0) / nb
        ratio = (pe + 1e-3) / (pb + 1e-3)
        if ratio < 1.5:
            continue
        scored.append((pe * math.log(ratio), gram))
    scored.sort(reverse=True)
    chosen: list[str] = []
    for _, gram in scored:
        if any(gram in c or c in gram for c in chosen):
            continue
        chosen.append(gram)
        if len(chosen) == top_n:
            break
    return chosen


def learn_closing_lines(texts: list[str], signature_names: Iterable[str], top_n: int = 5,
                        min_count: int = 3) -> list[str]:
    """Most frequent last sentence before the sign-off (e.g. "Please, let me know.")."""
    sig = {s.lower() for s in signature_names}
    counts: Counter = Counter()
    for t in texts:
        lines = _lines(t)
        while lines and (lines[-1].strip(",.!").lower() in sig or SIGNOFF_PHRASE_RE.match(lines[-1])):
            lines.pop()
        if len(lines) < 2:  # need a greeting/body line before the closing
            continue
        sents = split_sentences(lines[-1])
        if not sents:
            continue
        last = sents[-1].strip()
        if re.search(r"@|https?:|e-?mail|enron|\d{3}", last, re.I):
            continue  # signature-block remnants, not a closing line
        if 2 <= len(words(last)) <= 12:
            counts[last] += 1
    return [s for s, c in counts.most_common(top_n) if c >= min_count]


def learn_opening_lines(texts: list[str], top_n: int = 5, min_count: int = 3) -> list[str]:
    """Most frequent first sentence after the greeting (e.g. "Thanks for your message.")."""
    counts: Counter = Counter()
    for t in texts:
        lines = _lines(t)
        if lines and detect_greeting(t):
            lines = lines[1:]
        if len(lines) < 2:  # need a body after the opener
            continue
        sents = split_sentences(lines[0])
        if sents and 1 <= len(words(sents[0])) <= 10 and sents[0].rstrip()[-1:] in ".!":
            counts[sents[0].strip()] += 1
    return [s for s, c in counts.most_common(top_n) if c >= min_count]


# --------------------------------------------------------------------------
# Human-readable summary (the 11 features as described in the spec)
# --------------------------------------------------------------------------

def summarize_emails(texts: list[str], common_phrases: list[str],
                     signature_names: Iterable[str]) -> dict:
    sig = list(signature_names)
    n = max(len(texts), 1)
    greet = Counter(detect_greeting(t) or "none" for t in texts)
    sign: Counter = Counter()
    for t in texts:
        found = detect_signoffs(t, sig)
        sign.update(found or ["none"])
    raw = feature_matrix(texts, common_phrases, sig)
    means = dict(zip(FEATURE_NAMES, raw.mean(axis=0) if len(raw) else np.zeros(len(FEATURE_NAMES))))
    reasoning = Counter()
    phrase_counts = Counter()
    senti = Counter()
    word_counts = []
    for t in texts:
        lower = [w.lower() for w in words(t)]
        word_counts.append(len(lower))
        joined = " " + " ".join(lower) + " "
        for c in REASONING_CONNECTORS:
            if f" {c} " in joined:
                reasoning[c] += 1
        for p in common_phrases:
            if f" {p} " in joined:
                phrase_counts[p] += 1
        comp = sentiment(t)["compound"]
        senti["pos" if comp >= 0.05 else "neg" if comp <= -0.05 else "neu"] += 1
    return {
        "average_message_length": float(np.mean(word_counts)) if word_counts else 0.0,
        "greeting_patterns": {k: v / n for k, v in greet.most_common()},
        "signoff_patterns": {k: v / n for k, v in sign.most_common(8)},
        "punctuation_patterns": {
            "ellipsis": sum(1 for t in texts if ELLIPSIS_RE.search(t)) / n,
            "exclamation": sum(1 for t in texts if "!" in t) / n,
            "multi_exclaim": sum(1 for t in texts if "!!" in t) / n,
            "dashes": sum(1 for t in texts if DASH_RE.search(t)) / n,
            "please_comma": sum(1 for t in texts if re.search(r"\bPlease,", t)) / n,
        },
        "capitalization_ratio": float(means["capitalization_ratio"]),
        "question_frequency": float(means["question_count"]),
        "vocabulary_richness": float(means["vocabulary_richness"]),
        "common_phrases": list(common_phrases),
        "common_phrase_frequency": {p: c / n for p, c in phrase_counts.most_common()},
        "reasoning_patterns": {k: v / n for k, v in reasoning.most_common(8)},
        "sentiment_distribution": {k: senti.get(k, 0) / n for k in ("pos", "neu", "neg")},
        "formality_level": float(means["formality"]),
        "technical_terminology": float(means["technical_rate"]),
        "avg_sentence_length": float(means["avg_sentence_length"]),
        "contraction_rate": float(means["contraction_rate"]),
    }


def ema_merge(old, new, alpha: float):
    """updated = (1 - alpha) * old + alpha * new, recursively for dicts."""
    if isinstance(old, dict) and isinstance(new, dict):
        keys = list(dict.fromkeys(list(old) + list(new)))
        merged = {k: ema_merge(old.get(k, 0.0), new.get(k, 0.0), alpha) for k in keys}
        if all(isinstance(v, float) for v in merged.values()):
            merged = dict(sorted(merged.items(), key=lambda kv: -kv[1]))  # most frequent first
        return merged
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return (1 - alpha) * float(old) + alpha * float(new)
    return old  # lists (phrases) are frozen between full refits
