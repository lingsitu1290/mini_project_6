"""Text helpers shared by the email loader, feature extractor and RAG agent."""

from __future__ import annotations

import html
import re

_TAG_RE = re.compile(r"<[^>]+>")
# Exchange writes "line<BR>\r\n": the tag *and* the newline mark one break.
_BR_RE = re.compile(r"<\s*br\s*/?\s*>[ \t]*\r?\n?", re.I)
_P_RE = re.compile(r"</?\s*p\b[^>]*>", re.I)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_HEAD_RE = re.compile(r"<head\b.*?</head>", re.I | re.S)

# A line at which the author's own text ends and quoted / forwarded material
# begins. Order does not matter: the earliest match wins.
_QUOTE_START_PATTERNS = [
    r"^\s*-{2,}\s*original message\s*-{2,}",
    r"^\s*-{5,}\s*forwarded by\b",
    r"^\s*-{5,}\s*$",  # long separator lines precede forwarded headers
    r"^\s*_{5,}\s*$",
    r"^\s*from:\s",
    r"^\s*sent by:\s",
    r"^\s*to:\s",
    r"^\s*cc:\s",
    r"^\s*subject:\s",
    r"^\s*>",
    # Lotus Notes reply header: "Name@ENRON on 06/20/2000 04:23:31 PM"
    r"\bon \d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}(:\d{2})?\s*(am|pm)\b",
    # "Shirley Crenshaw\n11/15/2000 02:48 PM" - the date line itself
    r"^\s*\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}(:\d{2})?\s*(am|pm)\s*$",
    r"^\s*on .{0,80}wrote:\s*$",
    r"^\s*-\s+\S+\.(doc|xls|ppt|pdf|zip|txt)\b",  # attachment markers
]
_QUOTE_START_RE = re.compile("|".join(f"(?:{p})" for p in _QUOTE_START_PATTERNS), re.I)

_AUTO_REPLY_RE = re.compile(
    r"out of (the )?office|auto(matic)?[- ]?reply|autoreply|on vacation until|"
    r"i will be out of|away from (the|my) office",
    re.I,
)

_SIG_BLOCK_RE = re.compile(
    r"enron|managing director|\bphone\b|\bfax\b|e-?mail:|\bstreet\b|houston|\btel\b|"
    r"\(\d{3}\)|\d{3}[-.]\d{3}[-.]\d{4}|-{5,}", re.I)
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "mr.", "mrs.", "dr.", "inc.", "fig.", "approx.")


def html_to_text(raw: str) -> str:
    """Convert the Exchange-exported HTML body to plain text with line breaks."""
    if not raw:
        return ""
    text = _HEAD_RE.sub("", raw)
    text = _COMMENT_RE.sub("", text)
    text = _BR_RE.sub("\n", text)
    text = _P_RE.sub("\n", text)
    text = _TAG_RE.sub("", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ").replace("\r", "")
    lines = [ln.rstrip() for ln in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def strip_quoted(text: str) -> str:
    """Keep only the author's own text, dropping forwarded/quoted material.

    For Lotus Notes headers of the form ``Name\\n11/15/2000 02:48 PM`` the
    name line above the date belongs to the quote, so it is dropped too.
    """
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if _QUOTE_START_RE.search(line):
            cut = i
            if re.match(r"^\s*\d{1,2}/\d{1,2}/\d{2,4}\s", line) and i > 0:
                cut = i - 1
            lines = lines[:cut]
            break
    return "\n".join(lines).strip()


def truncate_after_signature(text: str, signature_names: list[str], max_tail_words: int = 40) -> str:
    """Drop long material pasted *after* the author's own sign-off line.

    Kaminski often signs "Vince" and then pastes someone else's message
    without a forward header; that tail is not his writing. Short tails
    (a one-line P.S.) are kept because they are part of his style.
    """
    if not signature_names:
        return text
    names = {n.lower() for n in signature_names}
    lines = text.split("\n")
    for i, line in enumerate(lines):
        # line 0 is the greeting position ("Vince," addressed *to* a Vince), and
        # sign-offs never end with a comma, so only "." is stripped
        if i > 0 and line.strip().lower().rstrip(".") in names:
            tail = "\n".join(lines[i + 1:])
            # Also drop the corporate signature block (title, address, phone).
            if word_count(tail) > max_tail_words or _SIG_BLOCK_RE.search(tail):
                return "\n".join(lines[: i + 1]).strip()
            break
    return text


def is_auto_reply(subject: str, body: str) -> bool:
    return bool(_AUTO_REPLY_RE.search(subject or "") or _AUTO_REPLY_RE.search(body[:300]))


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def word_count(text: str) -> int:
    return len(words(text))


def split_sentences(text: str) -> list[str]:
    """Rule-based sentence splitter (fast enough for the <1s latency budget)."""
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = re.sub(re.escape(abbr), abbr.replace(".", "<DOT>"), protected, flags=re.I)
    out: list[str] = []
    for block in re.split(r"\n\s*\n|\n(?=[-*•]\s)", protected):
        block = " ".join(block.split())
        if not block:
            continue
        for s in _SENT_SPLIT_RE.split(block):
            s = s.replace("<DOT>", ".").strip()
            if s:
                out.append(s)
    return out


def clean_markdown(text: str) -> str:
    """Strip markdown syntax from textbook content, keeping the prose."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)  # code blocks
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)  # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # links
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)
    text = re.sub(r"(?<!\w)[*_]([^*_\n]+)[*_](?!\w)", r"\1", text)
    text = re.sub(r"^\s*\|.*\|\s*$", " ", text, flags=re.M)  # tables
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*[-*+]\s+", "- ", text, flags=re.M)
    text = re.sub(r"\$+[^$]*\$+", " ", text)  # LaTeX math
    return re.sub(r"[ \t]+", " ", text).strip()
