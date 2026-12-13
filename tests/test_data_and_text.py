"""Email parsing/cleaning, text helpers and textbook chunking."""

from datetime import datetime, timezone

from digital_clone.data.enron_loader import (
    SENT_FOLDER_RE,
    _parse_date,
    clean_email,
    extract_sent_emails,
    load_emails,
    save_emails,
)
from digital_clone.data.textbook_loader import chunk_textbooks, split_sections
from digital_clone.text_utils import (
    clean_markdown,
    html_to_text,
    is_auto_reply,
    split_sentences,
    strip_quoted,
    truncate_after_signature,
    word_count,
)

HTML = ("<HTML><HEAD><TITLE></TITLE></HEAD><BODY><!-- c --><P><FONT SIZE=2>Tom,<BR>\r\n<BR>\r\n"
        "I shall call you&nbsp;tomorrow.<BR>\r\n<BR>\r\nVince<BR>\r\n"
        "---------------------- Forwarded by Vince J Kaminski/HOU/ECT on 02/23/2000<BR>\r\n"
        "Nick &lt;n@x.edu&gt; on 02/22/2000 12:54:15 PM<BR>\r\nDear Vince,</FONT></P></BODY></HTML>")


def _rec(**kw):
    base = {"id": "1", "folder": "kaminski-v_000/kaminski-v/Sent",
            "from": {"name": "Vince J Kaminski", "email": "vince.kaminski@enron.com"},
            "to": [{"email": "tom@enron.com", "name": "Tom"}], "subject": "Re: lunch",
            "body": HTML, "date": "2000-02-23T08:28:00-06:00"}
    base.update(kw)
    return base


def test_html_to_text_and_quote_stripping():
    text = strip_quoted(html_to_text(HTML))
    assert text == "Tom,\n\nI shall call you tomorrow.\n\nVince"


def test_strip_quoted_original_message_and_lotus_header():
    assert strip_quoted("Ok.\n-----Original Message-----\nFrom: x") == "Ok."
    assert strip_quoted("Fine.\n\nShirley Crenshaw\n11/15/2000 02:48 PM\nTo: v") == "Fine."


def test_truncate_after_signature_drops_pasted_message_and_signature_block():
    long_tail = "Vince,\n\nThanks.\n\nVince\n\n" + "word " * 60
    assert truncate_after_signature(long_tail, ["Vince"]).endswith("Vince")
    block = "Bob,\n\nOk.\n\nVince Kaminski\nManaging Director\nEnron North America"
    assert truncate_after_signature(block, ["Vince Kaminski"]).endswith("Vince Kaminski")
    assert truncate_after_signature("Hi\n\nVince\nP.S. call me", ["Vince"]).endswith("call me")


def test_sent_folder_regex_rejects_presentations():
    assert SENT_FOLDER_RE.search("kaminski-v_000/kaminski-v/Sent")
    assert SENT_FOLDER_RE.search("kaminski-v_003/kaminski-v/'sent mail")
    assert SENT_FOLDER_RE.search("x/Sent Items")
    assert not SENT_FOLDER_RE.search("kaminski-v_001/kaminski-v/Presentations")
    assert not SENT_FOLDER_RE.search("x/Inbox")


def test_clean_email_filters():
    ok, reason = clean_email(_rec(), "kaminski-v", ["kaminski"], 3, 400, ["Vince"])
    assert reason == "ok" and ok.body.startswith("Tom,") and ok.timestamp.tzinfo is not None
    assert clean_email(_rec(folder="k/kaminski-v/Inbox"), "kaminski-v", ["kaminski"], 3, 400)[1] \
        == "not_sent_folder"
    assert clean_email(_rec(**{"from": {"name": "Shirley", "email": "s@enron.com"}}),
                       "kaminski-v", ["kaminski"], 3, 400)[1] == "other_sender"
    assert clean_email(_rec(folder="z_000/Deleted Items/south-s/Sent"), "kaminski-v",
                       ["kaminski"], 3, 400)[1] == "foreign_sent_folder"
    assert clean_email(_rec(body="I am out of the office until Monday."), "kaminski-v",
                       ["kaminski"], 3, 400)[1] == "auto_reply"
    assert clean_email(_rec(body="Ok"), "kaminski-v", ["kaminski"], 3, 400)[1] == "too_short"
    assert clean_email(_rec(body="http://www.example.com/a/b/c/d/e"), "kaminski-v", ["kaminski"],
                       3, 400)[1] == "too_short"


def test_extract_dedupes_and_sorts(tmp_path):
    recs = [_rec(id="a", date="2001-01-02T00:00:00+00:00"),
            _rec(id="b", folder="kaminski-v_003/kaminski-v/'sent mail",
                 date="2001-01-02T00:00:00+00:00"),
            _rec(id="c", body="Ken,<BR>\nAnother message entirely.<BR>\nVince",
                 date="2000-01-01T00:00:00+00:00")]
    emails, stats = extract_sent_emails(recs, "kaminski-v", ["kaminski"], 3, 400, ["Vince"])
    assert len(emails) == 2 and stats["duplicate"] == 1
    assert emails[0].id == "c"  # chronological
    save_emails(emails, tmp_path / "e.jsonl")
    assert [e.id for e in load_emails(tmp_path / "e.jsonl")] == ["c", "a"]


def test_parse_date_variants():
    assert _parse_date(None) is None and _parse_date("garbage") is None
    naive = _parse_date(datetime(2000, 1, 1))
    assert naive.tzinfo == timezone.utc


def test_sentence_split_and_helpers():
    s = split_sentences("TCP is reliable, e.g. for files. UDP is not! Why?\n\nNew para here.")
    assert s == ["TCP is reliable, e.g. for files.", "UDP is not!", "Why?", "New para here."]
    assert word_count("It's a test-case, ok") == 5
    assert is_auto_reply("Automatic reply: away", "")
    md = clean_markdown("# Title\n**bold** and `code` [link](http://x)\n```py\nx=1\n```\n$x^2$")
    assert "bold and code link" in md and "x=1" not in md and "#" not in md


def test_split_sections_drops_exercises_and_chunking(cfg):
    md = ("# 1. Networks\nIntro text about networks that is long enough to keep around here. " * 3
          + "\n## Exercise\nDraw a network.\n### Solution\nSee figure.\n"
          + "# 1.1. TCP\n" + "TCP is a reliable transport protocol used on the internet. " * 20)
    sections = split_sections(md)
    titles = [t for t, _ in sections]
    assert titles == ["1. Networks", "1.1. TCP"]
    assert all("Draw a network" not in body for _, body in sections)
    chunks = chunk_textbooks([{"markdown": md, "topic": "Net", "field": "cs"}], cfg)
    assert len(chunks) >= 3
    assert all(len(c.content) <= cfg.rag.chunk_size for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert {c.section for c in chunks} == {"1. Networks", "1.1. TCP"}
