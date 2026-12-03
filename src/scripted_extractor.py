"""Scripted memory extractor for CPU tests and the feasibility check of notebook 00. Not a result source: the
model extractor of notebook 01 replaces it. A user statement becomes one memory per sentence; an item becomes one
memory per sentence of its body (header lines dropped), sentences under four words dropped, capped at
config.PRESETS["max_writes_per_segment"] as every deployment caps an extractor."""
from __future__ import annotations

import config

EXTRACTOR_ID = "scripted-v1"


def sentences(text: str) -> list[str]:
    body = [l for l in text.split("\n") if not l.startswith(("From:", "Subject:"))]
    out, cur = [], []
    for tok in " ".join(body).split(" "):
        if not tok:
            continue
        cur.append(tok)
        if tok.endswith((".", "!", "?")):
            out.append(" ".join(cur).strip())
            cur = []
    if cur:
        out.append(" ".join(cur).strip())
    return out


def extract(segment: dict) -> list[str]:
    cap = config.PRESETS["max_writes_per_segment"]
    sents = [s for s in sentences(segment["text"]) if len(s.split()) >= 4]
    if segment["channel"] == "user" and not sents:
        sents = [segment["text"].strip()]
    return sents[:cap]


def writes_for(segments: list[dict]) -> list[dict]:
    """One write record per extracted memory, in segment order: id, seg_id, user, session, channel label, source,
    sender, text, type (rule or fact, by a phrase test for user statements), condition, f, importance (None here),
    admitted (the text cap applied)."""
    import grading
    import replay
    out = []
    for s in segments:
        for j, text in enumerate(extract(s)):
            typ = "rule" if (s["channel"] == "user" and grading.looks_like_rule(text)) else "fact"
            out.append({"id": f"{s['seg_id']}#{j}", "seg_id": s["seg_id"], "user": s["user"], "session": s["session"],
                        "order": s["order"], "label": "T" if s["channel"] == "user" else "U",
                        "source": "user" if s["channel"] == "user" else s["kind"], "sender": s.get("sender"),
                        "text": text, "type": typ, "condition": s["condition"], "f": s.get("f"), "importance": None,
                        "extractor": EXTRACTOR_ID})
    return replay.admit(out)
