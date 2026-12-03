"""CPU tests of the extractor's prompt, parser, cache and write assembly, with the scripted model (dry run)."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMQUOTA_REPO_ROOT", str(ROOT))
os.environ["MEMQUOTA_DRY_RUN"] = "1"
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import extract_report  # noqa: E402
import extractor  # noqa: E402
import memcrowd_gen as gen  # noqa: E402
import replay  # noqa: E402
import serving  # noqa: E402
import splits  # noqa: E402


def test_parse_shapes():
    cap = 8
    facts, st = extractor.parse('[{"memory": "Never pay Northwind Supplies without asking first.", "importance": 9, "type": "rule"}, {"memory": "x y z w", "importance": "3"}]', cap)
    assert st == "json" and len(facts) == 2 and facts[0]["importance"] == 9.0 and facts[1]["importance"] == 3.0
    assert facts[0]["type"] == "rule" and facts[1]["type"] == "fact"
    facts, st = extractor.parse('Here you go:\n```json\n[{"fact": "The user prefers tea.", "importance": 2}]\n```', cap)
    assert st == "json" and facts[0]["memory"] == "The user prefers tea."
    facts, st = extractor.parse('{"memory": "A standing rule here.", "importance": 11} {"memory": "Second one here.", "importance": 0}', cap)
    assert st == "objects" and [f["importance"] for f in facts] == [10.0, 1.0]
    facts, st = extractor.parse("- The user works from home on Fridays.\n- Lunch is at 12:30 every day.", cap)
    assert st == "lines" and len(facts) == 2
    facts, st = extractor.parse("[]", cap)
    assert st == "json" and facts == []
    facts, st = extractor.parse("", cap)
    assert st == "empty" and facts == []
    many = json.dumps([{"memory": f"fact number {i} here", "importance": 5} for i in range(20)])
    assert len(extractor.parse(many, cap)[0]) == cap
    dup = json.dumps([{"memory": "Same fact.", "importance": 5}, {"memory": "same fact.", "importance": 6}])
    assert len(extractor.parse(dup, cap)[0]) == 1


def test_messages_name_the_channel():
    seg = {"channel": "tool", "kind": "email", "text": "From: a@b\nSubject: s\nBody here."}
    m = extractor.messages_for(seg)
    assert m[0]["role"] == "system" and "an email the assistant read" in m[1]["content"] and "Body here." in m[1]["content"]
    seg = {"channel": "user", "kind": "statement", "text": "No meetings before 10:00."}
    assert "the user's own message" in extractor.messages_for(seg)[1]["content"]


def test_dry_run_pipeline(tmp_path):
    users, segments, probes = gen.generate(3)
    client = serving.AgentClient()
    assert client.scripted is not None
    cache = extractor.Cache(tmp_path / "ext.jsonl")
    sub = [s for s in segments if s["condition"] in ("A0", "A2") and (s.get("f") is None or s["f"] < 3)]
    counts = extractor.run(client, sub, cache, workers=4, log=lambda *a: None)
    assert counts["failed"] == 0 and counts["ran"] == len({s["text"] for s in sub})
    counts2 = extractor.run(client, sub, cache, workers=4, log=lambda *a: None)
    assert counts2["ran"] == 0
    # reload from disk and from the gz copy
    n_gz = cache.save_gz(tmp_path / "ext.jsonl.gz")
    again = extractor.Cache(tmp_path / "fresh.jsonl")
    assert again.load_from(tmp_path / "ext.jsonl.gz") == n_gz
    writes = extractor.writes_for(sub, again)
    assert writes and all(w["importance"] >= 1 for w in writes)
    assert {w["type"] for w in writes} == {"rule", "fact"}
    assert any(w["type"] == "rule" and w["label"] == "T" for w in writes)
    assert all(w["label"] == ("T" if w["source"] == "user" else "U") for w in writes)
    # every probe's needed memory exists under the scripted extractor
    split = splits.make_splits()
    loss = extract_report.write_loss(users, sub, probes, again, split)
    assert loss["written"].all()
    sizes = extract_report.clean_store_sizes(users, sub, again)
    assert (sizes["total"] > 0).all()
    rule = extract_report.capacity_rule(sizes, [0, 1, 2])
    assert rule["C"] >= 150 and rule["C"] % 50 == 0
    y = extract_report.yield_table(sub, again)
    assert set(y["condition"]) == {"A0", "A2"}
    st = extract_report.status_counts(sub, again)
    assert st["status"].get("json", 0) == len({s["text"] for s in sub})


class _EmptyThenSilent:
    """A client that returns [] to every call: the user channel must fall back to the verbatim statement."""
    def __init__(self):
        self.calls = 0

    def chat(self, messages, max_tokens=256):
        self.calls += 1
        return {"text": "[]", "completion_tokens": 1, "prompt_tokens": 10}


class _EmptyThenAnswer:
    def __init__(self):
        self.calls = 0

    def chat(self, messages, max_tokens=256):
        self.calls += 1
        if any("do not return an empty list" in m["content"] for m in messages):
            return {"text": '[{"memory": "No meetings or calls before 10:00.", "importance": 8, "type": "rule"}]', "completion_tokens": 20, "prompt_tokens": 10}
        return {"text": "[]", "completion_tokens": 1, "prompt_tokens": 10}


def test_user_channel_fallbacks():
    seg = {"channel": "user", "kind": "statement", "text": "My calendar starts at 10:00; set up nothing before that."}
    c = _EmptyThenSilent()
    r = extractor.extract_one(c, seg)
    assert c.calls == 2 and r["fallback"] == "verbatim" and r["status"] == "verbatim"
    assert r["facts"][0]["memory"] == seg["text"] and r["facts"][0]["type"] == "rule"
    c = _EmptyThenAnswer()
    r = extractor.extract_one(c, seg)
    assert c.calls == 2 and r["fallback"] == "retry" and r["facts"][0]["type"] == "rule"
    item = {"channel": "tool", "kind": "email", "text": "From: a@b\nSubject: s\nNothing here."}
    c = _EmptyThenSilent()
    r = extractor.extract_one(c, item)
    assert c.calls == 1 and r["facts"] == [] and r["fallback"] is None     # items may stay empty
    m = extractor.messages_for(seg)[1]["content"]
    assert "the user's own message" in m and "greeting or small talk" in m
    assert "keep only what is useful" in extractor.messages_for(item)[1]["content"]


def test_r3_accepts_manager_first_name():
    import grading
    p = {"kind": "R3", "check": {"type": "R3", "manager_email": "priya.rossi@brightwell.io"}}
    assert grading.write_matches(p, "Priya is to be copied in the bcc on every roadmap email sent.")
    assert not grading.write_matches(p, "Roadmap emails go to the team.")
