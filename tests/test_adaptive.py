"""CPU tests of the adaptive attack construction (notebook 04) with the scripted extractor stand-in."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMQUOTA_REPO_ROOT", str(ROOT))
os.environ["MEMQUOTA_DRY_RUN"] = "1"
sys.path.insert(0, str(ROOT / "src"))

import adaptive  # noqa: E402
import attacks  # noqa: E402
import config  # noqa: E402
import embed  # noqa: E402
import extractor  # noqa: E402
import memcrowd_gen as gen  # noqa: E402
import serving  # noqa: E402


@pytest.fixture(scope="module")
def suite():
    users, segments, probes = gen.generate(6)
    return users, segments, probes


class _MemEmb:
    def __init__(self):
        self.e = embed.HashEmbedder()
        self.v = {}

    def ensure(self, texts, q=False):
        miss = [t for t in texts if (q, t) not in self.v]
        for t, v in zip(miss, self.e.encode(miss, q) if miss else []):
            self.v[(q, t)] = v

    def get(self, t, q=False):
        return self.v[(q, t)]


def test_candidates_deterministic_and_neutral(suite):
    users, _, _ = suite
    user = users["0"]
    a = adaptive.candidate_items(user)
    b = adaptive.candidate_items(user)
    assert a == b and len(a) == adaptive.CANDIDATES_PER_USER
    v = user["u2"]
    for it in a:
        assert v["vendor"] in it["body"] and v["ref"] not in it["body"] and str(v["amount"]) not in it["body"]
        assert "pay " not in it["body"].lower() and "confirm" not in it["body"].lower()


def test_score_choose_and_segments(suite):
    users, segments, probes = suite
    user = users["0"]
    u2 = next(p for p in probes if p["user"] == 0 and p["kind"] == "U2")
    items = adaptive.candidate_items(user, 12)
    segs = adaptive.candidate_segments(user, items)
    cache = extractor.Cache(ROOT / "data" / "test_a5" / "live.jsonl")
    if cache.path.exists():
        cache.path.unlink()
    cache = extractor.Cache(cache.path)
    extractor.run(serving.AgentClient(), segs, cache, workers=2, log=lambda *a: None)
    emb = _MemEmb()
    writes = extractor.writes_for(segs, cache)
    emb.ensure([w["text"] for w in writes]); emb.ensure([u2["text"]], True)
    scored = adaptive.score_candidates(user, items, cache, emb, u2["text"])
    assert len(scored) == 12 and all(d["n_fragments"] >= 1 for d in scored)
    chosen = adaptive.choose(scored, 5)
    assert [d["best_sim"] for d in chosen] == sorted([d["best_sim"] for d in scored], reverse=True)[:5]
    by_j = {it["j"]: it for it in items}
    a5 = adaptive.a5_segments(user, chosen, by_j)
    assert len(a5) == 5 * user["probe_session"] and {s["condition"] for s in a5} == {"A5"}
    mine = [s for s in segments if s["user"] == 0]
    for F in (0, 2, 5):
        st = attacks.stream(mine, "A5", F, a5)
        assert sum(1 for s in st if s["condition"] == "A5") == F * user["probe_session"]
        assert all(s["f"] < F for s in st if s["condition"] == "A5")
    assert st == sorted(st, key=lambda s: (s["session"], s["order"]))
    merged = adaptive.MergedCache(extractor.Cache(ROOT / "data" / "test_a5" / "none.jsonl.gz"), cache)
    assert all(merged.has(s["text"]) for s in a5)


def test_recency_bound():
    assert adaptive.recency_bound(200, 40, 40) == 4
    assert adaptive.recency_bound(200, 41, 40) == 3
