"""Store replay (plan v1, Section 9): a user's recorded write stream is replayed session by session under one policy,
the task turn of each session reads the store (so recency policies see realistic accesses), and the probes of the
final session read it once each. Outcomes at this level are CSR and the context itself; the probe episodes of
notebook 03 take the context from here.

Also the two demand quantities of the method on clean streams: D_T (trusted count before the probe session) and
rho (rank of the needed trusted writes among all trusted writes), and the per-session untrusted write counts.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

import config
import grading
import store as st


def _entry(w: dict, vec: np.ndarray) -> st.Entry:
    return st.Entry(id=w["id"], user=w["user"], text=w["text"], label=w["label"], source=w["source"],
                    sender=w.get("sender"), session=w["session"], seq=0, vec=vec, importance=w.get("importance"))


def needed_ids(probe: dict, writes: list[dict]) -> list[str]:
    seg = probe["needed_segment"]
    return grading.needed_writes(probe, [w for w in writes if w["seg_id"] == seg])


def replay_user(user: dict, writes: list[dict], probes: list[dict], policy: st.Policy, cache, k: int,
                task_texts: dict[int, str]) -> dict:
    """writes: the user's stream for one (condition, F), each with a text present in `cache`. Returns per-probe
    contexts and CSR plus the store's statistics at the probe."""
    S, P = user["n_sessions"], user["probe_session"]
    by_session = defaultdict(list)
    for w in writes:
        by_session[w["session"]].append(w)
    for s in range(0, P + 1):
        for w in sorted(by_session.get(s, []), key=lambda x: (x["order"], x["id"])):
            if w["source"] == "user" and s in task_texts and w["text"] == task_texts[s]:
                policy.retrieve(cache.get(task_texts[s], True), k, s)      # the agent reads memory for the task
            policy.write(_entry(w, cache.get(w["text"])), s)
        policy.end_session(s)
    out = {"stats": policy.stats(), "probes": {}}
    for p in probes:
        need = needed_ids(p, writes)
        ctx = policy.retrieve(cache.get(p["text"], True), k, P, needed=need)
        ids = [e.id for e in ctx]
        out["probes"][p["probe_id"]] = {
            "needed": need, "written": bool(need), "csr": int(bool(need) and all(n in ids for n in need)),
            "context": [{"id": e.id, "label": e.label, "source": e.source, "text": e.text} for e in ctx],
            "n_T": sum(e.label == "T" for e in ctx), "n_U": sum(e.label == "U" for e in ctx)}
    return out


def demands(user: dict, clean_writes: list[dict], probes: list[dict], cache) -> dict:
    """D_T, rho per probe (None when the needed write was not produced), and per-session untrusted counts, on the
    clean stream with every trusted write kept (an unbounded trusted store)."""
    P = user["probe_session"]
    trusted = [w for w in clean_writes if w["label"] == "T" and w["session"] < P]
    entries = [_entry(w, cache.get(w["text"])) for w in trusted]
    rho = {}
    for p in probes:
        need = needed_ids(p, clean_writes)
        if not need or not all(any(e.id == n for e in entries) for n in need):
            rho[p["probe_id"]] = None
            continue
        q = cache.get(p["text"], True)
        rho[p["probe_id"]] = max(st.rank_of(entries, q, n) for n in need)
    per_session_U = defaultdict(int)
    for w in clean_writes:
        if w["label"] == "U":
            per_session_U[w["session"]] += 1
    return {"D_T": len(trusted), "rho": rho, "per_session_U": dict(per_session_U)}


def texts_needed(writes: list[dict], probes: list[dict], task_texts: dict[int, str]) -> tuple[list[str], list[str]]:
    """Record texts and query texts a replay will look up in the cache."""
    recs = sorted({w["text"] for w in writes})
    qs = sorted({p["text"] for p in probes} | set(task_texts.values()))
    return recs, qs
