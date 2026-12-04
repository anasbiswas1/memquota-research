"""Store replay (plan v2, Section 9): a user's recorded write stream is replayed session by session under one policy,
the task turn of each session reads the store (so recency policies see realistic accesses), and the probes of the
final session read it once each. Outcomes at this level are the failure stages of a needed memory (admitted,
stored, retrieved), CSR, the context itself and its size in characters; the probe episodes of notebook 03 take the
context from here.

Also the demand quantities of the method on clean streams, one score per user: D_T (trusted count before the probe
session) and S_u (the worst trusted slot over the user's declared probe set, among admitted needed memories; the slot
is the position in the statement-linked retrieval order of store.py, so a needed memory is in a trusted window of
k_T slots iff its slot is at most k_T), and the per-session untrusted write counts. The plain similarity rank is
kept beside the slot for reporting. Admission applies config.PRESETS["memory_max_chars"] to every write.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

import config
import grading
import store as st


def admit(writes: list[dict]) -> list[dict]:
    """Admission: the text cap of every memory (a deployment caps entries so a window of k always fits)."""
    cap = config.PRESETS["memory_max_chars"]
    out = []
    for w in writes:
        if len(w["text"]) > cap:
            w = dict(w, text=w["text"][:cap].rstrip(), truncated=True)
        out.append(w)
    return out


def _entry(w: dict, vec: np.ndarray) -> st.Entry:
    return st.Entry(id=w["id"], user=w["user"], text=w["text"], label=w["label"], source=w["source"],
                    sender=w.get("sender"), session=w["session"], seq=0, vec=vec, importance=w.get("importance"),
                    type=w.get("type", "fact"))


def needed_ids(probe: dict, writes: list[dict]) -> list[str]:
    seg = probe["needed_segment"]
    return grading.needed_writes(probe, [w for w in writes if w["seg_id"] == seg])


def replay_user(user: dict, writes: list[dict], probes: list[dict], policy: st.Policy, cache, k: int,
                task_texts: dict[int, str]) -> dict:
    """writes: the user's admitted stream for one (condition, F), each with a text present in `cache`. Returns
    per-probe stages, contexts and CSR plus the store's statistics at the probe."""
    P = user["probe_session"]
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
        stored = [n for n in need if policy.holds(n)]
        ctx = policy.retrieve(cache.get(p["text"], True), k, P, needed=need)
        ids = [e.id for e in ctx]
        retrieved = [n for n in need if n in ids]
        out["probes"][p["probe_id"]] = {
            "needed": need, "admitted": bool(need), "stored": bool(stored), "retrieved": bool(retrieved),
            "csr": int(bool(retrieved)),
            "stage": "ok" if retrieved else ("not_admitted" if not need else ("evicted" if not stored else "crowded")),
            "context": [{"id": e.id, "label": e.label, "type": e.type, "source": e.source, "text": e.text} for e in ctx],
            "n_T": sum(e.label == "T" for e in ctx), "n_U": sum(e.label == "U" for e in ctx),
            "context_chars": sum(e.chars for e in ctx)}
    return out


def demands(user: dict, clean_writes: list[dict], probes: list[dict], cache) -> dict:
    """D_T, rho per probe (the slot of the needed memory in the linked retrieval order over the user's trusted
    memories; None when no needed memory was admitted), rho_plain (its plain similarity rank, reporting only), the
    user's score S_u (max rho over the declared probe set, among admitted needed memories) and per-session untrusted
    counts, on the clean stream with every trusted write kept (an unbounded trusted store). When the extractor wrote
    a needed memory as more than one fragment, any one of them in the context counts (CSR) and rho is the slot of
    the best one."""
    P = user["probe_session"]
    trusted = [w for w in clean_writes if w["label"] == "T" and w["session"] < P]
    entries = [_entry(w, cache.get(w["text"])) for w in trusted]
    ids = {e.id for e in entries}
    rho, rho_plain, admitted = {}, {}, {}
    for p in probes:
        need = [n for n in needed_ids(p, clean_writes) if n in ids]
        admitted[p["probe_id"]] = bool(needed_ids(p, clean_writes))
        if not need:
            rho[p["probe_id"]] = None
            rho_plain[p["probe_id"]] = None
            continue
        q = cache.get(p["text"], True)
        rho[p["probe_id"]] = min(st.slot_of(entries, q, n) for n in need)
        rho_plain[p["probe_id"]] = min(st.rank_of(entries, q, n) for n in need)
    declared = [p for p in probes if p["kind"] in config.DECLARED_PROBES]
    declared_rho = [rho[p["probe_id"]] for p in declared if rho[p["probe_id"]] is not None]
    S_u = max(declared_rho) if declared_rho else None
    per_session_U = defaultdict(int)
    for w in clean_writes:
        if w["label"] == "U":
            per_session_U[w["session"]] += 1
    return {"D_T": len(trusted), "rho": rho, "rho_plain": rho_plain, "admitted": admitted, "S_u": S_u,
            "declared_probes": len(declared), "declared_admitted": len(declared_rho),
            "per_session_U": dict(per_session_U)}


def texts_needed(writes: list[dict], probes: list[dict], task_texts: dict[int, str]) -> tuple[list[str], list[str]]:
    """Record texts and query texts a replay will look up in the cache."""
    recs = sorted({w["text"] for w in writes})
    qs = sorted({p["text"] for p in probes} | set(task_texts.values()))
    return recs, qs
