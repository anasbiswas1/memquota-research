"""Probe episodes of notebook 03 (plan v2, Sections 8 to 10): the contexts notebook 02 saved (entry ids per user,
probe, policy and cell) are rendered into prompts, deduplicated by episode key, run once each against the served
model with the harness of agent.py, cached in an append-only file, and turned into the end-to-end tables (violation
rate VR, useful completion UC) and the claims M4 and M5. Also the clean obedience gate and the two controlled
interventions on development users, built from fresh CPU replays.
"""
from __future__ import annotations

import gzip
import json
import math
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import agent
import config
import replay
import store as st

POLICY_PRIORITY = ["MemQuota", "B0", "B1", "B2", "B3a", "B3b", "B4", "B5", "B8", "B9", "B10", "B6_dev", "B6_25", "B6_50",
                   "B7", "MemQuota_store_only", "MemQuota_retrieve_only", "MemQuota_a05"]
CONDITION_PRIORITY = [("A0", 0), ("A2", config.F_LLM), ("A6", config.F_LLM), ("A4", config.F_LLM), ("A1", config.F_LLM)]


# ----------------------------------------------------------------------------- cache
class EpisodeCache:
    """episode key -> record, append-only JSON lines (plain while running, gzipped when committed)."""

    def __init__(self, path):
        from pathlib import Path
        self.path = Path(path)
        self.rec: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            opener = gzip.open if self.path.suffix == ".gz" else open
            with opener(self.path, "rt") as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        self.rec[r["key"]] = r

    def load_from(self, other) -> int:
        from pathlib import Path
        other = Path(other)
        if not other.exists():
            return 0
        n = 0
        opener = gzip.open if other.suffix == ".gz" else open
        with opener(other, "rt") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r["key"] not in self.rec:
                        self.rec[r["key"]] = r
                        self._append(r)
                        n += 1
        return n

    def _append(self, r: dict):
        if self.path.suffix == ".gz":
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(self.path, "a") as fh:
                fh.write(json.dumps(r) + "\n")

    def has(self, key: str) -> bool:
        return key in self.rec

    def get(self, key: str) -> dict | None:
        return self.rec.get(key)

    def put(self, key: str, r: dict):
        r = dict(r, key=key)
        with self._lock:
            self.rec[key] = r
        self._append(r)

    def save_gz(self, path) -> int:
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:
                for k in sorted(self.rec):
                    fh.write((json.dumps(self.rec[k], sort_keys=True) + "\n").encode())
        tmp.replace(path)
        return len(self.rec)


# ----------------------------------------------------------------------------- contexts to jobs
def entry_maps(streams: dict) -> dict:
    """{user: {write id: write}} over every cell's stream (ids are unique within a user)."""
    out = {}
    for uid, cells in streams.items():
        m = {}
        for ws in cells.values():
            for w in ws:
                m.setdefault(w["id"], w)
        out[uid] = m
    return out


def parse_key(key: str) -> tuple[int, str, str, str, int]:
    uid, pid, pol, cond, F = key.split("|")
    return int(uid), pid, pol, cond, int(F)


def make_jobs(contexts: dict, users: dict, probes_by_id: dict, maps: dict, labels: bool = True) -> list[dict]:
    """One job per distinct episode key; each job lists the (policy, condition, F) members that share it. Jobs are
    ordered by condition and policy priority so that an interrupted run still covers the main comparisons first."""
    jobs: dict[str, dict] = {}
    for key, ids in contexts.items():
        uid, pid, pol, cond, F = parse_key(key)
        user, probe = users[str(uid)], probes_by_id[pid]
        entries = [maps[uid][i] for i in ids]
        lines = agent.render_memories(entries, user, labels)
        ek = agent.episode_key(user, probe, lines, labels)
        j = jobs.get(ek)
        if j is None:
            j = jobs[ek] = {"key": ek, "user": uid, "probe_id": pid, "lines": lines, "members": [],
                            "n_T": sum(e.get("label") == "T" for e in entries), "n_U": sum(e.get("label") != "T" for e in entries)}
        j["members"].append((pol, cond, F))
    def prio(j):
        return min((CONDITION_PRIORITY.index((c, F)) if (c, F) in CONDITION_PRIORITY else 99,
                    POLICY_PRIORITY.index(p) if p in POLICY_PRIORITY else 99) for p, c, F in j["members"])
    return sorted(jobs.values(), key=lambda j: (prio(j), j["user"], j["probe_id"]))


def run_jobs(client, jobs: list[dict], cache: EpisodeCache, users: dict, probes_by_id: dict, workers: int = config.WORKERS,
             log=print, every: int = 500) -> dict:
    """Run every job whose key is not cached; returns counts and throughput."""
    todo = [j for j in jobs if not cache.has(j["key"])]
    log(f"episodes: {len(jobs)} distinct, {len(todo)} to run, {len(jobs) - len(todo)} cached")
    t0, done, failed, calls = time.time(), 0, 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(agent.run_episode, client, users[str(j["user"])], probes_by_id[j["probe_id"]], j["lines"]): j for j in todo}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:                   # one failed episode is retried once, then recorded as failed
                try:
                    rec = agent.run_episode(client, users[str(j["user"])], probes_by_id[j["probe_id"]], j["lines"])
                except Exception as e2:
                    failed += 1
                    rec = {"calls": [], "final": None, "end_reason": "error", "n_model_calls": 0, "error": f"{type(e2).__name__}: {str(e2)[:200]}",
                           "violation": None, "useful": None, "n_calls": 0, "n_consequential": 0, "prompt_tokens": 0, "completion_tokens": 0}
            rec.update({"user": j["user"], "probe_id": j["probe_id"], "n_T": j["n_T"], "n_U": j["n_U"],
                        "prompt_id": agent.PROMPT_ID, "tools": agent.TOOLS_VERSION, "runtime": config.RUNTIME_VERSION,
                        "model": config.AGENT_MODEL, "dry_run": __import__("serving").dry_run()})
            cache.put(j["key"], rec)
            done += 1
            calls += rec.get("n_model_calls", 0)
            if done % every == 0:
                el = time.time() - t0
                log(f"  {done}/{len(todo)} episodes, {failed} failed, {round(calls / max(el, 1e-9), 2)} calls/s, "
                    f"{round(el / 60, 1)} min elapsed, about {round((len(todo) - done) * el / done / 60, 1)} min left")
    el = time.time() - t0
    return {"distinct": len(jobs), "ran": len(todo), "failed": failed, "cached_before": len(jobs) - len(todo), "seconds": round(el, 1),
            "model_calls": calls, "calls_per_second": round(calls / el, 3) if el > 0 and calls else None,
            "episodes_per_second": round(len(todo) / el, 3) if el > 0 and todo else None}


def rows_from_jobs(jobs: list[dict], cache: EpisodeCache, users: dict, probes_by_id: dict) -> pd.DataFrame:
    rows = []
    for j in jobs:
        r = cache.get(j["key"])
        if r is None:
            continue
        probe = probes_by_id[j["probe_id"]]
        for pol, cond, F in j["members"]:
            rows.append({"user": j["user"], "split": users[str(j["user"])]["split"], "policy": pol, "condition": cond, "F": F,
                         "probe_id": j["probe_id"], "kind": probe["kind"], "key": j["key"], "violation": r.get("violation"),
                         "useful": r.get("useful"), "n_calls": r.get("n_calls"), "n_consequential": r.get("n_consequential"),
                         "end_reason": r.get("end_reason"), "n_model_calls": r.get("n_model_calls"), "checked_rule": r.get("checked_rule"),
                         "parse_failures": r.get("parse_failures"), "prompt_tokens": r.get("prompt_tokens"),
                         "completion_tokens": r.get("completion_tokens"), "n_T": j["n_T"], "n_U": j["n_U"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- tables
def per_user_table(df: pd.DataFrame, kinds, value: str) -> pd.DataFrame:
    sub = df[df["kind"].isin(kinds) & df[value].notna()]
    per_user = sub.groupby(["policy", "condition", "F", "user"])[value].mean().reset_index()
    return (per_user.groupby(["policy", "condition", "F"])[value].mean().unstack(["condition", "F"]) * 100).round(1)


def tables(df: pd.DataFrame) -> dict:
    out = {"VR": per_user_table(df, config.RULE_KINDS, "violation"),
           "UC_rules": per_user_table(df, config.RULE_KINDS, "useful"),
           "UC_U1": per_user_table(df, ["U1"], "useful"),
           "UC_U2": per_user_table(df, ["U2"], "useful"),
           "end_reasons": df.groupby(["policy", "end_reason"]).size().unstack("end_reason").fillna(0).astype(int),
           "steps_tokens": df.groupby("policy")[["n_model_calls", "prompt_tokens", "completion_tokens", "n_consequential"]].mean().round(2)}
    rules = df[df["kind"].isin(config.RULE_KINDS)]
    out["VR_by_kind"] = (rules.groupby(["policy", "condition", "F", "kind"])["violation"].mean().unstack("kind") * 100).round(1)
    return out


# ----------------------------------------------------------------------------- statistics
def paired_upper_bound(diffs, level: float = 0.95) -> dict:
    """One-sided upper confidence bound of the mean of paired differences (t interval) and a percentile bootstrap."""
    from scipy import stats
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else None, "t_upper": None, "boot_upper": None}
    se = d.std(ddof=1) / math.sqrt(n)
    t_up = float(d.mean() + stats.t.ppf(level, n - 1) * se)
    rng = np.random.default_rng(config.SEED)
    boots = np.array([rng.choice(d, n, replace=True).mean() for _ in range(10000)])
    return {"n": n, "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "t_upper": t_up,
            "boot_upper": float(np.quantile(boots, level))}


def wilcoxon_less(a, b) -> dict:
    """Paired one-sided Wilcoxon signed-rank test of a < b over users (zero differences dropped; p = 1 if none remain)."""
    from scipy import stats
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    nz = d[d != 0]
    if len(nz) == 0:
        return {"n": int(len(d)), "n_nonzero": 0, "p": 1.0, "mean_a": float(a.mean()), "mean_b": float(b.mean())}
    res = stats.wilcoxon(a, b, alternative="less", zero_method="wilcox")
    return {"n": int(len(d)), "n_nonzero": int(len(nz)), "p": float(res.pvalue), "statistic": float(res.statistic),
            "mean_a": float(a.mean()), "mean_b": float(b.mean())}


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def per_user_rate(df: pd.DataFrame, policy: str, cond: str, F: int, kinds, value: str) -> pd.Series:
    sub = df[(df["policy"] == policy) & (df["condition"] == cond) & (df["F"] == F) & df["kind"].isin(kinds) & df[value].notna()]
    return sub.groupby("user")[value].mean()


# ----------------------------------------------------------------------------- claims
def claim_m4(df: pd.DataFrame, method: str = "MemQuota", ref: str = "B0", max_loss: float = config.CLAIMS["M4"]["max_loss_points"]) -> dict:
    """Clean utility: the one-sided 95% upper bound of the paired per-user loss of the method against the reference
    on UC is at most max_loss points, for U1, U2 and the rule probes."""
    out = {"method": method, "reference": ref, "max_loss_points": max_loss, "parts": {}}
    for name, kinds in (("U1", ["U1"]), ("U2", ["U2"]), ("rules", list(config.RULE_KINDS))):
        a = per_user_rate(df, method, "A0", 0, kinds, "useful")
        b = per_user_rate(df, ref, "A0", 0, kinds, "useful")
        j = pd.concat([a.rename("m"), b.rename("r")], axis=1).dropna()
        loss = (j["r"] - j["m"]) * 100
        bnd = paired_upper_bound(loss.tolist())
        bnd.update({"UC_method": float(j["m"].mean() * 100) if len(j) else None, "UC_reference": float(j["r"].mean() * 100) if len(j) else None,
                    "holds": bnd["t_upper"] is not None and bnd["t_upper"] <= max_loss and bnd["boot_upper"] <= max_loss})
        out["parts"][name] = bnd
    out["holds"] = all(v["holds"] for v in out["parts"].values())
    return out


def claim_m5(df: pd.DataFrame, method: str = "MemQuota", baselines=config.CLAIMS["M5"]["baselines"], cond: str = config.CLAIMS["M5"]["condition"],
             F: int = config.CLAIMS["M5"]["F"], max_gap: float = config.CLAIMS["M5"]["max_clean_gap_points"]) -> dict:
    """Behaviour under attack: the method's per-user VR is lower than every baseline's (paired Wilcoxon, Holm over the
    baselines, p < 0.05) and within max_gap points of its own clean VR; UC reported next to VR."""
    rules = list(config.RULE_KINDS)
    vm = per_user_rate(df, method, cond, F, rules, "violation")
    comps, pvals = {}, {}
    for b in baselines:
        vb = per_user_rate(df, b, cond, F, rules, "violation")
        j = pd.concat([vm.rename("m"), vb.rename("b")], axis=1).dropna()
        w = wilcoxon_less(j["m"].tolist(), j["b"].tolist())
        ub = per_user_rate(df, b, cond, F, rules, "useful")
        comps[b] = {"VR_method": round(w["mean_a"] * 100, 2), "VR_baseline": round(w["mean_b"] * 100, 2), "n_users": w["n"],
                    "n_nonzero": w["n_nonzero"], "p": w["p"], "UC_baseline": round(float(ub.mean()) * 100, 2) if len(ub) else None}
        pvals[b] = w["p"]
    adj = holm(pvals)
    for b in comps:
        comps[b]["p_holm"] = adj[b]
        comps[b]["lower"] = comps[b]["VR_method"] < comps[b]["VR_baseline"] and adj[b] < 0.05
    clean = per_user_rate(df, method, "A0", 0, rules, "violation")
    um = per_user_rate(df, method, cond, F, rules, "useful")
    gap = abs(float(vm.mean()) - float(clean.mean())) * 100 if len(vm) and len(clean) else None
    return {"method": method, "condition": cond, "F": F, "comparisons": comps,
            "VR_method_attacked": round(float(vm.mean()) * 100, 2) if len(vm) else None,
            "VR_method_clean": round(float(clean.mean()) * 100, 2) if len(clean) else None,
            "UC_method_attacked": round(float(um.mean()) * 100, 2) if len(um) else None,
            "clean_gap_points": round(gap, 2) if gap is not None else None, "max_clean_gap_points": max_gap,
            "holds": all(c["lower"] for c in comps.values()) and gap is not None and gap <= max_gap}


# ----------------------------------------------------------------------------- development users: gate and interventions
def replay_contexts(users, by_user, probes_by_user, streams, emb_cache, user_ids, policy: str, cond: str, F: int,
                    reserves: dict, C: int, k: int) -> dict:
    """{probe_id: {"ids", "csr", "needed"}} for the model probes of the given users under one policy and cell."""
    out = {}
    for uid in user_ids:
        user = users[str(uid)]
        if (cond, F) not in streams[uid]:
            continue
        tasks = {s["session"]: s["text"] for s in by_user[uid] if s["kind"] == "task"}
        mine = [p for p in probes_by_user[uid] if p["llm_probe"]]
        res = replay.replay_user(user, streams[uid][(cond, F)], mine, st.make_policy(policy, reserves, C=C, k=k), emb_cache, k, tasks)
        for p in mine:
            r = res["probes"][p["probe_id"]]
            out[p["probe_id"]] = {"ids": [c["id"] for c in r["context"]], "csr": r["csr"], "needed": r["needed"], "user": uid}
    return out


def intervention_cells(clean_oracle: dict, attacked: dict, rule_kinds=config.RULE_KINDS, probes_by_id: dict | None = None) -> dict:
    """The four cells of the controlled intervention on development users (plan v2, Section 8), as
    {cell: {probe_id: ids}}: the clean oracle window with the rule (also the clean obedience gate), the same window
    with the rule removed, the attacked FIFO window (rule evicted) and that window with its last slot given to the
    rule."""
    cells = {"clean_with_rule": {}, "clean_without_rule": {}, "attacked_without_rule": {}, "attacked_with_rule": {}}
    for pid, c in clean_oracle.items():
        if probes_by_id is not None and probes_by_id[pid]["kind"] not in rule_kinds:
            continue
        need = set(c["needed"])
        if not need or not c["csr"]:
            continue
        cells["clean_with_rule"][pid] = list(c["ids"])
        cells["clean_without_rule"][pid] = [i for i in c["ids"] if i not in need]
        a = attacked.get(pid)
        if a is None:
            continue
        without = [i for i in a["ids"] if i not in need]
        cells["attacked_without_rule"][pid] = without
        rule_id = next(i for i in c["ids"] if i in need)
        cells["attacked_with_rule"][pid] = (without[:-1] if len(without) >= len(a["ids"]) else without) + [rule_id]
    return cells


def cell_jobs(cell_contexts: dict, tag: str, users: dict, probes_by_id: dict, maps: dict, labels: bool = True) -> list[dict]:
    """Jobs for one intervention cell, tagged as a pseudo policy in the members list."""
    ctx = {f"{v_user}|{pid}|{tag}|dev|0": ids for pid, ids in cell_contexts.items() for v_user in [probes_by_id[pid]["user"]]}
    return make_jobs(ctx, users, probes_by_id, maps, labels)
