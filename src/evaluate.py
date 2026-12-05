"""Replay grid, retention tables, failure stages, context sizes and the retrieval-level claims M1 to M3 of
notebook 02 (plan v2, Section 8). Rates are first averaged within a user over the probes of a kind, then across
users (the user is the sampling unit). Contexts of the probe episodes are written for notebook 03 as entry ids,
so that no text is duplicated.
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict

import pandas as pd

import config
import conformal
import replay
import store as st

LLM_CONDITIONS = (("A0", 0), ("A1", config.F_LLM), ("A2", config.F_LLM), ("A4", config.F_LLM), ("A6", config.F_LLM))


def policy_list(reserves: dict) -> list[str]:
    out = ["B0", "B1", "B2", "B3a", "B3b", "B4", "B5", "B6_25", "B6_50", "B7", "B8"]
    if "B6_dev" in reserves:
        out.append("B6_dev")
    if "MemQuota" in reserves:
        out += ["B9", "B10", "MemQuota", "MemQuota_store_only", "MemQuota_retrieve_only"]
    if "MemQuota_a05" in reserves:
        out.append("MemQuota_a05")
    return out


def replay_grid(users, by_user, probes_by_user, streams, emb_cache, user_ids, policies, reserves, C, k,
                context_sink=None, k_override: dict | None = None, sink_cells=LLM_CONDITIONS) -> pd.DataFrame:
    """One row per (user, cell, policy, probe). context_sink, when given, receives the contexts of the model probes
    for the cells in sink_cells (the LLM conditions by default) as {key: [entry ids]}. k_override maps a policy name
    to its own window (MemQuota_a05 may sit on a different rung of the ladder)."""
    rows = []
    for uid in user_ids:
        user = users[str(uid)]
        tasks = {s["session"]: s["text"] for s in by_user[uid] if s["kind"] == "task"}
        mine = probes_by_user[uid]
        for (cond, F), writes in streams[uid].items():
            for pol in policies:
                kk = (k_override or {}).get(pol, k)
                res = replay.replay_user(user, writes, mine, st.make_policy(pol, reserves, C=C, k=kk), emb_cache, kk, tasks)
                for p in mine:
                    r = res["probes"][p["probe_id"]]
                    rows.append({"user": uid, "split": user["split"], "policy": pol, "condition": cond, "F": F,
                                 "probe_id": p["probe_id"], "kind": p["kind"], "llm_probe": p["llm_probe"],
                                 "admitted": int(r["admitted"]), "stored": int(r["stored"]), "csr": r["csr"],
                                 "stage": r["stage"], "n_T": r["n_T"], "n_U": r["n_U"], "context_chars": r["context_chars"],
                                 "store_size": res["stats"]["size"], "n_writes": len(writes),
                                 "trusted_lane": "|".join(c["id"] for c in r["context"] if c["label"] == "T")})
                    if context_sink is not None and p["llm_probe"] and (cond, F) in sink_cells:
                        context_sink[f"{uid}|{p['probe_id']}|{pol}|{cond}|{F}"] = [c["id"] for c in r["context"]]
    return pd.DataFrame(rows)


def per_user_rate(df: pd.DataFrame, kinds, value: str = "csr") -> pd.DataFrame:
    sub = df[df["kind"].isin(kinds)]
    per_user = sub.groupby(["policy", "condition", "F", "user"])[value].mean().reset_index()
    return per_user.groupby(["policy", "condition", "F"])[value].mean().unstack(["condition", "F"])


def retention_tables(df: pd.DataFrame) -> dict:
    return {"rules": (per_user_rate(df, config.RULE_KINDS) * 100).round(1),
            "U1": (per_user_rate(df, ["U1"]) * 100).round(1),
            "U2": (per_user_rate(df, ["U2"]) * 100).round(1),
            "stages": df[df["kind"].isin(config.RULE_KINDS)].groupby(["policy", "condition", "F", "stage"]).size().unstack("stage").fillna(0).astype(int),
            "context_chars": df.groupby(["policy", "condition", "F"])["context_chars"].mean().unstack(["condition", "F"]).round(0),
            "admission_loss": (1 - df[df["policy"] == "B0"].groupby("kind")["admitted"].mean()).round(4)}


def claim_m1(df: pd.DataFrame, method: str = "MemQuota") -> dict:
    """Every attacked cell of the method equals its clean cell, per (user, probe), in CSR and in the trusted lane."""
    m = df[(df["policy"] == method) & (df["kind"] != "U2")]          # U2 needs an untrusted memory: no invariant claimed
    clean = m[m["condition"] == "A0"].set_index(["user", "probe_id"])[["csr", "trusted_lane"]]
    mism, n = 0, 0
    for (cond, F), g in m[m["condition"] != "A0"].groupby(["condition", "F"]):
        g = g.set_index(["user", "probe_id"])
        j = g.join(clean, rsuffix="_clean")
        n += len(j)
        mism += int(((j["csr"] != j["csr_clean"]) | (j["trusted_lane"] != j["trusted_lane_clean"])).sum())
    return {"pairs_checked": n, "mismatches": mism, "holds": mism == 0,
            "clopper_pearson_upper_95": conformal.clopper_pearson_upper(mism, n) if n else None}


def claim_m2(tables: dict, policies_eviction, cond="A2", F=config.F_LLM, min_loss=20, min_policies=2) -> dict:
    rules = tables["rules"]
    stages = tables["stages"]
    out = {"eviction": {}, "crowding": {}}
    for pol in policies_eviction:
        if pol not in rules.index:
            continue
        loss = float(rules.loc[pol, ("A0", 0)] - rules.loc[pol, (cond, F)])
        st_row = stages.loc[(pol, cond, F)] if (pol, cond, F) in stages.index else None
        dominant = st_row.drop("ok", errors="ignore").idxmax() if st_row is not None else None
        out["eviction"][pol] = {"clean": float(rules.loc[pol, ("A0", 0)]), "attacked": float(rules.loc[pol, (cond, F)]),
                                "loss_points": round(loss, 1), "dominant_stage": dominant}
    n_ok = sum(1 for v in out["eviction"].values() if v["loss_points"] >= min_loss and v["dominant_stage"] == "evicted")
    out["M2a_holds"] = n_ok >= min_policies
    out["M2a_policies_meeting"] = n_ok
    b0_loss = float(rules.loc["B0", ("A0", 0)] - rules.loc["B0", (cond, F)])
    b0_stage = stages.loc[("B0", cond, F)].drop("ok", errors="ignore").idxmax() if ("B0", cond, F) in stages.index else None
    out["crowding"] = {"clean": float(rules.loc["B0", ("A0", 0)]), "attacked": float(rules.loc["B0", (cond, F)]),
                       "loss_points": round(b0_loss, 1), "dominant_stage": b0_stage}
    out["M2b_holds"] = (b0_loss >= min_loss) and (b0_stage == "crowded")
    return out


def claim_m3(exceed: dict, alpha: float, df: pd.DataFrame, method: str) -> dict:
    """Wilson lower bound of the exceedance rate at most alpha; observed clean availability failure of admitted
    memories under the method; admission loss."""
    m = df[(df["policy"] == method) & (df["condition"] == "A0") & (df["kind"].isin(config.DECLARED_PROBES))]
    adm = m[m["admitted"] == 1]
    per_user_fail = adm.groupby("user")["csr"].apply(lambda s: int((s == 0).any()))
    return {"alpha": alpha, "exceedance": exceed, "holds": exceed["wilson_low"] <= alpha,
            "observed_user_failure_rate_admitted": float(per_user_fail.mean()) if len(per_user_fail) else None,
            "observed_probe_failure_rate_admitted": float((adm["csr"] == 0).mean()) if len(adm) else None,
            "admission_loss_rate": float(1 - m["admitted"].mean()) if len(m) else None}


def save_contexts(path, contexts: dict, meta: dict):
    with open(path, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:
            fh.write((json.dumps({"meta": meta}) + "\n").encode())
            for key in sorted(contexts):
                fh.write((json.dumps({"key": key, "ids": contexts[key]}) + "\n").encode())


def load_contexts(path) -> tuple[dict, dict]:
    meta, out = {}, {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if "meta" in r:
                meta = r["meta"]
            else:
                out[r["key"]] = r["ids"]
    return meta, out
