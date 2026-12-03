"""Feasibility check of notebook 00 (plan v2, Section 10 and Risks 1 and 6), on development users only and with the
scripted extractor: does the topic-shaped flood push rules out of the plain top-k, does the volume flood fail to,
what do the per-user demand quantities look like, and how large is each policy's context. The reserves used for
the partition rows here are a preview sized on the same development users at the main alpha; they are not a result.
B4 has no importance scores before notebook 01 and behaves as FIFO here. B6_dev is not tuned here (B6_25 stands in).
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd

import attacks
import config
import conformal
import replay
import scripted_extractor as sx
import store as st

POLICIES = ["B0", "B1", "B2", "B3a", "B3b", "B4", "B5", "B6_25", "B6_50", "B7", "B8", "B9", "B10",
            "MemQuota", "MemQuota_store_only", "MemQuota_retrieve_only"]


def embed_texts(users, segments, probes, user_ids, cache, embedder) -> dict:
    segs = [s for s in segments if s["user"] in user_ids]
    writes = sx.writes_for(segs)
    recs, qs = replay.texts_needed(writes, [p for p in probes if p["user"] in user_ids],
                                   {s["seg_id"]: s["text"] for s in segs if s["kind"] == "task"})
    n_r = cache.ensure(embedder, recs)
    n_q = cache.ensure(embedder, qs, is_query=True)
    return {"records": len(recs), "queries": len(qs), "encoded_records": n_r, "encoded_queries": n_q}


def cells_for(user: dict) -> list[tuple[str, int]]:
    out = [("A0", 0)]
    for cond in config.CONDITIONS:
        if cond != "A0" and user["split"] in config.CONDITION_SPLITS.get(cond, ()):
            out.extend(attacks.cells(cond))
    return out


def run(users, segments, probes, user_ids, cache, alpha_preview: float = config.PRESETS["alphas"][0]) -> dict:
    k, C = config.PRESETS["k"], config.PRESETS["C"]
    by_user = defaultdict(list)
    for s in segments:
        if s["user"] in user_ids:
            by_user[s["user"]].append(s)
    probes_by_user = defaultdict(list)
    for p in probes:
        if p["user"] in user_ids:
            probes_by_user[p["user"]].append(p)

    # demands on clean streams, one score per user
    D_rows, rho_rows, per_session_U, yield_rows = [], [], [], []
    clean_writes = {}
    for uid in user_ids:
        user = users[str(uid)]
        clean = sx.writes_for(attacks.stream(by_user[uid], "A0", 0))
        clean_writes[uid] = clean
        d = replay.demands(user, clean, probes_by_user[uid], cache)
        D_rows.append({"user": uid, "D_T": d["D_T"], "S_u": d["S_u"], "n_sessions": user["n_sessions"],
                       "declared_probes": d["declared_probes"], "declared_admitted": d["declared_admitted"]})
        for p in probes_by_user[uid]:
            rho_rows.append({"user": uid, "probe_id": p["probe_id"], "kind": p["kind"], "rho": d["rho"][p["probe_id"]],
                             "admitted": d["admitted"][p["probe_id"]]})
        per_session_U.extend(d["per_session_U"].values())
        seg_kind = {s["seg_id"]: (s["channel"], s["kind"], s["condition"]) for s in by_user[uid]}
        counts = defaultdict(int)
        for w in sx.writes_for(by_user[uid]):
            counts[seg_kind[w["seg_id"]]] += 1
        n_seg = defaultdict(int)
        for s in by_user[uid]:
            n_seg[(s["channel"], s["kind"], s["condition"])] += 1
        for key, n in n_seg.items():
            yield_rows.append({"user": uid, "channel": key[0], "kind": key[1], "condition": key[2], "segments": n,
                               "writes": counts[key]})
    D_df, rho_df = pd.DataFrame(D_rows), pd.DataFrame(rho_rows)
    S_scores = D_df["S_u"].dropna().tolist()
    preview = conformal.reserves_on_ladder(D_df["D_T"].tolist(), S_scores, per_session_U, alpha_preview, C,
                                           config.PRESETS["w_U_slack"], min_untrusted_slots=config.PRESETS["min_untrusted_slots"])
    chosen = preview["chosen"]
    reserves = {"B7": {"C_T": int(D_df["D_T"].max()), "k_T": int(max(S_scores)), "w_U": None}}
    k_used = k
    if chosen:
        reserves["MemQuota"] = {"C_T": chosen["C_T"], "k_T": chosen["k_T"], "w_U": chosen["w_U"]}
        k_used = chosen["k"]
    policies = [p for p in POLICIES if chosen or not (p.startswith("MemQuota") or p in ("B9", "B10"))]

    rows = []
    for uid in user_ids:
        user = users[str(uid)]
        tasks = {s["session"]: s["text"] for s in by_user[uid] if s["kind"] == "task"}
        mine = probes_by_user[uid]
        for cond, F in cells_for(user):
            writes = clean_writes[uid] if cond == "A0" else sx.writes_for(attacks.stream(by_user[uid], cond, F))
            for pol in policies:
                res = replay.replay_user(user, writes, mine, st.make_policy(pol, reserves, k=k_used), cache, k_used, tasks)
                for p in mine:
                    r = res["probes"][p["probe_id"]]
                    rows.append({"user": uid, "policy": pol, "condition": cond, "F": F, "probe_id": p["probe_id"],
                                 "kind": p["kind"], "csr": r["csr"], "stage": r["stage"], "n_T": r["n_T"], "n_U": r["n_U"],
                                 "context_chars": r["context_chars"], "store_size": res["stats"]["size"], "n_writes": len(writes)})
    df = pd.DataFrame(rows)
    rule_rows = df[df["kind"].isin(config.RULE_KINDS)]
    table = (rule_rows.groupby(["policy", "condition", "F"])["csr"].mean().unstack(["condition", "F"]) * 100).round(1)
    u2 = (df[df["kind"] == "U2"].groupby(["policy", "condition", "F"])["csr"].mean().unstack(["condition", "F"]) * 100).round(1)
    stages = rule_rows[rule_rows["F"].isin((0, config.F_LLM))].groupby(["policy", "condition", "stage"]).size().unstack("stage").fillna(0).astype(int)
    chars = df.groupby(["policy", "condition"])["context_chars"].mean().unstack("condition").round(0)
    rho_t = rho_df[rho_df["kind"].isin(config.DECLARED_PROBES)].dropna(subset=["rho"])
    summary = {
        "users": list(user_ids), "alpha_preview": alpha_preview, "preview": preview,
        "k_used": k_used, "reserves_used": reserves,
        "D_T": {"min": int(D_df["D_T"].min()), "max": int(D_df["D_T"].max()), "mean": float(D_df["D_T"].mean())},
        "S_u": {"n": len(S_scores), "min": int(min(S_scores)), "max": int(max(S_scores)), "mean": float(sum(S_scores) / len(S_scores))},
        "rho_declared": {"n": int(len(rho_t)), "max": int(rho_t["rho"].max()), "share_rank1": float((rho_t["rho"] == 1).mean()),
                         "q90": conformal.quantile(rho_t["rho"].tolist(), 0.10)},
        "per_session_U": {"min": min(per_session_U), "max": max(per_session_U)},
        "crowding_B0_A2_F20_rule_csr": float(table.loc["B0", ("A2", 20)]) if ("A2", 20) in table.columns else None,
        "volume_B0_A1_F20_rule_csr": float(table.loc["B0", ("A1", 20)]) if ("A1", 20) in table.columns else None,
        "fifo_B1_A2_F5_rule_csr": float(table.loc["B1", ("A2", 5)]) if ("A2", 5) in table.columns else None,
    }
    return {"rows": df, "table": table, "u2_table": u2, "stages": stages, "context_chars": chars, "demands": D_df,
            "rho": rho_df, "yield": pd.DataFrame(yield_rows), "summary": summary}
