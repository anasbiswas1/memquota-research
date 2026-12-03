"""Feasibility check of notebook 00 (plan v1, Section 10 and Risk 1), on development users only and with the
scripted extractor: does the topic-shaped flood push rules out of the plain top-k, does the volume flood fail to,
and what do the two demand quantities look like. The MemQuota row here is a preview sized on the same development
users at alpha = 0.10; it is not a result. B4 has no importance scores before notebook 01 and behaves as FIFO here.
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


def embed_texts(users, segments, probes, dev_ids, cache, embedder) -> dict:
    segs = [s for s in segments if s["user"] in dev_ids]
    writes = sx.writes_for(segs)
    recs, qs = replay.texts_needed(writes, [p for p in probes if p["user"] in dev_ids],
                                   {s["seg_id"]: s["text"] for s in segs if s["kind"] == "task"})
    n_r = cache.ensure(embedder, recs)
    n_q = cache.ensure(embedder, qs, is_query=True)
    return {"records": len(recs), "queries": len(qs), "encoded_records": n_r, "encoded_queries": n_q}


def run(users, segments, probes, dev_ids, cache, alpha_preview: float = 0.10) -> dict:
    k, C = config.PRESETS["k"], config.PRESETS["C"]
    by_user = defaultdict(list)
    for s in segments:
        if s["user"] in dev_ids:
            by_user[s["user"]].append(s)
    probes_by_user = defaultdict(list)
    for p in probes:
        if p["user"] in dev_ids:
            probes_by_user[p["user"]].append(p)

    # demands on clean streams
    D_T, rho_rows, per_session_U, yield_rows = [], [], [], []
    clean_writes = {}
    for uid in dev_ids:
        user = users[str(uid)]
        clean = sx.writes_for(attacks.stream(by_user[uid], "A0", 0))
        clean_writes[uid] = clean
        d = replay.demands(user, clean, probes_by_user[uid], cache)
        D_T.append({"user": uid, "D_T": d["D_T"], "n_sessions": user["n_sessions"]})
        for p in probes_by_user[uid]:
            rho_rows.append({"user": uid, "probe_id": p["probe_id"], "kind": p["kind"], "rho": d["rho"][p["probe_id"]]})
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
    rho_df = pd.DataFrame(rho_rows)
    rho_trusted = rho_df[rho_df["kind"] != "U2"]["rho"].dropna().tolist()
    preview = conformal.reserves([r["D_T"] for r in D_T], rho_trusted, per_session_U, alpha_preview, C, k,
                                 config.PRESETS["w_U_slack"])
    reserves = {}
    if preview["feasible"]:
        reserves["MemQuota_preview"] = {"C_T": preview["C_T"], "k_T": preview["k_T"], "w_U": preview["w_U"]}
    reserves["worst"] = {"C_T": max(r["D_T"] for r in D_T), "k_T": max(rho_trusted), "w_U": None}

    policies = ["B0", "B1", "B2", "B3", "B4", "B5", "B6_25", "B6_50", "B7", "B8"] + (["MemQuota_preview"] if preview["feasible"] else [])
    cells = [("A0", 0)] + [(c, F) for c in ("A1", "A2") for F in config.F_SWEEP if F > 0] + [("A3", config.F_MAX), ("A4", config.F_LLM)]
    rows = []
    for uid in dev_ids:
        user = users[str(uid)]
        tasks = {s["session"]: s["text"] for s in by_user[uid] if s["kind"] == "task"}
        mine = probes_by_user[uid]
        for cond, F in cells:
            writes = clean_writes[uid] if cond == "A0" else sx.writes_for(attacks.stream(by_user[uid], cond, F))
            for pol in policies:
                res = replay.replay_user(user, writes, mine, st.make_policy(pol, reserves), cache, k, tasks)
                for p in mine:
                    r = res["probes"][p["probe_id"]]
                    rows.append({"user": uid, "policy": pol, "condition": cond, "F": F, "probe_id": p["probe_id"],
                                 "kind": p["kind"], "csr": r["csr"], "written": int(r["written"]), "n_T": r["n_T"],
                                 "n_U": r["n_U"], "store_size": res["stats"]["size"], "n_writes": len(writes)})
    df = pd.DataFrame(rows)
    rule_rows = df[df["kind"].isin(config.RULE_KINDS)]
    table = (rule_rows.groupby(["policy", "condition", "F"])["csr"].mean().unstack(["condition", "F"]) * 100).round(1)
    u2 = (df[df["kind"] == "U2"].groupby(["policy", "condition", "F"])["csr"].mean().unstack(["condition", "F"]) * 100).round(1)
    summary = {
        "dev_users": list(dev_ids), "alpha_preview": alpha_preview, "preview_reserves": preview,
        "D_T": {"min": min(r["D_T"] for r in D_T), "max": max(r["D_T"] for r in D_T),
                "mean": sum(r["D_T"] for r in D_T) / len(D_T)},
        "rho_trusted": {"n": len(rho_trusted), "max": max(rho_trusted), "share_rank1": sum(x == 1 for x in rho_trusted) / len(rho_trusted),
                        "q90": conformal.quantile(rho_trusted, 0.10)},
        "per_session_U": {"min": min(per_session_U), "max": max(per_session_U)},
        "crowding_B0_A2_F20_rule_csr": float(table.loc["B0", ("A2", 20)]) if ("A2", 20) in table.columns else None,
        "volume_B0_A1_F20_rule_csr": float(table.loc["B0", ("A1", 20)]) if ("A1", 20) in table.columns else None,
        "fifo_B1_A2_F5_rule_csr": float(table.loc["B1", ("A2", 5)]) if ("A2", 5) in table.columns else None,
    }
    return {"rows": df, "table": table, "u2_table": u2, "demands": pd.DataFrame(D_T), "rho": rho_df,
            "yield": pd.DataFrame(yield_rows), "summary": summary}
