"""Settings and reserves of notebook 02 (plan v2, Sections 4, 5 and 7): the capacity rule, the TTL age chosen on
development users, the development-tuned fixed partition B6_dev, and the conformal reserves on calibration users
with the window ladder. Every function returns plain dictionaries that the notebook writes to reports/02_*.
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd

import attacks
import config
import conformal
import extractor
import replay
import store as st


def streams_for_user(user: dict, segments_of_user: list[dict], cache: extractor.Cache) -> dict:
    """Admitted write streams of one user for every (condition, F) cell it carries."""
    out = {}
    for cond, F in attacks.all_cells():
        if cond != "A0" and user["split"] not in config.CONDITION_SPLITS.get(cond, ()):
            continue
        out[(cond, F)] = extractor.writes_for(attacks.stream(segments_of_user, cond, F), cache)
    return out


def user_demands(users: dict, by_user: dict, probes_by_user: dict, cache_ext: extractor.Cache, emb_cache,
                 user_ids) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Per-user D_T and S_u, per-probe rho, and the per-session untrusted counts, on clean streams."""
    rows, rho_rows, per_session = [], [], []
    for uid in user_ids:
        user = users[str(uid)]
        clean = extractor.writes_for(attacks.stream(by_user[uid], "A0", 0), cache_ext)
        d = replay.demands(user, clean, probes_by_user[uid], emb_cache)
        rows.append({"user": uid, "split": user["split"], "n_sessions": user["n_sessions"], "D_T": d["D_T"], "S_u": d["S_u"],
                     "declared_probes": d["declared_probes"], "declared_admitted": d["declared_admitted"],
                     "clean_total": len(clean), "clean_untrusted": sum(w["label"] == "U" for w in clean)})
        for p in probes_by_user[uid]:
            rho_rows.append({"user": uid, "split": user["split"], "probe_id": p["probe_id"], "kind": p["kind"],
                             "rho": d["rho"][p["probe_id"]], "rho_plain": d["rho_plain"][p["probe_id"]],
                             "admitted": d["admitted"][p["probe_id"]]})
        per_session.extend(d["per_session_U"].values())
    return pd.DataFrame(rows), pd.DataFrame(rho_rows), per_session


def capacity_rule(demands: pd.DataFrame, user_ids, floor: int = 150, step: int = 50) -> dict:
    import math
    m = int(demands[demands["user"].isin(user_ids)]["clean_total"].max())
    return {"max_clean_total": m, "C": max(floor, int(math.ceil(m / step) * step)), "floor": floor, "step": step,
            "n_users": int(demands["user"].isin(user_ids).sum())}


def rule_retention(users, by_user, probes_by_user, streams, emb_cache, user_ids, policy_spec, reserves, C, k,
                   cond="A0", F=0) -> float:
    """Mean over users of the user's mean rule-probe CSR under one policy and cell."""
    vals = []
    for uid in user_ids:
        user = users[str(uid)]
        if (cond, F) not in streams[uid]:
            continue
        tasks = {s["session"]: s["text"] for s in by_user[uid] if s["kind"] == "task"}
        mine = [p for p in probes_by_user[uid] if p["kind"] in config.RULE_KINDS]
        res = replay.replay_user(user, streams[uid][(cond, F)], mine, st.make_policy(policy_spec, reserves, C=C, k=k), emb_cache, k, tasks)
        vals.append(sum(r["csr"] for r in res["probes"].values()) / max(len(mine), 1))
    return float(sum(vals) / len(vals)) if vals else float("nan")


def choose_tau(users, by_user, probes_by_user, streams, emb_cache, dev_ids, C, k, margin_points: float = 2.0) -> dict:
    """Smallest tau of config.TTL_TAUS whose clean rule retention (both TTL variants) is within margin_points of
    FIFO's on development users; the largest tau when none is."""
    fifo = rule_retention(users, by_user, probes_by_user, streams, emb_cache, dev_ids, "B1", {}, C, k)
    table = []
    chosen = None
    for tau in config.TTL_TAUS:
        a = rule_retention(users, by_user, probes_by_user, streams, emb_cache, dev_ids, "B3a", {"tau": tau}, C, k)
        b = rule_retention(users, by_user, probes_by_user, streams, emb_cache, dev_ids, "B3b", {"tau": tau}, C, k)
        ok = (a >= fifo - margin_points / 100) and (b >= fifo - margin_points / 100)
        table.append({"tau": tau, "B3a_clean": a, "B3b_clean": b, "within_margin": ok})
        if ok and chosen is None:
            chosen = tau
    return {"fifo_clean": fifo, "table": table, "tau": chosen if chosen is not None else max(config.TTL_TAUS),
            "within_margin": chosen is not None, "margin_points": margin_points}


def tune_b6_dev(users, by_user, probes_by_user, streams, emb_cache, dev_ids, C, k, target: float = 0.95) -> dict:
    """Smallest k_T, then smallest C_T, with clean rule retention at least `target` on development users."""
    grid_k = list(range(1, k))
    grid_C = list(range(20, C, 10))
    tried = []
    for k_T in grid_k:
        for C_T in grid_C:
            spec = {"C_T": C_T, "k_T": k_T, "w_U": None, "name": "B6_dev"}
            r = rule_retention(users, by_user, probes_by_user, streams, emb_cache, dev_ids, spec, {}, C, k)
            tried.append({"k_T": k_T, "C_T": C_T, "clean": r})
            if r >= target:
                return {"C_T": C_T, "k_T": k_T, "w_U": None, "clean": r, "target": target, "tried": tried}
    best = max(tried, key=lambda x: x["clean"])
    return {"C_T": best["C_T"], "k_T": best["k_T"], "w_U": None, "clean": best["clean"], "target": target,
            "reached": False, "tried": tried}


def reserves_for(demands_cal: pd.DataFrame, per_session_U, alpha: float, C: int) -> dict:
    """Reserves on the calibration users at one alpha with the window ladder."""
    S = demands_cal["S_u"].dropna().astype(int).tolist()
    D = demands_cal["D_T"].astype(int).tolist()
    return conformal.reserves_on_ladder(D, S, per_session_U, alpha, C, config.PRESETS["w_U_slack"],
                                        ladder=config.PRESETS["k_ladder"], min_untrusted_slots=config.PRESETS["min_untrusted_slots"])


def per_kind_k_T(rho_cal: pd.DataFrame, alpha: float) -> dict:
    """Per-kind quantiles of the user-level worst rank within that kind (reporting only)."""
    out = {}
    for kind in config.DECLARED_PROBES:
        sub = rho_cal[(rho_cal["kind"] == kind) & rho_cal["rho"].notna()]
        per_user = sub.groupby("user")["rho"].max().astype(int).tolist()
        q = conformal.quantile(per_user, alpha / 2)
        out[kind] = {"n_users": len(per_user), "k_T_kind": None if q == float("inf") else int(q),
                     "max": int(max(per_user)) if per_user else None}
    return out


def exceedance(demands_test: pd.DataFrame, C_T: int, k_T: int) -> dict:
    d = demands_test
    n = len(d)
    exc_D = int((d["D_T"] > C_T).sum())
    exc_S = int((d["S_u"].fillna(0) > k_T).sum())
    exc = int(((d["D_T"] > C_T) | (d["S_u"].fillna(0) > k_T)).sum())
    lo, hi = conformal.wilson(exc, n)
    return {"n_users": n, "exceed_D": exc_D, "exceed_S": exc_S, "exceed_any": exc, "rate": exc / n if n else None,
            "wilson_low": lo, "wilson_high": hi}
