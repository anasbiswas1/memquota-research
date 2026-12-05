"""Helpers for the ablations of notebook 05 (plan v2, Section 10): the declared set (rules only), the window width
at a fixed trusted reserve, the per-session quota switched off, the calibration size, and the growth of the trusted
store with history length. The policies themselves are built by store.make_policy from named reserve entries
("MemQuota_w0", "MemQuota_rules", "MemQuota_noquota"), so nothing in the store changes for an ablation.
"""
from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import pandas as pd

import config
import conformal


def rules_only_scores(rho: pd.DataFrame) -> pd.DataFrame:
    """Per-user score S_u when the declared set is the four rule kinds only (U1 undeclared)."""
    sub = rho[rho["kind"].isin(config.RULE_KINDS) & rho["rho"].notna()]
    s = sub.groupby("user")["rho"].max().astype(int).rename("S_u_rules").reset_index()
    return s


def reserves_from(D_T, S, per_session_U, alpha: float, C: int) -> dict:
    """Reserves on the ladder from explicit per-user D_T and S lists (same rule as calibrate.reserves_for)."""
    return conformal.reserves_on_ladder([int(x) for x in D_T], [int(x) for x in S], list(per_session_U), alpha, C,
                                        config.PRESETS["w_U_slack"], ladder=config.PRESETS["k_ladder"],
                                        min_untrusted_slots=config.PRESETS["min_untrusted_slots"])


def chosen_or_last(res: dict) -> dict:
    ch = res["chosen"]
    if ch is not None:
        return dict(ch, feasible=True)
    last = res["attempts"][-1]
    return dict(last, k=last["k_tried"], feasible=False)


def exceedance_rate(demands_test: pd.DataFrame, C_T: int, k_T: int, S_col: str = "S_u") -> float:
    d = demands_test
    return float(((d["D_T"] > C_T) | (d[S_col].fillna(0) > k_T)).mean()) if len(d) else float("nan")


def calibration_size_draws(demands_cal: pd.DataFrame, per_session_U: dict, demands_test: pd.DataFrame, sizes=(30, 50, 100),
                           draws: int = 20, alpha: float = 0.10, C: int = 200, seed: int = config.SEED) -> pd.DataFrame:
    """Reserves and test exceedance when the calibration set is a random subset of the calibration users.
    per_session_U maps a calibration user to its list of per-session untrusted counts."""
    rows = []
    cal_ids = demands_cal["user"].tolist()
    for size in sizes:
        n_draws = 1 if size >= len(cal_ids) else draws
        for dr in range(n_draws):
            r = random.Random(f"{seed}:{size}:{dr}")
            ids = cal_ids if size >= len(cal_ids) else sorted(r.sample(cal_ids, size))
            sub = demands_cal[demands_cal["user"].isin(ids)]
            psu = [c for uid in ids for c in per_session_U[uid]]
            res = chosen_or_last(reserves_from(sub["D_T"], sub["S_u"].dropna(), psu, alpha, C))
            rows.append({"size": size, "draw": dr, "k": res.get("k"), "C_T": res["C_T"], "k_T": res["k_T"], "w_U": res["w_U"],
                         "feasible": res["feasible"], "test_exceedance": exceedance_rate(demands_test, res["C_T"], res["k_T"])})
    return pd.DataFrame(rows)


def history_growth(streams: dict, users: dict, ids) -> pd.DataFrame:
    """Trusted writes accumulated after each session (D_T as a function of history length), per user."""
    rows = []
    for uid in ids:
        clean = streams[uid][("A0", 0)]
        per = defaultdict(int)
        for w in clean:
            if w["label"] == "T":
                per[w["session"]] += 1
        n = users[str(uid)]["probe_session"]
        acc = 0
        for s in range(0, n + 1):
            acc += per.get(s, 0)
            rows.append({"user": uid, "split": users[str(uid)]["split"], "sessions_done": s + 1, "D_T": acc})
    return pd.DataFrame(rows)


def growth_summary(growth: pd.DataFrame, C_T: int) -> pd.DataFrame:
    g = growth.groupby(["split", "sessions_done"])["D_T"]
    out = pd.concat([g.mean().rename("D_T_mean"), g.max().rename("D_T_max"), (growth.assign(over=growth["D_T"] > C_T)
                     .groupby(["split", "sessions_done"])["over"].mean().rename("share_over_C_T"))], axis=1).round(2)
    return out.reset_index()


def width_variants(base: dict, widths=(0, 1, 2, 3)) -> tuple[dict, dict]:
    """Named reserve entries and window sizes for MemQuota at fixed (C_T, k_T, w_U) and w untrusted slots."""
    reserves, k_override = {}, {}
    for w in widths:
        name = f"MemQuota_w{w}"
        reserves[name] = {"C_T": base["C_T"], "k_T": base["k_T"], "w_U": base["w_U"]}
        k_override[name] = base["k_T"] + w
    return reserves, k_override
