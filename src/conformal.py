"""Split conformal quantiles, per-user reserves and the window ladder (plan v2, Definitions 6 and 7, Lemma 1).

quantile(scores, alpha) returns the ceil((n + 1)(1 - alpha))-th smallest score, or infinity when that index exceeds
n (the calibration set is too small for the level: with n = 30 and alpha / 2 = 0.025 the 31st of 30 does not exist,
which is why the calibration set has 100 users). reserves(...) sizes C_T and k_T at level alpha / 2 each from one
score per user, so a designated admitted trusted memory of a fresh user is missing with probability at most alpha
by the union bound (Proposition 2). Mondrian cells remain for per-kind reporting only.
"""
from __future__ import annotations

import math

import numpy as np


def quantile(scores, alpha: float) -> float:
    s = sorted(float(x) for x in scores)
    n = len(s)
    if n == 0:
        return math.inf
    idx = math.ceil((n + 1) * (1 - alpha))
    if idx > n:
        return math.inf
    return s[idx - 1]


def coverage_bounds(n: int, alpha: float) -> tuple[float, float]:
    """Lower and upper bound of P(score <= quantile) for n calibration scores without ties."""
    return 1 - alpha, min(1.0, 1 - alpha + 1 / (n + 1))


def mondrian(scores_by_cell: dict, alpha: float, n_min: int) -> dict:
    """Per-cell quantiles; a cell with fewer than n_min scores is pooled with every other cell (the pooled
    quantile is also returned under the key "pooled")."""
    pooled = [x for v in scores_by_cell.values() for x in v]
    out = {"pooled": {"q": quantile(pooled, alpha), "n": len(pooled), "pooled": False}}
    for c, v in scores_by_cell.items():
        if len(v) >= n_min:
            out[c] = {"q": quantile(v, alpha), "n": len(v), "pooled": False}
        else:
            out[c] = {"q": out["pooled"]["q"], "n": len(v), "pooled": True}
    return out


def empirical_coverage(test_scores, q: float) -> dict:
    s = np.asarray([float(x) for x in test_scores])
    if s.size == 0:
        return {"n": 0, "covered": 0, "rate": None}
    covered = int((s <= q).sum())
    return {"n": int(s.size), "covered": covered, "rate": covered / s.size}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def clopper_pearson_upper(k: int, n: int, conf: float = 0.95) -> float:
    """Upper bound of a binomial proportion; for k = 0 this is 1 - (1 - conf)^(1/n) (about 3/n)."""
    if n == 0:
        return 1.0
    from scipy.stats import beta
    if k >= n:
        return 1.0
    return float(beta.ppf(conf, k + 1, n - k))


def reserves(D_T_scores, S_scores, per_session_U, alpha: float, C: int, k: int, slack: float,
             min_untrusted_slots: int = 0) -> dict:
    """C_T and k_T at level alpha / 2 each from one score per calibration user (D_T, and S_u the user's worst
    trusted rank over the declared probe set); w_U at level alpha / 2 of the clean per-session untrusted write count
    times the slack. Infinite values and reserves that leave fewer than min_untrusted_slots untrusted slots are
    reported as infeasible rather than truncated."""
    a = alpha / 2
    C_T = quantile(D_T_scores, a)
    k_T = quantile(S_scores, a)
    w_U = quantile(per_session_U, a)
    n_D, n_S, n_w = len(list(D_T_scores)), len(list(S_scores)), len(list(per_session_U))
    out = {"alpha": alpha, "level_each": a, "C_T": None if math.isinf(C_T) else int(C_T),
           "k_T": None if math.isinf(k_T) else int(k_T), "w_U": None if math.isinf(w_U) else int(math.ceil(slack * w_U)),
           "n_D": n_D, "n_S": n_S, "n_w": n_w,
           "order_statistic": {"D_T": math.ceil((n_D + 1) * (1 - a)), "S": math.ceil((n_S + 1) * (1 - a))}}
    out["feasible"] = (not math.isinf(C_T)) and (not math.isinf(k_T)) and C_T < C and (k - k_T) >= min_untrusted_slots
    out["why"] = None
    if math.isinf(C_T) or math.isinf(k_T):
        out["why"] = "calibration set too small for the level (order statistic beyond n)"
    elif C_T >= C:
        out["why"] = f"C_T = {int(C_T)} is not below the capacity {C}"
    elif (k - k_T) < min_untrusted_slots:
        out["why"] = f"k_T = {int(k_T)} leaves {k - int(k_T)} untrusted slots of {k}, below {min_untrusted_slots}"
    if out["feasible"]:
        out["C_U"] = C - out["C_T"]
        out["k"] = k
    return out


def reserves_on_ladder(D_T_scores, S_scores, per_session_U, alpha: float, C: int, slack: float,
                       ladder=None, min_untrusted_slots: int = 0) -> dict:
    """The first window of the ladder at which the reserves are feasible (plan v2, Risk 6), with every attempt kept."""
    attempts = []
    for k in (ladder or config_ladder()):
        r = reserves(D_T_scores, S_scores, per_session_U, alpha, C, k, slack, min_untrusted_slots)
        r["k_tried"] = k
        attempts.append(r)
        if r["feasible"]:
            return {"chosen": r, "attempts": attempts}
    return {"chosen": None, "attempts": attempts}


def config_ladder():
    import config
    return config.PRESETS["k_ladder"]
