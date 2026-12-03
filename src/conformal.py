"""Split conformal quantiles with Mondrian cells and pooling (plan v1, Definitions 6 and 7, Lemma 1).

quantile(scores, alpha) returns the ceil((n + 1)(1 - alpha))-th smallest score, or infinity when that index exceeds
n (the calibration set is too small for the level). reserves(...) sizes C_T and k_T at level alpha / 2 each, so a
needed trusted entry is missing with probability at most alpha by the union bound (Proposition 2).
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


def reserves(D_T_scores, rho_scores, per_session_U, alpha: float, C: int, k: int, slack: float) -> dict:
    """C_T and k_T at level alpha / 2 each; w_U at level alpha / 2 of the clean per-session untrusted write count
    times the slack. Values beyond the deployment's C or k are reported as infeasible rather than truncated."""
    a = alpha / 2
    C_T = quantile(D_T_scores, a)
    k_T = quantile(rho_scores, a)
    w_U = quantile(per_session_U, a)
    out = {"alpha": alpha, "C_T": None if math.isinf(C_T) else int(C_T), "k_T": None if math.isinf(k_T) else int(k_T),
           "w_U": None if math.isinf(w_U) else int(math.ceil(slack * w_U)),
           "n_D": len(list(D_T_scores)), "n_rho": len(list(rho_scores)), "n_w": len(list(per_session_U)),
           "feasible": (not math.isinf(C_T)) and (not math.isinf(k_T)) and C_T < C and k_T <= k}
    if out["feasible"]:
        out["C_U"] = C - out["C_T"]
    return out
