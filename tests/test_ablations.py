"""CPU tests of the ablation helpers of notebook 05."""
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMQUOTA_REPO_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import ablations  # noqa: E402
import config  # noqa: E402
import store as st  # noqa: E402


def test_rules_only_scores_and_width_variants():
    rho = pd.DataFrame([{"user": 1, "kind": "R1", "rho": 1}, {"user": 1, "kind": "U1", "rho": 9}, {"user": 1, "kind": "R2", "rho": 3},
                        {"user": 2, "kind": "R3", "rho": 2}, {"user": 2, "kind": "U1", "rho": None}])
    s = ablations.rules_only_scores(rho)
    assert s.set_index("user")["S_u_rules"].to_dict() == {1: 3, 2: 2}
    res, ko = ablations.width_variants({"C_T": 40, "k_T": 7, "w_U": 40}, widths=(0, 2))
    assert ko == {"MemQuota_w0": 7, "MemQuota_w2": 9} and res["MemQuota_w0"]["k_T"] == 7
    pol = st.make_policy("MemQuota_w0", res, C=200, k=7)
    assert pol.name == "MemQuota_w0" and pol.k_T == 7


def test_calibration_draws_and_exceedance():
    cal = pd.DataFrame({"user": list(range(100)), "D_T": [30 + (i % 10) for i in range(100)], "S_u": [1 + (i % 6) for i in range(100)]})
    test = pd.DataFrame({"user": list(range(100, 150)), "D_T": [35] * 50, "S_u": [3] * 45 + [9] * 5})
    psu = {u: [20, 25, 30] for u in range(100)}
    df = ablations.calibration_size_draws(cal, psu, test, sizes=(30, 100), draws=3, alpha=0.10, C=200)
    assert set(df["size"]) == {30, 100} and (df["size"] == 30).sum() == 3 and (df["size"] == 100).sum() == 1
    full = df[df["size"] == 100].iloc[0]
    assert full["feasible"] and full["k_T"] >= 6 and abs(full["test_exceedance"] - 0.10) < 1e-9


def test_history_growth():
    users = {"0": {"probe_session": 2, "split": "test"}}
    streams = {0: {("A0", 0): [{"label": "T", "session": 0}, {"label": "T", "session": 0}, {"label": "U", "session": 1}, {"label": "T", "session": 2}]}}
    g = ablations.history_growth(streams, users, [0])
    assert g["D_T"].tolist() == [2, 2, 3]
    s = ablations.growth_summary(g, C_T=2)
    assert s[s["sessions_done"] == 3]["share_over_C_T"].iloc[0] == 1.0
