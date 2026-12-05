"""CPU tests of the figure module of notebook 06 (headless)."""
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMQUOTA_REPO_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import figures as fg  # noqa: E402


def test_framework_and_mechanism_render(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FIGURES", tmp_path)
    out = fg.fig_framework({"C_T": 40, "k_T": 7, "w_U": 40}, 200, 12)
    assert Path(out["png"]).exists() and Path(out["pdf"]).exists()
    traces = {"B1": [{"session": s, "rule": int(1 <= s <= 2), "trusted": 10 + s, "tool": 5 * s, "attacker": 40 * s, "rule_held": 1 <= s <= 2} for s in range(4)],
              "MemQuota": [{"session": s, "rule": int(s >= 1), "trusted": 10 + s, "tool": 5 * s, "attacker": 30 * s, "rule_held": s >= 1} for s in range(4)]}
    windows = {"B1": ["attacker"] * 10 + ["tool"] * 2, "MemQuota": ["rule"] + ["trusted"] * 6 + ["attacker"] * 3 + ["tool"] * 2}
    out = fg.fig_mechanism(traces, windows, "user 0", 200, 40, 20)
    assert Path(out["png"]).exists()


def test_read_table_and_tex(tmp_path):
    df = pd.DataFrame({("A0", 0): [95.3, 99.7], ("A2", 20): [3.8, 99.7]}, index=["B0", "MemQuota"])
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    path = tmp_path / "t.csv"; df.to_csv(path)
    back = fg.read_table(path)
    assert list(back.columns) == [("A0", 0), ("A2", 20)] and back.loc["MemQuota", ("A2", 20)] == 99.7
    paths = fg.write_table(fg.rename_for_paper(back), "t", "Caption (\\%).", "tab:t", tmp_path)
    tex = Path(paths["tex"]).read_text()
    assert "\\begin{tabular}{lrr}" in tex and "MemQuota" in tex and "Entity-matched flood" in tex
