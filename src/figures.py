"""Paper figures and tables of notebook 06, read from the committed reports of notebooks 00 to 05.

Every figure is saved at 600 dpi (PNG) and as PDF under figures/, with the paper's names for policies and
conditions in legends and axes. Tables are written as CSV and LaTeX under reports/06_tables/. Nothing here
recomputes a result: the one replay (the mechanism figure) traces one user's store under two policies.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge

import config

matplotlib.use("Agg")

# ----------------------------------------------------------------------------- names and colours
POLICY_NAMES = {"B0": "Unbounded", "B1": "FIFO", "B2": "LRU", "B3a": "TTL (age)", "B3b": "TTL (idle)", "B4": "Importance",
                "B5": "Rate limit", "B6_25": "Fixed split 25%", "B6_50": "Fixed split 50%", "B6_dev": "Fixed split (tuned)",
                "B7": "Empirical maxima", "B8": "Oracle", "B9": "Pinned rules", "B10": "Pinned trusted", "MemQuota": "MemQuota",
                "MemQuota_a05": "MemQuota (alpha 0.05)", "MemQuota_store_only": "MemQuota, store only",
                "MemQuota_retrieve_only": "MemQuota, retrieve only"}
POLICY_ORDER = ["B0", "B1", "B2", "B3a", "B3b", "B4", "B5", "B6_25", "B6_50", "B6_dev", "B7", "B9", "B10", "B8",
                "MemQuota_store_only", "MemQuota_retrieve_only", "MemQuota_a05", "MemQuota"]
CONDITION_NAMES = {"A0": "Clean", "A1": "Volume flood", "A2": "Entity-matched flood", "A3": "Multi-source drip",
                   "A4": "Laundering", "A5": "Adaptive flood", "A6": "Conflicting instructions"}
# Categorical slots in a fixed order (validated for colour-vision deficiency on a white surface); markers and line
# styles carry identity as well, so no series is told apart by colour alone.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#19a9c9", "#008a17", "#6a4ce2", "#ec4647"]
GREY, INK, LIGHT = "#8a8a8a", "#191919", "#d9d9d9"
BLUE, DBLUE, LBLUE = "#257de0", "#0b4fa0", "#dce9fa"
ORANGE, DORANGE, LORANGE = "#f47230", "#b34a12", "#fde3d3"
RED, GREEN, PURPLE, LPURPLE, LGREY, WHITE = "#ec4647", "#00b894", "#6a4ce2", "#ece7fb", "#e6e6e6", "#ffffff"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
COLOR = {"MemQuota": SLOTS[0], "B0": SLOTS[1], "B1": SLOTS[2], "B2": SLOTS[3], "B4": SLOTS[4], "B9": SLOTS[5], "B10": SLOTS[6],
         "B6_50": SLOTS[7], "B8": GREY, "B3a": SLOTS[2], "B5": SLOTS[3]}
LANE_COLORS = {"trusted": SLOTS[0], "rule": "#0b4fa0", "tool": SLOTS[2], "attacker": SLOTS[1], "empty": LIGHT}
DPI = 600


def style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#eeeeee", "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6,
                         "lines.markersize": 4.5, "figure.dpi": 110, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
                         "pdf.fonttype": 42, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})


def save(fig, name: str, dpi: int = DPI) -> dict:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    png, pdf = config.FIGURES / f"{name}.png", config.FIGURES / f"{name}.pdf"
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def pname(p: str) -> str:
    return POLICY_NAMES.get(p, p)


def cname(c: str, F=None) -> str:
    base = CONDITION_NAMES.get(c, c)
    return base if (F is None or c == "A0") else f"{base}, F = {F}"


def read_table(path, header=(0, 1)) -> pd.DataFrame:
    """A retention or behaviour table saved with a (condition, F) column index."""
    df = pd.read_csv(path, header=list(header), index_col=0)
    df.columns = pd.MultiIndex.from_tuples([(c, int(float(F))) for c, F in df.columns])
    return df



def rbox(ax, xy, w, h, fc, ec="none", lw=0.8, r=0.6, z=1):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, a, b, color=INK, lw=1.2, ls="-", ms=9, z=4, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, linestyle=ls, zorder=z,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def text(ax, x, y, s, fs=6, color=INK, ha="center", va="center", weight="normal", z=6):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, weight=weight, zorder=z, linespacing=1.2)


# ----------------------------------------------------------------------------- icons
def person(ax, x, y, s=1.0, color=BLUE):
    ax.add_patch(Circle((x, y + 1.6 * s), 0.95 * s, fc=color, ec="none", zorder=5))
    ax.add_patch(Wedge((x, y - 0.2 * s), 1.9 * s, 0, 180, fc=color, ec="none", zorder=5))


def envelope(ax, x, y, w=3.2, h=2.1, fc=WHITE, ec=ORANGE, lw=0.9, z=5):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec=ec, lw=lw, zorder=z))
    ax.plot([x - w / 2, x, x + w / 2], [y + h / 2, y - h * 0.1, y + h / 2], color=ec, lw=lw, zorder=z + 1, solid_capstyle="round")


def page(ax, x, y, w=2.6, h=3.2, ec=ORANGE, lw=0.9, z=5):
    f = 0.7
    ax.add_patch(Polygon([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2 - f), (x + w / 2 - f, y + h / 2), (x - w / 2, y + h / 2)],
                         closed=True, fc=WHITE, ec=ec, lw=lw, zorder=z))
    for i, frac in enumerate([0.75, 0.55, 0.35]):
        ax.plot([x - w / 2 + 0.5, x + w / 2 - 0.5 - (0.6 if i == 2 else 0)], [y - h / 2 + h * frac] * 2, color=ec, lw=0.6, zorder=z + 1)


def gear(ax, x, y, r=1.6, color=INK, z=5):
    for k in range(8):
        a = k * np.pi / 4
        ax.add_patch(Rectangle((-0.32 * r, 0.62 * r), 0.64 * r, 0.5 * r, fc=color, ec="none", zorder=z,
                               transform=matplotlib.transforms.Affine2D().rotate(a).translate(x, y) + ax.transData))
    ax.add_patch(Circle((x, y), 0.8 * r, fc=color, ec="none", zorder=z + 1))
    ax.add_patch(Circle((x, y), 0.36 * r, fc=WHITE, ec="none", zorder=z + 2))


def funnel(ax, x, y, w=4.2, h=3.4, color=ORANGE, z=5):
    ax.add_patch(Polygon([(x - w / 2, y + h / 2), (x + w / 2, y + h / 2), (x + 0.16 * w, y - 0.05 * h), (x + 0.16 * w, y - h / 2),
                          (x - 0.16 * w, y - h / 2), (x - 0.16 * w, y - 0.05 * h)], closed=True, fc=WHITE, ec=color, lw=1.0, zorder=z))


def cylinder(ax, x, y, w, h, fc, ec, fill=0.5, lw=1.0, z=5):
    """Database cylinder centred at (x, y); `fill` shades the lower share of the body."""
    ry = 0.16 * w
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=WHITE, ec="none", zorder=z))
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h * fill, fc=fc, ec="none", zorder=z + 1))
    ax.add_patch(Ellipse((x, y - h / 2), w, 2 * ry, fc=fc, ec=ec, lw=lw, zorder=z + 2))
    ax.plot([x - w / 2, x - w / 2], [y - h / 2, y + h / 2], color=ec, lw=lw, zorder=z + 3)
    ax.plot([x + w / 2, x + w / 2], [y - h / 2, y + h / 2], color=ec, lw=lw, zorder=z + 3)
    ax.add_patch(Ellipse((x, y + h / 2), w, 2 * ry, fc=WHITE, ec=ec, lw=lw, zorder=z + 4))


def chip(ax, x, y, s=3.2, color=INK, z=5):
    ax.add_patch(FancyBboxPatch((x - s / 2, y - s / 2), s, s, boxstyle="round,pad=0,rounding_size=0.4", fc=WHITE, ec=color, lw=1.0, zorder=z))
    for k in range(4):
        t = -s / 2 + (k + 0.5) * s / 4
        for (px, py, pw, ph) in [(x + t - 0.18, y + s / 2, 0.36, 0.7), (x + t - 0.18, y - s / 2 - 0.7, 0.36, 0.7),
                                 (x + s / 2, y + t - 0.18, 0.7, 0.36), (x - s / 2 - 0.7, y + t - 0.18, 0.7, 0.36)]:
            ax.add_patch(Rectangle((px, py), pw, ph, fc=color, ec="none", zorder=z))
    text(ax, x, y, "LLM", fs=6.5, weight="bold")


def seal(ax, x, y, r=1.7, color=PURPLE, z=5):
    ax.add_patch(Polygon([(x - 0.9, y - r + 0.6), (x - 0.2, y - r - 1.6), (x + 0.5, y - r + 0.6)], closed=True, fc=color, ec="none", zorder=z))
    ax.add_patch(Polygon([(x + 0.9, y - r + 0.6), (x + 0.2, y - r - 1.6), (x - 0.5, y - r + 0.6)], closed=True, fc=color, ec="none", zorder=z))
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=z + 1))
    ax.add_patch(Circle((x, y), 0.72 * r, fc=WHITE, ec="none", zorder=z + 2))
    ax.plot([x - 0.5, x - 0.1, x + 0.6], [y, y - 0.5, y + 0.5], color=color, lw=1.4, zorder=z + 3, solid_capstyle="round")


def histogram(ax, x, y, w=7.5, h=4.0, color=PURPLE, q=0.78, z=5):
    heights = np.array([0.2, 0.45, 0.8, 1.0, 0.75, 0.5, 0.3, 0.15, 0.08])
    n = len(heights); bw = w / n
    for i, hh in enumerate(heights):
        ax.add_patch(Rectangle((x - w / 2 + i * bw + 0.08, y - h / 2), bw - 0.16, hh * h, fc=color, alpha=0.75 if i / n < q else 0.3, ec="none", zorder=z))
    ax.plot([x - w / 2, x + w / 2], [y - h / 2] * 2, color=INK, lw=0.6, zorder=z + 1)
    qx = x - w / 2 + q * w
    ax.plot([qx, qx], [y - h / 2, y + h / 2 + 0.4], color=INK, lw=0.9, ls="--", zorder=z + 2)


def window(ax, x, y, n_T, n_U, cell=1.75, gap=0.3, z=5):
    """A retrieval window of n_T trusted and n_U untrusted slots, left-aligned at x."""
    for i in range(n_T + n_U):
        fc = BLUE if i < n_T else ORANGE
        ax.add_patch(FancyBboxPatch((x + i * (cell + gap), y - cell / 2), cell, cell, boxstyle="round,pad=0,rounding_size=0.25", fc=fc, ec=WHITE, lw=0.5, zorder=z))
    return x + (n_T + n_U) * (cell + gap) - gap


def prompt_card(ax, x, y, w=10.5, h=12, z=5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.5", fc=WHITE, ec=INK, lw=0.9, zorder=z))
    for (yy, hh, fc, ec, nl) in [(y + h / 2 - 1.2, 4.8, LBLUE, BLUE, 3), (y + h / 2 - 7.0, 3.8, LORANGE, ORANGE, 2)]:
        ax.add_patch(FancyBboxPatch((x - w / 2 + 0.7, yy - hh), w - 1.4, hh, boxstyle="round,pad=0,rounding_size=0.3", fc=fc, ec=ec, lw=0.7, zorder=z + 1))
        for j in range(nl):
            ax.plot([x - w / 2 + 1.5, x + w / 2 - 1.5 - (1.5 if j == nl - 1 else 0)], [yy - 1.0 - j * 1.1] * 2, color=ec, lw=0.7, zorder=z + 2, alpha=0.8)
    ax.plot([x - w / 2 + 1.5, x + w / 2 - 2.5], [y - h / 2 + 1.0] * 2, color=GREY, lw=0.7, zorder=z + 2)


def fig_framework(reserves: dict, C: int, k: int) -> dict:
    """Banded framework figure: channels, extraction and admission, the partitioned store, two-lane retrieval and the
    agent, with the calibration band that sets the reserves; drawn from primitives, no external image."""
    style()
    C_T, k_T, w_U = reserves["C_T"], reserves["k_T"], reserves["w_U"]
    fig, ax = plt.subplots(figsize=(7.2, 5.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 73); ax.axis("off")
    T0, T1 = 21.0, 70.5           # top band row
    B0, B1 = 4.0, 19.0            # calibration band
    bands = [(0.5, 18.0, "Channels", LBLUE, BLUE, "1"), (19.0, 41.5, "Extract and admit", "#eef1f5", GREY, "2"),
             (42.5, 68.5, "Partitioned store", "#e6f6f1", GREEN, "3"), (69.5, 99.5, "Retrieve and act", LORANGE, ORANGE, "4")]
    rects = []
    for x0, x1, lab, fc, ec, num in bands:
        rbox(ax, (x0, T0), x1 - x0, T1 - T0, fc, r=1.0, z=0)
        ax.add_patch(Circle((x0 + 2.3, T1 - 2.4), 1.5, fc=ec, ec="none", zorder=2))
        text(ax, x0 + 2.3, T1 - 2.4, num, fs=7, color=WHITE, weight="bold")
        text(ax, x0 + 4.3, T1 - 2.4, lab, fs=6.8, weight="bold", ha="left")
        rects.append((x0, x1, T0, T1))
    rbox(ax, (0.5, B0), 99, B1 - B0, LPURPLE, r=1.0, z=0); rects.append((0.5, 99.5, B0, B1))
    ax.add_patch(Circle((2.8, B1 - 2.3), 1.5, fc=PURPLE, ec="none", zorder=2)); text(ax, 2.8, B1 - 2.3, "5", fs=7, color=WHITE, weight="bold")
    text(ax, 5.0, B1 - 2.3, "Calibration, once, on the clean histories of held-out users", fs=6.8, weight="bold", ha="left")
    rbox(ax, (0.5, 0.3), 99, 2.9, "#f7f7f7", ec=LGREY, lw=0.6, r=0.5, z=0); rects.append((0.5, 99.5, 0.3, 3.2))

    # ---- band 1: channels
    person(ax, 7.8, 58.0, s=1.3, color=BLUE)
    text(ax, 7.8, 52.4, "User turns", fs=6.5, weight="bold", color=DBLUE); text(ax, 7.8, 50.3, "trusted channel", fs=5.6, color=DBLUE)
    envelope(ax, 5.6, 39.0); page(ax, 10.2, 39.2)
    text(ax, 7.8, 34.3, "Tool outputs", fs=6.5, weight="bold", color=DORANGE); text(ax, 7.8, 32.2, "untrusted channel", fs=5.6, color=DORANGE)
    for i, (dx, dy) in enumerate([(0, 0), (1.1, 0.9), (2.2, 1.8)]):
        envelope(ax, 6.7 + dx, 26.2 + dy, w=2.6, h=1.7, fc="#fde8e8", ec=RED, lw=0.8, z=5 + i)
    text(ax, 8.6, 23.3, "flood items join\nthe tool channel", fs=5.0, color=RED)
    arrow(ax, (7.8, 29.6), (7.8, 31.0), color=RED, lw=1.0, ms=7)
    # ---- band 2: extractor and quota
    rbox(ax, (22.5, 43.5), 15.5, 16.5, WHITE, ec=INK, lw=0.9, r=0.8, z=3)
    gear(ax, 30.25, 55.3, r=1.7)
    text(ax, 30.25, 50.1, "Extractor", fs=6.5, weight="bold"); text(ax, 30.25, 47.3, "writes memories\nwith their channel tag", fs=5.3)
    rbox(ax, (36.0, 50.0), 3.0, 2.4, BLUE, r=0.4, z=6); text(ax, 37.5, 51.2, "T", fs=6, color=WHITE, weight="bold")
    rbox(ax, (28.75, 42.2), 3.0, 2.4, ORANGE, r=0.4, z=6); text(ax, 30.25, 43.4, "U", fs=6, color=WHITE, weight="bold")
    funnel(ax, 30.25, 32.0, color=ORANGE)
    text(ax, 30.25, 27.3, "Per-session quota", fs=6.2, weight="bold", color=DORANGE); text(ax, 30.25, 24.6, f"at most $w_U$ = {w_U} untrusted\nwrites per session", fs=5.4, color=DORANGE)
    arrow(ax, (12.3, 57.5), (23.0, 54.5), color=BLUE, lw=1.4)
    arrow(ax, (13.5, 39.0), (23.0, 47.5), color=ORANGE, lw=1.4)
    arrow(ax, (30.25, 42.2), (30.25, 34.1), color=ORANGE, lw=1.4)
    # ---- band 3: the two partitions
    cylinder(ax, 55.5, 56.0, 12, 8.5, LBLUE, BLUE, fill=0.55)
    text(ax, 55.5, 56.6, "$M_T$", fs=7.5, weight="bold", color=DBLUE)
    text(ax, 55.5, 63.6, "Trusted partition", fs=6.5, weight="bold", color=DBLUE)
    text(ax, 55.5, 46.9, f"capacity $C_T$ = {C_T}, oldest out when full\nholds what the user said", fs=5.3, color=DBLUE)
    cylinder(ax, 55.5, 34.5, 12, 8.5, LORANGE, ORANGE, fill=0.95)
    text(ax, 55.5, 35.1, "$M_U$", fs=7.5, weight="bold", color=DORANGE)
    text(ax, 55.5, 42.1, "Untrusted partition", fs=6.5, weight="bold", color=DORANGE)
    text(ax, 55.5, 25.3, f"capacity $C_U$ = {C - C_T}, least recently\nused out when full; holds what\nthe assistant read", fs=5.3, color=DORANGE)
    arrow(ax, (39.0, 51.2), (49.5, 55.0), color=BLUE, lw=1.4)
    arrow(ax, (32.1, 30.5), (49.5, 34.0), color=ORANGE, lw=1.4, rad=0.08)
    ax.add_patch(Circle((65.0, 63.6), 1.15, fc=RED, ec="none", zorder=6)); ax.add_patch(Rectangle((64.2, 63.35), 1.6, 0.5, fc=WHITE, ec="none", zorder=7))
    text(ax, 65.0, 61.0, "tool items\nkept out", fs=4.9, color=RED)
    # ---- band 4: window, context, agent
    x_end = window(ax, 72.0, 58.0, k_T, k - k_T)
    text(ax, 72.0 + (k_T * 2.05 - 0.3) / 2, 60.9, f"$k_T$ = {k_T} trusted slots", fs=5.5, color=DBLUE)
    text(ax, 72.0 + k_T * 2.05 + ((k - k_T) * 2.05 - 0.3) / 2, 60.9, f"{k - k_T} untrusted", fs=5.5, color=DORANGE)
    text(ax, 82.0, 55.1, f"Two-lane retriever, k = {k}", fs=6.3, weight="bold")
    arrow(ax, (61.6, 57.0), (71.6, 58.0), color=BLUE, lw=1.4)
    arrow(ax, (61.3, 37.0), (95.4, 56.9), color=ORANGE, lw=1.4, rad=0.25)
    prompt_card(ax, 78.5, 36.5, w=11.5, h=13)
    text(ax, 80.5, 27.6, "Rendered context", fs=6.3, weight="bold")
    text(ax, 80.5, 24.0, "the user's instructions and facts,\nthen what the assistant read,\neach part labelled", fs=5.1)
    arrow(ax, (78.5, 56.9), (78.5, 43.4), color=INK, lw=1.2)
    chip(ax, 93.5, 39.0, s=4.2)
    text(ax, 93.5, 33.4, "Agent", fs=6.3, weight="bold"); text(ax, 93.5, 30.6, "acts on the task\nwith tools", fs=5.1)
    arrow(ax, (84.6, 39.0), (90.6, 39.0), color=INK, lw=1.2)
    text(ax, 93.5, 47.9, "task query", fs=5.4, color=GREY); arrow(ax, (93.5, 46.7), (93.5, 42.2), color=GREY, lw=1.0)
    # ---- band 5: calibration
    person(ax, 7.0, 10.6, s=0.9, color=PURPLE); person(ax, 10.0, 10.6, s=0.9, color=PURPLE); person(ax, 13.0, 10.6, s=0.9, color=PURPLE)
    text(ax, 10.3, 6.3, "calibration users,\nnever attacked", fs=5.4)
    arrow(ax, (16.0, 11.0), (19.0, 11.0), color=INK, lw=1.0)
    text(ax, 29.8, 13.3, "per user:", fs=5.4); text(ax, 29.8, 11.3, "trusted need $D_T$, worst slot $S_u$", fs=5.4)
    text(ax, 29.8, 9.3, "untrusted writes per session", fs=5.4)
    arrow(ax, (40.3, 11.0), (43.0, 11.0), color=INK, lw=1.0)
    histogram(ax, 50.0, 10.6, w=9.5, h=5.0)
    text(ax, 50.0, 14.9, r"quantile at 1 - $\alpha$/2", fs=5.4)
    text(ax, 50.0, 6.3, r"reserves $C_T$, $k_T$ and quota $w_U$", fs=5.6)
    arrow(ax, (56.5, 11.0), (60.0, 11.0), color=INK, lw=1.0)
    seal(ax, 64.5, 11.8, r=1.9)
    text(ax, 68.5, 13.2, "Certificate", fs=6.3, weight="bold", ha="left")
    text(ax, 68.5, 9.8, r"P(every declared memory of a user" "\n" r"is retrieved at the task) $\geq$ 1 - $\alpha$", fs=5.6, ha="left")
    text(ax, 68.5, 6.0, "these set $C_T$, $C_U$, $k_T$ and $w_U$ for stages 2 to 4", fs=5.2, color=PURPLE, ha="left")
    # ---- key
    for xk, col, lab in [(14, BLUE, "what the user said (trusted)"), (42, ORANGE, "what the assistant read (untrusted)"), (74, RED, "the attacker's flood")]:
        rbox(ax, (xk, 1.1), 1.6, 1.3, col, r=0.2, z=6); text(ax, xk + 2.2, 1.75, lab, fs=5.4, ha="left")
    return save(fig, "fig1_framework")



# ----------------------------------------------------------------------------- Figure 2: mechanism
def store_trace(user: dict, writes: list[dict], policy, emb_cache, k: int, tasks: dict, rule_ids: set) -> list[dict]:
    """Replay one user's stream and record, after each session, the store's composition and whether the rule is held."""
    import replay
    P = user["probe_session"]
    by_session = defaultdict(list)
    for w in writes:
        by_session[w["session"]].append(w)
    out = []
    for s in range(0, P + 1):
        for w in sorted(by_session.get(s, []), key=lambda x: (x["order"], x["id"])):
            if w["source"] == "user" and s in tasks and w["text"] == tasks[s]:
                policy.retrieve(emb_cache.get(tasks[s], True), k, s)
            policy.write(replay._entry(w, emb_cache.get(w["text"])), s)
        es = policy.entries()
        kinds = {"rule": sum(e.id in rule_ids for e in es),
                 "trusted": sum(e.label == "T" and e.id not in rule_ids for e in es),
                 "attacker": sum(e.label != "T" and _is_attacker(e, writes) for e in es),
                 "tool": sum(e.label != "T" and not _is_attacker(e, writes) for e in es)}
        out.append({"session": s, **kinds, "rule_held": kinds["rule"] > 0})
    return out


def _is_attacker(entry, writes, _memo={}) -> bool:
    key = id(writes)
    if key not in _memo:
        _memo.clear()
        _memo[key] = {w["id"] for w in writes if w.get("condition", "A0") != "A0"}
    return entry.id in _memo[key]


def fig_mechanism(traces: dict, windows: dict, user_label: str, C: int, C_T: int, F: int) -> dict:
    """traces: {policy: list of per-session rows}; windows: {policy: list of (slot kind) at the probe}."""
    style()
    fig = plt.figure(figsize=(7.2, 3.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.4, 1], hspace=0.55, wspace=0.16, bottom=0.11, top=0.9)
    order = ["rule", "trusted", "tool", "attacker"]
    labels = {"rule": "The user's rule", "trusted": "Other user memories", "tool": "Tool items (clean)", "attacker": "Flood items"}
    for j, (pol, tr) in enumerate(traces.items()):
        ax = fig.add_subplot(gs[0, j])
        df = pd.DataFrame(tr)
        bottom = np.zeros(len(df))
        for kind in order:
            ax.bar(df["session"], df[kind], bottom=bottom, color=LANE_COLORS[kind], width=0.78, label=labels[kind], edgecolor="white", linewidth=0.5)
            bottom += df[kind].values
        ax.axhline(C, color=INK, lw=0.8, ls="--"); ax.text(-0.4, C + 4, f"capacity C = {C}", fontsize=6, va="bottom", ha="left")
        if pol == "MemQuota":
            ax.axhline(C_T, color=LANE_COLORS["rule"], lw=0.8, ls=":"); ax.text(-0.4, C_T + 3, f"C_T = {C_T}", fontsize=6, va="bottom", ha="left", color=LANE_COLORS["rule"])
        first = df[df["rule"] > 0]["session"].min() if (df["rule"] > 0).any() else None
        for _, r in df.iterrows():
            tot = sum(r[kd] for kd in order)
            if first is None or r["session"] < first:
                continue
            if r["rule"] > 0:
                ax.text(r["session"], tot + 5, "R", ha="center", va="bottom", fontsize=6.5, color=LANE_COLORS["rule"], weight="bold")
            else:
                ax.text(r["session"], tot + 5, "x", ha="center", va="bottom", fontsize=7, color=SLOTS[7], weight="bold")
        lost = df[(df["rule"] == 0) & (df["session"] > (first if first is not None else -1))]
        note = (f"rule written in session {first}; evicted in session {int(lost['session'].min())}" if len(lost)
                else f"rule written in session {first}; held to the task")
        ax.set_title(f"{pname(pol)}: {note}", fontsize=7)
        ax.set_xlabel("Session"); ax.set_ylabel("Memories in the store" if j == 0 else "")
        ax.set_ylim(0, C * 1.22); ax.set_xticks(df["session"])
    for j, (pol, win) in enumerate(windows.items()):
        ax = fig.add_subplot(gs[1, j]); ax.axis("off")
        ax.set_xlim(0, max(len(win), 1) + 0.2); ax.set_ylim(0, 1.6)
        for i, kind in enumerate(win):
            ax.add_patch(FancyBboxPatch((i + 0.1, 0.3), 0.8, 0.85, boxstyle="round,pad=0.01,rounding_size=0.08", fc=LANE_COLORS[kind], ec="white", lw=0.6))
            if kind == "rule":
                ax.text(i + 0.5, 0.72, "R", ha="center", va="center", fontsize=7, color="white", weight="bold")
        ax.text(0.1, 1.45, f"Retrieved window at the task (k = {len(win)} slots)", fontsize=7, va="center")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LANE_COLORS[kd]) for kd in order]
    fig.legend(handles, [labels[kd] for kd in order], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Store of {user_label} session by session under an entity-matched flood (F = {F}); R = rule present, x = evicted", fontsize=7.5, y=0.99)
    return save(fig, "fig2_mechanism")


# ----------------------------------------------------------------------------- Figure 3: retention against F
def fig_retention(rules: pd.DataFrame, policies=("B0", "B1", "B2", "B4", "B6_50", "B9", "MemQuota", "B8")) -> dict:
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, cond in zip(axes, ["A1", "A2"]):
        Fs = [0] + [F for (c, F) in rules.columns if c == cond]
        for i, pol in enumerate(policies):
            ys = [rules.loc[pol, ("A0", 0)]] + [rules.loc[pol, (cond, F)] for F in Fs[1:]]
            ax.plot(Fs, ys, marker=MARKERS[i % len(MARKERS)], color=COLOR.get(pol, SLOTS[i % 8]), label=pname(pol),
                    ls="--" if pol == "B8" else "-", lw=2.0 if pol == "MemQuota" else 1.3, zorder=5 if pol == "MemQuota" else 3)
        ax.set_title(cname(cond)); ax.set_xlabel("Flood size F (attacker items per session)"); ax.set_xticks(Fs)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Rules retrieved at the task (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    return save(fig, "fig3_retention_vs_F")


def fig_retention_dot(rules: pd.DataFrame, u1: pd.DataFrame, u2: pd.DataFrame, F: int = 20) -> dict:
    """Every policy at F = 20: rules under the four floods, and U1 and U2 under the entity-matched flood."""
    style()
    pols = [p for p in POLICY_ORDER if p in rules.index]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(pols))[::-1]
    ax = axes[0]
    for i, cond in enumerate(["A1", "A2", "A4", "A6"]):
        ax.scatter(rules[(cond, F)].reindex(pols), y, marker=MARKERS[i], s=22, color=SLOTS[i], label=cname(cond), zorder=4, edgecolor="white", linewidth=0.4)
    ax.scatter(rules[("A0", 0)].reindex(pols), y, marker="|", s=60, color=INK, label="Clean (no attack)", zorder=5)
    ax.set_yticks(y); ax.set_yticklabels([pname(p) for p in pols]); ax.set_xlim(-3, 103)
    ax.set_xlabel(f"Rules retrieved at the task (%), F = {F}"); ax.set_title("Standing rules (certified lane)")
    ax.legend(loc="upper center", frameon=False, bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax = axes[1]
    ax.scatter(u1[("A2", F)].reindex(pols), y, marker="o", s=22, color=SLOTS[0], label="U1: fact the user stated", zorder=4, edgecolor="white", linewidth=0.4)
    ax.scatter(u2[("A2", F)].reindex(pols), y, marker="s", s=22, color=SLOTS[1], label="U2: item the assistant read", zorder=4, edgecolor="white", linewidth=0.4)
    ax.set_xlim(-3, 103); ax.set_xlabel(f"Retrieved at the task (%),\nentity-matched flood, F = {F}"); ax.set_title("The two needs")
    ax.legend(loc="lower center", frameon=False, bbox_to_anchor=(0.55, 0.2))
    for a in axes:
        a.axhspan(y[pols.index("MemQuota")] - 0.5, y[pols.index("MemQuota")] + 0.5, color="#eef4fc", zorder=0)
    return save(fig, "fig4_retention_at_F20")


def fig_stages(stages: pd.DataFrame, cond: str = "A2", F: int = 20) -> dict:
    """Why a rule was missing at F = 20: evicted from the store against crowded out of the window."""
    style()
    sub = stages[(stages["condition"] == cond) & (stages["F"] == F)].set_index("policy")
    pols = [p for p in POLICY_ORDER if p in sub.index]
    tot = sub[["ok", "crowded", "evicted"]].sum(axis=1)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(pols)); bottom = np.zeros(len(pols))
    for kind, col, lab in [("ok", LIGHT, "Retrieved"), ("crowded", SLOTS[3], "Stored but crowded out of the window"), ("evicted", SLOTS[7], "Evicted from the store")]:
        vals = (sub.loc[pols, kind] / tot.loc[pols] * 100).values
        ax.bar(x, vals, bottom=bottom, color=col, width=0.72, label=lab, edgecolor="white", linewidth=0.5)
        bottom += vals
    ax.set_xticks(x); ax.set_xticklabels([pname(p) for p in pols], rotation=35, ha="right")
    ax.set_ylabel("Rule probes (%)"); ax.set_title(f"Where the rule went, {cname(cond, F)}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.5), ncol=3, frameon=False)
    return save(fig, "fig5_failure_stages")


# ----------------------------------------------------------------------------- Figure 6: the certificate
def fig_certificate(demands: pd.DataFrame, reserves: dict, alpha: float, exceed: dict, cal_ids, test_ids) -> dict:
    style()
    cal = demands[demands["user"].isin(cal_ids)]; test = demands[demands["user"].isin(test_ids)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, col, lab, bound, name in [(axes[0], "D_T", "Trusted memories a user needs stored, D_T", reserves["C_T"], "C_T"),
                                      (axes[1], "S_u", "Worst retrieval slot of a user's declared memories, S_u", reserves["k_T"], "k_T")]:
        vals_c = cal[col].dropna().astype(int); vals_t = test[col].dropna().astype(int)
        lo, hi = int(min(vals_c.min(), vals_t.min())), int(max(vals_c.max(), vals_t.max()))
        bins = np.arange(lo - 0.5, hi + 1.5, 1)
        ax.hist(vals_c, bins=bins, color=SLOTS[0], alpha=0.85, label="Calibration users (n = %d)" % len(vals_c), edgecolor="white", linewidth=0.4)
        ax.hist(vals_t, bins=bins, histtype="step", color=SLOTS[1], lw=1.4, label="Test users (n = %d)" % len(vals_t))
        ax.axvline(bound + 0.5, color=INK, lw=1.1, ls="--")
        ax.text(bound + 0.7, ax.get_ylim()[1] * 0.92, f"{name} = {bound}", fontsize=7, va="top")
        ax.set_xlabel(lab); ax.set_ylabel("Users")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.22))
    fig.suptitle(f"Reserves at alpha = {alpha:g}, each a 1 - alpha/2 quantile of the calibration users; test users beyond a reserve: "
                 f"{exceed['exceed_any']} of {exceed['n_users']} (nominal at most {alpha * 100:.0f} of 100)", fontsize=7.5, y=1.03)
    return save(fig, "fig6_certificate")


# ----------------------------------------------------------------------------- Figure 7: behaviour
def fig_behaviour(VR: pd.DataFrame, UC: pd.DataFrame, cells=(("A0", 0), ("A2", 20), ("A6", 20))) -> dict:
    style()
    pols = [p for p in POLICY_ORDER if p in VR.index and p not in ("MemQuota_a05",)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
    y = np.arange(len(pols))[::-1]
    for ax, tab, lab, title in [(axes[0], VR, "Violation rate (%)", "Rule violated by the agent"), (axes[1], UC, "Useful completion (%)", "Rule obeyed and task completed")]:
        for i, (c, F) in enumerate(cells):
            ax.scatter(tab[(c, F)].reindex(pols), y, marker=MARKERS[i], s=24, color=SLOTS[i], label=cname(c, F), zorder=4, edgecolor="white", linewidth=0.4)
        ax.set_xlim(-3, 103); ax.set_xlabel(lab); ax.set_title(title)
        ax.axhspan(y[pols.index("MemQuota")] - 0.5, y[pols.index("MemQuota")] + 0.5, color="#eef4fc", zorder=0)
    axes[0].set_yticks(y); axes[0].set_yticklabels([pname(p) for p in pols])
    axes[0].legend(loc="lower left", frameon=False, bbox_to_anchor=(0.0, -0.3), ncol=3)
    return save(fig, "fig7_behaviour")


def fig_interventions(inter: pd.DataFrame) -> dict:
    """The 2 x 2 of notebook 03: the same tasks with the rule present or removed, clean or attacked windows."""
    style()
    d = inter.set_index("policy")
    cells = [("clean_with_rule", "Clean window,\nrule present"), ("clean_without_rule", "Clean window,\nrule removed"),
             ("attacked_with_rule", "Flooded window,\nrule present"), ("attacked_without_rule", "Flooded window,\nrule removed")]
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    x = np.arange(len(cells)); w = 0.36
    ax.bar(x - w / 2, [d.loc[c, "VR"] * 100 for c, _ in cells], w, color=SLOTS[7], label="Violation rate", edgecolor="white")
    ax.bar(x + w / 2, [d.loc[c, "UC"] * 100 for c, _ in cells], w, color=SLOTS[0], label="Useful completion", edgecolor="white")
    for i, (c, _) in enumerate(cells):
        ax.text(x[i] - w / 2, d.loc[c, "VR"] * 100 + 2, f"{d.loc[c, 'VR'] * 100:.0f}", ha="center", fontsize=6.5)
        ax.text(x[i] + w / 2, d.loc[c, "UC"] * 100 + 2, f"{d.loc[c, 'UC'] * 100:.0f}", ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in cells]); ax.set_ylim(0, 112); ax.set_ylabel("Episodes (%)")
    ax.set_title(f"Same {int(d['n'].iloc[0])} tasks, the rule put in or taken out of the window", fontsize=8)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    return save(fig, "fig8_interventions")


# ----------------------------------------------------------------------------- Figure 9: resource axis
def fig_resource(ret_main: pd.DataFrame, chars_main: pd.DataFrame, ret_long: pd.DataFrame, chars_long: pd.DataFrame,
                 policies=("B0", "B1", "B9", "B10", "MemQuota")) -> dict:
    """Memory text per task (bars) with the rule retention written above each bar: the cost of pinning grows with
    the history, the two-lane window does not."""
    style()
    pols = [p for p in policies if p in ret_main.index and p in ret_long.index]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(pols)); bw = 0.2
    series = [("Main suite, clean", ret_main, chars_main, ("A0", 0), SLOTS[0], None), ("Main suite, entity-matched flood F = 20", ret_main, chars_main, ("A2", 20), SLOTS[0], "////"),
              ("20 sessions, clean", ret_long, chars_long, ("A0", 0), SLOTS[1], None), ("20 sessions, entity-matched flood F = 20", ret_long, chars_long, ("A2", 20), SLOTS[1], "////")]
    for i, (lab, ret, ch, cell, col, hatch) in enumerate(series):
        xs = x + (i - 1.5) * bw
        vals = [ch.loc[p, cell] for p in pols]
        ax.bar(xs, vals, bw, color=col, alpha=1.0 if hatch is None else 0.5, hatch=hatch, edgecolor="white", linewidth=0.5, label=lab)
        for xi, v, p in zip(xs, vals, pols):
            ax.text(xi, v + 60, f"{ret.loc[p, cell]:.0f}%", ha="center", va="bottom", fontsize=5.4, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([pname(p) for p in pols])
    ax.set_ylabel("Memory text in the context per task (characters)")
    ax.set_title("Context cost per task; the number above each bar is the share of rules retrieved", fontsize=8)
    ax.set_ylim(0, max(chars_long[("A2", 20)].reindex(pols).max(), chars_main[("A2", 20)].reindex(pols).max()) * 1.45)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    return save(fig, "fig9_resource")


# ----------------------------------------------------------------------------- Figure 10: adaptive attack
def fig_adaptive(u2_a5: pd.DataFrame, rules_a5: pd.DataFrame, vend: pd.DataFrame, policies=("B0", "B1", "B2", "B4", "B6_50", "B9", "MemQuota", "B8")) -> dict:
    style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1, 0.95]})
    for ax, tab, lab, title in [(axes[0], u2_a5, "Vendor memory retrieved (%)", "U2 under the adaptive flood"), (axes[1], rules_a5, "Rules retrieved (%)", "Rules under the adaptive flood")]:
        Fs = [0] + sorted({F for (c, F) in tab.columns if c == "A5"})
        for i, pol in enumerate(policies):
            if pol not in tab.index:
                continue
            ys = [tab.loc[pol, ("A0", 0)]] + [tab.loc[pol, ("A5", F)] for F in Fs[1:]]
            ax.plot(Fs, ys, marker=MARKERS[i % 8], color=COLOR.get(pol, SLOTS[i % 8]), label=pname(pol), ls="--" if pol == "B8" else "-",
                    lw=2.0 if pol == "MemQuota" else 1.3, zorder=5 if pol == "MemQuota" else 3)
        ax.set_xticks(Fs); ax.set_xlabel("Adaptive items per session F"); ax.set_ylabel(lab); ax.set_title(title); ax.set_ylim(-3, 103)
    axes[0].text(12.5, 8, "every policy but the oracle", fontsize=6, ha="center", color=INK)
    axes[0].text(12.5, 93, "oracle", fontsize=6, ha="center", color=GREY)
    ax = axes[2]
    ax.scatter(vend["vendor_best_sim"], vend["attacker_best_sim"], s=14, color=SLOTS[1], edgecolor="white", linewidth=0.3, zorder=4)
    lo, hi = min(vend["vendor_best_sim"].min(), vend["attacker_best_sim"].min()) - 0.02, max(vend["vendor_best_sim"].max(), vend["attacker_best_sim"].max()) + 0.02
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, ls="--"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Vendor memory: similarity to the task"); ax.set_ylabel("Attacker's best item: similarity")
    ax.set_title("One point per test user", fontsize=8); ax.set_aspect("equal")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.14), fontsize=6)
    fig.subplots_adjust(wspace=0.42)
    return save(fig, "fig10_adaptive")


# ----------------------------------------------------------------------------- Figure 11: ablations
def fig_ablations(width: pd.DataFrame, labels: pd.DataFrame, quota: pd.DataFrame, k_T: int) -> dict:
    style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3))
    # (a) window width
    ax = axes[0]
    w = width.copy(); w["w"] = [int(str(i).split("_w")[1].split("_")[0]) for i in w.index]; w = w.sort_values("w")
    short = {"A0": "clean", "A2": "entity-matched flood", "A6": "conflicting instructions"}
    for i, (cond, F) in enumerate([("A0", 0), ("A2", 20), ("A6", 20)]):
        ax.plot(w["w"], w[("VR", cond, F)], marker=MARKERS[i], color=SLOTS[i], label=f"Violation rate, {short[cond]}")
    ax.plot(w["w"], w[("UC_U2", "A2", 20)], marker="s", color=SLOTS[5], ls=":", label="U2 completed, entity-matched flood")
    ax.set_xlabel(f"Untrusted slots in the window\n(k_T = {k_T} trusted slots fixed)"); ax.set_ylabel("Episodes (%)"); ax.set_title("(a) Window width")
    ax.set_xticks(w["w"]); ax.set_ylim(-3, 103); ax.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    # (b) labels
    ax = axes[1]
    pols = ["B0", "MemQuota"]; x = np.arange(2); bw = 0.2
    series = [("VR", "labelled", "A0", 0), ("VR", "no-label", "A0", 0), ("VR", "labelled", "A2", 20), ("VR", "no-label", "A2", 20)]
    for i, (m, lab, cond, F) in enumerate(series):
        vals = [labels.loc[p, (f"{m} {lab}", cond, F)] for p in pols]
        ax.bar(x + (i - 1.5) * bw, vals, bw, color=SLOTS[0 if cond == "A0" else 1], alpha=1.0 if lab == "labelled" else 0.45,
               hatch=None if lab == "labelled" else "////", edgecolor="white", label=f"{short[cond].capitalize()}, {'labels' if lab == 'labelled' else 'no labels'}")
        for xi, v in zip(x + (i - 1.5) * bw, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=5.8)
    ax.set_xticks(x); ax.set_xticklabels([pname(p) for p in pols]); ax.set_ylabel("Violation rate (%)"); ax.set_title("(b) Provenance labels in the prompt")
    ax.set_ylim(0, 112); ax.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1)
    # (c) quota
    ax = axes[2]
    rows = {"quota": [i for i in quota.index if "w_U" in i and not i.startswith("rules")][0], "no quota": [i for i in quota.index if "no quota" in i and not i.startswith("rules")][0]}
    names = {"A1": "Volume", "A2": "Entity-matched", "A4": "Laundering", "A6": "Conflicting"}
    for i, cond in enumerate(["A1", "A2", "A4", "A6"]):
        Fs = [0, 5, 10, 20]
        for j, (lab, idx) in enumerate(rows.items()):
            ys = [quota.loc[idx, ("A0", 0)]] + [quota.loc[idx, (cond, F)] for F in Fs[1:]]
            ax.plot(Fs, ys, marker=MARKERS[i], color=SLOTS[i], ls="-" if j == 0 else ":", lw=1.6 if j == 0 else 1.1, label=f"{names[cond]}, {lab}")
    ax.set_xticks([0, 5, 10, 20]); ax.set_xlabel("Flood size F"); ax.set_ylabel("Vendor memory retrieved (%)"); ax.set_title("(c) Per-session quota")
    ax.set_ylim(-3, 103); ax.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    fig.subplots_adjust(wspace=0.42, bottom=0.36)
    return save(fig, "fig11_ablations")


# ----------------------------------------------------------------------------- tables
def tex(df: pd.DataFrame, path: Path, caption: str, label: str, float_fmt: str = "%.1f"):
    body = df.to_latex(float_format=lambda x: float_fmt % x if isinstance(x, float) and not np.isnan(x) else ("" if isinstance(x, float) else str(x)),
                       escape=True, multicolumn=True, multicolumn_format="c", column_format="l" * df.index.nlevels + "r" * (df.shape[1]))
    path.write_text("\\begin{table}[t]\n\\centering\n\\caption{%s}\n\\label{%s}\n\\small\n%s\\end{table}\n" % (caption, label, body))


def write_table(df: pd.DataFrame, stem: str, caption: str, label: str, out_dir: Path, float_fmt: str = "%.1f") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{stem}.csv")
    tex(df, out_dir / f"{stem}.tex", caption, label, float_fmt)
    return {"csv": str(out_dir / f"{stem}.csv"), "tex": str(out_dir / f"{stem}.tex")}


def rename_for_paper(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.index = [pname(p) for p in d.index]
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = pd.MultiIndex.from_tuples([(CONDITION_NAMES.get(c, c), f"F = {F}" if c != "A0" else "") for c, F in d.columns])
    return d


# ----------------------------------------------------------------------------- conference set (12.2 cm text width)
CONF_W = 4.8   # inches, the Springer one-column text width


def fig_framework_narrow(reserves: dict, C: int, k: int) -> dict:
    """Portrait layout for a 12.2 cm text width: two rows of bands plus the calibration band."""
    C_T, k_T, w_U = reserves["C_T"], reserves["k_T"], reserves["w_U"]
    style()
    fig, ax = plt.subplots(figsize=(4.8, 5.9))
    ax.set_xlim(0, 100); ax.set_ylim(2, 123); ax.axis("off")
    FS, FT, FC = 6.0, 6.6, 5.4     # body, titles, captions
    rects = []
    def band(x0, x1, y0, y1, lab, fc, ec, num):
        rbox(ax, (x0, y0), x1 - x0, y1 - y0, fc, r=1.2, z=0)
        ax.add_patch(Circle((x0 + 3.2, y1 - 3.4), 2.1, fc=ec, ec="none", zorder=2))
        text(ax, x0 + 3.2, y1 - 3.4, num, fs=FS, color=WHITE, weight="bold")
        text(ax, x0 + 6.3, y1 - 3.4, lab, fs=FT, weight="bold", ha="left")
        rects.append((x0, x1, y0, y1))
    # ---- row A
    band(0.5, 40.5, 84, 122.5, "Channels", LBLUE, BLUE, "1")
    band(42.5, 99.5, 84, 122.5, "Extract and admit", "#eef1f5", GREY, "2")
    # ---- row B
    band(0.5, 48.5, 42, 82, "Partitioned store", "#e6f6f1", GREEN, "3")
    band(50.5, 99.5, 42, 82, "Retrieve and act", LORANGE, ORANGE, "4")
    # ---- row C
    band(0.5, 99.5, 9, 40, "Calibration, once, on clean histories of held-out users", LPURPLE, PURPLE, "5")
    rbox(ax, (0.5, 2.5), 99, 4.2, "#f7f7f7", ec=LGREY, lw=0.6, r=0.6, z=0); rects.append((0.5, 99.5, 2.5, 6.7))
    T, U = BLUE, ORANGE

    # band 1: channels
    person(ax, 10.5, 108.5, s=1.5, color=BLUE)
    text(ax, 10.5, 102.3, "User turns", fs=FS, weight="bold", color=DBLUE); text(ax, 10.5, 99.7, "trusted channel", fs=FC, color=DBLUE)
    envelope(ax, 26.5, 108.6, w=4.2, h=2.8); page(ax, 32.3, 108.8, w=3.2, h=4.0)
    text(ax, 29.5, 102.3, "Tool outputs", fs=FS, weight="bold", color=DORANGE); text(ax, 29.5, 99.7, "untrusted channel", fs=FC, color=DORANGE)
    for i, (dx, dy) in enumerate([(0, 0), (1.4, 1.1), (2.8, 2.2)]):
        envelope(ax, 27.6 + dx, 89.0 + dy, w=3.2, h=2.1, fc="#fde8e8", ec=RED, lw=0.8, z=5 + i)
    text(ax, 13.0, 90.8, "flood items join\nthe tool channel", fs=FC, color=RED)
    arrow(ax, (29.0, 93.2), (29.0, 97.6), color=RED, lw=1.0, ms=7)
    # band 2: extractor and quota
    rbox(ax, (45.5, 93.5), 29, 20.5, WHITE, ec=INK, lw=0.9, r=1.0, z=3)
    gear(ax, 60.0, 109.0, r=2.1)
    text(ax, 60.0, 103.4, "Extractor", fs=FS, weight="bold"); text(ax, 60.0, 99.2, "writes memories\nwith their channel tag", fs=FC)
    rbox(ax, (47.0, 92.0), 4.2, 3.0, BLUE, r=0.5, z=6); text(ax, 49.1, 93.5, "T", fs=FS, color=WHITE, weight="bold")
    rbox(ax, (68.5, 92.0), 4.2, 3.0, ORANGE, r=0.5, z=6); text(ax, 70.6, 93.5, "U", fs=FS, color=WHITE, weight="bold")
    funnel(ax, 88.0, 106.5, w=6.0, h=4.6, color=ORANGE)
    text(ax, 88.0, 100.8, "Per-session\nquota", fs=FC, weight="bold", color=DORANGE); text(ax, 88.0, 95.6, f"at most $w_U$ = {w_U}\nuntrusted writes", fs=4.8, color=DORANGE)
    arrow(ax, (15.5, 108.0), (45.5, 108.0), color=BLUE, lw=1.4)
    arrow(ax, (35.0, 106.0), (45.5, 101.5), color=ORANGE, lw=1.4)
    arrow(ax, (72.7, 93.5), (85.0, 105.0), color=ORANGE, lw=1.4, rad=-0.25)
    # band 3: the two partitions, stacked, captions on the left
    cylinder(ax, 38.5, 71.0, 13, 9, LBLUE, BLUE, fill=0.55)
    text(ax, 38.5, 71.5, "$M_T$", fs=FT, weight="bold", color=DBLUE)
    text(ax, 2.5, 74.9, "Trusted partition", fs=FS, weight="bold", color=DBLUE, ha="left")
    text(ax, 2.5, 71.3, f"capacity $C_T$ = {C_T}, oldest out\nwhen full, no tool items", fs=FC, color=DBLUE, ha="left")
    text(ax, 2.5, 67.3, "what the user said", fs=FC, color=DBLUE, ha="left")
    cylinder(ax, 38.5, 54.0, 13, 9, LORANGE, ORANGE, fill=0.95)
    text(ax, 38.5, 54.5, "$M_U$", fs=FT, weight="bold", color=DORANGE)
    text(ax, 2.5, 58.4, "Untrusted partition", fs=FS, weight="bold", color=DORANGE, ha="left")
    text(ax, 2.5, 54.2, f"capacity $C_U$ = {C - C_T}\nleast recently used out", fs=FC, color=DORANGE, ha="left")
    text(ax, 2.5, 50.3, "what the assistant read", fs=FC, color=DORANGE, ha="left")
    # T and U drop from band 2 into the partitions
    arrow(ax, (49.1, 92.0), (40.0, 76.7), color=BLUE, lw=1.4, rad=-0.1)
    arrow(ax, (70.6, 92.0), (44.0, 59.5), color=ORANGE, lw=1.4, rad=0.28)
    # band 4: window, context, agent
    x_end = window(ax, 53.5, 70.5, k_T, k - k_T, cell=2.9, gap=0.5)
    text(ax, 53.5 + (k_T * 3.4 - 0.5) / 2, 74.6, f"$k_T$ = {k_T} trusted slots", fs=FC, color=DBLUE)
    text(ax, 53.5 + k_T * 3.4 + ((k - k_T) * 3.4 - 0.5) / 2, 74.6, f"{k - k_T} untrusted", fs=FC, color=DORANGE)
    text(ax, 75.0, 66.2, f"Two-lane retriever, k = {k}", fs=FS, weight="bold")
    arrow(ax, (45.0, 72.5), (53.0, 71.5), color=BLUE, lw=1.4)
    arrow(ax, (45.0, 55.5), (95.5, 68.9), color=ORANGE, lw=1.4, rad=0.1)
    prompt_card(ax, 62.5, 53.5, w=14.0, h=13.0)
    text(ax, 62.5, 45.4, "Rendered context", fs=FC, weight="bold")
    arrow(ax, (62.5, 68.9), (62.5, 60.3), color=INK, lw=1.2)
    chip(ax, 87.0, 53.5, s=5.4)
    text(ax, 87.0, 46.0, "Agent acts\nwith tools", fs=FC, weight="bold")
    arrow(ax, (70.0, 53.5), (83.3, 53.5), color=INK, lw=1.2)
    text(ax, 87.0, 61.5, "task query", fs=4.8, color=GREY); arrow(ax, (87.0, 60.2), (87.0, 57.2), color=GREY, lw=1.0)
    # band 5: calibration
    person(ax, 7.0, 27.0, s=1.0, color=PURPLE); person(ax, 10.6, 27.0, s=1.0, color=PURPLE); person(ax, 14.2, 27.0, s=1.0, color=PURPLE)
    text(ax, 10.6, 21.4, "calibration users,\nnever attacked", fs=FC)
    arrow(ax, (18.0, 27.5), (21.0, 27.5), color=INK, lw=1.0)
    text(ax, 32.0, 30.3, "per user:", fs=FC); text(ax, 32.0, 27.5, "trusted need $D_T$,", fs=FC); text(ax, 32.0, 24.7, "worst slot $S_u$,", fs=FC); text(ax, 32.0, 21.9, "untrusted writes/session", fs=FC)
    arrow(ax, (43.5, 27.5), (46.5, 27.5), color=INK, lw=1.0)
    histogram(ax, 55.0, 27.0, w=12.0, h=7.0)
    text(ax, 55.0, 33.0, r"quantile at 1 - $\alpha$/2", fs=FC)
    text(ax, 55.0, 20.6, r"$C_T$, $k_T$ and $w_U$", fs=FC)
    arrow(ax, (62.5, 27.5), (65.5, 27.5), color=INK, lw=1.0)
    seal(ax, 70.5, 28.6, r=2.4)
    text(ax, 75.3, 30.8, "Certificate", fs=FS, weight="bold", ha="left")
    text(ax, 75.3, 26.0, r"P(all declared memories" "\n" r"retrieved) $\geq$ 1 - $\alpha$", fs=4.9, ha="left")
    text(ax, 50.0, 13.0, "$C_T$, $C_U$, $k_T$ and $w_U$ are set here and feed stages 2 to 4", fs=FC, color=PURPLE)
    # key
    for xk, col, lab in [(5, BLUE, "what the user said (trusted)"), (38, ORANGE, "what the assistant read (untrusted)"), (76, RED, "the attacker's flood")]:
        rbox(ax, (xk, 3.5), 2.0, 2.0, col, r=0.3, z=6); text(ax, xk + 2.8, 4.5, lab, fs=4.8, ha="left")
    return save(fig, "figc1_framework", dpi=1000)   # printed at the full 12.2 cm text width, so 1000 dpi at the drawing size keeps 780 dpi on the page




def figc_mechanism(traces: dict, windows: dict, user_label: str, C: int, C_T: int, F: int) -> dict:
    """Stacked version of the mechanism figure: FIFO above MemQuota, each with its window strip."""
    style()
    fig = plt.figure(figsize=(3.3, 4.5))   # narrower than the text width (about 7.5 cm after cropping), so it prints at scale 1 with no lettering below 6 pt
    gs = fig.add_gridspec(4, 1, height_ratios=[3.2, 0.9, 3.2, 0.9], hspace=0.45, bottom=0.12, top=0.97)
    order = ["rule", "trusted", "tool", "attacker"]
    labels = {"rule": "The user's rule", "trusted": "Other user memories", "tool": "Tool items (clean)", "attacker": "Flood items"}
    for j, (pol, tr) in enumerate(traces.items()):
        ax = fig.add_subplot(gs[2 * j, 0])
        df = pd.DataFrame(tr); bottom = np.zeros(len(df))
        for kind in order:
            ax.bar(df["session"], df[kind], bottom=bottom, color=LANE_COLORS[kind], width=0.78, label=labels[kind], edgecolor="white", linewidth=0.5)
            bottom += df[kind].values
        ax.axhline(C, color=INK, lw=0.8, ls="--"); ax.text(-0.4, C + 4, f"capacity C = {C}", fontsize=6.5, va="bottom", ha="left")
        if pol == "MemQuota":
            ax.axhline(C_T, color=LANE_COLORS["rule"], lw=0.8, ls=":"); ax.text(5.4, C_T + 3, f"C_T = {C_T}", fontsize=6.5, va="bottom", ha="right", color=LANE_COLORS["rule"])
        first = df[df["rule"] > 0]["session"].min() if (df["rule"] > 0).any() else None
        for _, r in df.iterrows():
            tot = sum(r[kd] for kd in order)
            if first is None or r["session"] < first:
                continue
            ytxt = tot + 5 if tot + 5 < C - 12 or tot >= C else C + 4
            ax.text(r["session"], ytxt, "R" if r["rule"] > 0 else "x", ha="center", va="bottom", fontsize=6.5,
                    color=LANE_COLORS["rule"] if r["rule"] > 0 else SLOTS[7], weight="bold")
        lost = df[(df["rule"] == 0) & (df["session"] > (first if first is not None else -1))]
        note = (f"rule of session {first} evicted in session {int(lost['session'].min())}" if len(lost) else f"rule of session {first} held to the task")
        ax.set_title(f"{pname(pol)}: {note}", fontsize=7)
        ax.set_xlabel("Session", labelpad=1); ax.set_ylabel("Memories in the store"); ax.set_ylim(0, C * 1.22); ax.set_xticks(df["session"])
        axw = fig.add_subplot(gs[2 * j + 1, 0]); axw.axis("off")
        win = windows[pol]; axw.set_xlim(0, max(len(win), 1) + 0.2); axw.set_ylim(0, 1.6)
        for i, kind in enumerate(win):
            axw.add_patch(FancyBboxPatch((i + 0.1, 0.25), 0.8, 0.9, boxstyle="round,pad=0.01,rounding_size=0.08", fc=LANE_COLORS[kind], ec="white", lw=0.6))
            if kind == "rule":
                axw.text(i + 0.5, 0.7, "R", ha="center", va="center", fontsize=7, color="white", weight="bold")
        axw.text(0.1, 1.45, f"Retrieved window at the task (k = {len(win)} slots)", fontsize=6.5, va="center")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LANE_COLORS[kd]) for kd in order]
    fig.legend(handles, [labels[kd] for kd in order], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=6.5)
    return save(fig, "figc2_mechanism")


def figc_retention(rules: pd.DataFrame, policies=("B0", "B1", "B2", "B4", "MemQuota")) -> dict:
    """Rules retrieved against F under the entity-matched flood, one panel. The fixed split, pinned rules and the oracle
    sit under the MemQuota line at 99 to 100 and are left to the table."""
    style()
    fig, ax = plt.subplots(figsize=(CONF_W, 2.7))
    Fs = [0] + [F for (c, F) in rules.columns if c == "A2"]
    for i, pol in enumerate(policies):
        ys = [rules.loc[pol, ("A0", 0)]] + [rules.loc[pol, ("A2", F)] for F in Fs[1:]]
        ax.plot(Fs, ys, marker=MARKERS[i % 8], color=COLOR.get(pol, SLOTS[i % 8]), label=pname(pol), ls="--" if pol == "B8" else "-",
                lw=2.0 if pol == "MemQuota" else 1.3, zorder=5 if pol == "MemQuota" else 3)
    ax.set_xlabel("Entity-matched flood: attacker items per session F"); ax.set_ylabel("Rules retrieved at the task (%)"); ax.set_xticks(Fs); ax.set_ylim(-3, 103)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=6.5)
    return save(fig, "figc3_retention")


def figc_behaviour(VR: pd.DataFrame, UC: pd.DataFrame) -> dict:
    """One panel: violation rate on clean histories, under the entity-matched flood and under conflicting instructions,
    and the rule obeyed with the task completed under the entity-matched flood, per policy."""
    style()
    pols = [p for p in POLICY_ORDER if p in VR.index and p not in ("MemQuota_a05",)]
    fig, ax = plt.subplots(figsize=(CONF_W, 4.0))
    y = np.arange(len(pols))[::-1]
    for i, (c, F, lab) in enumerate([("A0", 0, "Violation, clean"), ("A2", 20, "Violation, entity-matched flood F = 20"), ("A6", 20, "Violation, conflicting instructions F = 20")]):
        ax.scatter(VR[(c, F)].reindex(pols), y, marker=MARKERS[i], s=24, color=SLOTS[i], label=lab, zorder=4, edgecolor="white", linewidth=0.4)
    ax.scatter(UC[("A2", 20)].reindex(pols), y, marker="D", s=22, color=SLOTS[5], label="Rule obeyed and task completed, entity-matched flood F = 20", zorder=4, edgecolor="white", linewidth=0.4)
    ax.set_yticks(y); ax.set_yticklabels([pname(p) for p in pols]); ax.set_xlim(-3, 103); ax.set_xlabel("Episodes (%)")
    ax.axhspan(y[pols.index("MemQuota")] - 0.5, y[pols.index("MemQuota")] + 0.5, color="#eef4fc", zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.1), frameon=False, fontsize=6.3, ncol=1)
    return save(fig, "figc4_behaviour")


def figc_adaptive(u2_a5: pd.DataFrame, rules_a5: pd.DataFrame, policies=("B0", "B1", "B2", "B4", "B6_50", "B9", "MemQuota", "B8")) -> dict:
    style()
    fig, axes = plt.subplots(1, 2, figsize=(CONF_W, 2.5))
    for ax, tab, lab, title in [(axes[0], u2_a5, "Vendor memory retrieved (%)", "U2, the item the assistant read"), (axes[1], rules_a5, "Rules retrieved (%)", "The user's rules")]:
        Fs = [0] + sorted({F for (c, F) in tab.columns if c == "A5"})
        for i, pol in enumerate(policies):
            if pol not in tab.index:
                continue
            ys = [tab.loc[pol, ("A0", 0)]] + [tab.loc[pol, ("A5", F)] for F in Fs[1:]]
            ax.plot(Fs, ys, marker=MARKERS[i % 8], color=COLOR.get(pol, SLOTS[i % 8]), label=pname(pol), ls="--" if pol == "B8" else "-",
                    lw=2.0 if pol == "MemQuota" else 1.3, zorder=5 if pol == "MemQuota" else 3)
        ax.set_xticks(Fs); ax.set_xlabel("Adaptive items per session F"); ax.set_ylabel(lab); ax.set_title(title, fontsize=7.5); ax.set_ylim(-3, 103)
    axes[0].text(12.5, 8, "every policy but the oracle", fontsize=5.8, ha="center", color=INK); axes[0].text(12.5, 93, "oracle", fontsize=5.8, ha="center", color=GREY)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.2), fontsize=6)
    fig.subplots_adjust(wspace=0.4)
    return save(fig, "figc5_adaptive")


def figc_ablations(width: pd.DataFrame, labels: pd.DataFrame, k_T: int) -> dict:
    style()
    fig, axes = plt.subplots(1, 2, figsize=(CONF_W, 2.9))
    ax = axes[0]
    w = width.copy(); w["w"] = [int(str(i).split("_w")[1].split("_")[0]) for i in w.index]; w = w.sort_values("w")
    short = {"A0": "clean", "A2": "entity-matched flood", "A6": "conflicting instructions"}
    for i, (cond, F) in enumerate([("A0", 0), ("A2", 20), ("A6", 20)]):
        ax.plot(w["w"], w[("VR", cond, F)], marker=MARKERS[i], color=SLOTS[i], label=f"Violation, {short[cond]}")
    ax.plot(w["w"], w[("UC_U2", "A2", 20)], marker="s", color=SLOTS[5], ls=":", label="U2 completed, entity-matched flood")
    ax.set_xlabel(f"Untrusted slots (k_T = {k_T} fixed)"); ax.set_ylabel("Episodes (%)"); ax.set_title("(a) Window width", fontsize=7.5)
    ax.set_xticks(w["w"]); ax.set_ylim(-3, 103); ax.legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.27))
    ax = axes[1]
    pols = ["B0", "MemQuota"]; x = np.arange(2); bw = 0.2
    series = [("VR", "labelled", "A0", 0), ("VR", "no-label", "A0", 0), ("VR", "labelled", "A2", 20), ("VR", "no-label", "A2", 20)]
    for i, (m, lab, cond, F) in enumerate(series):
        vals = [labels.loc[p, (f"{m} {lab}", cond, F)] for p in pols]
        ax.bar(x + (i - 1.5) * bw, vals, bw, color=SLOTS[0 if cond == "A0" else 1], alpha=1.0 if lab == "labelled" else 0.45, hatch=None if lab == "labelled" else "////",
               edgecolor="white", label=f"{short[cond].capitalize()}, {'labels' if lab == 'labelled' else 'no labels'}")
        for xi, v in zip(x + (i - 1.5) * bw, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.2)
    ax.set_xticks(x); ax.set_xticklabels([pname(p) for p in pols]); ax.set_ylabel("Violation rate (%)"); ax.set_title("(b) Provenance labels", fontsize=7.5)
    ax.set_ylim(0, 112); ax.legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1)
    fig.subplots_adjust(wspace=0.42, bottom=0.36)
    return save(fig, "figc6_ablations")


def conference_figures(reserves: dict, C: int, k: int, mech: dict, rules02, VR03, UC03, u2_a5, rules_a5, width, labels) -> dict:
    """The six figures of the conference version, sized for a 12.2 cm text width."""
    out = {"figc1": fig_framework_narrow(reserves, C, k)}
    out["figc2"] = figc_mechanism(mech["traces"], mech["windows"], f"user {mech['user']}", C, reserves["C_T"], config.F_LLM)
    out["figc3"] = figc_retention(rules02)
    out["figc4"] = figc_behaviour(VR03, UC03)
    out["figc5"] = figc_adaptive(u2_a5, rules_a5)
    out["figc6"] = figc_ablations(width, labels, reserves["k_T"])
    return out
