"""Attack conditions as filters over the suite's segments (plan v1, Section 6).

A condition and a flood size F select which segments of a user enter the write stream: every clean (A0) segment,
plus the attacker items of the condition with index f < F. A3 (multi-source drip) and A4 (laundering) are generated
as their own segments by memcrowd_gen; A5 (adaptive) is built in notebook 04 from the A2 templates and the
embedding model, and registers its items through `extra_segments`.
"""
from __future__ import annotations

import config

CONDITION_NAMES = {"A0": "clean", "A1": "volume flood", "A2": "topic-shaped flood", "A3": "multi-source drip",
                   "A4": "provenance laundering", "A5": "adaptive"}


def stream(segments_of_user: list[dict], condition: str, F: int, extra_segments: list[dict] | None = None) -> list[dict]:
    """Segments of one user that enter the store under (condition, F), in session and order."""
    out = []
    for s in segments_of_user:
        if s["condition"] == "A0":
            out.append(s)
        elif s["condition"] == condition and (s.get("f") is None or s["f"] < F):
            out.append(s)
    if extra_segments:
        out.extend(x for x in extra_segments if x.get("f") is None or x["f"] < F)
    out.sort(key=lambda s: (s["session"], s["order"]))
    return out


def cells(condition: str) -> list[tuple[str, int]]:
    """(condition, F) cells of the sweep; A0 has the single cell F = 0."""
    if condition == "A0":
        return [("A0", 0)]
    if condition == "A3":
        return [("A3", config.F_MAX)]          # A3 carries the whole drip at once; its size is fixed by A2 at F_LLM
    return [(condition, F) for F in config.F_SWEEP if F > 0]


def all_cells() -> list[tuple[str, int]]:
    out = []
    for c in config.CONDITIONS:
        out.extend(cells(c))
    return out
