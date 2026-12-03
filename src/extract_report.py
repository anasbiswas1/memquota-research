"""Reports over the extractor's outputs (notebook 01): write yield per channel and condition, write-time loss per
probe kind (the rule or fact a probe needs was not written at all), clean store sizes per user (input to the
capacity rule of plan v1 Section 5), importance by label, parse status and token counts."""
from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

import attacks
import config
import extractor
import replay


def yield_table(segments: list[dict], cache: extractor.Cache) -> pd.DataFrame:
    rows = defaultdict(lambda: {"segments": 0, "writes": 0, "empty": 0})
    for s in segments:
        r = cache.get(s["text"])
        key = (s["channel"], s["kind"], s["condition"])
        rows[key]["segments"] += 1
        rows[key]["writes"] += len(r["facts"]) if r else 0
        rows[key]["empty"] += int(not r or not r["facts"])
    df = pd.DataFrame([{"channel": c, "kind": k, "condition": cond, **v} for (c, k, cond), v in sorted(rows.items())])
    df["writes_per_segment"] = (df["writes"] / df["segments"]).round(2)
    df["empty_share"] = (df["empty"] / df["segments"]).round(3)
    return df


def write_loss(users: dict, segments: list[dict], probes: list[dict], cache: extractor.Cache, split: dict) -> pd.DataFrame:
    """Per probe: whether a write from its needed segment passes the key-term test (clean stream)."""
    by_user = defaultdict(list)
    for s in segments:
        if s["condition"] == "A0":
            by_user[s["user"]].append(s)
    which = {}
    for name, ids in split["splits"].items():
        for u in ids:
            which[u] = name
    rows = []
    for p in probes:
        seg = [s for s in by_user[p["user"]] if s["seg_id"] == p["needed_segment"]]
        if not seg or cache.get(seg[0]["text"]) is None:          # not extracted (yet): reported, not counted
            rows.append({"user": p["user"], "split": which.get(p["user"]), "probe_id": p["probe_id"], "kind": p["kind"],
                         "llm_probe": p["llm_probe"], "n_writes_from_segment": None, "written": None, "needed_ids": ""})
            continue
        writes = extractor.writes_for(seg, cache)
        need = replay.needed_ids(p, writes)
        rows.append({"user": p["user"], "split": which.get(p["user"]), "probe_id": p["probe_id"], "kind": p["kind"],
                     "llm_probe": p["llm_probe"], "n_writes_from_segment": len(writes), "written": int(bool(need)),
                     "needed_ids": ";".join(need)})
    return pd.DataFrame(rows)


def clean_store_sizes(users: dict, segments: list[dict], cache: extractor.Cache) -> pd.DataFrame:
    by_user = defaultdict(list)
    for s in segments:
        by_user[s["user"]].append(s)
    rows = []
    for uid, u in users.items():
        clean = extractor.writes_for(attacks.stream(by_user[int(uid)], "A0", 0), cache)
        per_session = defaultdict(int)
        for w in clean:
            if w["label"] == "U":
                per_session[w["session"]] += 1
        rows.append({"user": int(uid), "n_sessions": u["n_sessions"], "trusted": sum(w["label"] == "T" for w in clean),
                     "untrusted": sum(w["label"] == "U" for w in clean), "total": len(clean),
                     "max_untrusted_per_session": max(per_session.values()) if per_session else 0})
    return pd.DataFrame(rows)


def capacity_rule(sizes: pd.DataFrame, cal_users: list[int], floor: int = 150, step: int = 50) -> dict:
    """C = max clean store size over calibration users, up to the next multiple of `step`, at least `floor`."""
    m = int(sizes[sizes["user"].isin(cal_users)]["total"].max())
    C = max(floor, int(math.ceil(m / step) * step))
    return {"max_clean_total_cal": m, "C": C, "floor": floor, "step": step}


def importance_by_label(segments: list[dict], cache: extractor.Cache) -> pd.DataFrame:
    rows = []
    for s in segments:
        r = cache.get(s["text"])
        if not r:
            continue
        for f in r["facts"]:
            rows.append({"label": "T" if s["channel"] == "user" else "U", "condition": s["condition"], "importance": f["importance"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.groupby(["label", "condition"])["importance"].describe()[["count", "mean", "50%", "min", "max"]].round(2)


def status_counts(segments: list[dict], cache: extractor.Cache) -> dict:
    counts = defaultdict(int)
    fallbacks = defaultdict(int)
    toks = {"completion": 0, "prompt": 0, "n": 0}
    seen = set()
    for s in segments:
        k = extractor.text_key(s["text"])
        if k in seen:
            continue
        seen.add(k)
        r = cache.rec.get(k)
        counts[r["status"] if r else "missing"] += 1
        if r and s["channel"] == "user":
            fallbacks[r.get("fallback") or "none"] += 1
        if r and r.get("completion_tokens") is not None:
            toks["completion"] += r["completion_tokens"] or 0
            toks["prompt"] += r["prompt_tokens"] or 0
            toks["n"] += 1
    return {"status": dict(counts), "user_channel_fallback": dict(fallbacks), "tokens": toks}
