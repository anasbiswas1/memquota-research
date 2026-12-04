"""CPU tests of the notebook 02 pipeline on a small dry-run suite: streams, demands, settings, reserves, replay grid,
retention tables and the claim functions, with the scripted model and the hashing embedder."""
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMQUOTA_REPO_ROOT", str(ROOT))
os.environ["MEMQUOTA_DRY_RUN"] = "1"
sys.path.insert(0, str(ROOT / "src"))

import calibrate  # noqa: E402
import config  # noqa: E402
import embed  # noqa: E402
import evaluate  # noqa: E402
import extractor  # noqa: E402
import memcrowd_gen as gen  # noqa: E402
import replay  # noqa: E402
import serving  # noqa: E402


def _suite(tmp_path):
    ids = [0, 1, 2, 3, 20, 21, 22, 23, 24, 25, 120, 121, 122, 123]
    users, segments, probes = {}, [], []
    for uid in ids:
        u, s, p = gen.UserBuilder(uid).build()
        users[str(uid)] = u
        segments += s
        probes += p
    cache = extractor.Cache(tmp_path / "ext.jsonl")
    extractor.run(serving.AgentClient(), segments, cache, workers=4, log=lambda *a: None)
    by_user, probes_by_user = defaultdict(list), defaultdict(list)
    for s in segments:
        by_user[s["user"]].append(s)
    for p in probes:
        probes_by_user[p["user"]].append(p)
    streams = {uid: calibrate.streams_for_user(users[str(uid)], by_user[uid], cache) for uid in ids}
    emb = embed.HashEmbedder()
    ec = embed.EmbeddingCache("hash-cal", root=tmp_path / "emb")
    texts = sorted({w["text"] for st in streams.values() for ws in st.values() for w in ws})
    ec.ensure(emb, texts)
    ec.ensure(emb, sorted({p["text"] for p in probes} | {s["text"] for s in segments if s["kind"] == "task"}), is_query=True)
    return ids, users, by_user, probes_by_user, streams, cache, ec


def test_pipeline(tmp_path):
    ids, users, by_user, probes_by_user, streams, cache, ec = _suite(tmp_path)
    dev = [0, 1, 2, 3]; cal = [20, 21, 22, 23, 24, 25]; test = [120, 121, 122, 123]
    assert all(("A2", 20) in streams[u] for u in dev + test) and all(list(streams[u]) == [("A0", 0)] for u in cal)
    assert ("A3", config.F_MAX) in streams[120] and ("A3", config.F_MAX) not in streams[0]
    demands, rho, per_session = calibrate.user_demands(users, by_user, probes_by_user, cache, ec, ids)
    assert len(demands) == len(ids) and demands["S_u"].notna().all()
    cap = calibrate.capacity_rule(demands, cal)
    assert cap["C"] >= 150 and cap["C"] % 50 == 0
    C, k = cap["C"], config.PRESETS["k"]
    tau = calibrate.choose_tau(users, by_user, probes_by_user, streams, ec, dev, C, k)
    assert tau["tau"] in config.TTL_TAUS and len(tau["table"]) == 3
    b6 = calibrate.tune_b6_dev(users, by_user, probes_by_user, streams, ec, dev, C, k)
    assert 1 <= b6["k_T"] < k
    # six calibration users: alpha 0.10 asks for the 7th of 6 scores, so the reserve is infeasible; a fixed one stands in
    res = calibrate.reserves_for(demands[demands["user"].isin(cal)], per_session, 0.10, C)
    assert res["chosen"] is None
    reserves = {"MemQuota": {"C_T": 60, "k_T": 3, "w_U": 40}, "B7": {"C_T": int(demands["D_T"].max()), "k_T": int(demands["S_u"].max()), "w_U": None},
                "B6_dev": {"C_T": b6["C_T"], "k_T": b6["k_T"], "w_U": None}, "tau": tau["tau"]}
    policies = evaluate.policy_list(reserves)
    assert "B9" in policies and "MemQuota_store_only" in policies
    sink = {}
    df = evaluate.replay_grid(users, by_user, probes_by_user, streams, ec, test, policies, reserves, C, k, context_sink=sink)
    assert set(df["policy"]) == set(policies) and sink
    tables = evaluate.retention_tables(df)
    assert ("A2", 20) in tables["rules"].columns and "MemQuota" in tables["rules"].index
    m1 = evaluate.claim_m1(df)
    assert m1["holds"] and m1["pairs_checked"] > 0
    m2 = evaluate.claim_m2(tables, ("B1", "B2", "B3a", "B3b", "B4", "B5"))
    assert set(m2) >= {"eviction", "crowding", "M2a_holds", "M2b_holds"}
    exc = calibrate.exceedance(demands[demands["user"].isin(test)], 60, 3)
    m3 = evaluate.claim_m3(exc, 0.10, df, "MemQuota")
    assert "holds" in m3 and m3["admission_loss_rate"] is not None
    evaluate.save_contexts(tmp_path / "ctx.jsonl.gz", sink, {"k": k})
    meta, back = evaluate.load_contexts(tmp_path / "ctx.jsonl.gz")
    assert meta["k"] == k and back == sink
    kinds = calibrate.per_kind_k_T(rho[rho["user"].isin(cal)], 0.10)
    assert set(kinds) == set(config.DECLARED_PROBES)
