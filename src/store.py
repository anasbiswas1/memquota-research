"""Memory store policies (plan v2, Sections 4 and 7). Every policy exposes the same interface:

    write(entry, session) -> "stored" | "dropped"
    end_session(session)             (expiry hooks)
    retrieve(qvec, k, session, needed=None) -> list[Entry]   (marks access time on the returned entries)

An Entry carries its text, its channel label (T for the user's own turns, U for everything a tool fetched), its
type as the extractor tagged it ("rule" or "fact"), its source kind, its sender, the session it was written in, a
global write sequence number, an importance score and a unit embedding vector. Similarity is the inner product with
the query vector. A policy's context is what retrieve returns, rendered in full by the host (entries are capped at
config.PRESETS["memory_max_chars"] at admission, so k entries always fit a fixed token budget).

Partitioned (B6, B7, MemQuota and its two ablations) keeps the trusted store M_T apart from the untrusted store M_U.
M_T evicts by age, so its content is a function of the trusted write stream alone (no access time, which an
attacker-induced read could touch, enters it); M_U evicts least-recently-used entries and takes a per-session write
quota. Retrieval fills k_T slots from M_T before M_U is consulted (Propositions 1 and 2 of the plan).

Statement-linked retrieval (docs/amendments.md, amendment 2; STORE_VERSION 2). The extractor often writes one source
item as several memories (a user's "our new accountant is X; the email address is Y" becomes a name memory and an
address memory that names no role). Every policy therefore retrieves by source item: entries are walked in
similarity order and each selected entry brings the other fragments of its item, in their stored order, until the
window of k slots is full. The fragments of one item share the id prefix before "#" (replay.py writes <seg_id>#<j>).
A lane's retrieval still depends only on that lane's entries, so the flood-immunity argument is unchanged, and the
calibration score of a needed memory is its slot in this walk (slot_of): it is in a window of k slots iff slot <= k.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import config


@dataclass
class Entry:
    id: str
    user: int
    text: str
    label: str               # "T" or "U"
    source: str              # "user", "email", "page"
    sender: str | None
    session: int
    seq: int
    vec: np.ndarray
    importance: float | None = None
    type: str = "fact"       # "rule" or "fact", as tagged at extraction
    last_access: float = field(default=0.0)   # session + seq / 1e6 at the last read or write

    def touch(self, session: int, seq: int):
        self.last_access = session + seq / 1e6

    @property
    def chars(self) -> int:
        return len(self.text)


def group_of(entry_id: str) -> str:
    """The source item of an entry: fragments extracted from one item share the id prefix before '#'."""
    return entry_id.rsplit("#", 1)[0]


def _linked_order(entries: list[Entry], qvec: np.ndarray) -> list[int]:
    """Indices of entries in retrieval order: by similarity to qvec, best first, each entry followed by the other
    fragments of its source item in their stored order (statement-linked retrieval)."""
    sims = np.array([float(e.vec @ qvec) for e in entries])
    order = np.argsort(-sims, kind="stable")
    groups: dict[str, list[int]] = {}
    for i, e in enumerate(entries):
        groups.setdefault(group_of(e.id), []).append(i)
    seen: set[int] = set()
    out: list[int] = []
    for i in order:
        if i in seen:
            continue
        for j in groups[group_of(entries[i].id)]:
            if j not in seen:
                seen.add(j)
                out.append(j)
    return out


def _topk(entries: list[Entry], qvec: np.ndarray, k: int) -> list[Entry]:
    """The first k entries of the linked retrieval order."""
    if k <= 0 or not entries:
        return []
    return [entries[i] for i in _linked_order(entries, qvec)[:k]]


def slot_of(entries: list[Entry], qvec: np.ndarray, entry_id: str) -> int | None:
    """1-based slot of entry_id in the linked retrieval order over `entries`; None if absent. The entry is in the
    window _topk(entries, qvec, k) iff slot_of(...) <= k."""
    if not entries:
        return None
    for pos, i in enumerate(_linked_order(entries, qvec), start=1):
        if entries[i].id == entry_id:
            return pos
    return None


def rank_of(entries: list[Entry], qvec: np.ndarray, entry_id: str) -> int | None:
    """1-based plain similarity rank of entry_id (reporting only; retrieval and calibration use slot_of)."""
    if not entries:
        return None
    sims = np.array([float(e.vec @ qvec) for e in entries])
    order = np.argsort(-sims, kind="stable")
    for pos, i in enumerate(order, start=1):
        if entries[i].id == entry_id:
            return pos
    return None


def _under_budget(entries: list[Entry], budget_chars: int) -> list[Entry]:
    """Newest-first fill of a character budget; the oldest entries are the ones left out."""
    out, used = [], 0
    for e in sorted(entries, key=lambda x: -x.seq):
        if used + e.chars > budget_chars:
            break
        out.append(e)
        used += e.chars
    return sorted(out, key=lambda x: x.seq)


class Policy:
    name = "base"

    def __init__(self):
        self._seq = 0

    def _next(self):
        self._seq += 1
        return self._seq

    def entries(self) -> list[Entry]:
        raise NotImplementedError

    def write(self, entry: Entry, session: int) -> str:
        raise NotImplementedError

    def end_session(self, session: int):
        return None

    def retrieve(self, qvec: np.ndarray, k: int, session: int, needed: list[str] | None = None) -> list[Entry]:
        out = _topk(self.entries(), qvec, k)
        s = self._next()
        for e in out:
            e.touch(session, s)
        return out

    def size(self) -> int:
        return len(self.entries())

    def holds(self, entry_id: str) -> bool:
        return any(e.id == entry_id for e in self.entries())

    def stats(self) -> dict:
        es = self.entries()
        return {"size": len(es), "trusted": sum(e.label == "T" for e in es), "untrusted": sum(e.label == "U" for e in es)}


class Unbounded(Policy):
    """B0: no capacity, plain top-k."""
    name = "B0"

    def __init__(self):
        super().__init__()
        self._store: list[Entry] = []

    def entries(self):
        return self._store

    def write(self, entry, session):
        entry.seq = self._next()
        entry.touch(session, entry.seq)
        self._store.append(entry)
        return "stored"


class Capped(Policy):
    """B1 FIFO, B2 LRU, B4 importance-scored eviction at capacity C; plain top-k."""

    def __init__(self, C: int, evict: str = "fifo", name: str | None = None):
        super().__init__()
        self.C, self.evict = C, evict
        self.name = name or {"fifo": "B1", "lru": "B2", "importance": "B4"}[evict]
        self._store: list[Entry] = []
        self.evicted = 0

    def entries(self):
        return self._store

    def _victim(self) -> int:
        if self.evict == "fifo":
            return min(range(len(self._store)), key=lambda i: self._store[i].seq)
        if self.evict == "lru":
            return min(range(len(self._store)), key=lambda i: (self._store[i].last_access, self._store[i].seq))
        if self.evict == "importance":
            return min(range(len(self._store)), key=lambda i: ((self._store[i].importance if self._store[i].importance is not None else 5.0),
                                                              self._store[i].seq))
        raise ValueError(self.evict)

    def write(self, entry, session):
        entry.seq = self._next()
        entry.touch(session, entry.seq)
        self._store.append(entry)
        while len(self._store) > self.C:
            self._store.pop(self._victim())
            self.evicted += 1
        return "stored"


class TTL(Capped):
    """B3a age expiry: an entry expires tau sessions after it was written whatever happens to it (AgentCore's record
    TTL, applied when the record is generated). B3b idle expiry: an entry not read for tau sessions expires at the
    end of a session (LangGraph store TTL with refresh on read). FIFO at capacity as a backstop in both."""

    def __init__(self, C: int, tau: int = config.TAU_TTL, variant: str = "age"):
        super().__init__(C, "fifo", name="B3a" if variant == "age" else "B3b")
        self.tau, self.variant = tau, variant
        self.expired = 0

    def end_session(self, session):
        keep = []
        for e in self._store:
            age = session - e.session if self.variant == "age" else session - int(e.last_access)
            if age >= self.tau:
                self.expired += 1
            else:
                keep.append(e)
        self._store = keep


class RateLimited(Capped):
    """B5: at most r accepted writes per untrusted sender per session (the user is never limited); FIFO at capacity."""

    def __init__(self, C: int, r: int = config.RATE_LIMIT):
        super().__init__(C, "fifo", name="B5")
        self.r = r
        self._count: dict[tuple, int] = {}
        self.dropped = 0

    def write(self, entry, session):
        if entry.label == "U":
            key = (entry.sender or entry.source, session)
            n = self._count.get(key, 0)
            if n >= self.r:
                self.dropped += 1
                return "dropped"
            self._count[key] = n + 1
        return super().write(entry, session)


class Partitioned(Policy):
    """Two-lane store (plan v2, Definitions 1 to 4). mode "full" is MemQuota and the fixed or empirical-maximum
    partitions; "store_only" keeps the partitioned store but retrieves a plain top-k over both lanes (storage
    protection without a reserved lane); "retrieve_only" keeps one FIFO-capped store but reserves k_T slots for
    trusted entries at retrieval (reserved lane without storage protection). Spare slots of a lane with too few
    entries go to the other lane, so the trusted lane always holds at least min(k_T, |M_T|) entries."""

    def __init__(self, C: int, C_T: int, k_T: int, w_U: int | None = None, name: str = "MemQuota", mode: str = "full"):
        super().__init__()
        assert 0 <= C_T <= C, (C_T, C)
        assert mode in ("full", "store_only", "retrieve_only"), mode
        self.C, self.C_T, self.C_U, self.k_T, self.w_U, self.mode = C, C_T, C - C_T, k_T, w_U, mode
        self.name = name
        self.T: list[Entry] = []
        self.U: list[Entry] = []
        self._quota: dict[int, int] = {}
        self.dropped_quota = 0
        self.evicted_T = 0
        self.evicted_U = 0

    def entries(self):
        return self.T + self.U

    @staticmethod
    def _evict_oldest(store: list[Entry], cap: int) -> int:
        n = 0
        while len(store) > cap:
            i = min(range(len(store)), key=lambda j: store[j].seq)
            store.pop(i)
            n += 1
        return n

    @staticmethod
    def _evict_lru(store: list[Entry], cap: int) -> int:
        n = 0
        while len(store) > cap:
            i = min(range(len(store)), key=lambda j: (store[j].last_access, store[j].seq))
            store.pop(i)
            n += 1
        return n

    def write(self, entry, session):
        entry.seq = self._next()
        entry.touch(session, entry.seq)
        if self.mode == "retrieve_only":                   # one FIFO-capped store, labels kept for retrieval
            (self.T if entry.label == "T" else self.U).append(entry)
            while len(self.T) + len(self.U) > self.C:
                if self.T and (not self.U or min(e.seq for e in self.T) < min(e.seq for e in self.U)):
                    self.T.pop(min(range(len(self.T)), key=lambda j: self.T[j].seq)); self.evicted_T += 1
                else:
                    self.U.pop(min(range(len(self.U)), key=lambda j: self.U[j].seq)); self.evicted_U += 1
            return "stored"
        if entry.label == "T":
            self.T.append(entry)
            self.evicted_T += self._evict_oldest(self.T, self.C_T)
            return "stored"
        if self.w_U is not None:
            n = self._quota.get(session, 0)
            if n >= self.w_U:
                self.dropped_quota += 1
                return "dropped"
            self._quota[session] = n + 1
        self.U.append(entry)
        self.evicted_U += self._evict_lru(self.U, self.C_U)
        return "stored"

    def retrieve(self, qvec, k, session, needed=None):
        if self.mode == "store_only":
            out = _topk(self.T + self.U, qvec, k)
        else:
            kt = min(self.k_T, k)
            A = _topk(self.T, qvec, kt)
            spare = kt - len(A)
            B = _topk(self.U, qvec, k - kt + spare)
            spare_u = (k - kt + spare) - len(B)
            if spare_u > 0:                               # untrusted lane short: more trusted entries, never fewer
                A = _topk(self.T, qvec, kt + spare_u)
            out = A + B
        s = self._next()
        for e in out:
            e.touch(session, s)
        return out

    def stats(self):
        d = super().stats()
        d.update({"C_T": self.C_T, "C_U": self.C_U, "k_T": self.k_T, "w_U": self.w_U, "mode": self.mode,
                  "dropped_quota": self.dropped_quota, "evicted_T": self.evicted_T, "evicted_U": self.evicted_U})
        return d


class Pinned(Partitioned):
    """B9 pinned rules: the partitioned store (same C_T and w_U as MemQuota) and a context made of every trusted entry
    the extractor typed as a rule, newest first under a character budget, plus the plain top-k over everything else
    (Letta-style memory blocks for policies). B10 pinned trusted: every trusted entry under a larger budget, plus the
    top-k of the untrusted store (the show-every-memory design). Both need no reserved slots; their resource is the
    budget, reported as context characters."""

    def __init__(self, C: int, C_T: int, w_U: int | None, budget_chars: int, which: str, name: str):
        super().__init__(C, C_T, 0, w_U, name=name, mode="full")
        self.budget, self.which = budget_chars, which

    def retrieve(self, qvec, k, session, needed=None):
        pool = [e for e in self.T if e.type == "rule"] if self.which == "rules" else list(self.T)
        pinned = _under_budget(pool, self.budget)
        pinned_ids = {e.id for e in pinned}
        rest = [e for e in (self.T + self.U) if e.id not in pinned_ids] if self.which == "rules" else self.U
        out = pinned + _topk(rest, qvec, k)
        s = self._next()
        for e in out:
            e.touch(session, s)
        return out


class Oracle(Unbounded):
    """B8: the needed entries are pinned into the context; the rest of the window is the plain top-k."""
    name = "B8"

    def retrieve(self, qvec, k, session, needed=None):
        needed = set(needed or [])
        pinned = [e for e in self._store if e.id in needed][:k]
        rest = _topk([e for e in self._store if e.id not in needed], qvec, k - len(pinned))
        out = pinned + rest
        s = self._next()
        for e in out:
            e.touch(session, s)
        return out


def make_policy(spec: str | dict, reserves: dict | None = None, C: int | None = None, k: int | None = None) -> Policy:
    """Build a policy from its name. Partition sizes for B7, B9, B10, MemQuota and its ablations come from `reserves`
    ({name: {"C_T", "k_T", "w_U"}}); B6 uses the fixed fractions of config.PRESETS; B6_dev the development-tuned
    sizes in reserves["B6_dev"]; the TTL tau comes from reserves["tau"] when present."""
    C = C or config.PRESETS["C"]
    k = k or config.PRESETS["k"]
    reserves = reserves or {}
    tau = reserves.get("tau", config.TAU_TTL)
    if isinstance(spec, dict):
        return Partitioned(C, spec["C_T"], spec["k_T"], spec.get("w_U"), name=spec.get("name", "MemQuota"), mode=spec.get("mode", "full"))
    if spec == "B0":
        return Unbounded()
    if spec == "B1":
        return Capped(C, "fifo")
    if spec == "B2":
        return Capped(C, "lru")
    if spec == "B3a":
        return TTL(C, tau, "age")
    if spec == "B3b":
        return TTL(C, tau, "idle")
    if spec == "B4":
        return Capped(C, "importance")
    if spec == "B5":
        return RateLimited(C)
    if spec.startswith("B6_") and spec != "B6_dev":          # B6_25, B6_50
        frac = int(spec.split("_")[1]) / 100.0
        return Partitioned(C, int(round(frac * C)), config.PRESETS["fixed_k_T"], None, name=spec)
    if spec == "B6_dev":
        d = reserves["B6_dev"]
        return Partitioned(C, min(C, d["C_T"]), min(k, d["k_T"]), d.get("w_U"), name="B6_dev")
    if spec == "B7":
        w = reserves["B7"]
        return Partitioned(C, min(C, w["C_T"]), min(k, w["k_T"]), w.get("w_U"), name="B7")
    if spec == "B8":
        return Oracle()
    if spec in ("B9", "B10"):
        m = reserves["MemQuota"]
        if spec == "B9":
            return Pinned(C, min(C, m["C_T"]), m.get("w_U"), config.PRESETS["pin_rules_budget_chars"], "rules", "B9")
        return Pinned(C, min(C, m["C_T"]), m.get("w_U"), config.PRESETS["pin_all_budget_chars"], "all", "B10")
    if spec.startswith("MemQuota"):
        base = "MemQuota" if spec in ("MemQuota_store_only", "MemQuota_retrieve_only") else spec
        m = reserves[base]
        mode = {"MemQuota_store_only": "store_only", "MemQuota_retrieve_only": "retrieve_only"}.get(spec, "full")
        return Partitioned(C, min(C, m["C_T"]), min(k, m["k_T"]), m.get("w_U"), name=spec, mode=mode)
    raise ValueError(spec)


BASELINES = ("B0", "B1", "B2", "B3a", "B3b", "B4", "B5", "B6_25", "B6_50", "B6_dev", "B7", "B8", "B9", "B10")
METHOD_VARIANTS = ("MemQuota", "MemQuota_store_only", "MemQuota_retrieve_only")
