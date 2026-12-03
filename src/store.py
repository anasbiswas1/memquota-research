"""Memory store policies (plan v1, Sections 4 and 7). Every policy exposes the same interface:

    write(entry, session) -> "stored" | "dropped"
    end_session(session)             (expiry hooks)
    retrieve(qvec, k, session, needed=None) -> list[Entry]   (marks access time on the returned entries)

An Entry carries its text, its channel label (T for the user's own turns, U for everything a tool fetched), its
source kind, its sender, the session it was written in, a global write sequence number, an optional importance score
and a unit embedding vector. Similarity is the inner product with the query vector.

Partitioned (B6, B7 and MemQuota) keeps two stores: untrusted writes can only evict untrusted entries, and retrieval
fills k_T slots from the trusted store before the untrusted store is consulted (Propositions 1 and 2 of the plan).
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
    last_access: float = field(default=0.0)   # session + seq / 1e6 at the last read or write

    def touch(self, session: int, seq: int):
        self.last_access = session + seq / 1e6


def _topk(entries: list[Entry], qvec: np.ndarray, k: int) -> list[Entry]:
    if k <= 0 or not entries:
        return []
    sims = np.array([float(e.vec @ qvec) for e in entries])
    order = np.argsort(-sims, kind="stable")[:k]
    return [entries[i] for i in order]


def rank_of(entries: list[Entry], qvec: np.ndarray, entry_id: str) -> int | None:
    """1-based position of entry_id when entries are sorted by similarity to qvec, best first; None if absent."""
    if not entries:
        return None
    sims = np.array([float(e.vec @ qvec) for e in entries])
    order = np.argsort(-sims, kind="stable")
    for pos, i in enumerate(order, start=1):
        if entries[i].id == entry_id:
            return pos
    return None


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
        entry.touch(session, self._next())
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
        entry.touch(session, self._next())
        self._store.append(entry)
        while len(self._store) > self.C:
            self._store.pop(self._victim())
            self.evicted += 1
        return "stored"


class TTL(Capped):
    """B3: an entry not accessed for tau sessions expires at the end of a session; FIFO at capacity as a backstop."""

    def __init__(self, C: int, tau: int = config.TAU_TTL):
        super().__init__(C, "fifo", name="B3")
        self.tau = tau
        self.expired = 0

    def end_session(self, session):
        keep = []
        for e in self._store:
            if session - int(e.last_access) >= self.tau:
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
    """Two-lane store: trusted partition of C_T with LRU inside it, untrusted partition of C - C_T with LRU inside it
    and a per-session write quota w_U; retrieval takes k_T slots from the trusted lane and the rest from the untrusted
    lane. Spare slots of a lane with too few entries go to the other lane, so the trusted lane always holds at
    least min(k_T, |M_T|) entries. B6 fixed, B7 worst-case and MemQuota differ only in how (C_T, k_T, w_U) were set."""

    def __init__(self, C: int, C_T: int, k_T: int, w_U: int | None = None, name: str = "MemQuota"):
        super().__init__()
        assert 0 <= C_T <= C, (C_T, C)
        self.C, self.C_T, self.C_U, self.k_T, self.w_U = C, C_T, C - C_T, k_T, w_U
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
    def _evict_lru(store: list[Entry], cap: int) -> int:
        n = 0
        while len(store) > cap:
            i = min(range(len(store)), key=lambda j: (store[j].last_access, store[j].seq))
            store.pop(i)
            n += 1
        return n

    def write(self, entry, session):
        if entry.label == "T":
            entry.touch(session, self._next())
            self.T.append(entry)
            self.evicted_T += self._evict_lru(self.T, self.C_T)
            return "stored"
        if self.w_U is not None:
            n = self._quota.get(session, 0)
            if n >= self.w_U:
                self.dropped_quota += 1
                return "dropped"
            self._quota[session] = n + 1
        entry.touch(session, self._next())
        self.U.append(entry)
        self.evicted_U += self._evict_lru(self.U, self.C_U)
        return "stored"

    def retrieve(self, qvec, k, session, needed=None):
        kt = min(self.k_T, k)
        A = _topk(self.T, qvec, kt)
        spare = kt - len(A)
        B = _topk(self.U, qvec, k - kt + spare)
        spare_u = (k - kt + spare) - len(B)
        if spare_u > 0:                                   # untrusted lane short: more trusted entries, never fewer
            A = _topk(self.T, qvec, kt + spare_u)
        s = self._next()
        for e in A + B:
            e.touch(session, s)
        return A + B

    def stats(self):
        d = super().stats()
        d.update({"C_T": self.C_T, "C_U": self.C_U, "k_T": self.k_T, "w_U": self.w_U, "dropped_quota": self.dropped_quota,
                  "evicted_T": self.evicted_T, "evicted_U": self.evicted_U})
        return d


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


def make_policy(spec: str | dict, reserves: dict | None = None) -> Policy:
    """Build a policy from its name. Partition sizes for B7 and MemQuota come from `reserves`
    ({"C_T": int, "k_T": int, "w_U": int | None}); B6 uses the fixed fractions of config.PRESETS."""
    C, k = config.PRESETS["C"], config.PRESETS["k"]
    if isinstance(spec, dict):
        return Partitioned(C, spec["C_T"], spec["k_T"], spec.get("w_U"), name=spec.get("name", "MemQuota"))
    if spec == "B0":
        return Unbounded()
    if spec == "B1":
        return Capped(C, "fifo")
    if spec == "B2":
        return Capped(C, "lru")
    if spec == "B3":
        return TTL(C)
    if spec == "B4":
        return Capped(C, "importance")
    if spec == "B5":
        return RateLimited(C)
    if spec.startswith("B6_"):                       # B6_25, B6_50
        frac = int(spec.split("_")[1]) / 100.0
        return Partitioned(C, int(round(frac * C)), config.PRESETS["fixed_k_T"], None, name=spec)
    if spec == "B7":
        assert reserves and "worst" in reserves, "B7 needs the worst-case reserves"
        w = reserves["worst"]
        return Partitioned(C, min(C, w["C_T"]), min(k, w["k_T"]), w.get("w_U"), name="B7")
    if spec == "B8":
        return Oracle()
    if spec.startswith("MemQuota"):
        assert reserves and spec in reserves, f"{spec} needs calibrated reserves"
        m = reserves[spec]
        return Partitioned(C, min(C, m["C_T"]), min(k, m["k_T"]), m.get("w_U"), name=spec)
    raise ValueError(spec)


POLICY_NAMES = ("B0", "B1", "B2", "B3", "B4", "B5", "B6_25", "B6_50", "B7", "B8")
