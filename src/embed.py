"""Embedding models and the on-disk embedding cache.

STEmbedder wraps a sentence-transformers model (all-MiniLM-L6-v2 is the main retriever and runs on CPU; bge-base
takes a query instruction). HashEmbedder is a deterministic bag-of-words hashing embedder for CPU tests and dry runs
only; it is never a result source, and a notebook that falls back to it says so in its report. The cache stores unit
vectors keyed by (role, text hash) in one .npz per model under data/embeddings/, so no text is encoded twice.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

import config


def text_key(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8", errors="ignore")).hexdigest()


class HashEmbedder:
    tag = "hash"
    is_real = False

    def __init__(self, dim: int = 384, bigrams: bool = True):
        self.dim, self.bigrams = dim, bigrams

    def _feats(self, t: str):
        w = re.findall(r"[a-z0-9£@.]+", t.lower())
        feats = list(w)
        if self.bigrams:
            feats += [a + "_" + b for a, b in zip(w, w[1:])]
        return feats

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f in self._feats(t):
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


class STEmbedder:
    is_real = True

    def __init__(self, tag: str = config.MAIN_RETRIEVER, device: str = "cpu", batch_size: int = 128):
        from sentence_transformers import SentenceTransformer
        self.tag, self.batch_size = tag, batch_size
        self.model = SentenceTransformer(config.RETRIEVERS[tag], device=device)
        self.instruction = config.QUERY_INSTRUCTION[tag]

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and self.instruction:
            texts = [self.instruction + t for t in texts]
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True,
                              show_progress_bar=False)
        return v.astype(np.float32)


class EmbeddingCache:
    def __init__(self, tag: str, root: Path | None = None):
        self.tag = tag
        self.path = Path(root or (config.DATA / "embeddings")) / f"{tag}.npz"
        self.vec: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            for k, v in zip(z["keys"], z["vecs"]):
                self.vec[str(k)] = v

    def ensure(self, embedder, texts: list[str], is_query: bool = False) -> int:
        role = "q" if is_query else "r"
        missing = sorted({t for t in texts if f"{role}:{text_key(t)}" not in self.vec})
        for i in range(0, len(missing), 4096):
            chunk = missing[i:i + 4096]
            vs = embedder.encode(chunk, is_query)
            for t, v in zip(chunk, vs):
                self.vec[f"{role}:{text_key(t)}"] = v
        return len(missing)

    def get(self, text: str, is_query: bool = False) -> np.ndarray:
        return self.vec[f"{'q' if is_query else 'r'}:{text_key(text)}"]

    def get_many(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        return np.stack([self.get(t, is_query) for t in texts])

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self.vec.keys()))
        vecs = np.stack(list(self.vec.values())) if self.vec else np.zeros((0, 1), np.float32)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=keys, vecs=vecs)
        tmp.replace(self.path)


def load_embedder(tag: str = config.MAIN_RETRIEVER, device: str = "cpu", allow_hash_fallback: bool = False):
    """The real model, or (only when allowed) the hashing embedder with a reason string."""
    try:
        return STEmbedder(tag, device=device), None
    except Exception as e:                      # model not downloadable here (no network, gated) or library missing
        if not allow_hash_fallback:
            raise
        return HashEmbedder(), f"{type(e).__name__}: {str(e)[:160]}"
