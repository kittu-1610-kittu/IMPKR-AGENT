"""S_vec: FAISS vector retrieval (faiss-cpu 1.14.2, cosine, k = 10).

Cosine similarity (Eq. 9) is realised as inner product over L2-normalised
GraphCodeBERT embeddings in an ``IndexFlatIP``.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("impkr.faiss")

try:
    import faiss  # type: ignore
    HAVE_FAISS = True
except Exception:  # pragma: no cover
    faiss = None
    HAVE_FAISS = False


class VectorStore:
    def __init__(self, encoder, dim: int | None = None):
        self.encoder = encoder
        self.dim = dim or getattr(encoder, "dim", 768)
        self.docs: list[dict] = []
        self._lock = threading.RLock()
        self._mat = np.zeros((0, self.dim), dtype=np.float32)
        self.index = faiss.IndexFlatIP(self.dim) if HAVE_FAISS else None
        self.backend = f"faiss-cpu {getattr(faiss, '__version__', '?')} IndexFlatIP" if HAVE_FAISS else "numpy (faiss missing)"

    def __len__(self) -> int:
        return len(self.docs)

    def add(self, docs: list[dict]) -> None:
        """docs: [{id, title, text, source_type, updated_at, reliability, ...}]"""
        if not docs:
            return
        vecs = self.encoder.encode([f"{d.get('title', '')}. {d.get('text', '')}" for d in docs]).astype(np.float32)
        with self._lock:
            self.docs.extend(docs)
            if HAVE_FAISS:
                self.index.add(vecs)
            self._mat = np.vstack([self._mat, vecs]) if len(self._mat) else vecs

    def search(self, query: str, k: int = 10) -> list[tuple[dict, float]]:
        if not self.docs:
            return []
        q = self.encoder.encode([query]).astype(np.float32)
        k = min(k, len(self.docs))
        with self._lock:
            if HAVE_FAISS:
                scores, idx = self.index.search(q, k)
                pairs = [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
            else:
                sims = self._mat @ q[0]
                top = np.argsort(-sims)[:k]
                pairs = [(int(i), float(sims[i])) for i in top]
        return [(self.docs[i], s) for i, s in pairs]

    def embeddings_for(self, ids: list[int]) -> np.ndarray:
        return self._mat[ids]

    def rebuild(self) -> None:
        """Embedding / index refresh (Fig. 2)."""
        docs = list(self.docs)
        with self._lock:
            self.docs = []
            self._mat = np.zeros((0, self.dim), dtype=np.float32)
            if HAVE_FAISS:
                self.index = faiss.IndexFlatIP(self.dim)
        self.add(docs)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "docs.json").write_text(json.dumps(self.docs), encoding="utf-8")
        np.save(folder / "emb.npy", self._mat)
        if HAVE_FAISS:
            faiss.write_index(self.index, str(folder / "index.faiss"))

    def load(self, folder: Path) -> bool:
        try:
            self.docs = json.loads((folder / "docs.json").read_text(encoding="utf-8"))
            self._mat = np.load(folder / "emb.npy")
            if HAVE_FAISS:
                p = folder / "index.faiss"
                if p.exists():
                    self.index = faiss.read_index(str(p))
                else:
                    self.index = faiss.IndexFlatIP(self.dim)
                    self.index.add(self._mat)
            return True
        except Exception:
            return False
