"""phi(.) encoder: microsoft/graphcodebert-base (Table V) with a hashed fallback.

GraphCodeBERT is a RoBERTa-style encoder trained on code + text; we use masked
mean pooling of the last hidden layer and L2-normalise so that the inner
product equals cosine similarity (Eq. 9).
"""
from __future__ import annotations

import hashlib
import logging
import re
import threading

import numpy as np

log = logging.getLogger("impkr.emb")


class HashedEncoder:
    """Deterministic word + char-trigram feature hashing (no model download)."""

    name = "hashed-ngram-768"

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _feats(self, text: str):
        words = re.findall(r"[a-z0-9_]+", text.lower())
        for w in words:
            yield "w:" + w, 1.0
            if len(w) > 3:
                yield "w:" + w[:5], 0.5
        for a, b in zip(words, words[1:]):
            yield f"b:{a}_{b}", 0.7
        s = " " + " ".join(words) + " "
        for i in range(len(s) - 2):
            yield "c:" + s[i:i + 3], 0.25

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for f, w in self._feats(t or ""):
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                out[r, h % self.dim] += w * (1 if (h >> 63) & 1 else -1)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


class GraphCodeBERTEncoder:
    name = "microsoft/graphcodebert-base"

    def __init__(self, model_name: str, max_length: int = 256, batch_size: int = 16):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.max_length, self.batch_size = max_length, batch_size
        self.dim = self.model.config.hidden_size
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        vecs = []
        with self._lock, torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = [t or "" for t in texts[i:i + self.batch_size]]
                enc = self.tok(batch, padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.device)
                hid = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hid * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                vecs.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
        return np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, self.dim), np.float32)


_ENC = None


def get_encoder(cfg):
    global _ENC
    if _ENC is not None:
        return _ENC
    use = str(cfg.dget("embeddings.use_transformer", "auto")).lower()
    if use in ("auto", "true"):
        try:
            _ENC = GraphCodeBERTEncoder(cfg.dget("embeddings.model_name", "microsoft/graphcodebert-base"),
                                        int(cfg.dget("embeddings.max_length", 256)),
                                        int(cfg.dget("embeddings.batch_size", 16)))
            log.info("Encoder: %s", _ENC.name)
            return _ENC
        except Exception as e:
            if use == "true":
                raise
            log.warning("GraphCodeBERT unavailable (%s) - using hashed encoder", e)
    _ENC = HashedEncoder(int(cfg.dget("embeddings.dim", 768)))
    return _ENC
