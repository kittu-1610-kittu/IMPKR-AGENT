"""Extractive evidence reader for the fast path.

An extractive QA model (default deepset/tinyroberta-squad2, 82M parameters, SQuAD 2.0)
selects the answer span directly from the fused evidence K*.  It cannot invent text
that is not in the evidence, and it runs in ~0.1-0.2 s on a CPU for a batch of
passages, versus ~10 s for a single CodeLlama-13B call on the same machine.

For each passage the reader returns the best span and its probability
p = P_start(a) * P_end(b) (softmax over the passage tokens and the no-answer token),
plus the no-answer probability, as in the standard SQuAD 2.0 decoding.
"""
from __future__ import annotations

import logging
import threading

log = logging.getLogger("impkr.reader")


class ExtractiveReader:
    def __init__(self, model_name: str = "deepset/tinyroberta-squad2", max_len: int = 256, max_answer_tokens: int = 16,
                 quantize: bool = True):
        self.name = model_name
        self.max_len = max_len
        self.quantize = quantize
        self.max_answer_tokens = max_answer_tokens
        self._tok = self._model = None
        self._lock = threading.Lock()
        self.calls = 0

    def load(self) -> "ExtractiveReader":
        with self._lock:
            if self._model is None:
                from transformers import AutoModelForQuestionAnswering, AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(self.name)
                model = AutoModelForQuestionAnswering.from_pretrained(self.name).eval()
                if self.quantize:             # int8 dynamic quantisation of the Linear layers (CPU inference)
                    try:
                        import warnings
                        import torch
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                    except Exception as e:
                        log.warning("reader quantisation unavailable (%s); using fp32", e)
                self._model = model
        return self

    def read(self, question: str, passages: list[str]) -> list[dict]:
        """One result per passage: {"text", "p", "p_null", "i"}."""
        if not passages:
            return []
        import torch
        self.load()
        with self._lock:
            enc = self._tok([question] * len(passages), passages, truncation="only_second", max_length=self.max_len,
                            padding=True, return_tensors="pt", return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")
            with torch.inference_mode():
                out = self._model(**enc)
            self.calls += len(passages)
        res = []
        L = self.max_answer_tokens
        for i, passage in enumerate(passages):
            seq = enc.sequence_ids(i)
            ctx = torch.tensor([s == 1 for s in seq])
            keep = ctx.clone()
            keep[0] = True                                         # the no-answer (CLS) position
            s = out.start_logits[i].masked_fill(~keep, -1e4).softmax(-1)
            e = out.end_logits[i].masked_fill(~keep, -1e4).softmax(-1)
            p_null = float(s[0] * e[0])
            sc = (s * ctx)[:, None] * (e * ctx)[None, :]            # P(start=a) P(end=b), context only
            n = sc.shape[0]
            band = torch.ones(n, n).triu() - torch.ones(n, n).triu(L)
            sc = sc * band
            flat = int(sc.argmax())
            a, b = divmod(flat, n)
            p = float(sc[a, b])
            if p <= 0:
                res.append({"text": "", "p": 0.0, "p_null": p_null, "i": i})
                continue
            st, en = int(offsets[i][a][0]), int(offsets[i][b][1])
            text = passage[st:en].strip(" ,.;:()\"'")
            res.append({"text": text, "p": p, "p_null": p_null, "i": i})
        return res
