"""LLM interface + usage accounting (Eqs. 40-41)."""
from __future__ import annotations

import contextvars
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

from backend.core.text import approx_tokens

SYSTEM_PROMPT = (
    "You are a careful, evidence-grounded assistant. Use ONLY the supplied evidence when it is "
    "relevant, reason step by step, and never invent facts that the evidence does not support."
)


@dataclass
class LLMOutput:
    text: str
    input_tokens: int
    output_tokens: int
    confidence: float = 0.5        # M(O_i): mean token probability or simulator score
    latency_ms: float = 0.0
    truncated: bool = False        # stopped at the response deadline (latency budget)


@dataclass
class UsageTracker:
    """Counts N_reason, N_verify, N_refine and token usage per instance."""

    calls: dict = field(default_factory=lambda: {"reason": 0, "verify": 0, "refine": 0, "other": 0})
    input_tokens: int = 0
    output_tokens: int = 0
    llm_ms: float = 0.0

    def record(self, purpose: str, out: LLMOutput) -> None:
        key = purpose if purpose in self.calls else "other"
        self.calls[key] += 1
        self.input_tokens += out.input_tokens
        self.output_tokens += out.output_tokens
        self.llm_ms += out.latency_ms

    @property
    def n_llm(self) -> int:  # Eq. (40)
        return self.calls["reason"] + self.calls["verify"] + self.calls["refine"] + self.calls["other"]

    @property
    def n_tokens(self) -> int:  # Eq. (41)
        return self.input_tokens + self.output_tokens

    def as_dict(self) -> dict:
        return {**self.calls, "N_LLM": self.n_llm, "N_input": self.input_tokens,
                "N_output": self.output_tokens, "N_tokens": self.n_tokens}


current_tracker: contextvars.ContextVar[UsageTracker | None] = contextvars.ContextVar("tracker", default=None)
# Optional live-token callback: fn(event: str, payload: dict) with event in {"start", "delta", "end"}
current_stream: contextvars.ContextVar = contextvars.ContextVar("stream", default=None)
# Optional absolute deadline (time.perf_counter() seconds): a backend stops generating when it is
# reached and returns what it has, flagged truncated (the 30 s response budget)
current_deadline: contextvars.ContextVar = contextvars.ContextVar("deadline", default=None)


@contextmanager
def deadline(t: float | None):
    tok = current_deadline.set(t)
    try:
        yield
    finally:
        current_deadline.reset(tok)


@contextmanager
def track():
    tr = UsageTracker()
    tok = current_tracker.set(tr)
    try:
        yield tr
    finally:
        current_tracker.reset(tok)


class LLM:
    """Abstract LLM. ``meta`` carries structured task info; real backends use the
    prompt, the offline simulator uses ``meta`` (it cannot read free text)."""

    name = "base"
    is_simulated = False

    def __init__(self, cfg):
        self.cfg = cfg
        self.temperature = float(cfg.dget("llm.temperature", 0.2))
        self.top_p = float(cfg.dget("llm.top_p", 0.95))
        self.max_new_tokens = int(cfg.dget("llm.max_new_tokens", 2048))

    # -- to implement -------------------------------------------------
    def _generate(self, prompt: str, system: str, temperature: float, top_p: float,
                  max_tokens: int, seed: int | None, meta: dict) -> LLMOutput:
        raise NotImplementedError

    # -- public -------------------------------------------------------
    def generate(self, prompt: str, *, purpose: str = "reason", system: str | None = None,
                 temperature: float | None = None, top_p: float | None = None,
                 max_tokens: int | None = None, seed: int | None = None,
                 meta: dict | None = None) -> LLMOutput:
        t0 = time.perf_counter()
        meta = meta or {}
        if max_tokens is None:
            caps = self.cfg.dget("llm.max_tokens_by_kind", {}) or {}
            max_tokens = int(caps.get(meta.get("kind", ""), self.max_new_tokens))
        max_tokens = min(max_tokens, self.max_new_tokens)
        cb = current_stream.get()
        if cb:
            cb("start", {"kind": meta.get("kind", "answer"), "purpose": purpose})
        out = self._generate(prompt, system or SYSTEM_PROMPT,
                             self.temperature if temperature is None else temperature,
                             self.top_p if top_p is None else top_p,
                             max_tokens, seed, meta)
        out.latency_ms = (time.perf_counter() - t0) * 1000
        if cb:
            cb("end", {"kind": meta.get("kind", "answer"), "ms": round(out.latency_ms), "text": out.text[-600:],
                       "truncated": out.truncated})
        if not out.input_tokens:
            out.input_tokens = approx_tokens(prompt) + approx_tokens(system or "")
        if not out.output_tokens:
            out.output_tokens = approx_tokens(out.text)
        tr = current_tracker.get()
        if tr is not None:
            tr.record(purpose, out)
        return out

    @staticmethod
    def codellama_prompt(system: str, user: str) -> str:
        """CodeLlama-Instruct chat template."""
        return f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user.strip()} [/INST]"


# ---------------------------------------------------------------- parsing

def extract_answer(text: str) -> str:
    m = (re.search(r"(?:final answer|answer)\s*[:\-]\s*(.+)", text, re.I)
         or re.search(r"\b(?:the )?answer (?:is|would be)\s*:?\s*(.+)", text, re.I)
         or re.search(r"\btherefore,?\s+(.+)", text, re.I))
    ans = m.group(1) if m else text.strip().splitlines()[-1] if text.strip() else ""
    ans = ans.strip().strip("*").strip()
    ans = re.split(r"\n", ans)[0]
    ans = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", ans)          # citation markers like [2] or [1, 3]
    ans = re.sub(r"^(?:the answer is|it is)\s+", "", ans, flags=re.I)
    return ans.rstrip(".").strip().strip('"').strip()


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py|java)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len).strip("\n")
    m = re.search(r"((?:import|from|def|class|public|private)\b.*)", text, re.S)
    return (m.group(1) if m else text).strip()


def extract_list(text: str) -> list[str]:
    items = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if len(line) > 3 and not line.lower().startswith(("claims", "here are", "questions")):
            items.append(line)
    return items
