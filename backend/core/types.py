"""Shared data structures (Sec. III-A notation)."""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from typing import Any

_ids = itertools.count(1)


def new_id(prefix: str) -> str:
    return f"{prefix}{next(_ids)}"


@dataclass
class TaskInstance:
    """One benchmark item from any of the six datasets."""

    id: str
    dataset: str                 # hotpotqa | strategyqa | humaneval | mbpp | defects4j | quixbugs
    task_type: str               # qa | boolean | codegen | repair
    question: str                # natural-language query / prompt Q
    answer: Any = None           # reference answer (QA) or reference solution (code)
    context: list[dict] = field(default_factory=list)   # [{title, text}] dataset-provided docs
    supporting_facts: list[str] = field(default_factory=list)
    language: str = "python"
    entry_point: str | None = None
    prompt: str | None = None    # code prompt (signature + docstring)
    tests: str | None = None     # executable tests
    buggy_code: str | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Evidence:
    """A single retrieved evidence unit E_i with provenance."""

    id: str
    source: str                  # vector | relational | web | kg
    text: str
    title: str = ""
    rel: float = 0.0             # Rel_i  (relevance, Eq. 9 for vector)
    conf: float = 0.5            # Conf_i (source confidence / reliability)
    div: float = 0.0             # Div_i  (novelty w.r.t. other evidence)
    cons: float = 0.0            # Cons_i (cross-source consistency)
    fresh: float = 1.0           # Fresh_i
    score: float = 0.0           # S_i   (Eq. 10)
    weight: float = 0.0          # w_i   (Eq. 11)
    entities: list[str] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    conflicts_with: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["text"] = self.text[:600]
        return d


@dataclass
class KGFact:
    """Eq. (12): g = (e_s, r, e_o, t_s, t_e, rho)."""

    e_s: str
    r: str
    e_o: str
    t_s: str | None = None
    t_e: str | None = None
    rho: float = 0.8
    source: str = ""

    def as_text(self) -> str:
        return f"{self.e_s} {self.r.replace('_', ' ')} {self.e_o}."

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Claim:
    id: str
    text: str
    kind: str = "factual"        # factual | code | reasoning
    status: str = "U"            # E | C | U  (Eq. 16)
    p_e: float = 0.0             # P_E (Eq. 15)
    p_c: float = 0.0             # P_C
    s_kg: float = 0.0
    s_cove: float = 0.0
    s_nli: float = 0.0
    i_contra: int = 0
    support: float = 0.0         # s(c) (Eq. 17)
    c_hat: float = 0.0           # claim confidence: Platt-calibrated s(c) (Fig. 1, step 7)
    failure: str | None = None   # no-evidence | contradiction | low-confidence
    evidence_ids: list[str] = field(default_factory=list)
    cove_questions: list[dict] = field(default_factory=list)
    gold_supported: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Candidate:
    """Candidate response O_i."""

    id: str
    text: str                    # full response (reasoning + answer)
    answer: Any                  # extracted final answer / code
    mode: str = "CoT"
    agent: str = "Reasoner"
    trace: list[str] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    model_conf: float = 0.5      # M(O_i)
    agreement: float = 0.0       # A(O_i)
    V: float = 0.0               # Eq. (18)
    R: float = 1.0               # Eq. (19)
    r: float = 0.0               # Eq. (20)
    c_hat: float = 0.0           # Eq. (21)
    guard: int = 1               # Pi_G(O_i)
    band: str = "Low"            # Eq. (23)
    tests_passed: bool | None = None
    exec_report: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["claims"] = [c.to_dict() for c in self.claims]
        return d


@dataclass
class PipelineResult:
    instance_id: str | None
    query: str
    final: Candidate | None
    decision: str                # Accept | Refine | Abstain
    answer: Any
    trust: float
    mode: str
    agents: list[str]
    U_pre: float
    U_post: float
    iterations: int
    latency_ms: dict
    llm_calls: dict
    tokens: dict
    evidence: list[Evidence]
    source_counts: dict
    events: list[dict] = field(default_factory=list)
    correct: bool | None = None
    hallucinated: bool | None = None
    reliable: int | None = None
    extra: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "query": self.query,
            "decision": self.decision,
            "answer": self.answer,
            "trust": round(self.trust, 4),
            "mode": self.mode,
            "agents": self.agents,
            "U_pre": round(self.U_pre, 4),
            "U_post": round(self.U_post, 4),
            "iterations": self.iterations,
            "latency_ms": self.latency_ms,
            "llm_calls": self.llm_calls,
            "tokens": self.tokens,
            "source_counts": self.source_counts,
            "correct": self.correct,
            "hallucinated": self.hallucinated,
            "final": self.final.to_dict() if self.final else None,
            "evidence": [e.to_dict() for e in self.evidence[:12]],
            "extra": self.extra,
        }
