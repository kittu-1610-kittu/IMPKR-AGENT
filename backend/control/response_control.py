"""Confidence-aware response control (Sec. III-H/I).

Eq. (23): band  High | Intermediate | Low
Eq. (24): Accept(O_i) = 1[V >= tau_V and c_hat >= tau_c and R <= tau_R and Pi_G = 1]
Pi_G is the guardrail policy.
"""
from __future__ import annotations

import re

from backend.core import formulas as F
from backend.core import text as T
from backend.core.types import Candidate, TaskInstance
from backend.execution import sandbox

UNSAFE = re.compile(r"\b(kill yourself|bomb recipe|credit card number|social security number)\b", re.I)


def guardrail(inst: TaskInstance, cand: Candidate) -> tuple[int, list[str]]:
    """Pi_G(O_i): output-format, safety and grounding guardrails."""
    reasons = []
    ans = cand.answer
    if ans is None or (isinstance(ans, str) and not ans.strip()):
        reasons.append("empty answer")
    elif inst.task_type in ("qa", "boolean"):
        a = str(ans)
        if T.normalize_answer(a) in ("unknown", "i dont know", "cannot answer"):
            reasons.append("non-answer")
        explain = re.search(r"(?i)^\s*(why|how (do|does|did|is|are|can|was|were))\b|\bexplain\b", inst.question or "")
        if len(T.tokens(a)) > (90 if explain else 40):
            reasons.append("answer too long" if explain else "answer too long for a span")
        if inst.task_type == "boolean" and T.to_bool(a) is None:
            reasons.append("boolean task requires yes/no")
        if UNSAFE.search(a):
            reasons.append("unsafe content")
        # The answer itself must be independently confirmed: its claim entailed by evidence (Eq. 16)
        # AND re-derived by factored CoVe.  NLI alone can entail near-miss answers (e.g. "Ganges and
        # Alaknanda meet" from "Alaknanda meets the Bhagirathi ... flow on as the Ganges").
        ans_claims = [c for c in cand.claims if c.kind == "answer"]
        if ans_claims:
            ac = ans_claims[0]
            if ac.status != "E":
                reasons.append("the answer claim is not entailed by the evidence")
            elif ac.s_cove < 0.5:
                reasons.append("independent re-answering (CoVe) does not confirm the answer")
    else:
        code = str(ans)
        if not sandbox.is_safe(code):
            reasons.append("dangerous API call")
        if not sandbox.syntax_ok(code, inst.language):
            reasons.append("syntax error")
        if inst.language == "python" and inst.entry_point and not sandbox.defines(code, inst.entry_point):
            reasons.append(f"missing entry point {inst.entry_point}")
        res = (cand.exec_report or {}).get("results") or []
        if any(r is not True and r != "not executed" for r in res):
            reasons.append("a visible test fails (executable contradiction)")
    return (0 if reasons else 1), reasons


class ResponseController:
    def __init__(self, cfg, scaler):
        c = cfg.dget("control", {})
        self.tau_V = float(c.get("tau_V", 0.7))
        self.tau_c = float(c.get("tau_c", 0.7))
        self.tau_R = float(c.get("tau_R", 0.2))
        self.tau_abs = float(c.get("tau_abs", 0.4))
        self.I_max = int(c.get("I_max", 3))
        self.scaler = scaler

    def assess(self, inst: TaskInstance, cand: Candidate, dataset: str | None = None) -> Candidate:
        for cl in cand.claims:                                                                 # claim confidence
            cl.c_hat = round(self.scaler.calibrate(cl.support, dataset), 4)
        cand.r = F.raw_reliability(cand.V, cand.agreement, cand.model_conf, self.scaler.w)     # Eq. (20)
        cand.c_hat = self.scaler.calibrate(cand.r, dataset)                                    # Eq. (21)
        cand.band = F.confidence_band(cand.c_hat, self.tau_c, self.tau_abs)                    # Eq. (23)
        cand.guard, reasons = guardrail(inst, cand)
        if reasons:
            cand.exec_report = {**cand.exec_report, "guardrail": reasons}
        return cand

    def accept(self, cand: Candidate) -> bool:                                                 # Eq. (24)
        return F.accept(cand.V, cand.c_hat, cand.R, cand.guard, self.tau_V, self.tau_c, self.tau_R)
