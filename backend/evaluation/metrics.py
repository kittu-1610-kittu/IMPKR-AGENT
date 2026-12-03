"""Per-instance scoring and aggregate metrics (Sec. IV-B, IV-E)."""
from __future__ import annotations

import numpy as np

from backend.core import formulas as F
from backend.core import text as T
from backend.core.types import PipelineResult, TaskInstance
from backend.execution import sandbox
from backend.verification.nli import LexicalNLI

_ORACLE = LexicalNLI()


def _norm_code(s: str) -> str:
    return "\n".join(l.rstrip() for l in (s or "").strip().splitlines() if l.strip())


def score_instance(inst: TaskInstance, res: PipelineResult) -> PipelineResult:
    """Task correctness, hallucination (Eq. 27 numerator), reliability y_i (Eq. 34)
    and oracle claim labels for Eqs. (29)-(31)."""
    abstained = res.decision == "Abstain"
    ans = res.answer
    claims = res.final.claims if res.final else []
    ext = res.extra
    if inst.task_type in ("qa", "boolean"):
        if inst.task_type == "boolean":
            correct = (not abstained) and T.to_bool(ans) is not None and T.to_bool(ans) == T.to_bool(inst.answer)
        else:
            correct = (not abstained) and T.qa_correct(ans, inst.answer)
        fb = ext.get("fallback_answer")
        ext["answer_f1"] = T.f1_score(fb, inst.answer) if fb is not None else 0.0
        ext["correct_if_forced"] = T.qa_correct(fb, inst.answer) if inst.task_type == "qa" else \
            (T.to_bool(fb) == T.to_bool(inst.answer))
        gold_text = " ".join(c["text"] for c in inst.context if c["title"] in inst.supporting_facts) or \
            " ".join(c["text"] for c in inst.context)
        for c in claims:
            if c.kind == "answer":
                c.gold_supported = int(bool(ext["correct_if_forced"]))
            else:
                p_e, p_c, _ = _ORACLE.predict(gold_text, c.text)
                c.gold_supported = int(p_e >= 0.6 and p_c < 0.5)
    else:
        code = ans if not abstained else None
        fb_code = ext.get("fallback_answer") or ""
        rep = sandbox.evaluate_code(inst, fb_code, "hidden")
        if rep.get("passed") is None and inst.answer:  # no executable tests (e.g. no JDK): exact-fix match
            passed = _norm_code(fb_code) == _norm_code(inst.answer)
            rep["passed"], rep["exact_fix_match"] = passed, True
        ext["hidden_tests"] = {k: rep.get(k) for k in ("passed", "n_pass", "n_total", "error", "exact_fix_match")}
        ext["correct_if_forced"] = bool(rep.get("passed"))
        ext["answer_f1"] = (rep["n_pass"] / rep["n_total"]) if rep.get("n_total") else float(bool(rep.get("passed")))
        correct = (code is not None) and bool(rep.get("passed"))
        for c in claims:
            if c.kind == "code:test":
                c.gold_supported = int(c.status == "E") if rep.get("passed") is None else \
                    int(bool(rep.get("passed")) or c.status == "E")
            else:
                c.gold_supported = int(c.status == "E")
    has_bad_claim = any(c.status == "C" for c in claims)
    hallucinated = (not abstained) and ((not correct) or has_bad_claim)
    res.correct, res.hallucinated = bool(correct), bool(hallucinated)
    res.reliable = F.reliable_outcome(correct, hallucinated)                 # Eq. (34)
    return res


def aggregate(results: list[PipelineResult], n_bins: int = 10) -> dict:
    """Metrics of Sec. IV-E over one seed's results."""
    if not results:
        return {}
    correct = [bool(r.correct) for r in results]
    halluc = [bool(r.hallucinated) for r in results]
    conf = [float(r.trust) for r in results]
    y = [int(r.reliable or 0) for r in results]
    claims = [c for r in results if r.final for c in r.final.claims]
    y_true = [int(c.gold_supported or 0) for c in claims if c.gold_supported is not None]
    y_pred = [int(c.status == "E") for c in claims if c.gold_supported is not None]
    prec, rec, f1 = F.precision_recall_f1(y_true, y_pred)
    lat = [float(r.latency_ms.get("L_total", 0)) for r in results]
    decisions = [r.decision for r in results]
    modes = [r.mode for r in results]
    agents = [len(r.agents) for r in results]
    cond = [a for r in results for a in r.agents if a in ("Critic", "Contradiction Analyzer", "Verifier")]
    calls = [r.llm_calls.get("N_LLM", 0) for r in results]
    toks = [r.tokens.get("total", 0) for r in results]
    decomp = {k: float(np.mean([r.latency_ms.get(k, 0) or 0 for r in results]))
              for k in ("L_retrieval", "L_reason", "L_verify", "L_refine", "L_overhead", "L_par")}
    sd = [float(r.extra.get("source_diversity", 0)) for r in results]
    return {
        "n": len(results),
        "accuracy": 100 * F.decision_accuracy(correct),                      # Eq. (26) / Pass@1
        "accuracy_if_forced": 100 * float(np.mean([bool(r.extra.get("correct_if_forced")) for r in results])),
        "answer_f1": float(np.mean([r.extra.get("answer_f1", 0.0) for r in results])),
        "hr": F.hallucination_rate(halluc),                                  # Eq. (27)
        "kgs": F.knowledge_grounding_score(sum(1 for c in claims if c.status == "E"), len(claims)),  # Eq. (28)
        "claim_precision": prec, "claim_recall": rec, "claim_f1": f1,       # Eqs. (29)-(31)
        "ece": F.expected_calibration_error(conf, y, n_bins),               # Eq. (32)
        "brier": F.brier_score(conf, y),                                    # Eq. (33)
        "trust": float(np.mean(conf)),                                      # Eq. (22)
        "latency_ms": F.average_latency([0] * len(lat), lat),               # Eq. (37)
        "latency_decomposition": decomp,                                    # Eqs. (38)-(39)
        "llm_calls": float(np.mean(calls)),                                 # Eq. (40)
        "tokens": float(np.mean(toks)),                                     # Eq. (41)
        "source_diversity": float(np.mean(sd)),                             # Eq. (42)
        "response_control": F.response_control_proportions(decisions),      # Eq. (43)
        "tot_rate": 100 * sum(1 for m in modes if m == "ToT") / len(modes),
        "agents_per_query": float(np.mean(agents)),
        "conditional_activation": len(cond) / len(results),
        "refinement_iterations": float(np.mean([r.iterations for r in results])),
        "risk_coverage": F.risk_coverage_curve(conf, y),                    # Eqs. (35)-(36)
        "reliability_diagram": F.reliability_bins(conf, y, n_bins),
        "_conf": conf, "_y": y,
    }


SCALAR_KEYS = ["accuracy", "accuracy_if_forced", "answer_f1", "hr", "kgs", "claim_precision", "claim_recall",
               "claim_f1", "ece", "brier", "trust", "latency_ms", "llm_calls", "tokens", "source_diversity",
               "tot_rate", "agents_per_query", "conditional_activation", "refinement_iterations"]


def across_seeds(per_seed: list[dict]) -> dict:
    """mean +- sample sd and 95% t-interval (Eq. 44) over seed-level results."""
    out = {}
    for k in SCALAR_KEYS:
        vals = [m[k] for m in per_seed if k in m]
        if vals:
            mean, sd, lo, hi = F.ci95(vals)
            out[k] = {"mean": mean, "sd": sd, "ci": [lo, hi]}
    for k in ("response_control",):
        out[k] = {kk: float(np.mean([m[k][kk] for m in per_seed])) for kk in ("Accept", "Refine", "Abstain")}
    out["latency_decomposition"] = {kk: float(np.mean([m["latency_decomposition"][kk] for m in per_seed]))
                                    for kk in per_seed[0]["latency_decomposition"]}
    conf = [c for m in per_seed for c in m["_conf"]]
    y = [v for m in per_seed for v in m["_y"]]
    out["risk_coverage"] = F.risk_coverage_curve(conf, y)
    out["reliability_diagram"] = F.reliability_bins(conf, y)
    out["n"] = per_seed[0]["n"]
    out["seeds"] = len(per_seed)
    return out
