"""Every equation of the IMPKR-AGENT manuscript as a pure function.

Equation numbers refer to the manuscript. Section III (method) covers
Eqs. (1)-(25); Section IV (evaluation) covers Eqs. (26)-(44).
Eq. (1) is the full composition F(Q, K*, G_t, A, M, V, C, Pi_G) and is
realised by ``backend.orchestrator.orchestrator.IMPKRAgent.run``.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------- Sec. III


def sigmoid(z: float) -> float:
    """Eq. (4): sigma(z) = 1 / (1 + e^{-z})."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def u_pre(x_q: Sequence[float], lam: Sequence[float], lam0: float = 0.0) -> float:
    """Eq. (3): U_pre = sigma(lambda^T x_Q) (+ optional fixed offset)."""
    return sigmoid(float(np.dot(lam, x_q)) + lam0)


def u_post(x_e: Sequence[float], mu: Sequence[float], mu0: float = 0.0) -> float:
    """Eq. (7): U_post = sigma(mu^T x_E) (+ optional fixed offset)."""
    return sigmoid(float(np.dot(mu, x_e)) + mu0)


def cosine(q: np.ndarray, d: np.ndarray) -> float:
    """Eq. (9): s_i = phi(Q)^T phi(d_i) / (||phi(Q)|| ||phi(d_i)||)."""
    nq, nd = np.linalg.norm(q), np.linalg.norm(d)
    if nq == 0 or nd == 0:
        return 0.0
    return float(np.dot(q, d) / (nq * nd))


def evidence_score(rel: float, conf: float, div: float, cons: float, fresh: float,
                   alpha: float, beta: float, gamma: float, delta: float, eta: float) -> float:
    """Eq. (10): S_i = a Rel + b Conf + g Div + d Cons + e Fresh, sum(weights)=1."""
    total = alpha + beta + gamma + delta + eta
    if abs(total - 1.0) > 1e-6:  # enforce the simplex constraint
        alpha, beta, gamma, delta, eta = (w / total for w in (alpha, beta, gamma, delta, eta))
    return alpha * rel + beta * conf + gamma * div + delta * cons + eta * fresh


def softmax_weights(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Eq. (11) left: w_i = exp(S_i) / sum_j exp(S_j)."""
    if not scores:
        return []
    s = np.asarray(scores, dtype=float) / max(temperature, 1e-9)
    s = s - s.max()
    e = np.exp(s)
    return (e / e.sum()).tolist()


def fuse_embeddings(weights: Sequence[float], embs: np.ndarray) -> np.ndarray:
    """Eq. (11) right: E_f = sum_i w_i E_i."""
    return np.einsum("i,ij->j", np.asarray(weights, dtype=float), np.asarray(embs, dtype=float))


def branch_score(sup: float, cons: float, lambda_s: float, lambda_c: float) -> float:
    """Eq. (14): S(T_k^j) = l_s Sup + l_c Cons with l_s,l_c >= 0, l_s + l_c = 1."""
    lambda_s, lambda_c = max(lambda_s, 0.0), max(lambda_c, 0.0)
    t = lambda_s + lambda_c or 1.0
    return (lambda_s / t) * sup + (lambda_c / t) * cons


def claim_status(p_e: float, p_c: float, tau_e: float, tau_c: float) -> str:
    """Eq. (16): E if P_E>=tau_E and P_E>P_C ; C if P_C>=tau_C and P_C>P_E ; else U."""
    if p_e >= tau_e and p_e > p_c:
        return "E"
    if p_c >= tau_c and p_c > p_e:
        return "C"
    return "U"


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def claim_support(s_kg: float, s_cove: float, s_nli: float, i_contra: int,
                  alpha: float, beta: float, gamma: float, delta: float) -> float:
    """Eq. (17): s(c) = clip_[0,1](a S_KG + b S_CoVe + g S_NLI - d I_contra)."""
    return clip01(alpha * s_kg + beta * s_cove + gamma * s_nli - delta * i_contra)


def verification_score(supports: Sequence[float]) -> float:
    """Eq. (18): V_i = (1/|C_i|) sum_c s(c)."""
    return float(np.mean(supports)) if len(supports) else 0.0


def claim_risk(statuses: Sequence[str]) -> float:
    """Eq. (19): R(O_i) = sum 1[Status in {C,U}] / |C_i|."""
    if not statuses:
        return 1.0
    return sum(1 for s in statuses if s in ("C", "U")) / len(statuses)


def raw_reliability(V: float, A: float, M: float, w: Sequence[float]) -> float:
    """Eq. (20): r_i = w1 V + w2 A + w3 M with sum(w)=1."""
    t = sum(w) or 1.0
    return (w[0] * V + w[1] * A + w[2] * M) / t


def platt(r: float, a: float, b: float) -> float:
    """Eq. (21): c_hat = sigma(a r + b)."""
    return sigmoid(a * r + b)


def trust(c_hat: float) -> float:
    """Eq. (22): T_i = c_hat_i."""
    return c_hat


def confidence_band(c_hat: float, tau_c: float, tau_abs: float) -> str:
    """Eq. (23): High / Intermediate / Low."""
    if c_hat >= tau_c:
        return "High"
    if c_hat >= tau_abs:
        return "Intermediate"
    return "Low"


def accept(V: float, c_hat: float, R: float, guard: int,
           tau_V: float, tau_c: float, tau_R: float) -> bool:
    """Eq. (24): Accept = 1[V>=tau_V and c_hat>=tau_c and R<=tau_R and Pi_G=1]."""
    return V >= tau_V and c_hat >= tau_c and R <= tau_R and guard == 1


def agreement(answers: Sequence[str], target: str) -> float:
    """A(O_i): fraction of candidates/agents agreeing with O_i's answer."""
    if not answers:
        return 0.0
    return sum(1 for a in answers if a == target) / len(answers)


# ---------------------------------------------------------------- Sec. IV


def decision_accuracy(correct: Sequence[bool]) -> float:
    """Eq. (26): DA = N_correct / N_total."""
    return sum(bool(c) for c in correct) / len(correct) if correct else 0.0


def pass_at_1(passed: Sequence[bool]) -> float:
    """Pass@1: proportion of first-attempt solutions passing all tests."""
    return decision_accuracy(passed)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021) - pass@1 when k=1."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def hallucination_rate(hallucinated: Sequence[bool]) -> float:
    """Eq. (27): HR = N_hallucinated / N_responses x 100."""
    return 100.0 * sum(bool(h) for h in hallucinated) / len(hallucinated) if hallucinated else 0.0


def knowledge_grounding_score(n_supported: int, n_claims: int) -> float:
    """Eq. (28): KGS = N_supported_claims / N_claims."""
    return n_supported / n_claims if n_claims else 0.0


def precision_recall_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[float, float, float]:
    """Eqs. (29)-(31)."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def expected_calibration_error(conf: Sequence[float], y: Sequence[int], n_bins: int = 10) -> float:
    """Eq. (32): ECE = sum_m |B_m|/N |acc(B_m) - conf(B_m)|."""
    conf_a, y_a = np.asarray(conf, float), np.asarray(y, float)
    n = len(conf_a)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for m in range(n_bins):
        lo, hi = edges[m], edges[m + 1]
        mask = (conf_a > lo) & (conf_a <= hi) if m else (conf_a >= lo) & (conf_a <= hi)
        if mask.any():
            ece += mask.sum() / n * abs(y_a[mask].mean() - conf_a[mask].mean())
    return float(ece)


def reliability_bins(conf: Sequence[float], y: Sequence[int], n_bins: int = 10) -> list[dict]:
    conf_a, y_a = np.asarray(conf, float), np.asarray(y, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for m in range(n_bins):
        lo, hi = edges[m], edges[m + 1]
        mask = (conf_a > lo) & (conf_a <= hi) if m else (conf_a >= lo) & (conf_a <= hi)
        out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(mask.sum()),
                    "acc": float(y_a[mask].mean()) if mask.any() else None,
                    "conf": float(conf_a[mask].mean()) if mask.any() else None})
    return out


def brier_score(conf: Sequence[float], y: Sequence[int]) -> float:
    """Eq. (33): BS = 1/N sum (c_hat - y)^2 with y from Eq. (34)."""
    if not len(conf):
        return 0.0
    return float(np.mean((np.asarray(conf, float) - np.asarray(y, float)) ** 2))


def reliable_outcome(correct: bool, hallucinated: bool) -> int:
    """Eq. (34): y_i = 1 if response i is reliable, else 0."""
    return int(bool(correct) and not bool(hallucinated))


def coverage(conf: Sequence[float], tau: float) -> float:
    """Eq. (35): Coverage(tau) = 1/N sum 1[c_hat >= tau]."""
    return float(np.mean(np.asarray(conf) >= tau)) if len(conf) else 0.0


def risk(conf: Sequence[float], y: Sequence[int], tau: float) -> float:
    """Eq. (36): Risk(tau) = 1 - sum 1[c>=tau] y / sum 1[c>=tau]."""
    c, yy = np.asarray(conf), np.asarray(y)
    kept = c >= tau
    return float(1.0 - yy[kept].sum() / kept.sum()) if kept.sum() else 0.0


def risk_coverage_curve(conf: Sequence[float], y: Sequence[int], taus: Iterable[float] | None = None) -> list[dict]:
    taus = list(taus) if taus is not None else [i / 20 for i in range(21)]
    return [{"tau": t, "coverage": coverage(conf, t), "risk": risk(conf, y, t)} for t in taus]


def average_latency(t_in: Sequence[float], t_out: Sequence[float]) -> float:
    """Eq. (37): L_avg = 1/N sum (T_out - T_in)."""
    return float(np.mean(np.asarray(t_out) - np.asarray(t_in))) if len(t_in) else 0.0


def parallel_latency(l_faiss: float, l_sql: float, l_web: float, l_kg: float, l_sync: float) -> float:
    """Eq. (38): L_par = max(L_FAISS, L_SQL, L_Web, L_KG) + L_sync."""
    return max(l_faiss, l_sql, l_web, l_kg) + l_sync


def total_latency(l_retrieval: float, l_reason: float, l_verify: float,
                  l_refine: float, l_overhead: float) -> float:
    """Eq. (39): L_total = L_retrieval + L_reason + L_verify + L_refine + L_overhead."""
    return l_retrieval + l_reason + l_verify + l_refine + l_overhead


def llm_calls(n_reason: int, n_verify: int, n_refine: int) -> int:
    """Eq. (40): N_LLM = N_reason + N_verify + N_refine."""
    return n_reason + n_verify + n_refine


def token_total(n_input: int, n_output: int) -> int:
    """Eq. (41): N_tokens = N_input + N_output."""
    return n_input + n_output


def source_diversity(sources: Sequence[str], n_active: int | None = None) -> float:
    """Eq. (42): SD = -sum p_s log p_s / log S (normalised Shannon entropy)."""
    if not sources:
        return 0.0
    counts = Counter(sources)
    S = n_active or len(counts)
    if S <= 1:
        return 0.0
    n = len(sources)
    h = -sum((c / n) * math.log(c / n) for c in counts.values())
    return h / math.log(S)


def response_control_proportions(decisions: Sequence[str]) -> dict:
    """Eq. (43): P_acc + P_ref + P_abs = 1."""
    n = len(decisions) or 1
    p = {k: sum(1 for d in decisions if d == k) / n for k in ("Accept", "Refine", "Abstain")}
    p["sum"] = round(p["Accept"] + p["Refine"] + p["Abstain"], 10)
    return p


T_0975_4 = 2.776


def ci95(values: Sequence[float]) -> tuple[float, float, float, float]:
    """Eq. (44): CI = x_bar +- t_{0.975,n-1} s / sqrt(n)  (t=2.776 for 5 seeds).

    Returns (mean, sample_sd, lo, hi).
    """
    v = np.asarray(values, float)
    n = len(v)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = float(v.mean())
    if n == 1:
        return mean, 0.0, mean, mean
    sd = float(v.std(ddof=1))
    t = T_0975_4 if n == 5 else _t_crit(n - 1)
    half = t * sd / math.sqrt(n)
    return mean, sd, mean - half, mean + half


def _t_crit(df: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
             8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}
    if df in table:
        return table[df]
    keys = sorted(table)
    for k in keys:
        if k >= df:
            return table[k]
    return 1.96
