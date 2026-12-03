"""Adaptive query routing and evidence-driven re-orchestration (Sec. III-B, Table III).

x_Q = [C_Q, T_Q, H_Q, T_M, C_0]               (Eq. 2)
U_pre = sigma(lambda^T x_Q)                    (Eq. 3)
(A_0, M_0) = pi_pre(x_Q, U_pre)                (Eq. 5)
x_E = [D_E, U_G, Q_E, X_E]                     (Eq. 6)
U_post = sigma(mu^T x_E)                       (Eq. 7)
(A_1, M_1) = pi_post(A_0, M_0, U_post, K*)     (Eq. 8)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.core import formulas as F
from backend.core import text as T

BASE_AGENTS = ["Planner", "Retriever", "Reasoner", "Validator"]
CONDITIONAL_AGENTS = ["Critic", "Contradiction Analyzer", "Verifier"]
TASK_MODALITY = {"qa": 0.2, "boolean": 0.4, "codegen": 0.6, "repair": 0.8}


@dataclass
class RoutingDecision:
    agents: list[str]
    mode: str                         # CoT | ToT
    condition: str                    # Table III evidence condition
    routing: str                      # Table III routing decision
    resources: list[str] = field(default_factory=list)
    targeted_retrieval: bool = False

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def query_features(q: str, task_type: str, kg=None) -> tuple[list[float], dict]:
    """Eq. (2): x_Q = [C_Q, T_Q, H_Q, T_M, C_0], each in [0, 1]."""
    toks = T.tokens(q)
    ents = T.entities(q)
    ql = q.lower()
    # C_Q: query complexity (length, entity count, connectives)
    connectives = len(re.findall(r"\b(and|or|both|either|than|while|whereas|which|that|who)\b", ql))
    c_q = F.clip01(0.35 * min(1, len(toks) / 30) + 0.35 * min(1, len(ents) / 4) + 0.3 * min(1, connectives / 3))
    # T_Q: query type (factoid < boolean < comparison/bridge < open/procedural)
    if task_type in ("codegen", "repair"):
        t_q = 0.5
    elif re.search(r"\b(or|compare|more|less|older|younger|first|earlier|later)\b", ql) and "?" in q:
        t_q = 0.8
    elif ql.split()[:1] and ql.split()[0] in ("is", "are", "was", "were", "do", "does", "did", "can", "could", "has", "have"):
        t_q = 0.45
    elif re.search(r"\b(why|how)\b", ql):
        t_q = 0.7
    else:
        t_q = 0.35
    # H_Q: estimated reasoning hops (nested relations / possessives / relative clauses)
    hops = 1 + len(re.findall(r"\b(of the|'s|whose|which|that|who|where the|in which)\b", ql))
    if task_type == "boolean":
        hops += 1  # StrategyQA questions are implicit multi-step
    if task_type in ("codegen", "repair"):
        hops = 1 + min(3, len(re.findall(r"\b(return|if|each|list|sorted|recursive|loop)\b", ql)) // 2)
    h_q = F.clip01((hops - 1) / 3)
    # T_M: task / modality indicator
    t_m = TASK_MODALITY.get(task_type, 0.3)
    # C_0: initial context feature = fraction of query entities unknown to G_t
    if kg is not None and ents:
        unknown = sum(1 for e in ents if not kg.link_entities([e]))
        c_0 = unknown / len(ents)
    else:
        c_0 = 0.5
    x = [c_q, t_q, h_q, t_m, c_0]
    return x, {"C_Q": c_q, "T_Q": t_q, "H_Q": h_q, "T_M": t_m, "C_0": c_0}


class Router:
    def __init__(self, cfg):
        r = cfg.dget("routing", {})
        self.lam = r.get("lambda", [2.2, 0.6, 2.0, 0.5, 0.9])
        self.lam0 = float(r.get("lambda_0", -3.0))
        self.mu = r.get("mu", [2.4, 1.6, -2.6, 2.4])
        self.mu0 = float(r.get("mu_0", -0.4))
        self.tau_U = float(r.get("tau_U", 0.55))
        self.tau_low = float(r.get("tau_low", 0.35))
        self.tau_conflict = float(r.get("tau_conflict", 0.40))
        self.tau_quality = float(r.get("tau_quality", 0.35))

    def u_pre(self, x_q) -> float:
        return F.u_pre(x_q, self.lam, self.lam0)

    def u_post(self, x_e) -> float:
        return F.u_post(x_e, self.mu, self.mu0)

    def pi_pre(self, x_q, u_pre: float) -> RoutingDecision:
        """Eq. (5): initial agents/mode from query features only."""
        if u_pre < self.tau_low:
            return RoutingDecision(["Retriever", "Reasoner", "Validator"], "CoT", "Low uncertainty", "Retain A0")
        if u_pre < self.tau_U:
            return RoutingDecision(list(BASE_AGENTS), "CoT", "Moderate uncertainty", "Selective agent activation")
        return RoutingDecision(list(BASE_AGENTS), "ToT", "High uncertainty", "Expand A0")

    def pi_post(self, d0: RoutingDecision, u_post: float, x_e_named: dict) -> RoutingDecision:
        """Eq. (8) + Algorithm 1 lines 8-14 + Table III."""
        agents = list(d0.agents)
        X_E, Q_E, D_E = x_e_named["X_E"], x_e_named["Q_E"], x_e_named["D_E"]

        def add(*names):
            for n in names:
                if n not in agents:
                    agents.append(n)

        if X_E >= self.tau_conflict:
            add("Contradiction Analyzer", "Verifier")
            d = RoutingDecision(agents, "ToT", "Cross-source conflict", "Conflict-driven expansion",
                                ["Contradiction Analyzer", "Verifier"])
        elif u_post >= self.tau_U:                       # Algorithm 1, line 9-11
            add("Critic", "Verifier")
            d = RoutingDecision(agents, "ToT", "High uncertainty", "Expand A0", ["Critic", "Verifier"])
        elif u_post >= self.tau_low:
            sel = []
            if D_E > 0.6:
                sel.append("Critic")
            if Q_E < 0.5:
                sel.append("Verifier")
            add(*sel)
            d = RoutingDecision(agents, "CoT", "Moderate uncertainty", "Selective agent activation", sel)
        else:                                            # Algorithm 1, line 13
            d = RoutingDecision(agents, "CoT", "Low uncertainty", "Retain A0", [])
        if Q_E < self.tau_quality:
            d.targeted_retrieval = True
            add("Claim-specific Retriever")
            d.agents = agents
            d.resources = d.resources + ["Claim-specific retriever"]
            if d.condition == "Low uncertainty":
                d.condition, d.routing = "Low evidence quality", "Targeted retrieval"
        return d
