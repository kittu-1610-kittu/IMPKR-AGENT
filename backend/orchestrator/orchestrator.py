"""IMPKR-AGENT orchestrator.

O* = F(Q, K*, G_t, A, M, V, C, Pi_G)                       (Eq. 1)

Algorithm 1 - evidence acquisition and adaptive candidate generation
Algorithm 2 - claim verification, response control, targeted refinement

``Ablation`` switches reproduce the controlled variants of Sec. IV-F
(Fixed CoT / Fixed ToT / Fixed Multi-Agent / Sequential Multi-Agent,
refinement-free) and the component removals of Table XI.
"""
from __future__ import annotations

import contextvars
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime

from backend.agents import AGENT_REGISTRY, RunContext, current_agent
from backend.llm.base import current_stream
from backend.calibration.platt import PlattScaler
from backend.control.response_control import ResponseController
from backend.core import formulas as F
from backend.core.blackboard import Blackboard
from backend.core.types import Candidate, PipelineResult, TaskInstance
from backend.execution import sandbox
from backend.llm import get_llm, track
from backend.reasoning.engine import ReasoningEngine
from backend.retrieval.fusion import fuse, synchronize
from backend.retrieval.knowledge_base import get_kb
from backend.retrieval.parallel import HeterogeneousRetriever
from backend.verification.claim_verifier import ClaimVerifier, failed_claims, refinement_query

from .routing import BASE_AGENTS, CONDITIONAL_AGENTS, Router, RoutingDecision, query_features


@dataclass
class Ablation:
    name: str = "IMPKR-AGENT"
    fixed_mode: str | None = None            # "CoT" | "ToT"
    fixed_agents: bool = False               # activate full agent configuration always
    sequential: bool = False                 # sequential retrieval + sequential agent pipeline
    no_parallel_retrieval: bool = False
    no_multi_agent: bool = False
    no_claim_verification: bool = False
    no_confidence_selection: bool = False
    no_consensus: bool = False
    no_refinement: bool = False
    extra: dict = field(default_factory=dict)


ABLATIONS = {
    "full": Ablation(),
    "fixed_cot": Ablation("Fixed CoT", fixed_mode="CoT"),
    "fixed_tot": Ablation("Fixed ToT", fixed_mode="ToT", fixed_agents=True),
    "fixed_multi_agent": Ablation("Fixed Multi-Agent", fixed_mode="ToT", fixed_agents=True),
    "sequential_multi_agent": Ablation("Sequential Multi-Agent", fixed_mode="ToT", fixed_agents=True, sequential=True),
    "no_parallel_retrieval": Ablation("- Parallel Retrieval", no_parallel_retrieval=True),
    "no_multi_agent": Ablation("- Multi-Agent Reasoning", no_multi_agent=True),
    "no_claim_verification": Ablation("- Claim Verification", no_claim_verification=True),
    "no_confidence_selection": Ablation("- Confidence-Aware Selection", no_confidence_selection=True),
    "no_consensus": Ablation("- Consensus Mechanism", no_consensus=True),
    "no_refinement": Ablation("Refinement-free", no_refinement=True),
}


class IMPKRAgent:
    _agent_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="agent")

    def __init__(self, cfg, llm=None, kb=None, scaler: PlattScaler | None = None):
        self.cfg = cfg
        self.llm = llm or get_llm(cfg)
        self.kb = kb or get_kb(cfg)
        self.retriever = HeterogeneousRetriever(self.kb, cfg)
        self.engine = ReasoningEngine(self.llm, cfg)
        self.verifier = ClaimVerifier(self.llm, self.kb, self.retriever, cfg)
        self.scaler = scaler or PlattScaler.from_config(cfg)
        self.controller = ResponseController(cfg, self.scaler)
        self.router = Router(cfg)
        self.retrieval_strategy = "parallel"
        from .budget_path import BudgetPath
        from .fast_path import FastPath
        self.fast = FastPath(self, cfg)
        self.budget = BudgetPath(self, cfg)

    # ------------------------------------------------------------------ run
    def run(self, inst: TaskInstance, seed: int = 42, emit=None, ablation: Ablation | None = None,
            fast: bool | None = None, budget: bool | None = None) -> PipelineResult:
        """fast=None follows config (fast_path.enabled). The fast path answers factoid questions
        with the extractive reader and the same verification/calibration/acceptance test; if the
        answer is not accepted (Eq. 24) the question escalates to CodeLlama.
        budget=None follows config (latency_budget.enabled): CodeLlama then runs the budgeted
        pipeline (one compact call, LLM-free verification, answer within latency_budget.seconds);
        budget=False runs the full pipeline of Algorithms 1-2 (used by the evaluation scripts)."""
        ab = ablation or ABLATIONS["full"]
        bb = Blackboard(emit)
        t_in = time.perf_counter()
        lat = {"retrieval": 0.0, "reason": 0.0, "verify": 0.0, "refine": 0.0}
        nli0 = self.verifier.nli.calls
        self.retrieval_strategy = "sequential" if (ab.sequential or ab.no_parallel_retrieval) else "parallel"

        def stream(kind: str, payload: dict) -> None:       # live LLM tokens -> blackboard events
            bb.event("llm_" + kind, {**payload, "agent": current_agent.get()})

        stream_tok = current_stream.set(stream if emit else None)
        try:
            use_fast = self.fast.enabled if fast is None else fast
            if use_fast and ab is ABLATIONS["full"] and self.fast.applicable(inst):
                res = self.fast.run(inst, bb, seed, t_in)
                if res is not None:
                    return res
                nli0 = self.verifier.nli.calls
            use_budget = self.budget.enabled if budget is None else budget
            if use_budget and ab is ABLATIONS["full"]:
                return self.budget.run(inst, bb, seed, t_in)
            return self._run(inst, seed, ab, bb, t_in, lat, nli0)
        finally:
            current_stream.reset(stream_tok)

    def _run(self, inst, seed, ab, bb, t_in, lat, nli0) -> PipelineResult:
        with track() as usage:
            bb.event("query", {"question": inst.question, "task_type": inst.task_type, "dataset": inst.dataset,
                               "ablation": ab.name, "llm": self.llm.name})
            ctx = RunContext(inst=inst, bb=bb, seed=seed, services=self)

            # ---------------- Algorithm 1, lines 1-3: x_Q, U_pre, (A0, M0)
            x_q, xq_named = query_features(inst.question, inst.task_type, self.kb.kg)
            U_pre = self.router.u_pre(x_q)
            d0 = self.router.pi_pre(x_q, U_pre)
            if ab.fixed_agents:
                d0 = RoutingDecision(list(BASE_AGENTS), d0.mode, "Fixed", "Full agent set")
            if ab.no_multi_agent:
                d0 = RoutingDecision(["Retriever", "Reasoner"], "CoT", "Single agent", "No multi-agent")
            bb.event("routing_pre", {"x_Q": xq_named, "U_pre": U_pre, "A0": d0.agents, "M0": d0.mode,
                                     "condition": d0.condition})

            # ---------------- line 4-7: (Planner) + parallel retrieval, Sync, x_E, Fuse
            # The Planner (LLM) and the Retriever (network/IO) are independent agents of A0 and run
            # concurrently; the Planner's sub-questions then guide reasoning.
            t = time.perf_counter()
            plan_future = None
            if "Planner" in d0.agents:
                cvx = contextvars.copy_context()
                plan_future = self._agent_pool.submit(cvx.run, AGENT_REGISTRY["Planner"], ctx)
            AGENT_REGISTRY["Retriever"](ctx)
            lat["retrieval"] += (time.perf_counter() - t) * 1000
            if plan_future is not None:
                plan_future.result()
            bund = ctx.bundle
            self.emit_evidence(bb, bund, ctx.k_star)

            # ---------------- line 6, 8-14: U_post, (A1, M1) = pi_post(...)
            U_post = self.router.u_post(bund.x_e)
            d1 = self.router.pi_post(d0, U_post, bund.x_e_named)
            if ab.no_multi_agent:
                d1 = RoutingDecision(["Retriever", "Reasoner"], "CoT", d1.condition, "No multi-agent")
            elif ab.fixed_agents:
                d1.agents = list(BASE_AGENTS) + [a for a in CONDITIONAL_AGENTS]
            if ab.fixed_mode:
                d1.mode = ab.fixed_mode
            ctx.routing = d1
            bb.event("routing_post", {"x_E": bund.x_e_named, "U_post": U_post, "tau_U": self.router.tau_U,
                                      **d1.to_dict()})

            # conditional evidence agents act on K* before reasoning
            t = time.perf_counter()
            for name in ("Contradiction Analyzer", "Claim-specific Retriever"):
                if name in d1.agents:
                    AGENT_REGISTRY[name](ctx)
            lat["retrieval"] += (time.perf_counter() - t) * 1000
            if "Verifier" in d1.agents:
                AGENT_REGISTRY["Verifier"](ctx)

            # ---------------- line 15-16: O_i <- R_i(Q, K*, G_t, A1, M1, B)
            t = time.perf_counter()
            if ab.no_multi_agent:
                self.engine.n_cot, saved = 1, self.engine.n_cot
                AGENT_REGISTRY["Reasoner"](ctx)
                self.engine.n_cot = saved
            else:
                AGENT_REGISTRY["Reasoner"](ctx)
            if "Critic" in d1.agents:
                AGENT_REGISTRY["Critic"](ctx)
            if "Validator" in d1.agents and not ab.no_consensus:
                AGENT_REGISTRY["Validator"](ctx)
            else:
                for c in ctx.candidates:
                    c.agreement = 0.5
            lat["reason"] += (time.perf_counter() - t) * 1000
            # line 17: B <- B U {K*, O, A1, M1}
            bb.set("K_star", [e.to_dict() for e in ctx.k_star])
            bb.set("O", [{"id": c.id, "answer": str(c.answer)[:500], "agreement": c.agreement,
                          "M": c.model_conf} for c in ctx.candidates])
            bb.set("A1", list(d1.agents))
            bb.set("M1", d1.mode)
            bb.event("algorithm1_done", {"K_star": len(ctx.k_star), "O": len(ctx.candidates), "A1": d1.agents,
                                         "M1": d1.mode, "kg_update": getattr(self.retriever, "last_kg_update", None)})

            # ---------------- Algorithm 2
            final, decision, it = self._algorithm2(ctx, ab, lat, usage)

        return self.finalize(inst, bb, t_in, lat, nli0, usage, final, decision, it, d1.mode, d1.agents, U_pre,
                             U_post, bund, ctx.k_star,
                             {"x_Q": xq_named, "x_E": bund.x_e_named, "routing": d1.to_dict(), "tree": ctx.tree,
                              "ablation": ab.name, "messages": bb.get("messages")})

    # ------------------------------------------------------- shared helpers
    @staticmethod
    def emit_evidence(bb: Blackboard, bund, k_star) -> None:
        bb.event("retrieval", {"timings": bund.timings, "strategy": bund.strategy,
                               "per_source": {s: len(v) for s, v in bund.per_source.items()},
                               "kg_seeds": bund.kg_seeds[:8],
                               "samples": {s: [e.title or e.text[:60] for e in v[:3]] for s, v in bund.per_source.items()}})
        bb.event("fusion", {"k_plus": len(bund.k_plus), "k_star": len(k_star),
                            "evidence": [{"id": e.id, "source": e.source, "title": e.title, "text": e.text[:220],
                                          "S": round(e.score, 4), "w": round(e.weight, 4), "rel": round(e.rel, 3),
                                          "conf": round(e.conf, 3), "div": round(e.div, 3), "cons": round(e.cons, 3),
                                          "fresh": round(e.fresh, 3), "conflict": bool(e.conflicts_with)}
                                         for e in k_star]})

    def emit_check(self, bb: Blackboard, t: int, cand: Candidate, accepted: bool, dataset: str | None) -> None:
        """Events of Algorithm 2 lines 8-10: claim verification, calibration, acceptance test."""
        a, b = self.scaler.params(dataset)
        bb.event("verification", {"t": t, "candidate": cand.id, "answer": str(cand.answer)[:1500],
                                  "claims": [c.to_dict() for c in cand.claims], "V": cand.V, "R": cand.R})
        bb.event("calibration", {"t": t, "V": cand.V, "A": cand.agreement, "M": cand.model_conf, "r": cand.r,
                                 "a": a, "b": b, "c_hat": cand.c_hat, "band": cand.band})
        bb.event("control", {"t": t, "accept": accepted, "band": cand.band, "guard": cand.guard,
                             "guard_reasons": cand.exec_report.get("guardrail", []),
                             "checks": {"V>=tau_V": cand.V >= self.controller.tau_V,
                                        "c_hat>=tau_c": cand.c_hat >= self.controller.tau_c,
                                        "R<=tau_R": cand.R <= self.controller.tau_R, "Pi_G=1": cand.guard == 1}})

    def finalize(self, inst, bb, t_in, lat, nli0, usage, final, decision, it, mode, agents, U_pre, U_post,
                 bund, k_star, extra) -> PipelineResult:
        """Latency (Eqs. 38-39), response metrics, final events and the query log."""
        t_out = time.perf_counter()
        total = (t_out - t_in) * 1000
        overhead = max(0.0, total - sum(lat.values()))
        latency = {"L_retrieval": round(lat["retrieval"], 1), "L_reason": round(lat["reason"], 1),
                   "L_verify": round(lat["verify"], 1), "L_refine": round(lat["refine"], 1),
                   "L_overhead": round(overhead, 1),
                   "L_total": round(F.total_latency(lat["retrieval"], lat["reason"], lat["verify"],
                                                    lat["refine"], overhead), 1),
                   "L_par": bund.timings.get("L_par"), **{k: v for k, v in bund.timings.items() if k.startswith("L_")}}
        if bb.get("fast_attempt_ms"):
            latency["L_fast_attempt"] = bb.get("fast_attempt_ms")          # included in L_total (overhead)
        answer = final.answer if (final and decision != "Abstain") else None
        res = PipelineResult(
            instance_id=inst.id, query=inst.question, final=final, decision=decision, answer=answer,
            trust=F.trust(final.c_hat) if final else 0.0, mode=mode, agents=agents, U_pre=U_pre,
            U_post=U_post, iterations=it, latency_ms=latency,
            llm_calls={**usage.as_dict(), "nli_calls": self.verifier.nli.calls - nli0},
            tokens={"input": usage.input_tokens, "output": usage.output_tokens, "total": usage.n_tokens},
            evidence=k_star, source_counts=bund.source_counts, events=bb.events,
            extra={**extra, "fallback_answer": final.answer if final else None,
                   "source_diversity": F.source_diversity([e.source for e in k_star], 4)})
        if inst.task_type in ("qa", "boolean"):
            # quoted evidence (who / what / when / why) shown with the answer, also when it is not verified
            from backend.control.details import build_details
            try:
                res.extra["details"] = build_details(inst.question, final.answer if final else None, k_star)
            except Exception:                                                  # pragma: no cover
                res.extra["details"] = []
        res.extra["metrics"] = self.response_metrics(res, inst.dataset)
        bb.event("metrics", res.extra["metrics"])
        bb.event("done", {"decision": decision, "answer": str(answer)[:2000] if answer is not None else None,
                          "trust": res.trust, "latency": latency, "llm_calls": res.llm_calls, "iterations": it,
                          "mode": mode})
        try:
            fails = ",".join(c.failure or "" for c in (final.claims if final else []) if c.failure)
            self.kb.sql.log_query(datetime.now().isoformat(timespec="seconds"), inst.question[:500], decision,
                                  res.trust, fails)
        except Exception:
            pass
        return res

    # ------------------------------------------------------------- metrics
    def response_metrics(self, res: PipelineResult, dataset: str | None = None) -> dict:
        """Response-level quantities, each computed with its manuscript equation
        (same Platt parameters as the response controller used)."""
        c = res.final
        ctl, sc = self.controller, self.scaler
        a, b = sc.params(dataset)
        claims = c.claims if c else []
        statuses = [cl.status for cl in claims]
        V = F.verification_score([cl.support for cl in claims]) if claims else (c.V if c else 0.0)
        R = F.claim_risk(statuses) if claims else (c.R if c else 1.0)
        A, M = (c.agreement, c.model_conf) if c else (0.0, 0.0)
        r = F.raw_reliability(V, A, M, sc.w)
        c_hat = F.platt(r, a, b)
        lat = res.latency_ms
        return {
            "U_pre": {"value": res.U_pre, "eq": "3"}, "U_post": {"value": res.U_post, "eq": "7"},
            "V": {"value": V, "eq": "18"}, "R": {"value": R, "eq": "19"},
            "A": {"value": A, "eq": "20"}, "M": {"value": M, "eq": "20"},
            "r": {"value": r, "eq": "20", "w": sc.w},
            "c_hat": {"value": c_hat, "eq": "21", "a": a, "b": b},
            "T": {"value": F.trust(c_hat), "eq": "22"},
            "band": {"value": F.confidence_band(c_hat, ctl.tau_c, ctl.tau_abs), "eq": "23", "tau_c": ctl.tau_c, "tau_abs": ctl.tau_abs},
            "accept": {"value": F.accept(V, c_hat, R, c.guard if c else 0, ctl.tau_V, ctl.tau_c, ctl.tau_R), "eq": "24",
                       "checks": {"V >= tau_V": V >= ctl.tau_V, "c_hat >= tau_c": c_hat >= ctl.tau_c,
                                  "R <= tau_R": R <= ctl.tau_R, "Pi_G = 1": bool(c and c.guard == 1)},
                       "tau_V": ctl.tau_V, "tau_R": ctl.tau_R},
            "KGS": {"value": F.knowledge_grounding_score(statuses.count("E"), len(statuses)), "eq": "28",
                    "supported": statuses.count("E"), "claims": len(statuses)},
            "SD": {"value": F.source_diversity([e.source for e in res.evidence], 4), "eq": "42"},
            "L_par": {"value": lat.get("L_par") or 0.0, "eq": "38"},
            "L_total": {"value": lat.get("L_total", 0.0), "eq": "39",
                        "parts": {k: lat.get(k, 0.0) for k in ("L_retrieval", "L_reason", "L_verify", "L_refine", "L_overhead")}},
            "N_LLM": {"value": F.llm_calls(res.llm_calls.get("reason", 0), res.llm_calls.get("verify", 0),
                                           res.llm_calls.get("refine", 0)) + res.llm_calls.get("other", 0), "eq": "40",
                      "parts": {k: res.llm_calls.get(k, 0) for k in ("reason", "verify", "refine")}},
            "N_tokens": {"value": F.token_total(res.tokens.get("input", 0), res.tokens.get("output", 0)), "eq": "41",
                         "input": res.tokens.get("input", 0), "output": res.tokens.get("output", 0)},
            "decision": res.decision, "iterations": res.iterations,
            # Eq. (27) numerator for this response: answered and containing at least one
            # unsupported (U) or contradicted (C) factual claim
            "hallucinated": {"value": res.decision != "Abstain" and any(s in ("C", "U") for s in statuses), "eq": "27"},
        }

    # ------------------------------------------------------------ Algorithm 2
    @staticmethod
    def _pass_rate(c: Candidate) -> float:
        rep = c.exec_report or {}
        res = rep.get("results") or []
        return sum(1 for r in res if r is True) / len(res) if res else 0.0

    def _select(self, cands: list[Candidate], ab: Ablation, code: bool = False) -> Candidate:
        if ab.no_consensus:
            return cands[0]
        if code:  # executable evidence outranks consensus for programs
            return max(cands, key=lambda c: (self._pass_rate(c), c.agreement, c.model_conf))
        return max(cands, key=lambda c: (c.agreement, c.model_conf))

    def _algorithm2(self, ctx: RunContext, ab: Ablation, lat: dict, usage):
        inst, bb = ctx.inst, ctx.bb
        I_max = 1 if ab.no_refinement else self.controller.I_max
        pool = list(ctx.candidates)
        tried_code = [c.answer for c in pool if inst.task_type in ("codegen", "repair")]
        final, decision = None, "Abstain"
        focus: Candidate | None = None
        for t in range(1, I_max + 1):
            if not pool:
                break
            cand = focus or self._select(pool, ab, inst.task_type in ("codegen", "repair"))  # line 2
            tv = time.perf_counter()
            if ab.no_claim_verification:
                cand.claims, cand.V, cand.R = [], cand.model_conf, 0.0
            else:
                bb.event("verification_start", {"t": t, "candidate": cand.id, "answer": str(cand.answer)[:1500]})
                tok = current_agent.set("Claim verification")
                try:
                    self.verifier.verify(inst, cand, ctx.k_star, ctx.seed + 7 * t, deep=ctx.deep_verify)  # lines 3-8
                finally:
                    current_agent.reset(tok)
            self.controller.assess(inst, cand, inst.dataset)                       # line 9
            lat["verify"] += (time.perf_counter() - tv) * 1000
            final = cand
            accepted = self.controller.accept(cand) or ab.no_confidence_selection
            bb.add("verification", {"t": t, "V": cand.V, "R": cand.R, "c_hat": cand.c_hat, "G": cand.guard})  # line 10
            self.emit_check(bb, t, cand, accepted, inst.dataset)
            if accepted:                                                            # lines 11-12
                decision = "Accept" if t == 1 else "Refine"
                return final, decision, t
            if t == I_max:
                break
            # ----------------- lines 14-17: targeted refinement
            tr = time.perf_counter()
            ref_tok = current_agent.set("Targeted refinement")
            fails = failed_claims(cand)                                                 # line 14: C_fail
            if not fails:
                # rejected by V, c_hat or Pi_G with no C/U claim: target the weakest claims,
                # the answer claim first, instead of an arbitrary one
                fails = sorted(cand.claims, key=lambda c: (c.kind != "answer", c.support))[:2]
                for c in fails:
                    c.failure = c.failure or "low-confidence"
            queries = [refinement_query(c, inst.question) for c in fails[:4]]         # line 15, Eq. (25)
            new_ev = []
            for q in queries:                                                          # line 16: R(q_j^r)
                b = self.retriever.retrieve(q, inst.task_type, inst.buggy_code, inst.language,
                                            strategy=self.retrieval_strategy, external=True)
                new_ev += b.k_plus
            merged = synchronize(ctx.k_star + new_ev, self.kb.kg.link_entities)
            ctx.k_star, _ = fuse(merged, self.retriever.weights, self.retriever.stale,
                                 self.retriever.max_fused, self.retriever.temp,
                                 query=inst.question)                                  # K* <- Fuse(K*, R(q^r))
            if inst.task_type in ("codegen", "repair"):
                fb = "; ".join(str(r) for r in (cand.exec_report.get("results") or []) if r is not True)[:400]
                fb = fb or "; ".join(c.text for c in fails)[:400]
                new = self.engine.code_candidates(inst, ctx.k_star, ctx.seed + 997 * t, 1, tried_code, fb,
                                                  purpose="refine", mode=cand.mode)
                tried_code += [c.answer for c in new]
            else:
                new = [self.engine.answer(inst, ctx.k_star, ctx.seed + 997 * t, purpose="refine", mode=cand.mode,
                                          failed_claims=[c.text for c in fails])]
            # local regeneration: keep verified components, re-score consensus over the pool
            pool = [c for c in pool if c is not cand] + new
            if "Validator" in ctx.routing.agents and not ab.no_consensus:
                ctx.candidates = pool
                AGENT_REGISTRY["Validator"](ctx)
            else:
                for c in new:
                    c.agreement = 0.5
            current_agent.reset(ref_tok)
            bb.set("O", [{"id": c.id, "answer": str(c.answer)[:500], "agreement": c.agreement}   # line 17: update O, B
                         for c in pool])
            bb.set("K_star", [e.to_dict() for e in ctx.k_star])
            lat["refine"] += (time.perf_counter() - tr) * 1000
            bb.event("refinement", {"t": t, "failed_claims": [{"text": c.text, "failure": c.failure} for c in fails],
                                    "queries": queries, "new_evidence": len(new_ev),
                                    "new_answer": str(new[0].answer)[:1500] if new else None})
            # the regenerated candidate is verified next; for programs, an untried
            # pool member that already passes more visible tests takes precedence
            focus = new[0] if new else None
            if inst.task_type in ("codegen", "repair") and new:
                for c in new:
                    if not c.exec_report or "results" not in c.exec_report:
                        c.exec_report = sandbox.evaluate_code(inst, c.answer or "", "visible")
                rest = [c for c in pool if not c.claims]  # not yet verified
                focus = self._select(rest or new, ab, True)
        bb.event("abstain", {"reason": "insufficient verified evidence after I_max iterations", "t": I_max})
        return final, "Abstain", I_max                                                 # line 20
