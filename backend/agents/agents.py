"""Agents coordinating through the shared blackboard B.

Base agents        : Planner, Retriever, Reasoner, Validator        (Table II)
Conditional agents : Critic, Contradiction Analyzer, Verifier       (Table II / III)
Targeted retrieval : Claim-specific Retriever                       (Table III, Eq. 25)
"""
from __future__ import annotations

import contextvars
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from backend.core import text as T
from backend.core.blackboard import Blackboard
from backend.core.types import Candidate, Evidence, TaskInstance
from backend.execution import sandbox
from backend.llm.base import extract_list
from backend.reasoning import prompts as P
from backend.retrieval.fusion import fuse, synchronize


@dataclass
class RunContext:
    inst: TaskInstance
    bb: Blackboard
    seed: int
    services: Any                       # IMPKRAgent (llm, kb, retriever, engine, verifier, controller)
    routing: Any = None
    bundle: Any = None
    k_star: list[Evidence] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    sub_questions: list[str] = field(default_factory=list)
    tree: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    deep_verify: bool = False
    critic_notes: dict = field(default_factory=dict)


current_agent: contextvars.ContextVar[str] = contextvars.ContextVar("current_agent", default="Orchestrator")


class Agent:
    name = "Agent"
    role = ""

    def __call__(self, ctx: RunContext) -> None:
        t0 = time.perf_counter()
        ctx.bb.event("agent_start", {"agent": self.name, "role": self.role})
        tok = current_agent.set(self.name)
        try:
            self.run(ctx)
        finally:
            current_agent.reset(tok)
        ms = (time.perf_counter() - t0) * 1000
        ctx.bb.add("agents", {"agent": self.name, "ms": round(ms, 1)})
        ctx.bb.event("agent_done", {"agent": self.name, "ms": round(ms, 1)})

    def run(self, ctx: RunContext) -> None:
        raise NotImplementedError


class Planner(Agent):
    name, role = "Planner", "decomposes the query into sub-goals that steer retrieval and reasoning"

    def run(self, ctx):
        inst = ctx.inst
        if inst.task_type in ("codegen", "repair"):
            ctx.sub_questions = [f"Which algorithm or API solves: {inst.question[:160]}"]
        else:
            out = ctx.services.llm.generate(P.plan(inst.question), purpose="reason", seed=ctx.seed,
                                            meta={"kind": "plan", "question": inst.question})
            ctx.sub_questions = extract_list(out.text)[:3]
        ctx.bb.add("hypotheses", {"sub_questions": ctx.sub_questions})
        ctx.bb.post(self.name, "Sub-goals: " + " | ".join(ctx.sub_questions))


class Retriever(Agent):
    name, role = "Retriever", "parallel heterogeneous retrieval + synchronisation + fusion"

    def run(self, ctx):
        inst = ctx.inst
        q = inst.question if inst.task_type != "repair" else f"{inst.question}\n{inst.buggy_code or ''}"
        extra = [e for sq in ctx.sub_questions for e in T.entities(sq)]
        strategy = getattr(ctx.services, "retrieval_strategy", "parallel")
        ctx.bundle = ctx.services.retriever.retrieve(q, inst.task_type, inst.buggy_code, inst.language,
                                                     strategy=strategy, extra_entities=extra,
                                                     sub_queries=ctx.sub_questions[:3], external=True)
        ctx.k_star = ctx.bundle.k_star
        ctx.bb.add("evidence", [e.to_dict() for e in ctx.k_star])
        ctx.bb.post(self.name, f"Fused {len(ctx.k_star)} evidence items from "
                               f"{sum(1 for v in ctx.bundle.source_counts.values() if v)} sources")


class Reasoner(Agent):
    name, role = "Reasoner", "evidence-grounded CoT / ToT candidate generation"

    def run(self, ctx):
        eng, inst, mode = ctx.services.engine, ctx.inst, ctx.routing.mode
        emit = ctx.bb.event
        focus = " ".join(ctx.sub_questions[:2]) if inst.task_type not in ("codegen", "repair") else ""
        if inst.task_type in ("codegen", "repair"):
            if mode == "ToT":
                ctx.candidates, ctx.tree = eng.code_tot(inst, ctx.k_star, ctx.seed, emit)
            else:
                ctx.candidates = eng.code_candidates(inst, ctx.k_star, ctx.seed, eng.n_cot)
        else:
            if mode == "ToT":
                ctx.candidates, ctx.tree = eng.tot(inst, ctx.k_star, ctx.seed, emit)
            else:
                ctx.candidates = eng.cot(inst, ctx.k_star, ctx.seed, focus=focus)
        if ctx.tree:
            ctx.bb.event("tot_tree", {"nodes": ctx.tree})
        ctx.bb.add("candidates", [{"id": c.id, "answer": str(c.answer)[:300], "mode": c.mode,
                                   "conf": round(c.model_conf, 3)} for c in ctx.candidates])
        ctx.bb.post(self.name, f"{mode}: generated {len(ctx.candidates)} candidate(s)")


class Validator(Agent):
    name, role = "Validator", "format/guardrail checks, executable checks and agent agreement A(O_i)"

    def run(self, ctx):
        inst = ctx.inst
        if inst.task_type in ("codegen", "repair"):
            for c in ctx.candidates:
                if not c.exec_report or "results" not in c.exec_report:
                    c.exec_report = sandbox.evaluate_code(inst, c.answer or "", "visible")
            sigs = [self._sig(c) for c in ctx.candidates]
            cnt = Counter(sigs)
            agree = [cnt[s] / len(sigs) for s in sigs]
        else:
            # semantic consensus: "Christopher Nolan" and "Nolan" count as the same answer
            def same(a, b):
                if inst.task_type == "boolean":
                    return T.to_bool(a) is not None and T.to_bool(a) == T.to_bool(b)
                return T.qa_correct(a, b) or T.qa_correct(b, a)
            agree = [sum(1 for o in ctx.candidates if same(c.answer, o.answer)) / len(ctx.candidates)
                     for c in ctx.candidates]
        for c, a in zip(ctx.candidates, agree):
            c.agreement = a                                        # A(O_i): consensus across agents/samples
            if ctx.critic_notes.get(c.id) == "UNSUPPORTED":
                c.agreement *= 0.7
        best = max(ctx.candidates, key=lambda c: (c.agreement, c.model_conf), default=None)
        ctx.bb.post(self.name, f"Consensus {best.agreement:.2f} on '{str(best.answer)[:60]}'" if best else "no candidates")

    @staticmethod
    def _sig(c: Candidate):
        rep = c.exec_report or {}
        return (bool(rep.get("compiled")), tuple(r is True for r in rep.get("results", [])))


class Critic(Agent):
    name, role = "Critic", "challenges candidates whose answers are not explicitly supported"

    def run(self, ctx):
        if ctx.inst.task_type in ("codegen", "repair"):
            for c in ctx.candidates:
                rep = c.exec_report or {}
                if rep.get("n_total") and rep.get("n_pass", 0) < rep["n_total"]:
                    ctx.critic_notes[c.id] = "UNSUPPORTED"
                    c.model_conf *= 0.8
            ctx.bb.post(self.name, f"flagged {len(ctx.critic_notes)} failing program(s)")
            return
        texts = [f"{e.title}. {e.text}" for e in ctx.k_star]
        for c in ctx.candidates:
            out = ctx.services.llm.generate(P.critique(ctx.inst.question, str(c.answer), ctx.k_star),
                                            purpose="verify", seed=ctx.seed,
                                            meta={"kind": "critique", "answer": str(c.answer), "evidence": texts})
            verdict = "UNSUPPORTED" if "UNSUPPORTED" in out.text.upper() else "SUPPORTED"
            ctx.critic_notes[c.id] = verdict
            if verdict == "UNSUPPORTED":
                c.model_conf *= 0.8
        ctx.bb.post(self.name, "Verdicts: " + ", ".join(f"{k}:{v}" for k, v in ctx.critic_notes.items()))


class ContradictionAnalyzer(Agent):
    name, role = "Contradiction Analyzer", "resolves cross-source conflicts by reliability and freshness"

    def run(self, ctx):
        by_id = {e.id: e for e in ctx.k_star}
        resolved = 0
        for e in ctx.k_star:
            for oid in e.conflicts_with:
                o = by_id.get(oid)
                if not o:
                    continue
                loser = e if (e.conf + 0.2 * e.fresh) < (o.conf + 0.2 * o.fresh) else o
                if not loser.provenance.get("conflict_demoted"):
                    loser.weight *= 0.5
                    loser.provenance["conflict_demoted"] = True
                    resolved += 1
        tot = sum(e.weight for e in ctx.k_star) or 1.0
        for e in ctx.k_star:
            e.weight /= tot
        ctx.k_star.sort(key=lambda e: -e.weight)
        ctx.bb.post(self.name, f"resolved {resolved} conflicting evidence pair(s); conflicts retained with provenance")


class Verifier(Agent):
    name, role = "Verifier", "enables deep claim verification (CoVe on every claim)"

    def run(self, ctx):
        ctx.deep_verify = True
        ctx.bb.post(self.name, "deep verification enabled: KG + multi-question CoVe + NLI on every claim")


class ClaimSpecificRetriever(Agent):
    name, role = "Claim-specific Retriever", "targeted retrieval when evidence quality is low"

    def run(self, ctx):
        inst = ctx.inst
        queries = ctx.sub_questions or [inst.question]
        extra: list[Evidence] = []
        for q in queries[:3]:
            b = ctx.services.retriever.retrieve(q, inst.task_type, inst.buggy_code, inst.language)
            extra += b.k_plus
        merged = synchronize(ctx.k_star + extra, ctx.services.kb.kg.link_entities)
        ctx.k_star, _ = fuse(merged, ctx.services.retriever.weights, ctx.services.retriever.stale,
                             ctx.services.retriever.max_fused, ctx.services.retriever.temp)
        ctx.bb.post(self.name, f"targeted retrieval added {len(extra)} item(s); K* = {len(ctx.k_star)}")


AGENT_REGISTRY: dict[str, Agent] = {a.name: a for a in (Planner(), Retriever(), Reasoner(), Validator(), Critic(),
                                                        ContradictionAnalyzer(), Verifier(), ClaimSpecificRetriever())}
