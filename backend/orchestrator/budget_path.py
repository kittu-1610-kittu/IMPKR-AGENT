"""Budgeted pipeline: every answer within a fixed response time (default 30 s) on a CPU.

Why it exists
-------------
On a laptop CPU without a GPU, CodeLlama-13B-Instruct (Q4) reads about 15-20 prompt tokens/s
and writes about 5-7 tokens/s.  One call with the full evidence block (~550 prompt tokens) takes
~35 s, and the full pipeline (Planner, 3 CoT samples or a ToT tree, Critic, LLM claim
decomposition, LLM CoVe questions/answers per claim, up to 3 refinements) makes 10-25 calls:
4-6 minutes per question.  The budgeted pipeline keeps the IMPKR-AGENT structure and formulas
and spends the time budget on ONE short CodeLlama call:

  Algorithm 1  x_Q, U_pre, pi_pre; parallel retrieval, Sync, x_E, Fuse -> K* (reused from the
               fast path when the question escalated from it); U_post, pi_post (reported)
               O_1 <- CodeLlama, compact evidence prompt (top items, short excerpts), cut at the
                      deadline (the answer line is generated first)
               O_2 <- second, independent agent: the extractive reader (QA) or the NLI verdict of
                      the question's statement (yes/no)       -> agreement A(O_i)
  Algorithm 2  claims = the answer claim + the model's reason sentence (no LLM decomposition)
               P_E, P_C (Eq. 15, DeBERTa), S_KG (G_t), S_CoVe = independent re-answering by the
               other agent / entailment by held-out evidence (no LLM CoVe calls);
               Status (16), s(c) (17), V (18), R (19), r (20), c_hat (21), T (22), band (23),
               Accept (24) with Pi_G -- unchanged formulas and thresholds
               one targeted refinement (Eq. 25) only if the remaining budget fits another call
               otherwise Abstain (the unverified draft is shown as such)

Programs (codegen/repair) use one compact generation call; their claims are checked by
execution in the sandbox as in the full pipeline.  The full pipeline is unchanged and is what
the evaluation scripts run (``evaluation.latency_budget: false``).
"""
from __future__ import annotations

import re
import time

from backend.core import formulas as F
from backend.core import text as T
from backend.core.types import Candidate, Claim, new_id
from backend.execution import sandbox
from backend.llm import track
from backend.agents import current_agent as _agent_var
from backend.llm.base import deadline, extract_answer, extract_code
from backend.reasoning import prompts as P
from backend.reasoning.engine import normalize_final
from backend.retrieval.fusion import query_coverage
from backend.verification.claim_verifier import failed_claims, refinement_query
from backend.verification.nli import declarative

from .fast_path import NON_FACTOID, PRESENT, FastPath, same_answer
from .routing import query_features

AGENTS_QA = ["Retriever", "Reasoner", "Reader", "Validator", "Claim verification"]
AGENTS_BOOL = ["Retriever", "Reasoner", "NLI judge", "Validator", "Claim verification"]
AGENTS_CODE = ["Retriever", "Reasoner", "Validator", "Claim verification"]


class BudgetPath:
    def __init__(self, agent, cfg):
        b = cfg.dget("latency_budget", {}) or {}
        self.agent = agent
        self.enabled = bool(b.get("enabled", True))
        self.seconds = float(b.get("seconds", 30))
        self.safety = float(b.get("safety_s", 1.5))          # for finalising, events and the HTTP reply
        self.verify_reserve = float(b.get("verify_reserve_s", 3.0))
        self.items = int(b.get("evidence_items", 3))
        self.chars = int(b.get("evidence_chars", 200))
        self.answer_tokens = int(b.get("answer_tokens", 48))
        self.explain_tokens = int(b.get("explain_tokens", 56))
        self.explain_chars = int(b.get("explain_chars", 320))   # explanations need more context, one sentence out
        self.code_tokens = int(b.get("code_tokens", 200))
        self.ext_wait_s = float(b.get("external_wait_s", 4.0))
        self.nli_docs = int(b.get("nli_evidence", 6))
        self.max_reason_claims = int(b.get("reason_claims", 2))

    # ----------------------------------------------------------------- run
    def run(self, inst, bb, seed: int, t_in: float):
        a = self.agent
        q = inst.question
        self._bb = bb
        t_deadline = t_in + self.seconds - self.safety
        lat = {"retrieval": 0.0, "reason": 0.0, "verify": 0.0, "refine": 0.0}
        nli0 = a.verifier.nli.calls
        code = inst.task_type in ("codegen", "repair")
        boolean = inst.task_type == "boolean"
        agents = AGENTS_CODE if code else AGENTS_BOOL if boolean else AGENTS_QA
        prior = bb.get("fast_state")
        info = {"seconds": self.seconds, "deadline_hit": False, "llm_truncated": False,
                "reused_fast_retrieval": bool(prior)}
        with track() as usage:
            if not prior:
                bb.event("query", {"question": q, "task_type": inst.task_type, "dataset": inst.dataset,
                                   "ablation": f"IMPKR-AGENT ({self.seconds:.0f} s budget)", "llm": a.llm.name})
            # ---------------- Algorithm 1, lines 1-3
            x_q, xq_named = query_features(q, inst.task_type, a.kb.kg)
            U_pre = a.router.u_pre(x_q)
            d0 = a.router.pi_pre(x_q, U_pre)
            if not prior:
                bb.event("routing_pre", {"x_Q": xq_named, "U_pre": U_pre, "A0": d0.agents, "M0": d0.mode,
                                         "condition": d0.condition})
            # ---------------- lines 4-7: parallel retrieval, Sync, x_E, Fuse
            if prior:
                bund, k_star = prior["bund"], list(prior["k_star"])
                lat["retrieval"] = prior["lat"].get("retrieval", 0.0)
            else:
                bb.event("agent_start", {"agent": "Retriever"})
                t = time.perf_counter()
                text_q = q if inst.task_type != "repair" else f"{q}\n{inst.buggy_code or ''}"
                bund = a.retriever.retrieve(text_q, inst.task_type, inst.buggy_code, inst.language,
                                            strategy="parallel", external=not code, ext_wait_s=self.ext_wait_s)
                k_star = bund.k_star
                lat["retrieval"] = (time.perf_counter() - t) * 1000
                bb.event("agent_done", {"agent": "Retriever", "ms": round(lat["retrieval"], 1)})
                a.emit_evidence(bb, bund, k_star)
            if not code:
                kept = self.unshadowed(q, k_star)
                if len(kept) < len(k_star):
                    bb.event("budget", {"set_aside": [e.title for e in k_star if e not in kept],
                                        "message": "pages about a longer name than the one asked about"})
                    k_star = kept
            # ---------------- lines 6, 8-14: U_post, pi_post (computed and reported)
            U_post = a.router.u_post(bund.x_e)
            d1 = a.router.pi_post(d0, U_post, bund.x_e_named)
            bb.event("routing_post", {"x_E": bund.x_e_named, "U_post": U_post, "tau_U": a.router.tau_U,
                                      **d1.to_dict(), "routed_mode": d1.mode, "routed_agents": d1.agents,
                                      "mode": "CoT", "agents": agents,
                                      "condition": f"{d1.condition}; {self.seconds:.0f} s budget: one compact "
                                                   f"CodeLlama candidate + independent check"})

            # ---------------- lines 15-16: O_1 by CodeLlama within the budget
            t = time.perf_counter()
            # O_2 first: the independent second agent (reader / NLI judge) does not depend on CodeLlama's
            # answer, so it runs before the call and the call's deadline already accounts for it
            other, other_ans = None, None
            if not code and not self.explanatory(inst):      # an explanation has no span to re-extract
                other, other_ans = self._second_view(inst, k_star, prior, bb)
            llm_deadline = t_deadline - (0.5 if code else
                                         self.verify_reserve + (2.5 if self.explanatory(inst) else 0.0))
            cand = self._generate(inst, k_star, seed, llm_deadline, info)
            lat["reason"] = (time.perf_counter() - t) * 1000
            pool = [c for c in (cand, other) if c is not None]
            if not pool:
                return self._abstain(inst, bb, t_in, lat, nli0, usage, None, agents, U_pre, U_post, bund,
                                     k_star, xq_named, d1, info, "CodeLlama produced no answer within the budget")
            self._agreement(inst, pool)
            final = cand if cand is not None else other            # CodeLlama's answer is primary
            bb.set("O", [{"id": c.id, "answer": str(c.answer)[:500], "agreement": c.agreement, "M": c.model_conf}
                         for c in pool])
            bb.event("algorithm1_done", {"K_star": len(k_star), "O": len(pool), "A1": agents, "M1": "CoT"})

            # ---------------- Algorithm 2
            decision, it = "Abstain", 1
            for it in (1, 2):
                tv = time.perf_counter()
                verify_s = 0.0
                bb.event("verification_start", {"t": it, "candidate": final.id, "answer": str(final.answer)[:1500]})
                self._verify(inst, final, k_star, other_ans if final is cand else (cand.answer if cand else None),
                             seed + 7 * it, t_deadline)
                a.controller.assess(inst, final, inst.dataset)                     # Eqs. (20)-(23), Pi_G
                accepted = a.controller.accept(final)                              # Eq. (24)
                lat["verify"] += (time.perf_counter() - tv) * 1000
                bb.add("verification", {"t": it, "V": final.V, "R": final.R, "c_hat": final.c_hat, "G": final.guard})
                a.emit_check(bb, it, final, accepted, inst.dataset)
                if accepted:
                    decision = "Accept" if it == 1 else "Refine"
                    break
                # one targeted refinement only if another CodeLlama call fits in what is left
                # another call must fit together with verifying its answer (as long as this pass took)
                verify_s = time.perf_counter() - tv
                need = self._call_estimate(usage)
                left = t_deadline - max(self.verify_reserve, verify_s + 0.5) - time.perf_counter()
                if it == 2 or code or left < need:
                    bb.event("budget", {"t": it, "left_s": round(max(0.0, left), 1), "need_s": round(need, 1),
                                        "message": "no time left for a refinement within the budget"})
                    break
                tr = time.perf_counter()
                fails = failed_claims(final) or sorted(final.claims, key=lambda c: (c.kind != "answer", c.support))[:1]
                queries = [refinement_query(c, q) for c in fails[:2]]                   # Eq. (25)
                new_ev = []
                for rq in queries:
                    new_ev += a.retriever.retrieve(rq, inst.task_type, sources=("vector", "relational", "kg"),
                                                   strategy="parallel").k_plus
                from backend.retrieval.fusion import fuse, synchronize
                k_star, _ = fuse(synchronize(k_star + new_ev, a.kb.kg.link_entities), a.retriever.weights,
                                 a.retriever.stale, a.retriever.max_fused, a.retriever.temp, query=q)
                new = self._generate(inst, k_star, seed + 997, t_deadline - max(self.verify_reserve, verify_s + 0.5), info,
                                     failed=[c.text for c in fails], purpose="refine")
                lat["refine"] += (time.perf_counter() - tr) * 1000
                bb.event("refinement", {"t": it, "failed_claims": [{"text": c.text, "failure": c.failure} for c in fails],
                                        "queries": queries, "new_evidence": len(new_ev),
                                        "new_answer": str(new.answer)[:1500] if new else None})
                if new is None:
                    break
                pool.append(new)
                self._agreement(inst, pool)
                final = new
            info["deadline_hit"] = time.perf_counter() > t_deadline
            bb.set("K_star", [e.to_dict() for e in k_star])
            if decision == "Abstain":
                bb.event("abstain", {"reason": f"not verified within the {self.seconds:.0f} s budget", "t": it})

        return a.finalize(inst, bb, t_in, lat, nli0, usage, final, decision, it, "CoT", agents, U_pre, U_post,
                          bund, k_star,
                          {"x_Q": xq_named, "x_E": bund.x_e_named,
                           "routing": {**d1.to_dict(), "budget": True, "routed_mode": d1.mode}, "tree": None,
                           "ablation": f"IMPKR-AGENT ({self.seconds:.0f} s budget)",
                           "messages": bb.get("messages"), "budget": info})

    # ------------------------------------------------------------ helpers
    def _generate(self, inst, k_star, seed, t_stop, info, failed=None, purpose="reason") -> Candidate | None:
        a = self.agent
        llm = a.llm
        texts = [f"{e.title}. {e.text}" for e in k_star[: self.items]]
        if inst.task_type == "repair":
            prompt = P.budget_repair(inst.buggy_code or "", k_star, inst.language)
            meta = {"kind": "repair", "buggy_code": inst.buggy_code, "language": inst.language,
                    "evidence": [e.text for e in k_star], "weights": [e.weight or e.score for e in k_star], "tried": [],
                    "prefill": f"```{inst.language}\n"}      # the reply starts with the code block
            cap = self.code_tokens
        elif inst.task_type == "codegen":
            prompt = P.budget_code(inst.prompt or q_of(inst), k_star)
            snippets = [{"name": e.title, "doc": e.text.split("\n")[0], "code": e.provenance.get("code")}
                        for e in k_star if e.provenance.get("code")]
            meta = {"kind": "code", "prompt": inst.prompt or inst.question, "entry_point": inst.entry_point,
                    "snippets": snippets, "tried": [], "feedback": "", "prefill": "```python\n"}
            cap = self.code_tokens
        else:
            explain = self.explanatory(inst)
            # the few prompt items are the ones covering the question best (entities included), not
            # only the highest fusion weight: a decoy (Titanic for "Dom Cobb") must not crowd out the answer
            k_star = sorted(k_star, key=lambda e: -(query_coverage(inst.question, f"{e.title} {e.text}")
                                                     + 0.25 * e.weight))
            texts = [f"{e.title}. {e.text}" for e in k_star[: self.items]]
            prompt = P.budget_answer(inst.question, k_star, inst.task_type, self.items,
                                     self.explain_chars if explain else self.chars, failed, explain)
            meta = {"kind": "answer", "question": inst.question, "evidence": texts,
                    "weights": [e.weight or 1.0 / max(1, len(texts)) for e in k_star[: self.items]],
                    "task_type": inst.task_type}
            cap = self.explain_tokens if explain else self.answer_tokens
        self.agent_event("agent_start", "Reasoner")
        tok = _agent_var.set("Reasoner")
        try:
            with deadline(t_stop):
                out = llm.generate(prompt, purpose=purpose, seed=seed, max_tokens=cap, meta=meta)
        finally:
            _agent_var.reset(tok)
        self.agent_event("agent_done", "Reasoner")
        info["llm_truncated"] = info["llm_truncated"] or out.truncated
        if inst.task_type in ("codegen", "repair"):
            code = extract_code(out.text)
            if not code.strip():
                return None
            if inst.task_type == "codegen" and inst.prompt and inst.entry_point and inst.language == "python" \
                    and not sandbox.defines(code, inst.entry_point):
                code = inst.prompt + "\n" + code
            c = Candidate(id=new_id("O"), text=out.text, answer=code, mode="CoT", agent="Reasoner",
                          trace=["generated within the latency budget"], model_conf=out.confidence)
            c.exec_report = sandbox.evaluate_code(inst, code, "visible")
            return c
        ans = normalize_final(extract_answer(out.text), inst.task_type) if out.text.strip() else ""
        if not ans or T.normalize_answer(str(ans)) == "answer":
            # "Answer:" alone on its line, the answer on the next one(s), before "Because:"
            mm = re.search(r"(?is)answer\s*:\s*\n\s*(.+?)(?:\n\s*because\s*:|$)", out.text)
            ans = normalize_final(" ".join(mm.group(1).split()), inst.task_type) if mm else ""
        if not ans or T.normalize_answer(str(ans)) in ("unknown", "", "insufficient", "not stated"):
            return None
        # the "Because:" line only (not the word "because" inside an explanatory answer)
        m = re.search(r"(?im)^\s*because\s*:\s*(.+)", out.text) or re.search(r"(?im)^\s*reasoning\s*:\s*(.+)", out.text)
        cut = out.truncated or out.output_tokens >= cap          # stopped by the deadline or the token cap
        trace = self.complete_sentences(m.group(1), cut) if m else []
        if self.explanatory(inst):
            ans = " ".join(self.complete_sentences(str(ans), cut and not m)) or ans
        return Candidate(id=new_id("O"), text=out.text, answer=ans, mode="CoT", agent="Reasoner", trace=trace,
                         model_conf=out.confidence)

    @staticmethod
    def complete_sentences(text: str, cut: bool) -> list[str]:
        """Sentences of the model's text without citation wrappers; when generation was cut, the last
        sentence is dropped unless it ends properly (a half sentence is not a checkable claim)."""
        ref = r"\[?\d+\]?(?:\s*(?:,|and|&)\s*\[?\d+\]?)*"
        text = re.sub(r"(?i),?\s*\(?\s*(as (stated|mentioned|shown|given|seen) in|according to|see|from)\s+(the )?"
                      r"(evidence|passages?|sources?|items?)\s*" + ref + r"\)?", "", text)
        text = re.sub(r"(?i)^(the )?evidence (suggests|shows|states|says|indicates) that\s+", "", text)
        text = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", text).strip()
        sents = [x.strip() for x in T.sentences(text) if x.strip()]
        if cut and sents and not re.search(r"[.!?)\"']\s*$", sents[-1]):
            sents = sents[:-1]
        return sents

    def agent_event(self, stage, name):
        bb = getattr(self, "_bb", None)
        if bb is not None:
            bb.event(stage, {"agent": name})

    def _second_view(self, inst, k_star, prior, bb):
        """An independent agent's answer: the extractive reader (QA) or the NLI verdict on the
        question's statement (yes/no). Returns (candidate or None, answer or None)."""
        a = self.agent
        q = inst.question
        if inst.task_type == "boolean":
            hyp = declarative(q, "yes")
            ranked = self._ranked(hyp, q, k_star)
            p_e, p_c, _ = a.verifier.nli.score(hyp, [f"{e.title}. {e.text}" for e in ranked[: self.nli_docs]], fast=True)
            verdict = "yes" if p_e >= 0.5 and p_e > p_c else "no" if p_c >= 0.5 else None
            bb.event("agent_done", {"agent": "NLI judge", "verdict": verdict, "P_E": round(p_e, 4), "P_C": round(p_c, 4)})
            if verdict is None:
                return None, None
            return (Candidate(id=new_id("O"), text=f"NLI verdict on '{hyp}'", answer=verdict, mode="CoT",
                              agent="NLI judge", model_conf=round(max(p_e, p_c), 4)), verdict)
        fp: FastPath = a.fast
        if prior and prior.get("groups") is not None:
            groups = prior["groups"]
        else:
            try:
                fp.reader.load()
            except Exception:
                return None, None
            chunks = fp.chunks(q, k_star)
            outs = fp.reader.read(q, [c for _, c in chunks])
            groups = fp.aggregate(outs, chunks, fp.min_p, True, bool(PRESENT.search(q)))
        if not groups:
            return None, None
        g = groups[0]
        bb.event("agent_done", {"agent": "Reader", "answer": g["answer"], "p": round(g["p"], 4)})
        return (Candidate(id=new_id("O"), text=f"Extractive reading: {g['answer']}", answer=g["answer"], mode="CoT",
                          agent="Reader", model_conf=round(g["p"], 4)), g["answer"])

    @staticmethod
    def explanatory(inst) -> bool:
        return inst.task_type == "qa" and bool(NON_FACTOID.search(inst.question or ""))

    @staticmethod
    def _same(inst, x, y) -> bool:
        if inst.task_type == "boolean":
            return T.to_bool(x) is not None and T.to_bool(x) == T.to_bool(y)
        return same_answer(str(x), str(y))

    def _agreement(self, inst, pool):
        """A(O_i): share of agents whose answer agrees (the Validator's rule). A lone candidate gets 0.5."""
        if inst.task_type in ("codegen", "repair") or len(pool) < 2:
            for c in pool:
                c.agreement = 0.5
            return
        for c in pool:
            c.agreement = sum(1 for o in pool if self._same(inst, c.answer, o.answer)) / len(pool)

    @staticmethod
    def _ranked(claim, q, k_star):
        return sorted(k_star, key=lambda e: -max(query_coverage(claim, f"{e.title} {e.text}"),
                                                  query_coverage(q, f"{e.title} {e.text}")))

    @staticmethod
    def missing_in(q: str, text: str) -> list[str]:
        """Named entities of the question that `text` does not mention."""
        text = text.lower()
        out = []
        for ent in T.entities(q):
            toks = [t for t in T.content_tokens(ent) if t not in ("is", "are", "was", "were", "did", "does", "do")]
            if toks and not all(t in text for t in toks):
                out.append(ent)
        return out

    @staticmethod
    def unshadowed(q: str, k_star) -> list:
        """K* without pages about a longer name built on the question's name when the page for that
        exact name is present: for 'When was the Taj Mahal built?' with a 'Taj Mahal' page, the pages
        'Taj Mahal Palace Hotel' and 'Taj Mahal (1963 film)' are about something else."""
        def core(title: str) -> str:
            return re.sub(r"\s*\(.*?\)\s*", " ", title or "").strip().lower()
        ql = q.lower()
        exact = {core(e.title) for e in k_star if e.title and "(" not in e.title and len(core(e.title)) > 3
                 and re.search(rf"\b{re.escape(core(e.title))}\b", ql)}
        out = []
        for e in k_star:
            c, t = core(e.title), (e.title or "").lower()
            longer = e.source == "web" and any(
                (c.startswith(x + " ") and c not in ql) or (c == x and "(" in t) for x in exact)
            if not longer:
                out.append(e)
        return out or list(k_star)

    @staticmethod
    def unbridged(q: str, answer: str, prem: str, texts: list[str]) -> bool:
        """True when `prem` joins sentences of several documents without a real bridge: the
        sentence that names the answer and the sentence that names the question's entities share
        no entity except the question's own.  'Titanic was directed by James Cameron; DiCaprio
        played Jack Dawson' + 'In Inception DiCaprio plays Dom Cobb' share only DiCaprio, so they do
        not show who directed the Dom Cobb film; 'The Colosseum is in Rome' + 'The Tiber flows
        through Rome' are bridged by Rome."""
        if not prem or any(prem in t for t in texts):
            return False                                   # one document: the grounding check covers it
        a_toks = [t for t in T.content_tokens(str(answer)) if len(t) > 2]
        q_ents = [e for e in T.entities(q)]
        if not a_toks or not q_ents:
            return False
        sents = T.sentences(prem) or [prem]
        low = [s.lower() for s in sents]
        a_idx = [i for i, s in enumerate(low) if all(t in s for t in a_toks)]
        q_idx = [i for i, s in enumerate(low) if any(e.lower() in s for e in q_ents)]
        if not a_idx or any(i in q_idx and all(e.lower() in low[i] for e in q_ents) for i in a_idx):
            return False                                   # the answer sentence itself names the question
        q_low = q.lower()

        def own(s: str) -> set[str]:
            names = {e.lower() for e in T.entities(s)} | {w.lower() for w in re.findall(r"\b[A-Z][a-z]{2,}\b", s)}
            return {n for n in names if n not in T.STOP and n not in ("this", "these", "those", "there", "here")}
        for i in a_idx:
            for j in q_idx:
                if i == j:
                    continue
                shared = {e for e in own(sents[i]) & own(sents[j]) if e not in q_low}
                if shared:
                    return False
        return True

    @classmethod
    def ungrounded(cls, q: str, k_star) -> list[str]:
        """Named entities of the question that no evidence item mentions."""
        return cls.missing_in(q, " ".join(f"{e.title} {e.text}" for e in k_star))

    def _verify(self, inst, cand: Candidate, k_star, other_ans, seed, t_stop: float | None = None) -> None:
        """Algorithm 2 lines 3-8 without LLM calls (Eqs. 15-19). The optional checks (chained and
        held-out entailment) are skipped when the deadline is near; a skipped check scores 0."""
        def time_left() -> bool:
            return t_stop is None or time.perf_counter() < t_stop - 0.8
        a = self.agent
        v = a.verifier
        if inst.task_type in ("codegen", "repair"):
            v.verify(inst, cand, k_star, seed)        # code claims: syntax, signature, executed tests, APIs
            return
        q = inst.question
        claims = []
        for s in cand.trace[: self.max_reason_claims]:
            s = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", s).strip()
            if len(s.split()) >= 4 and not re.match(r"(?i)^(the )?(question|evidence|passage)\b", s):
                claims.append(Claim(id=new_id("c"), text=s[0].upper() + s[1:], kind="reasoning"))
        if self.explanatory(inst):
            # an explanation is itself the claim set: each answer sentence is verified (no Q/A rewrite)
            for s in T.sentences(str(cand.answer))[:2] or [str(cand.answer)]:
                claims.append(Claim(id=new_id("c"), text=s.strip(), kind="answer"))
        else:
            claims.append(Claim(id=new_id("c"), text=declarative(q, str(cand.answer)), kind="answer"))
        skipped = []
        for c in claims:
            if c.kind == "reasoning" and t_stop is not None and time.perf_counter() > t_stop - 2.5:
                skipped.append(c)              # no time left: the answer claim is checked, this one is not
                continue
            ranked = self._ranked(c.text, q, k_star)
            texts = [f"{e.title}. {e.text}" for e in ranked[: self.nli_docs]]
            P_E, P_C, prem = v.nli.score(c.text, texts, fast=True)                   # Eq. (15)
            if c.kind == "answer" and P_E < v.tau_E and time_left():
                # chained entailment: the answer may follow from reasoning claims that the evidence
                # already entails (status E), e.g. "Aristotle lived 384-322 BCE; laptops did not exist
                # then" -> "Aristotle did not use a laptop". A restatement of the answer is not a premise.
                chain = [r.text for r in claims if r.kind == "reasoning" and r.status == "E"
                         and T.normalize_answer(r.text) != T.normalize_answer(c.text)]
                if chain:
                    p_e2, p_c2, prem2 = v.nli.score(c.text, [" ".join(chain)], fast=True)
                    if p_e2 > P_E:
                        P_E, P_C, prem = p_e2, p_c2, prem2
            # yes/no: the claim restates the question, so its entities must be in the evidence it was
            # checked against; wh-questions: in the premise that entails it (the answer must satisfy them)
            missing = ([] if c.kind != "answer" else
                       self.missing_in(q, " ".join(texts)) if inst.task_type == "boolean" else
                       self.missing_in(q, prem))
            if (not missing and c.kind == "answer" and inst.task_type == "qa" and not self.explanatory(inst)
                    and self.unbridged(q, str(cand.answer), prem, texts)):
                missing = ["no bridge between the documents"]
            if missing:
                # grounding: the entailing premise must mention the question's named entities. The NLI
                # model otherwise accepts e.g. "James Cameron directed the film in which DiCaprio played
                # Dom Cobb" from a Titanic premise about Jack Dawson.
                P_E = min(P_E, 0.5)
            s_kg, _path, kg_contra = a.kb.kg.support(c.text)                          # S_KG
            if c.kind == "answer" and other_ans is not None:
                # factored CoVe: the other agent answered independently, never seeing this draft
                s_cove = 1.0 if self._same(inst, cand.answer, other_ans) else 0.0
                c.cove_questions.append({"q": q, "a": f"independent answer: {other_ans or 'none'}",
                                         "consistency": s_cove})
            else:
                # held-out check: entailment by the evidence WITHOUT the premise that supported it best
                held = [t for t in texts if t not in prem and prem not in t][: self.nli_docs - 1]
                s_cove, _, prem3 = v.nli.score(c.text, held, fast=True) if held and time_left() else (0.0, 0.0, "")
                if c.kind == "answer" and (self.missing_in(q, prem3) or (
                        inst.task_type == "qa" and not self.explanatory(inst)
                        and self.unbridged(q, str(cand.answer), prem3, held))):
                    s_cove = min(s_cove, 0.5)
                c.cove_questions.append({"q": "held-out evidence", "a": f"P_E = {s_cove:.2f}",
                                         "consistency": round(s_cove, 3)})
            c.p_e, c.p_c = round(P_E, 4), round(P_C, 4)
            c.status = F.claim_status(P_E, P_C, v.tau_E, v.tau_C)                       # Eq. (16)
            c.s_kg, c.s_cove, c.s_nli = round(s_kg, 4), round(s_cove, 4), round(P_E, 4)
            c.i_contra = int(c.status == "C" or kg_contra)
            c.support = round(F.claim_support(s_kg, s_cove, P_E, c.i_contra, v.a, v.b, v.g, v.d), 4)  # Eq. (17)
            c.evidence_ids = [e.id for e in ranked[:2]]
            if c.status == "C":
                c.failure = "contradiction"
            elif c.status == "U":
                c.failure = ("ungrounded: " + ", ".join(missing) if c.kind == "answer" and missing else
                             "no-evidence" if max(P_E, s_kg) < 0.3 else "low-confidence")
        if skipped:
            self._bb.event("budget", {"skipped_claims": [c.text for c in skipped],
                                      "message": "reason claims not checked: no time left in the budget"})
        cand.claims = [c for c in claims if c not in skipped]
        claims = cand.claims
        cand.V = F.verification_score([c.support for c in claims])                     # Eq. (18)
        cand.R = F.claim_risk([c.status for c in claims])                              # Eq. (19)

    @staticmethod
    def _call_estimate(usage) -> float:
        """Seconds another CodeLlama call would take, from the speed measured on this question."""
        ms = usage.llm_ms if usage.n_llm else 0.0
        return (ms / usage.n_llm / 1000.0) if usage.n_llm else 20.0

    def _abstain(self, inst, bb, t_in, lat, nli0, usage, final, agents, U_pre, U_post, bund, k_star, xq_named,
                 d1, info, reason):
        a = self.agent
        info["deadline_hit"] = True
        bb.event("abstain", {"reason": reason, "t": 1})
        empty = Candidate(id=new_id("O"), text="", answer=None, mode="CoT", agent="Reasoner")
        return a.finalize(inst, bb, t_in, lat, nli0, usage, empty, "Abstain", 1, "CoT", agents, U_pre, U_post,
                          bund, k_star, {"x_Q": xq_named, "x_E": bund.x_e_named, "routing": d1.to_dict(),
                                         "tree": None, "ablation": f"IMPKR-AGENT ({self.seconds:.0f} s budget)",
                                         "messages": bb.get("messages"), "budget": info})


def q_of(inst) -> str:
    return inst.question or ""
