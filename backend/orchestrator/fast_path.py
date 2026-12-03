"""Fast path: sub-second evidence-grounded answers for factoid questions.

Why it exists
-------------
The manuscript reports ~980 ms per query, a hardware-dependent figure (Sec. V notes that
latency depends on "hardware, implementation, batching").  On a laptop CPU without a GPU a
single CodeLlama-13B-Instruct call takes ~10 s, so no answer that needs CodeLlama can meet
that budget.  The fast path keeps the IMPKR-AGENT control logic and replaces only the
generator:

  Algorithm 1   x_Q, U_pre, pi_pre -> parallel retrieval, Sync, x_E, Fuse -> K*  (unchanged)
                U_post, pi_post are computed and reported (unchanged)
                O_i <- extractive reader over K*  (instead of CoT/ToT with CodeLlama)
  Algorithm 2   C_i = {answer claim}; P_E, P_C (Eq. 15, DeBERTa NLI), S_KG (G_t),
                S_CoVe = factored re-answering on HELD-OUT evidence (the source of the
                answer is removed and the question is answered again),
                Status (16), s(c) (17), V (18), R (19), r (20), c_hat (21), T (22),
                band (23), Accept (24) with the guardrail Pi_G      (unchanged formulas)

If Accept(O_i) = 0, nothing is returned from here: the question escalates to the full
pipeline (CodeLlama, CoT/ToT, multi-agent reasoning, targeted refinement, abstention).
So the fast path can only make answering faster; it never lowers the acceptance bar.
"""
from __future__ import annotations

import re
import time

from backend.core import formulas as F
from backend.core import text as T
from backend.core.types import Candidate, Claim, new_id
from backend.llm import track
from backend.reasoning.reader import ExtractiveReader
from backend.retrieval.fusion import query_coverage
from backend.verification.nli import declarative

from .routing import query_features

# factoid questions whose answer is a short span of the evidence
FACTOID = re.compile(r"(?i)^\s*(who|whom|whose|what|which|when|where|how (many|much|old|long|tall|far|big|large)|"
                     r"in (what|which)|on (what|which)|at (what|which)|name)\b")
NON_FACTOID = re.compile(r"(?i)\b(why|explain|describe|compare|difference between|how (do|does|did|can|to|is|are)|"
                         r"write|code|program|function|opinion|should i|summari[sz]e|list all)\b")
PRESENT = re.compile(r"(?i)\b(is|are|current|currently|now|present|today|incumbent|serving)\b")
ENDED = re.compile(r"(?i)\(\s*(?:from [^)]*?)?until \d{4}")


def same_answer(a: str, b: str) -> bool:
    if not a or not b:
        return False
    return T.qa_correct(a, b) or T.qa_correct(b, a)


class FastPath:
    def __init__(self, agent, cfg):
        fp = cfg.dget("fast_path", {}) or {}
        self.agent = agent
        self.enabled = bool(fp.get("enabled", True))
        self.reader = ExtractiveReader(fp.get("reader_model", "deepset/tinyroberta-squad2"),
                                       int(fp.get("max_seq_len", 256)), quantize=bool(fp.get("quantize", True)))
        self.max_chunks = int(fp.get("max_chunks", 10))
        self.chunk_words = int(fp.get("chunk_words", 60))
        self.min_p = float(fp.get("min_span_prob", 0.1))
        self.ext_wait_s = float(fp.get("external_wait_s", 3.0))
        self.nli_docs = int(fp.get("nli_evidence", 6))

    # ------------------------------------------------------------ routing
    def applicable(self, inst) -> bool:
        q = inst.question or ""
        return (inst.task_type == "qa" and len(q) < 300 and bool(FACTOID.search(q))
                and not NON_FACTOID.search(q))

    def warm(self) -> None:
        """Load the reader and run each encoder once so the first question is not slowed down."""
        self.reader.load()
        self.reader.read("warm up", ["warm up passage"])
        self.agent.verifier.nli.score("warm up.", ["warm up passage."], fast=True)

    # ------------------------------------------------------------- reader
    def chunks(self, q: str, k_star, limit: int | None = None) -> list[tuple]:
        """Passages for the reader, as (evidence items, text):
        * each evidence item split into sentence windows of at most `chunk_words` words (title
          kept), the most question-relevant windows first;
        * up to 3 bridge passages for multi-hop questions: a top window joined with the best
          window of a document whose title (the bridge entity) it mentions, e.g.
          "Colosseum: ... in the centre of Rome" + "Rome: ... on the Tiber"."""
        wins = []
        for e in k_star:
            sents = T.sentences(e.text) or [e.text]
            win, n = [], 0
            for s in sents:
                w = len(s.split())
                if win and n + w > self.chunk_words:
                    wins.append((e, " ".join(win)))
                    win, n = [], 0
                win.append(s)
                n += w
            if win:
                wins.append((e, " ".join(win)))
        scored = []
        for i, (e, txt) in enumerate(wins):
            body = txt if (not e.title or txt.startswith(e.title)) else f"{e.title}: {txt}"
            scored.append((query_coverage(q, body) + 0.25 * e.weight, -i, e, body))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        best_of = {}
        for s, _, e, body in scored:                       # best window of each document title
            best_of.setdefault(e.title.lower(), (e, body))
        bridges = []
        for s, _, e, body in scored[:4]:
            low = body.lower()
            for title, (e2, body2) in best_of.items():
                if len(bridges) >= 3:
                    break
                if title and title != e.title.lower() and len(title) > 3 and title not in q.lower() \
                        and re.search(rf"\b{re.escape(title)}\b", low):
                    bridges.append(([e, e2], f"{body} {body2}"))
        n = limit or self.max_chunks
        single = [([e], body) for _, _, e, body in scored[: max(1, n - len(bridges))]]
        return single + bridges

    @staticmethod
    def ended(es, body: str) -> bool:
        """Evidence describing a fact whose validity interval has ended (t_e set, Eq. 12)."""
        return any((e.provenance or {}).get("valid_to") for e in es) or bool(ENDED.search(body))

    @classmethod
    def aggregate(cls, outs: list[dict], chunks: list[tuple], min_p: float, answerable_only: bool,
                  present: bool = False) -> list[dict]:
        """Group equivalent spans across passages; mass = sum of p * (0.5 + 0.5 w/w_max).
        For present-tense questions, spans from facts whose validity has ended weigh 0.2x."""
        w_max = max((e.weight for es, _ in chunks for e in es), default=1.0) or 1.0
        groups: list[dict] = []
        for o in outs:
            if not o["text"] or o["p"] < (min_p if answerable_only else 0.0):
                continue
            if answerable_only and o["p"] <= o["p_null"]:
                continue
            es, body = chunks[o["i"]]
            w = max(e.weight for e in es)
            m = o["p"] * (0.5 + 0.5 * w / w_max)
            if present and cls.ended(es, body):
                m *= 0.2
            g = next((g for g in groups if same_answer(g["answer"], o["text"])), None)
            if g is None:
                g = {"answer": o["text"], "mass": 0.0, "p": 0.0, "members": []}
                groups.append(g)
            g["mass"] += m
            g["members"].append(o)
            if o["p"] > g["p"]:
                g["p"], g["answer"] = o["p"], o["text"]
        groups.sort(key=lambda g: -g["mass"])
        return groups

    # ---------------------------------------------------------------- run
    def run(self, inst, bb, seed: int, t_in: float):
        a = self.agent
        q = inst.question
        lat = {"retrieval": 0.0, "reason": 0.0, "verify": 0.0, "refine": 0.0}
        nli0 = a.verifier.nli.calls
        t_fast = time.perf_counter()
        with track() as usage:
            bb.event("query", {"question": q, "task_type": inst.task_type, "dataset": inst.dataset,
                               "ablation": "IMPKR-AGENT (fast path)", "llm": f"extractive reader {self.reader.name}",
                               "fast": True})
            # Algorithm 1, lines 1-3
            x_q, xq_named = query_features(q, inst.task_type, a.kb.kg)
            U_pre = a.router.u_pre(x_q)
            d0 = a.router.pi_pre(x_q, U_pre)
            bb.event("routing_pre", {"x_Q": xq_named, "U_pre": U_pre, "A0": d0.agents, "M0": d0.mode,
                                     "condition": d0.condition})
            # lines 4-7: parallel retrieval, Sync, x_E, Fuse
            bb.event("agent_start", {"agent": "Retriever"})
            t = time.perf_counter()
            bund = a.retriever.retrieve(q, inst.task_type, strategy="parallel", external=True,
                                        ext_wait_s=self.ext_wait_s)
            lat["retrieval"] = (time.perf_counter() - t) * 1000
            k_star = bund.k_star
            a.emit_evidence(bb, bund, k_star)
            # lines 6, 8-14: U_post and pi_post are computed and reported
            U_post = a.router.u_post(bund.x_e)
            d1 = a.router.pi_post(d0, U_post, bund.x_e_named)
            agents = ["Retriever", "Reader", "Claim verification"]
            bb.event("routing_post", {"x_E": bund.x_e_named, "U_post": U_post, "tau_U": a.router.tau_U,
                                      **d1.to_dict(), "routed_mode": d1.mode, "routed_agents": d1.agents,
                                      "mode": "Fast", "agents": agents,
                                      "condition": f"{d1.condition}; fast path: extractive reading of K*"})

            # O_i <- extractive reader over K*
            t = time.perf_counter()
            chunks = self.chunks(q, k_star)
            outs = self.reader.read(q, [c for _, c in chunks])
            now = bool(PRESENT.search(q))
            groups = self.aggregate(outs, chunks, self.min_p, True, now)
            lat["reason"] = (time.perf_counter() - t) * 1000
            # kept for an escalation: the budgeted pipeline reuses this retrieval and reading
            bb.set("fast_state", {"bund": bund, "k_star": k_star, "groups": groups, "lat": dict(lat)})
            if not groups:
                return self._escalate(bb, t_fast, ["the evidence does not contain an answer span"], None, lat)
            best = groups[0]
            ans = best["answer"]
            total_mass = sum(g["mass"] for g in groups)
            A = best["mass"] / total_mass                      # agreement among evidence readers
            M = best["p"]                                      # reader probability of the span
            top = max(best["members"], key=lambda o: o["p"])
            comps, src_text = chunks[top["i"]]
            # the source of the answer: the evidence item whose text contains the extracted span
            src = next((e for e in comps if T.normalize_answer(ans) in T.normalize_answer(f"{e.title} {e.text}")),
                       comps[-1])
            cand = Candidate(id=new_id("o"), text=f"{src_text}\nAnswer: {ans}", answer=ans, mode="Fast",
                             agent="Reader", model_conf=round(M, 4), agreement=round(A, 4))
            bb.event("fast_read", {"reader": self.reader.name, "passages": len(chunks),
                                   "bridges": sum(1 for es, _ in chunks if len(es) > 1),
                                   "candidates": [{"answer": g["answer"], "mass": round(g["mass"], 4),
                                                   "p": round(g["p"], 4), "support": len(g["members"])}
                                                  for g in groups[:5]],
                                   "source": src.title, "A": A, "M": M})
            bb.event("verification_start", {"t": 1, "candidate": cand.id, "answer": ans})

            # Algorithm 2, lines 2-9 for the answer claim
            t = time.perf_counter()
            claim = Claim(id=new_id("c"), text=declarative(q, ans), kind="answer")
            ranked = sorted(k_star, key=lambda e: -max(query_coverage(claim.text, f"{e.title} {e.text}"),
                                                       query_coverage(q, f"{e.title} {e.text}")))
            texts = [f"{e.title}. {e.text}" for e in ranked[: self.nli_docs]]
            P_E, P_C, _prem = a.verifier.nli.score(claim.text, texts, fast=True)          # Eq. (15)
            s_kg, _path, kg_contra = a.kb.kg.support(claim.text)                          # S_KG
            # factored CoVe: answer the question again, independently, from the evidence WITHOUT the
            # item the answer was extracted from, and compare (the draft answer is never shown)
            held_ev = [e for e in k_star if e.id != src.id]
            held_chunks = self.chunks(q, held_ev, limit=6)
            held_outs = self.reader.read(q, [c for _, c in held_chunks]) if held_chunks else []
            alt = (self.aggregate(held_outs, held_chunks, self.min_p, True, now)
                   or self.aggregate(held_outs, held_chunks, self.min_p, False, now))
            alt_ans = alt[0]["answer"] if alt else ""
            s_cove = 1.0 if same_answer(alt_ans, ans) else 0.0                             # S_CoVe
            claim.cove_questions.append({"q": q, "a": f"independent answer from other sources: {alt_ans or 'none'}",
                                         "consistency": s_cove})
            claim.p_e, claim.p_c = round(P_E, 4), round(P_C, 4)
            claim.status = F.claim_status(P_E, P_C, a.verifier.tau_E, a.verifier.tau_C)  # Eq. (16)
            claim.s_kg, claim.s_cove, claim.s_nli = round(s_kg, 4), s_cove, round(P_E, 4)
            claim.i_contra = int(claim.status == "C" or kg_contra)
            v = a.verifier
            claim.support = round(F.claim_support(s_kg, s_cove, P_E, claim.i_contra, v.a, v.b, v.g, v.d), 4)  # (17)
            claim.evidence_ids = [src.id]
            if claim.status == "C":
                claim.failure = "contradiction"
            elif claim.status == "U":
                claim.failure = "no-evidence" if max(P_E, s_kg) < 0.3 else "low-confidence"
            cand.claims = [claim]
            cand.V = F.verification_score([claim.support])                                # Eq. (18)
            cand.R = F.claim_risk([claim.status])                                         # Eq. (19)
            a.controller.assess(inst, cand, inst.dataset)                                 # Eqs. (20)-(23), Pi_G
            accepted = a.controller.accept(cand)                                          # Eq. (24)
            lat["verify"] = (time.perf_counter() - t) * 1000
            bb.add("verification", {"t": 1, "V": cand.V, "R": cand.R, "c_hat": cand.c_hat, "G": cand.guard})
            a.emit_check(bb, 1, cand, accepted, inst.dataset)
            if not accepted:
                reasons = [k for k, ok in {"V >= tau_V": cand.V >= a.controller.tau_V,
                                           "c_hat >= tau_c": cand.c_hat >= a.controller.tau_c,
                                           "R <= tau_R": cand.R <= a.controller.tau_R,
                                           "Pi_G = 1": cand.guard == 1}.items() if not ok]
                reasons += cand.exec_report.get("guardrail", [])
                return self._escalate(bb, t_fast, reasons, ans, lat)
            bb.set("K_star", [e.to_dict() for e in k_star])
            bb.set("O", [{"id": cand.id, "answer": ans, "agreement": A, "M": M}])

        return a.finalize(inst, bb, t_in, lat, nli0, usage, cand, "Accept", 1, "Fast", agents, U_pre, U_post,
                          bund, k_star,
                          {"x_Q": xq_named, "x_E": bund.x_e_named,
                           "routing": {**d1.to_dict(), "fast_path": True, "routed_mode": d1.mode},
                           "tree": None, "ablation": "IMPKR-AGENT (fast path)", "messages": bb.get("messages"),
                           "reader": self.reader.name})

    @staticmethod
    def _escalate(bb, t_fast, reasons, answer, lat):
        ms = round((time.perf_counter() - t_fast) * 1000, 1)
        bb.set("fast_attempt_ms", ms)
        bb.event("escalate", {"reasons": reasons, "fast_answer": answer, "fast_ms": ms,
                              "parts_ms": {k: round(v, 1) for k, v in lat.items() if v},
                              "message": "Fast path not confident enough: running the full CodeLlama pipeline"})
        return None
