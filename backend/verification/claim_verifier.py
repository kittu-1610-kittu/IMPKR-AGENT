"""Claim-level verification (Sec. III-G, Algorithm 2 lines 2-9).

C_i = Gamma(O_i)                     atomic claim decomposition
q_j^v = Gamma_v(c_j), E_j^v = R(q_j^v) CoVe verification questions + claim-specific retrieval
(S_KG, S_CoVe, P_E, P_C) = Verify(c_j, E_j^v, G_t)
Status(c) Eq. (16), s(c) Eq. (17), V_i Eq. (18), R(O_i) Eq. (19)
"""
from __future__ import annotations

import builtins
import re

from backend.core import formulas as F
from backend.core import text as T
from backend.core.types import Candidate, Claim, Evidence, TaskInstance, new_id
from backend.execution import sandbox
from backend.llm.base import extract_answer, extract_list
from backend.reasoning import prompts as P

from .nli import NLIScorer, declarative


class ClaimVerifier:
    def __init__(self, llm, kb, retriever, cfg):
        self.llm, self.kb, self.retriever, self.cfg = llm, kb, retriever, cfg
        v = cfg.dget("verification", {})
        self.tau_E = float(v.get("tau_E", 0.7))
        self.tau_C = float(v.get("tau_C", 0.7))
        w = v.get("support_weights", {})
        self.a, self.b, self.g, self.d = (float(w.get(k, x)) for k, x in
                                          (("alpha", 0.3), ("beta", 0.3), ("gamma", 0.4), ("delta", 0.5)))
        self.n_cove = int(v.get("cove_questions_per_claim", 2))
        self.max_claims = int(v.get("max_claims", 8))
        self.nli = NLIScorer(cfg)

    # ------------------------------------------------------- Gamma(O_i)
    def decompose(self, inst: TaskInstance, cand: Candidate, seed: int) -> list[Claim]:
        if inst.task_type in ("codegen", "repair"):
            return self._code_claims(inst, cand)
        claims: list[Claim] = []
        reasoning = cand.text.split("Answer:")[0]
        out = self.llm.generate(P.decompose(reasoning), purpose="verify", seed=seed,
                                meta={"kind": "decompose", "text": cand.text})
        seen: set[str] = set()
        for c in extract_list(out.text):
            # claims must be about the world: "The evidence (also) includes the information that X" -> "X";
            # statements about the question or the evidence itself are not factual claims
            c = re.sub(r"(?i)^(the )?evidence (also )?(includes|states|shows|says|mentions|indicates)( the information)?( that)?\s*", "", c).strip()
            # citation markers are not part of the fact: ", as per [6]", "(see [2])", "[1, 3]"
            c = re.sub(r"(?i),?\s*\(?\s*(as (?:per|stated in|mentioned in|shown in|seen in|given in)|according to|"
                       r"see|per|from|cf\.?)\s*(evidence\s*)?\[\d+(?:\s*,\s*\d+)*\]\)?", "", c)
            c = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", c)
            c = re.sub(r"(?i),?\s*as (?:stated|mentioned|shown|seen|given) in\s*\.?$", ".", c).strip()  # orphaned remainder
            if not c or re.match(r"(?i)^(the )?(question|evidence|passage|context)\b", c):
                continue
            c = c[0].upper() + c[1:]
            key = T.normalize_answer(c)
            # the final answer is verified as its own claim; skip conclusion restatements
            if key in seen or re.match(r"(?i)^\s*(therefore|thus|so|hence|in conclusion)\b|^\s*(the )?(final )?answer\b", c):
                continue
            seen.add(key)
            claims.append(Claim(id=new_id("c"), text=c, kind="reasoning"))
            if len(claims) >= self.max_claims - 1:
                break
        if cand.answer not in (None, "", "unknown"):
            claims.append(Claim(id=new_id("c"), text=declarative(inst.question, cand.answer), kind="answer"))
        return claims

    def _code_claims(self, inst: TaskInstance, cand: Candidate) -> list[Claim]:
        code = cand.answer or ""
        claims = [Claim(id=new_id("c"), text=f"The program is syntactically valid {inst.language}.", kind="code:syntax")]
        if inst.entry_point:
            claims.append(Claim(id=new_id("c"), text=f"The program defines `{inst.entry_point}` with the requested signature.",
                                kind="code:signature"))
        for t in sandbox.visible_tests(inst)[:5]:
            claims.append(Claim(id=new_id("c"), text=f"Behaviour: {t.replace('assert ', '').strip()}", kind="code:test"))
        if inst.language == "java":
            claims.append(Claim(id=new_id("c"), text=f"Behaviour: the regression tests for {inst.meta.get('class_name')} pass.",
                                kind="code:test"))
        calls = self._external_calls(code)[:4]
        if calls:
            claims.append(Claim(id=new_id("c"), text=f"The program uses valid APIs: {', '.join(calls)}.", kind="code:api"))
        return claims

    @staticmethod
    def _external_calls(code: str) -> list[str]:
        defined = set(re.findall(r"\b(?:def|class)\s+(\w+)", code))
        defined |= set(re.findall(r"\b(?:public|private|protected|static)[\w<>\[\]\s]*?\s(\w+)\s*\(", code))
        calls = re.findall(r"\b([A-Za-z_][\w.]*)\s*\(", code)
        kw = {"if", "for", "while", "return", "elif", "switch", "catch", "new", "print", "yield", "not", "and", "or", "in"}
        out = []
        for c in calls:
            base = c.split(".")[-1]
            if c in defined or base in defined or c in kw or c in out:
                continue
            out.append(c)
        return out

    # ------------------------------------------- Algorithm 2, line 4
    @staticmethod
    def cloze_target(claim: str) -> str | None:
        """The claim's key value to hide: its last named entity or number that is not the
        subject (so the verification question targets what the claim asserts)."""
        spans = [e for e in T.entities(claim, 20)]
        if len(spans) < 2:
            nums = list(T.numbers(claim))
            return nums[-1] if nums and claim.strip().split()[0] not in nums else None
        subject = spans[0]
        for s in reversed(spans):
            if s != subject and s.lower() not in subject.lower() and len(s) > 1:
                return s
        return None

    def verification_question(self, claim: Claim, inst: TaskInstance, seed: int, j: int) -> str:
        """q_j^v = Gamma_v(c_j). Answer claim: the original question itself (factored
        re-answering). Other claims: a cloze question that blanks the claim's key value;
        if the claim has none, the LLM writes a direct factual question."""
        if claim.kind == "answer" and j == 0:
            return inst.question
        target = self.cloze_target(claim.text) if j == 0 else None
        if target:
            return claim.text.replace(target, "___", 1)
        out = self.llm.generate(P.cove_question(claim.text), purpose="verify", seed=seed + j,
                                meta={"kind": "cove_q", "claim": claim.text})
        return (extract_list(out.text) or [out.text.strip()])[0][:300]

    def claim_evidence(self, q_v: str, claim: Claim, k_star: list[Evidence], inst: TaskInstance) -> list[Evidence]:
        """E_j^v <- R(q_j^v): evidence retrieved for the verification question, plus the
        fused evidence K* most related to the claim."""
        # local sources (fast); live Web/Wikidata evidence from the main retrieval is already in K*.
        # E_j^v is ranked by relevance to the verification question and the claim, NOT by origin:
        # otherwise irrelevant local hits push the live evidence out of the CoVe prompt.
        from backend.retrieval.fusion import query_coverage
        b = self.retriever.retrieve(q_v, inst.task_type, sources=("vector", "relational", "kg"), strategy="parallel")
        seen, pool = set(), []
        for e in list(k_star) + b.k_star[:6]:
            if e.text not in seen:
                seen.add(e.text)
                pool.append(e)
        def rel(e):
            txt = f"{e.title} {e.text}"
            return max(query_coverage(q_v, txt), query_coverage(claim.text, txt)) + 0.05 * (e in k_star)
        return sorted(pool, key=lambda e: -rel(e))[:10]

    # ------------------------------------------------------------ verify
    def verify_claim(self, claim: Claim, inst: TaskInstance, cand: Candidate, k_star: list[Evidence],
                     seed: int, deep: bool) -> Claim:
        """(S_KG, S_CoVe, P_E, P_C) <- Verify(c_j, E_j^v, G_t); Status (Eq. 16); s(c) (Eq. 17)."""
        if claim.kind.startswith("code:"):
            return self._verify_code_claim(claim, inst, cand)
        n_q = self.n_cove if deep else 1            # the Verifier agent adds verification questions
        p_es, p_cs, coves, evs_all = [], [], [], []
        for j in range(n_q):
            q_v = self.verification_question(claim, inst, seed, j)
            evs = self.claim_evidence(q_v, claim, k_star, inst)
            evs_all += evs
            texts = [f"{e.title}. {e.text}" for e in evs]
            # Eq. (15): P_E = P(entailment | c, E), P_C = P(contradiction | c, E)
            p_e, p_c, _ = self.nli.score(claim.text, texts)
            p_es.append(p_e)
            p_cs.append(p_c)
            # CoVe: answer q_v independently (the answering step never sees the claim)
            if claim.kind == "answer" and j == 0:
                s, a = self._reanswer_agreement(inst, cand, evs, seed)
            elif "___" in q_v:
                # cloze CoVe: fill the blank independently, compare with the hidden value
                target = self.cloze_target(claim.text)
                a_out = self.llm.generate(P.cove_cloze(q_v, evs), purpose="verify", seed=seed + 50 + j,
                                          meta={"kind": "cove_a", "question": q_v, "evidence": texts})
                a = extract_answer("Answer: " + a_out.text.strip().splitlines()[0] if a_out.text.strip() else "")
                filled = q_v.replace("___", a, 1)
                if T.qa_correct(a, target) or T.qa_correct(target, a) or \
                        (T.normalize_answer(target) and T.normalize_answer(target) in T.normalize_answer(a)):
                    s = 1.0
                elif T.normalize_answer(a) in ("unknown", ""):
                    s = 0.0
                else:   # a different value: does the independently filled sentence still entail the claim?
                    s, c_c, _ = self.nli.score(claim.text, [filled])
                    p_cs[-1] = max(p_cs[-1], c_c) if c_c >= self.tau_C else p_cs[-1]
            else:
                a_out = self.llm.generate(P.cove_answer(q_v, evs), purpose="verify", seed=seed + 50 + j,
                                          meta={"kind": "cove_a", "question": q_v, "evidence": texts})
                a = a_out.text.strip()
                s, _, _ = self.nli.score(claim.text, [f"{q_v} {a}"])
            coves.append(s)
            claim.cove_questions.append({"q": q_v, "a": a[:240], "consistency": round(s, 3)})
        P_E, P_C = max(p_es), max(p_cs)
        s_kg, _path, kg_contra = self.kb.kg.support(claim.text)                       # S_KG
        s_cove = sum(coves) / len(coves)                                                # S_CoVe
        claim.p_e, claim.p_c = round(P_E, 4), round(P_C, 4)
        claim.status = F.claim_status(P_E, P_C, self.tau_E, self.tau_C)                # Eq. (16)
        claim.s_kg, claim.s_cove, claim.s_nli = round(s_kg, 4), round(s_cove, 4), round(P_E, 4)
        claim.i_contra = int(claim.status == "C" or kg_contra)                         # I_contra
        claim.support = round(F.claim_support(s_kg, s_cove, P_E, claim.i_contra,
                                              self.a, self.b, self.g, self.d), 4)     # Eq. (17)
        claim.evidence_ids = [e.id for e in evs_all if T.overlap(claim.text, e.text) > 0.3][:5]
        if claim.status == "C":
            claim.failure = "contradiction"
        elif claim.status == "U":
            claim.failure = "no-evidence" if max(P_E, s_kg) < 0.3 else "low-confidence"
        return claim

    def _reanswer_agreement(self, inst: TaskInstance, cand: Candidate, evidence: list[Evidence], seed: int):
        texts = [f"{e.title}. {e.text}" for e in evidence]
        out = self.llm.generate(P.cot_answer(inst.question, evidence, inst.task_type), purpose="verify",
                                seed=seed + 211, meta={"kind": "answer", "question": inst.question, "evidence": texts,
                                                       "weights": [e.weight or 1 / max(1, len(evidence)) for e in evidence],
                                                       "task_type": inst.task_type})
        ans = extract_answer(out.text)
        if inst.task_type == "boolean":
            ok = T.to_bool(ans) is not None and T.to_bool(ans) == T.to_bool(cand.answer)
        else:
            ok = T.qa_correct(ans, cand.answer) or T.qa_correct(cand.answer, ans)
        return (1.0 if ok else 0.0), f"independent answer: {ans}"

    def _verify_code_claim(self, claim: Claim, inst: TaskInstance, cand: Candidate) -> Claim:
        code = cand.answer or ""
        kind = claim.kind
        if kind == "code:syntax":
            ok = sandbox.syntax_ok(code, inst.language)
            p_e, p_c, s_kg = (0.99, 0.0, 1.0) if ok else (0.0, 0.99, 0.0)
        elif kind == "code:signature":
            ok = sandbox.defines(code, inst.entry_point) if inst.language == "python" else (inst.entry_point or "") in code
            p_e, p_c, s_kg = (0.97, 0.0, 1.0) if ok else (0.0, 0.95, 0.0)
        elif kind == "code:test":
            if not cand.exec_report or "results" not in cand.exec_report:
                cand.exec_report = sandbox.evaluate_code(inst, code, "visible")
            tests = sandbox.visible_tests(inst)
            idx = next((i for i, t in enumerate(tests) if t.replace("assert ", "").strip() in claim.text), None)
            res = cand.exec_report.get("results", [])
            if idx is not None and idx < len(res):
                ok = res[idx] is True
            else:
                ok = cand.exec_report.get("passed")
            if ok is None:   # cannot execute (e.g. no JDK): unresolved
                p_e, p_c, s_kg = 0.5, 0.1, 0.5
            else:
                p_e, p_c, s_kg = (0.98, 0.0, 0.8) if ok else (0.02, 0.95, 0.2)
            if not ok and idx is not None and idx < len(res):
                claim.cove_questions.append({"q": "execute test", "a": str(res[idx])[:200], "consistency": 0.0})
        else:  # code:api - external calls must be builtins, imported modules or KG-known APIs
            calls = self._external_calls(code)[:6]
            imported = set(re.findall(r"^\s*(?:import|from)\s+(\w+)", code, re.M)) | \
                set(re.findall(r"import\s+\w+\s+as\s+(\w+)", code))
            known = sum(1 for c in calls if hasattr(builtins, c) or c.split(".")[0] in imported
                        or self.kb.kg.link_entities([c]))
            frac = known / len(calls) if calls else 1.0
            p_e, p_c, s_kg = 0.72 + 0.25 * frac, 0.0, frac
        claim.p_e, claim.p_c, claim.s_kg, claim.s_nli = round(p_e, 4), round(p_c, 4), round(s_kg, 4), round(p_e, 4)
        claim.s_cove = round(p_e, 4)  # re-execution consistency
        claim.status = F.claim_status(p_e, p_c, self.tau_E, self.tau_C)
        claim.i_contra = int(claim.status == "C")
        claim.support = round(F.claim_support(s_kg, claim.s_cove, p_e, claim.i_contra, self.a, self.b, self.g, self.d), 4)
        if claim.status == "C":
            claim.failure = "contradiction"
        elif claim.status == "U":
            claim.failure = "low-confidence"
        return claim

    def verify(self, inst: TaskInstance, cand: Candidate, k_star: list[Evidence], seed: int,
               deep: bool = True) -> Candidate:
        if inst.task_type in ("codegen", "repair") and (not cand.exec_report or "results" not in cand.exec_report):
            cand.exec_report = sandbox.evaluate_code(inst, cand.answer or "", "visible")
        cand.claims = [self.verify_claim(c, inst, cand, k_star, seed + 13 * i, deep)
                       for i, c in enumerate(self.decompose(inst, cand, seed))]
        cand.V = F.verification_score([c.support for c in cand.claims])           # Eq. (18)
        cand.R = F.claim_risk([c.status for c in cand.claims])                    # Eq. (19)
        return cand


def failed_claims(cand: Candidate) -> list[Claim]:
    """C_fail = {c_j : Status(c_j) in {C, U}}."""
    return [c for c in cand.claims if c.status in ("C", "U")]


def refinement_query(claim: Claim, question: str) -> str:
    """Eq. (25): q_j^r = Gamma_r(c_j, F_j) - failure-type specific reformulation."""
    ents = " ".join(T.entities(claim.text)[:4])
    if claim.failure == "contradiction":
        return f"{ents} {claim.text} correct fact"
    if claim.failure == "no-evidence":
        core = " ".join(T.content_tokens(claim.text)[:8])
        return f"{ents} {core}".strip() or question
    return f"{question} {ents}".strip()
