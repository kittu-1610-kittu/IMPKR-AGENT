"""Adaptive CoT / ToT reasoning (Sec. III-F).

ToT expansion  T_0 -> {T_1^1..T_1^b} -> ... -> {T_d^1..T_d^b}     (Eq. 13)
Branch score   S(T_k^j) = l_s Sup(T_k^j) + l_c Cons(T_k^j)          (Eq. 14)
Low-quality branches are pruned (keep ``tot_keep`` per level).
"""
from __future__ import annotations

import re

from backend.core import formulas as F
from backend.core import text as T
from backend.core.types import Candidate, Evidence, TaskInstance, new_id
from backend.execution import sandbox
from backend.llm.base import extract_answer, extract_code
from backend.retrieval.fusion import lexical_conflict

from . import prompts as P


def _ev_texts(evs: list[Evidence]) -> tuple[list[str], list[float]]:
    return [f"{e.title}. {e.text}" for e in evs], [e.weight or 1.0 / len(evs) for e in evs]


def normalize_final(ans, task_type: str):
    if task_type == "boolean":
        b = T.to_bool(ans)
        return "yes" if b else "no" if b is not None else str(ans)
    return ans


class ReasoningEngine:
    def __init__(self, llm, cfg):
        self.llm, self.cfg = llm, cfg
        r = cfg.dget("reasoning", {})
        self.n_cot = int(r.get("cot_candidates", 3))
        self.b = int(r.get("tot_breadth", 3))
        self.d = int(r.get("tot_depth", 2))
        self.keep = int(r.get("tot_keep", 2))
        self.ls = float(r.get("lambda_s", 0.6))
        self.lc = float(r.get("lambda_c", 0.4))

    # ================================================================ QA
    def answer(self, inst: TaskInstance, evs: list[Evidence], seed: int, focus: str = "",
               purpose: str = "reason", agent: str = "Reasoner", mode: str = "CoT",
               failed_claims: list[str] | None = None) -> Candidate:
        texts, weights = _ev_texts(evs)
        prompt = (P.refine_answer(inst.question, evs, failed_claims, inst.task_type) if failed_claims
                  else P.cot_answer(inst.question, evs, inst.task_type, focus))
        out = self.llm.generate(prompt, purpose=purpose, seed=seed,
                                meta={"kind": "answer", "question": inst.question, "evidence": texts,
                                      "weights": weights, "task_type": inst.task_type, "focus": focus})
        ans = normalize_final(extract_answer(out.text), inst.task_type)
        trace = [s for s in T.sentences(out.text.split("Answer:")[0].replace("Reasoning:", ""))]
        return Candidate(id=new_id("O"), text=out.text, answer=ans, mode=mode, agent=agent, trace=trace,
                         model_conf=out.confidence)

    def cot(self, inst, evs, seed, n: int | None = None, focus: str = "") -> list[Candidate]:
        n = n or self.n_cot
        return [self.answer(inst, evs, seed + 101 * i, focus) for i in range(n)]

    def _sup(self, thought: str, evs: list[Evidence]) -> float:
        if not evs:
            return 0.0
        mx = max(e.weight for e in evs) or 1.0
        return max(T.overlap(thought, e.title + " " + e.text) * (0.5 + 0.5 * e.weight / mx) for e in evs)

    @staticmethod
    def _cons(thought: str, path: list[str], question: str) -> float:
        if not path:
            return T.overlap(question, thought) * 0.5 + 0.5
        last = path[-1]
        ents_last = set(T.entities(last)) | set(T.entities(question))
        ents_t = set(T.entities(thought))
        continuity = 1.0 if ents_last & ents_t else T.jaccard(last, thought)
        contra = any(lexical_conflict(thought, p) for p in path)
        novelty = 0.0 if thought in path else 1.0
        return F.clip01(0.5 * continuity + 0.3 * (0.0 if contra else 1.0) + 0.2 * novelty)

    def tot(self, inst, evs, seed, emit=None) -> tuple[list[Candidate], list[dict]]:
        texts, weights = _ev_texts(evs)
        tree = [{"id": "T0", "parent": None, "text": inst.question, "depth": 0, "score": 1.0, "pruned": False}]
        frontier = [("T0", [])]
        for k in range(1, self.d + 1):
            children = []
            for pid, path in frontier:
                for j in range(self.b):
                    out = self.llm.generate(P.tot_thought(inst.question, evs, path, j), purpose="reason",
                                            seed=seed + 1000 * k + 17 * j,
                                            meta={"kind": "thought", "question": inst.question, "evidence": texts,
                                                  "weights": weights, "path": path, "branch": j})
                    thought = (out.text.strip().splitlines() or [""])[0].strip()
                    if not thought or any(c[2][-1] == thought for c in children if c[2]):
                        continue
                    sup = self._sup(thought, evs)
                    cons = self._cons(thought, path, inst.question)
                    s = F.branch_score(sup, cons, self.ls, self.lc)           # Eq. (14)
                    nid = f"T{k}_{len(tree)}"
                    node = {"id": nid, "parent": pid, "text": thought, "depth": k, "score": round(s, 4),
                            "sup": round(sup, 3), "cons": round(cons, 3), "pruned": False}
                    tree.append(node)
                    children.append((s, nid, path + [thought]))
            children.sort(key=lambda x: -x[0])
            kept = children[: self.keep]
            kept_ids = {c[1] for c in kept}
            for node in tree:
                if node["depth"] == k and node["id"] not in kept_ids:
                    node["pruned"] = True
            if emit:
                emit("tot_level", {"depth": k, "kept": len(kept), "pruned": len(children) - len(kept)})
            frontier = [(nid, path) for _, nid, path in kept] or frontier
        cands = []
        for i, (nid, path) in enumerate(frontier):
            c = self.answer(inst, evs, seed + 7 * i, focus=" ".join(path), mode="ToT",
                            agent="Reasoner")
            c.trace = path + c.trace[-1:]
            cands.append(c)
        return cands, tree

    # ============================================================= CODE
    def code_candidates(self, inst, evs, seed, n: int, tried: list[str] | None = None,
                        feedback: str = "", purpose: str = "reason", mode: str = "CoT") -> list[Candidate]:
        tried = list(tried or [])
        snippets = []
        for e in evs:
            code = e.provenance.get("code")
            if code:
                snippets.append({"name": e.title, "doc": e.text.split("\n")[0], "code": code})
        cands = []
        for i in range(n):
            if inst.task_type == "repair":
                prompt = P.repair(inst.buggy_code or "", evs, inst.language, feedback)
                meta = {"kind": "repair", "buggy_code": inst.buggy_code, "language": inst.language,
                        "evidence": [e.text for e in evs], "weights": [e.weight or e.score for e in evs],
                        "tried": tried}
            else:
                prompt = P.code_gen(inst.prompt or inst.question, evs, feedback)
                meta = {"kind": "code", "prompt": inst.prompt or inst.question, "entry_point": inst.entry_point,
                        "snippets": snippets, "tried": tried, "feedback": feedback}
            out = self.llm.generate(prompt, purpose=purpose, seed=seed + 131 * i, meta=meta)
            code = extract_code(out.text)
            if inst.task_type != "repair" and inst.prompt and inst.entry_point and \
                    not sandbox.defines(code, inst.entry_point) and inst.language == "python":
                code = inst.prompt + "\n" + code  # body-only completion
            tried.append(code)
            desc = re.search(r"(?:Patch|Approach):\s*(.+)", out.text)
            cands.append(Candidate(id=new_id("O"), text=out.text, answer=code, mode=mode, agent="Reasoner",
                                   trace=[desc.group(1)] if desc else ["generated from retrieved code knowledge"],
                                   model_conf=out.confidence))
        return cands

    def code_tot(self, inst, evs, seed, emit=None) -> tuple[list[Candidate], list[dict]]:
        """ToT over program candidates: Sup = visible-test pass rate, Cons = syntax &
        signature consistency + behavioural agreement with sibling branches."""
        tree = [{"id": "T0", "parent": None, "text": inst.entry_point or "program", "depth": 0, "score": 1.0,
                 "pruned": False}]
        tried: list[str] = []
        frontier: list[tuple[str, Candidate]] = []
        level = self.code_candidates(inst, evs, seed, self.b, tried, mode="ToT")
        for k in range(1, self.d + 1):
            scored = []
            sigs = []
            for c in level:
                rep = sandbox.evaluate_code(inst, c.answer, "visible")
                c.exec_report = rep
                sigs.append(tuple(r is True for r in rep.get("results", [])))
            for c, sig in zip(level, sigs):
                rep = c.exec_report
                sup = rep["n_pass"] / rep["n_total"] if rep.get("n_total") else (0.6 if rep.get("compiled") else 0.0)
                agree = sum(1 for s in sigs if s == sig) / len(sigs)
                ok = 1.0 if sandbox.syntax_ok(c.answer, inst.language) and sandbox.defines(c.answer, inst.entry_point) else 0.0
                cons = 0.5 * ok + 0.5 * agree
                s = F.branch_score(sup, cons, self.ls, self.lc)
                nid = f"T{k}_{len(tree)}"
                tree.append({"id": nid, "parent": frontier[0][0] if frontier else "T0",
                             "text": (c.trace[0] if c.trace else "candidate")[:120], "depth": k,
                             "score": round(s, 4), "sup": round(sup, 3), "cons": round(cons, 3), "pruned": False})
                scored.append((s, nid, c))
            scored.sort(key=lambda x: -x[0])
            kept = scored[: self.keep]
            kept_ids = {x[1] for x in kept}
            for node in tree:
                if node["depth"] == k and node["id"] not in kept_ids:
                    node["pruned"] = True
            if emit:
                emit("tot_level", {"depth": k, "kept": len(kept), "pruned": len(scored) - len(kept)})
            frontier = [(nid, c) for _, nid, c in kept]
            if k == self.d or all(c.exec_report.get("passed") for _, c in frontier):
                break
            # expand: refine failing kept branches with their test feedback
            level = []
            for _, c in frontier:
                if c.exec_report.get("passed"):
                    level.append(c)
                    continue
                fb = "; ".join(str(r) for r in c.exec_report.get("results", []) if r is not True)[:300]
                level += self.code_candidates(inst, evs, seed + 50 * k, 1, tried, fb, mode="ToT")
        return [c for _, c in frontier], tree
