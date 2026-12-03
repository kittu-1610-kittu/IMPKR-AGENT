"""Offline evidence-extractive LLM simulator.

Used automatically when neither Ollama nor a CUDA GPU is available so the full
IMPKR-AGENT pipeline (routing, parallel retrieval, CoT/ToT, verification,
calibration, refinement) can run end-to-end on any laptop.

It is NOT CodeLlama: it only *extracts and recombines* retrieved evidence
(QA), *adapts* retrieved code snippets (code generation) and performs
evidence-guided mutation search (program repair). Numbers produced with it
are a functional smoke test, not a reproduction of the paper's results.
It produces the same textual formats a real model is prompted for, so all
downstream parsers are exercised identically.
"""
from __future__ import annotations

import ast
import math
import random
import re
import zlib

from backend.core import text as T

from .base import LLM, LLMOutput

WH = ("who", "whom", "whose", "what", "which", "when", "where", "how", "why")
AUX = ("is", "are", "was", "were", "do", "does", "did", "can", "could", "has", "have", "had",
       "will", "would", "should", "might", "may")


class SimulatedLLM(LLM):
    name = "offline-simulator (evidence-extractive)"
    is_simulated = True

    def _generate(self, prompt, system, temperature, top_p, max_tokens, seed, meta) -> LLMOutput:
        rng = random.Random((seed or 0) * 7919 + zlib.crc32(prompt.encode("utf-8")) % 100003)
        kind = meta.get("kind", "answer")
        fn = getattr(self, f"_k_{kind}", None)
        if fn is None:
            return LLMOutput(text="I cannot answer from the supplied evidence.", input_tokens=0,
                             output_tokens=0, confidence=0.3)
        text, conf = fn(meta, rng, temperature)
        return LLMOutput(text=text, input_tokens=0, output_tokens=0, confidence=conf)

    # ============================================================== QA ==
    @staticmethod
    def _qtype(q: str) -> str:
        ql = q.lower().strip()
        first = ql.split()[0] if ql.split() else ""
        if first in AUX:
            return "boolean"
        if re.search(r"\bhow (many|much|long|old)\b", ql):
            return "number"
        if re.search(r"\b(when|what year|which year|what date)\b", ql):
            return "date"
        if re.search(r"\b(who|whom|whose)\b", ql):
            return "person"
        if re.search(r"\bwhere\b", ql):
            return "place"
        return "entity"

    @staticmethod
    def _sent_pool(evidence: list[str], weights: list[float] | None) -> list[tuple[str, float, int, str]]:
        """(sentence, weight, doc index, doc title); the title gives pronoun-free
        context for entity linking ("He was born ..." belongs to the title entity)."""
        pool = []
        for i, ev in enumerate(evidence):
            w = weights[i] if weights and i < len(weights) else 1.0 / (i + 1)
            sents = T.sentences(ev) or [ev]
            title = ""
            if len(sents) > 1 and len(sents[0].split()) <= 7:
                title = sents[0].rstrip(".")
                sents = sents[1:]
            for s in sents:
                pool.append((s, w, i, title))
        return pool

    def _rank_sentences(self, q: str, evidence: list[str], weights, focus: str = "") -> list[tuple[str, float]]:
        pool = self._sent_pool(evidence, weights)
        qents = [e.lower() for e in T.entities(q)]
        scored = []
        seen: set[str] = set()
        for s, w, _, title in pool:
            key = T.normalize_answer(s)
            if key in seen:          # the same sentence can arrive from several sources
                continue
            seen.add(key)
            ctx = f"{title} {s}".lower()
            n_ent = sum(1 for e in qents if e in ctx)
            sc = T.overlap(q + " " + focus, s) + 0.25 * n_ent
            scored.append([s, sc * (0.6 + 0.4 * min(1.0, w * len(evidence))), n_ent, title])
        if not scored:
            return []
        # hop 1 = the sentence matching the most question entities (ties: score);
        # its title/entities are bridge entities that unlock the second hop
        hop1 = max(scored, key=lambda x: (x[2], x[1]))
        bridge = [e for e in T.entities(hop1[0]) + ([hop1[3]] if hop1[3] else [])
                  if e.lower() not in q.lower() and len(e) > 2]
        self._bridge = bridge
        for row in scored:
            if row is hop1:
                row[1] += 0.3
            elif any(b.lower() in f"{row[3]} {row[0]}".lower() for b in bridge):
                row[1] += 0.35
        scored.sort(key=lambda x: -x[1])
        return [(s, sc) for s, sc, _, _ in scored]

    def _candidates(self, q: str, ranked: list[tuple[str, float]], qtype: str) -> list[tuple[str, float]]:
        ql = q.lower()
        rel_words = [w for w in T.content_tokens(q) if not any(w in e.lower() for e in T.entities(q))]
        bridge = [b.lower() for b in getattr(self, "_bridge", [])]
        # bridge questions ("the country where ...", "the film in which ...") never answer with the bridge entity
        multi_hop = bool(re.search(r"\b(where|in which|that|whose|of the|of a|who)\b", " ".join(ql.split()[2:])))
        bridge_pen = 0.2 if multi_hop else 0.7
        date_re = (r"\b(?:\d{1,2} )?(?:January|February|March|April|May|June|July|August|September|October|"
                   r"November|December)?\s?\d{1,4}(?:,? \d{4})?\b")
        cands: dict[str, float] = {}
        numeric_seen = False
        for rank, (s, sc) in enumerate(ranked[:6]):
            spans = T.entities(s, 20)
            if qtype in ("date", "number"):
                nums = [x.strip() for x in re.findall(date_re, s)
                        if (re.search(r"\d{3,4}", x) if qtype == "date" else re.search(r"\d", x))]
                numeric_seen |= bool(nums)
                spans = nums if nums else spans
            elif qtype in ("person", "place"):
                spans = [x for x in spans if not re.search(r"\d", x)]
            toks = T.content_tokens(s)
            for sp in spans:
                sp = sp.strip(" ,.")
                if not sp or sp.lower() in ql or T.normalize_answer(sp) in T.normalize_answer(q):
                    continue
                is_num = bool(re.search(r"\d", sp))
                bonus = 1.0
                if qtype == "date" and re.search(r"\d{3,4}", sp):
                    bonus = 2.0
                elif qtype == "number" and is_num:
                    bonus = 2.0
                elif qtype in ("person", "place", "entity") and not is_num:
                    bonus = 1.2
                # proximity to a relation word of the question ("formed in X", "X is the capital")
                sp_toks = T.content_tokens(sp)
                if sp_toks and sp_toks[0] in toks:
                    i0 = toks.index(sp_toks[0])
                    near = [j for j, t in enumerate(toks) if t in rel_words or t.rstrip("s") in rel_words]
                    if any(abs(j - i0) <= 1 or abs(j - (i0 + len(sp_toks) - 1)) <= 1 for j in near):
                        bonus *= 1.5
                if qtype == "person" and len(sp.split()) >= 2:
                    bonus *= 1.3              # person names are usually multi-token
                nsp = T.normalize_answer(sp)
                if any(nsp == T.normalize_answer(b) or (nsp and nsp in T.normalize_answer(b)) for b in bridge):
                    bonus *= bridge_pen       # bridge entities lead to the answer; they are not the answer
                cands[sp] = cands.get(sp, 0.0) + (sc + 0.05) * bonus / (1 + 0.25 * rank)
        if qtype in ("date", "number") and numeric_seen:
            cands = {k: v for k, v in cands.items() if re.search(r"\d", k)}
        return sorted(cands.items(), key=lambda x: -x[1])

    def _comparison(self, q: str, ranked) -> tuple[str, float] | None:
        m = re.search(r",?\s*([A-Z][^,?]*?)\s+or\s+([A-Z][^,?]*?)\?", q)
        if not m:
            return None
        a, b = m.group(1).strip(), m.group(2).strip()
        ql = q.lower()

        def num_for(x):
            for s, _ in ranked:
                if x.lower() in s.lower():
                    nums = re.findall(r"\b(1\d{3}|20\d{2})\b", s) or re.findall(r"\b\d+(?:\.\d+)?\b", s)
                    if nums:
                        return float(nums[0])
            return None

        na, nb = num_for(a), num_for(b)
        if na is not None and nb is not None and na != nb:
            want_min = any(w in ql for w in ("first", "earlier", "older", "before", "oldest", "earliest"))
            want_max = any(w in ql for w in ("later", "younger", "more recent", "larger", "more", "taller",
                                             "higher", "longer", "bigger", "most"))
            if want_min:
                return (a if na < nb else b), 0.85
            if want_max:
                return (a if na > nb else b), 0.85
        sa = sum(sc for s, sc in ranked[:6] if a.lower() in s.lower())
        sb = sum(sc for s, sc in ranked[:6] if b.lower() in s.lower())
        return (a if sa >= sb else b), 0.6

    def _boolean(self, q: str, ranked) -> tuple[str, float]:
        ql = q.lower()
        both = re.search(r"\b(?:are|were|is|was) both (.+?) and (.+?) (\w[\w\s]*?)\?", q, re.I)
        if both:
            prop = T.content_tokens(both.group(3))
            ok = []
            for ent in (both.group(1), both.group(2)):
                sents = [s for s, _ in ranked if ent.lower().split()[0] in s.lower()]
                ok.append(any(any(p in T.tokens(s) or p.rstrip("s") in T.tokens(s) for p in prop) for s in sents))
            return ("yes" if all(ok) else "no"), 0.75
        # temporal plausibility rule (e.g. "Did Aristotle use a laptop?")
        years_q_ent, years_obj = [], []
        q_ents = [e.lower() for e in T.entities(q) if not re.fullmatch(r"\d+", e)]
        q_terms = [t for t in T.content_tokens(q) if len(t) > 3 and not any(t in e for e in q_ents)]
        for s, _ in ranked[:10]:
            sl = s.lower()
            ys = [int(y) for y in re.findall(r"\b(\d{3,4})\b", s)]
            if not ys:
                continue
            y = -ys[0] if (" bc" in sl or "bce" in sl) else ys[0]
            # the subject's lifetime must come from a sentence naming that exact entity
            if re.search(r"\b(died|born|lived|reigned)\b", sl) and any(e in sl for e in q_ents):
                years_q_ent.append(y)
            elif re.search(r"\b(invented|introduced|released|first|launched|created|discovered|built|"
                           r"published|completed|opened)\b", sl) and any(t in sl for t in q_terms + q_ents):
                years_obj.append(y)
        if years_q_ent and years_obj and re.search(r"\b(use|used|own|owned|see|saw|watch|play|read|listen|drive|fly)\b", ql):
            return ("no" if max(years_q_ent) < min(years_obj) else "yes"), 0.8
        if not ranked:
            return "no", 0.4
        best, sc = ranked[0]
        hyp = re.sub(r"^\s*(%s)\s+" % "|".join(AUX), "", q.rstrip("?"), flags=re.I)
        cov = T.overlap(hyp, " ".join(s for s, _ in ranked[:3]))
        neg = T.has_negation(" ".join(s for s, _ in ranked[:2])) != T.has_negation(hyp)
        if neg and cov > 0.4:
            return "no", 0.7
        return ("yes" if cov >= 0.5 else "no"), 0.55 + 0.3 * abs(cov - 0.5)

    def _answer_core(self, meta, rng, temperature):
        q = meta.get("question", "")
        ev = meta.get("evidence", [])
        ranked = self._rank_sentences(q, ev, meta.get("weights"), meta.get("focus", ""))
        qtype = "boolean" if meta.get("task_type") == "boolean" else self._qtype(q)
        if qtype == "boolean":
            ans, conf = self._boolean(q, ranked)
        else:
            comp = self._comparison(q, ranked)
            if comp:
                ans, conf = comp
            else:
                cands = self._candidates(q, ranked, qtype)
                if not cands:
                    return ranked, "unknown", 0.15
                top = cands[:4]
                logits = [c[1] / max(temperature, 0.05) for c in top]
                mx = max(logits)
                probs = [math.exp(x - mx) for x in logits]
                z = sum(probs)
                probs = [p / z for p in probs]
                idx = rng.choices(range(len(top)), weights=probs)[0]
                ans, conf = top[idx][0], probs[idx] * min(1.0, 0.45 + top[idx][1])
        return ranked, ans, conf

    def _k_answer(self, meta, rng, temperature):
        ranked, ans, conf = self._answer_core(meta, rng, temperature)
        steps = [s for s, _ in ranked[:2]]
        reasoning = " ".join(steps) if steps else "No relevant evidence was found."
        return f"Reasoning: {reasoning} Therefore, the answer is {ans}.\nAnswer: {ans}", float(conf)

    def _k_thought(self, meta, rng, temperature):
        q = meta.get("question", "")
        path = meta.get("path", [])
        j = int(meta.get("branch", 0))
        focus = " ".join(path[-1:])
        ranked = self._rank_sentences(q, meta.get("evidence", []), meta.get("weights"), focus)
        fresh = [(s, sc) for s, sc in ranked if s not in path]
        if not fresh:
            return "No further evidence to consider.", 0.2
        pick = fresh[min(j, len(fresh) - 1)]
        return pick[0], float(min(1.0, 0.3 + pick[1]))

    def _k_plan(self, meta, rng, temperature):
        q = meta.get("question", "")
        ents = T.entities(q)
        subs = [f"What is known about {e}?" for e in ents[:3]] or [q]
        subs.append(q)
        return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(subs)), 0.7

    def _k_decompose(self, meta, rng, temperature):
        txt = meta.get("text", "")
        txt = re.sub(r"^Reasoning:\s*", "", txt.split("\nAnswer:")[0]).strip()
        parts = [s for s in T.sentences(txt) if len(T.content_tokens(s)) >= 2]
        parts = [p for p in parts if not p.lower().startswith("therefore")]
        return "\n".join(f"- {p}" for p in parts), 0.8

    def _k_cove_q(self, meta, rng, temperature):
        claim = meta.get("claim", "")
        ents = T.entities(claim)
        if ents:
            target = ents[-1]
            q = claim.replace(target, "what", 1).rstrip(".") + "?"
        else:
            q = "Is it true that " + claim.rstrip(".") + "?"
        return f"1. {q}", 0.7

    def _k_cove_a(self, meta, rng, temperature):
        ranked = self._rank_sentences(meta.get("question", ""), meta.get("evidence", []), None)
        if not ranked:
            return "Unknown.", 0.2
        return ranked[0][0], float(min(1.0, 0.3 + ranked[0][1]))

    def _k_critique(self, meta, rng, temperature):
        ans = meta.get("answer", "")
        evidence = " ".join(meta.get("evidence", []))
        if ans and T.normalize_answer(ans) in T.normalize_answer(evidence):
            return "Critique: the answer is mentioned in the evidence. Verdict: SUPPORTED", 0.75
        return "Critique: the answer is not explicitly stated in the evidence. Verdict: UNSUPPORTED", 0.6

    def _k_judge(self, meta, rng, temperature):
        a = meta.get("a", "")
        b = " ".join(meta.get("evidence", []))
        sc = T.overlap(a, b)
        return f"Score: {sc:.2f}", sc

    # ============================================================ CODE ==
    def _k_code(self, meta, rng, temperature):
        prompt = meta.get("prompt", "")
        entry = meta.get("entry_point") or "solution"
        snippets = [s for s in meta.get("snippets", []) if s.get("code")]
        tried = set(meta.get("tried", []))
        doc = prompt
        scored = []
        for s in snippets:
            sim = T.jaccard(doc, s.get("doc", "") + " " + s.get("name", "").replace("_", " "))
            sim += 0.5 * T.overlap(entry.replace("_", " "), s.get("name", "").replace("_", " "))
            scored.append((sim, s))
        scored.sort(key=lambda x: -x[0])
        scored = [x for x in scored if x[1]["code"] not in tried] or scored
        if not scored:
            body = f"def {entry}(*args):\n    raise NotImplementedError\n"
            return f"```python\n{body}```", 0.1
        top = scored[:3]
        logits = [x[0] / max(temperature, 0.05) for x in top]
        mx = max(logits)
        probs = [math.exp(v - mx) for v in logits]
        z = sum(probs)
        idx = rng.choices(range(len(top)), weights=[p / z for p in probs])[0]
        sim, snip = top[idx]
        code = self._adapt(prompt, entry, snip["code"])
        return f"Approach: adapt {snip.get('name', 'snippet')}\n```python\n{code}\n```", float(min(1.0, 0.35 + sim))

    @staticmethod
    def _adapt(prompt: str, entry: str, snippet: str) -> str:
        """Rename the snippet's function/params to the prompt's signature."""
        header_imports = "\n".join(l for l in prompt.splitlines() if l.startswith(("import ", "from ")))
        try:
            p_tree = ast.parse(prompt + ("\n    pass\n" if prompt.rstrip().endswith(('"""', "'''", ":")) else ""))
            p_fn = next(n for n in ast.walk(p_tree) if isinstance(n, ast.FunctionDef) and n.name == entry)
            p_args = [a.arg for a in p_fn.args.args]
        except Exception:
            p_args = []
        try:
            s_tree = ast.parse(snippet)
            s_fn = next(n for n in s_tree.body if isinstance(n, ast.FunctionDef))
            s_args = [a.arg for a in s_fn.args.args]
            s_name = s_fn.name
        except Exception:
            return (header_imports + "\n" + snippet).strip()
        code = snippet
        code = re.sub(rf"\b{re.escape(s_name)}\b", entry, code)
        if len(p_args) == len(s_args):
            tmp = {a: f"__P{i}__" for i, a in enumerate(s_args)}
            for a, t in tmp.items():
                code = re.sub(rf"\b{re.escape(a)}\b", t, code)
            for i, a in enumerate(p_args):
                code = code.replace(f"__P{i}__", a)
        return (header_imports + "\n\n" + code).strip()

    # ========================================================== REPAIR ==
    OPS = [("^=", "&="), ("&=", "^="), (" ^ ", " & "), (" < ", " <= "), (" <= ", " < "), (" > ", " >= "),
           (" >= ", " > "), (" + ", " - "), (" - ", " + "), (" == ", " != "), (" != ", " == "),
           (" and ", " or "), (" or ", " and "), ("not ", "")]

    def _mutants(self, code: str, lang: str) -> list[tuple[str, str]]:
        lines = code.splitlines()
        out: list[tuple[str, str]] = []

        def add(i, new_line, desc):
            nl = lines[:i] + [new_line] + lines[i + 1:]
            out.append(("\n".join(nl), desc))

        for i, line in enumerate(lines):
            s = line.strip()
            if not s or s.startswith(("#", "//", "def ", "\"\"\"", "public ", "import ", "from ")):
                continue
            for a, b in self.OPS:
                if a in line:
                    add(i, line.replace(a, b, 1), f"L{i + 1}: '{a.strip()}' -> '{b.strip()}'")
            for m in re.finditer(r"\b(mid|i|j|k|n|lo|hi|end|start|low|high|left|right|index|len\([a-z_]+\)|[a-z_]+\.length)(?![\w(])", line):
                v = m.group(1)
                for d in ("+ 1", "- 1"):
                    nl = line[:m.start()] + f"{v} {d}" + line[m.end():]
                    add(i, nl, f"L{i + 1}: {v} -> {v} {d}")
            for m in re.finditer(r"(\w+)\((\w[\w\s%*+\-]*?),\s*(\w[\w\s%*+\-]*?)\)", line):
                nl = line[:m.start()] + f"{m.group(1)}({m.group(3)}, {m.group(2)})" + line[m.end():]
                add(i, nl, f"L{i + 1}: swap arguments of {m.group(1)}")
            m = re.match(r"(\s*)(\w+)\s*=\s*\2\s*\+\s*(.+)", line)
            if m:
                add(i, f"{m.group(1)}{m.group(2)} = max(0, {m.group(2)} + {m.group(3)})", f"L{i + 1}: clamp at 0")
            m = re.match(r"(\s*)(yield|return)\s+(\w+)\((\w+)\)\s*;?$", line)
            if m:
                add(i, f"{m.group(1)}{m.group(2)} {m.group(4)}{';' if lang == 'java' else ''}",
                    f"L{i + 1}: replace call by argument")
            m = re.match(r"(\s*)return \[\]\s*$", line)
            if m and lang == "python":
                params = re.findall(r"def \w+\((\w+)", code)
                for v in params[:1]:
                    add(i, f"{m.group(1)}return [{v}]", f"L{i + 1}: return [] -> return [{v}]")
            m = re.match(r"(\s*)return (True|False|true|false)\s*;?$", line)
            if m:
                ints = re.findall(r"\b(\w+)\s*=\s*0\b", code)
                for v in ints[:2]:
                    add(i, f"{m.group(1)}return {v} == 0{';' if lang == 'java' else ''}", f"L{i + 1}: return {v} == 0")
        seen, uniq = set(), []
        for c, d in out:
            if c in seen or c == code:
                continue
            seen.add(c)
            if lang == "python":
                try:
                    ast.parse(c)
                except SyntaxError:
                    continue
            uniq.append((c, d))
        return uniq

    def _k_repair(self, meta, rng, temperature):
        code = meta.get("buggy_code", "")
        lang = meta.get("language", "python")
        evid = meta.get("evidence", [])
        ws = meta.get("weights") or [1.0] * len(evid)
        wmax = max(ws) if ws else 1.0
        hints = " ".join(evid).lower()
        tried = set(meta.get("tried", []))
        muts = [(c, d) for c, d in self._mutants(code, lang) if c not in tried]
        if not muts:
            return f"```{lang}\n{code}\n```", 0.1
        hint_toks = set(re.findall(r"[a-z_]+|\d+|[%^&<>=+\-]+", hints))
        # fix fragments from bug-pattern evidence, weighted by that evidence's fusion weight
        frags = [(f.strip(), w / wmax) for e, w in zip(evid, ws) for f in re.findall(r"`([^`]+)`", e.lower()) if f.strip()]

        def score(c: str, d: str) -> float:
            diff_new = set(c.splitlines()) - set(code.splitlines())
            new = " ".join(diff_new).lower()
            toks = set(re.findall(r"[a-z_]+|\d+|[%^&<>=+\-]+", new))
            sc = len(toks & hint_toks) / (len(toks) + 1)
            sc += max((2.0 * w for f, w in frags if f in new), default=0.0)
            return sc + rng.random() * 0.05

        ranked = sorted(muts, key=lambda x: -score(*x))
        best, desc = ranked[0]
        conf = min(0.95, 0.3 + score(best, desc) / 3)
        return f"Patch: {desc}\n```{lang}\n{best}\n```", float(conf)
