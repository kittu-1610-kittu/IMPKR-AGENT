"""NLI: P_E = P(entailment | c, E), P_C = P(contradiction | c, E)   (Eq. 15).

Model: cross-encoder/nli-deberta-v3-base (Table V), label order
[contradiction, entailment, neutral].  A calibrated lexical NLI is used when
the model is unavailable.  NLI encoder calls are counted separately from LLM
calls (Sec. IV-E-7).
"""
from __future__ import annotations

import logging
import re
import threading

import numpy as np

from backend.core import text as T

log = logging.getLogger("impkr.nli")


def _stem(t: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > 4 and t.endswith(suf):
            return t[: -len(suf)]
    return t


class LexicalNLI:
    name = "lexical-nli"

    def predict(self, premise: str, hypothesis: str) -> tuple[float, float, float]:
        h = {_stem(t) for t in T.content_tokens(hypothesis)}
        p = {_stem(t) for t in T.content_tokens(premise)}
        if not h:
            return 0.0, 0.0, 1.0
        cov = len(h & p) / len(h)
        hn, pn = T.numbers(hypothesis), T.numbers(premise)
        num_ok = not hn or hn <= pn
        num_conflict = bool(hn) and bool(pn) and not (hn & pn) and cov >= 0.5
        neg_conflict = T.has_negation(hypothesis) != T.has_negation(premise) and cov >= 0.7
        p_c = 0.85 if (num_conflict or neg_conflict) else 0.05 + 0.1 * (1 - cov) * (cov > 0.6)
        p_e = 0.0 if p_c > 0.5 else (cov ** 1.3) * (1.0 if num_ok else 0.4)
        p_e = min(0.97, p_e)
        p_n = max(0.0, 1.0 - p_e - p_c)
        return p_e, p_c, p_n


class CrossEncoderNLI:
    name = "cross-encoder/nli-deberta-v3-base"

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
        self._lock = threading.Lock()
        id2label = getattr(self.model.model.config, "id2label", {0: "contradiction", 1: "entailment", 2: "neutral"})
        lab = {v.lower(): k for k, v in id2label.items()}
        self.ic, self.ie, self.in_ = lab.get("contradiction", 0), lab.get("entailment", 1), lab.get("neutral", 2)

    def predict_many(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float, float]]:
        if not pairs:
            return []
        with self._lock:
            logits = np.asarray(self.model.predict(pairs, convert_to_numpy=True))
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        return [(float(p[self.ie]), float(p[self.ic]), float(p[self.in_])) for p in probs]

    def predict(self, premise: str, hypothesis: str) -> tuple[float, float, float]:
        return self.predict_many([(premise, hypothesis)])[0]


class NLIScorer:
    def __init__(self, cfg):
        self.calls = 0
        use = str(cfg.dget("verification.use_nli_model", "auto")).lower()
        self.model = None
        if use in ("auto", "true"):
            try:
                self.model = CrossEncoderNLI(cfg.dget("verification.nli_model", "cross-encoder/nli-deberta-v3-base"))
            except Exception as e:
                if use == "true":
                    raise
                log.warning("NLI cross-encoder unavailable (%s) - lexical NLI", e)
        self.lexical = LexicalNLI()
        self.name = self.model.name if self.model else self.lexical.name

    @staticmethod
    def _split_doc(text: str) -> tuple[str, list[str]]:
        sents = T.sentences(text) or [text]
        if len(sents) > 1 and len(sents[0].split()) <= 8:
            return sents[0].rstrip(". "), sents[1:]
        return "", sents

    @staticmethod
    def _terms(text: str) -> dict[str, float]:
        """Claim terms with weights: named entities 2, other content words 1 (stemmed)."""
        ents = [e.lower() for e in T.entities(text) if not e.isdigit()]
        w = {e: 2.0 for e in ents}
        for t in T.content_tokens(text):
            if not any(t in e for e in ents):
                w[_stem(t)] = 1.0
        for n in T.numbers(text):
            w[n] = 2.0
        return w

    @staticmethod
    def _covered(terms: dict[str, float], text: str) -> set[str]:
        """Which claim terms appear in the text: multi-word entities and numbers by
        substring, single words by stem."""
        low = text.lower()
        stems = {_stem(t) for t in T.content_tokens(text)}
        out = set()
        for t in terms:
            if " " in t or not t.isalpha():
                if t in low:
                    out.add(t)
            elif _stem(t) in stems:
                out.add(t)
        return out

    def premises(self, claim: str, evidence_texts: list[str], k: int = 4, n_docs: int = 8,
                 max_chars: int = 600) -> list[str]:
        """Candidate premises E for Eq. (15).

        * every document whole (title-tagged), so a single document stating the whole
          claim is always tested;
        * the best single sentences;
        * a multi-hop premise from a greedy set cover of the claim's entities and words
          (the documents that jointly cover the claim, not merely the most similar ones).
        Titles are kept so the NLI model can tell documents apart (otherwise 'X directed a
        film starring D' + 'D plays Cobb' from two different films would read as one)."""
        docs, seen = [], set()
        for t in evidence_texts:
            title, sents = self._split_doc(t)
            sents = [s for s in sents if s]
            key = (title.lower(), " ".join(sents)[:120].lower())
            if sents and key not in seen:
                seen.add(key)
                docs.append((title, sents))
        if not docs:
            return [""]
        terms = self._terms(claim)
        whole = [((f"{ti}: " if ti else "") + " ".join(ss))[:max_chars] for ti, ss in docs]
        cover = [self._covered(terms, w) for w in whole]
        weight = lambda s: sum(terms[t] for t in s)
        order = sorted(range(len(docs)), key=lambda i: -weight(cover[i]))
        prem = [whole[i] for i in order[:n_docs]]
        tagged = [(f"{ti}: {s}" if ti else s) for ti, ss in docs for s in ss]
        prem += sorted(tagged, key=lambda s: -weight(self._covered(terms, s)))[:k]
        # greedy set cover for multi-hop claims
        chosen, got = [], set()
        for _ in range(3):
            best = max((i for i in range(len(docs)) if i not in chosen),
                       key=lambda i: weight(cover[i] - got), default=None)
            if best is None or weight(cover[best] - got) == 0:
                break
            chosen.append(best)
            got |= cover[best]
        if len(chosen) >= 2:
            prem.append(" ".join(whole[i][: min(450, max_chars)] for i in chosen))
            # compact form: the most covering sentence of each chosen document
            best = []
            for i in chosen:
                ti, ss = docs[i]
                s = max(ss, key=lambda x: weight(self._covered(terms, (ti or "") + " " + x)))
                best.append(f"{ti}: {s}" if ti else s)
            prem.append(" ".join(best))
        return list(dict.fromkeys(prem))

    def score(self, claim: str, evidence_texts: list[str], fast: bool = False) -> tuple[float, float, str]:
        """Return (P_E, P_C, best_premise) maximised over candidate premises.
        fast=True tests the 3 most covering documents, the 2 best sentences and the multi-hop
        premises, shortened (about a third of the encoder work; same aggregation rule)."""
        prem = (self.premises(claim, evidence_texts, k=2, n_docs=3, max_chars=400) if fast
                else self.premises(claim, evidence_texts))
        predict = (self.model.predict_many if self.model
                   else lambda pairs: [self.lexical.predict(p, h) for p, h in pairs])
        if fast and len(prem) > 2:
            # the most covering document and the multi-hop premise first; stop as soon as one
            # premise clearly entails the claim (the aggregation below would select it anyway)
            order = list(dict.fromkeys([0, len(prem) - 1] + list(range(len(prem)))))
            prem = [prem[i] for i in order]
            res = predict([(p, claim) for p in prem[:2]])
            if max(r[0] for r in res) < 0.9:
                res += predict([(p, claim) for p in prem[2:]])
            prem = prem[: len(res)]
        else:
            res = predict([(p, claim) for p in prem])
        self.calls += len(res)
        # Evidence aggregation (standard in fact verification): the claim is entailed if some
        # premise entails it; otherwise contradicted if some on-topic premise contradicts it.
        # The reported (P_E, P_C) always come from ONE premise (Eq. 15).
        i_e = int(np.argmax([r[0] for r in res]))
        if res[i_e][0] >= 0.5:
            return res[i_e][0], res[i_e][1], prem[i_e]
        on_topic = [i for i in range(len(res)) if T.overlap(claim, prem[i]) >= 0.3] or list(range(len(res)))
        i_c = max(on_topic, key=lambda i: res[i][1])
        if res[i_c][1] >= 0.5:
            return res[i_c][0], res[i_c][1], prem[i_c]
        return res[i_e][0], res[i_e][1], prem[i_e]


def declarative(question: str, answer: str) -> str:
    """Rewrite (question, answer) as a declarative claim for verification."""
    q = question.strip().rstrip("?")
    a = str(answer).strip()
    b = T.to_bool(a)
    m = re.match(r"(?i)^(is|are|was|were|do|does|did|can|could|has|have|had|will|would|should)\s+(.+)$", q)
    if m and b is not None:
        aux, body = m.group(1).lower(), m.group(2)
        name = r"(?:[A-Z][\w'\-]*(?:\s+(?:da|de|di|del|von|van|der|of|the|la|le|bin|al)(?=\s+[A-Z]))?\s?)+"
        both = re.match(rf"(?i:both|either)\s+({name}\s*and\s+{name})(.*)$", body)
        if both:                                   # "Are both X and Y Z?" -> "Both X and Y are Z."
            subj, pred = both.group(1).strip(), both.group(2).strip()
            return (f"Both {subj} {aux} {pred}" if b else f"Not both {subj} {aux} {pred}") + "."
        # split "<subject> <predicate>": a leading (article +) proper-name span, else an (article +) word
        sm = re.match(rf"((?:the |a |an )?{name})(.*)$", body) or re.match(r"((?:the |a |an )?\S+)\s+(.*)$", body, re.I)
        if sm and sm.group(2).strip():
            subj, pred = sm.group(1).strip(), sm.group(2).strip()
            return f"{subj} {aux}{'' if b else ' not'} {pred}."
        return (body if b else f"It is not true that {body}") + "."
    m = re.match(r"(?i)^(when|where) (was|is|were|did|does) (.+?)( born| founded| released| established| located| built| created| formed)?$", q)
    if m:
        prep = "in" if m.group(1).lower() == "when" or not m.group(4) else "in"
        verb = (m.group(4) or "").strip()
        return f"{m.group(3)} {m.group(2) if m.group(2) in ('was', 'is', 'were') else ''} {verb} {prep} {a}.".replace("  ", " ")
    m = re.match(r"(?i)^(?:in|on|at) (?:what|which) \w+ (was|were|is|are) (.+) (\w+)$", q)
    if m:                                       # "In what year was X born" -> "X was born in <a>"
        return f"{m.group(2)} {m.group(1).lower()} {m.group(3)} in {a}."
    m = re.match(r"(?i)^(which|what)\s+(?!is\b|are\b|was\b|were\b|did\b|does\b|do\b|has\b|have\b|can\b)(\w+)\s+(.+)$", q)
    if m:                                       # "Which magazine was started first" -> "<a> is the magazine that was ..."
        return f"{a} is the {m.group(2)} that {m.group(3)}."
    m = re.match(r"(?i)^(who|what|which)\s+(.+)$", q)
    if m:                                       # "Who directed Inception" -> "<a> directed Inception"
        return f"{a} {m.group(2)}."
    m = re.match(r"(?i)^how (many|much|old|long) (.+)$", q)
    if m:
        return f"{m.group(2)}: {a}."
    return f"{q}: {a}."
