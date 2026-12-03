"""Detailed, evidence-grounded explanation shown with every answer.

The short answer (a span, yes/no or one sentence) is what the claim verifier checks.  The details
around it are *quoted* sentences from the fused evidence K* - who, what, when, where and why - each
with its source, so they add context without adding unverified generated text and cost no LLM
call (a few milliseconds, well inside the 30 s response budget).
"""
from __future__ import annotations

import re

from backend.core import text as T

WHY = re.compile(r"(?i)\b(because|due to|caused?|causes|result(?:ed|s)? in|so that|in order to|leads? to|led to|"
                 r"therefore|thus|since|reason|responsible for|allows?|enables?|makes?)\b")
WHEN = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b|\b(January|February|March|April|May|June|July|August|September|"
                  r"October|November|December)\b|\b(century|decade|BC|AD|BCE|CE)\b")
EXPLAIN_Q = re.compile(r"(?i)^\s*(why|how|explain|describe|what (causes|caused|happens|is the reason))\b")
BOOL = {"yes", "no", "true", "false", "unknown"}
FACT = re.compile(r"^[^.:]{2,90}:\s*[^.:]{1,80}\.?$")       # structured "subject property: value" fact



def _answer_terms(answer) -> list[str]:
    a = str(answer or "").strip()
    if not a or a.lower().strip(".") in BOOL:
        return []
    return [t for t in T.content_tokens(a) if len(t) > 2][:8]


def build_details(question: str, answer, k_star, max_items: int = 5, max_chars: int = 1100) -> list[dict]:
    """Up to `max_items` evidence sentences that best explain the answer to `question`, most
    relevant first: [{text, title, source, url}]."""
    from backend.retrieval.fusion import query_coverage
    a_terms = _answer_terms(answer)
    explain = bool(EXPLAIN_Q.search(question or ""))
    # the question's names ("Moon", "Taj Mahal"): a detail must be about one of them or about the answer
    q_names = [[t for t in T.content_tokens(n) if len(t) > 2] for n in T.entities(question or "")]
    q_names = [n for n in q_names if n]
    cands = []
    for rank, e in enumerate(sorted(k_star or [], key=lambda x: -x.weight)[:8]):
        for i, s in enumerate(T.sentences(" ".join((e.text or "").split()))[:15]):
            s = s.strip()
            if len(s) < 30 or len(s) > 420 or s.endswith("…"):
                continue
            if explain and FACT.match(s):
                continue                                   # "X start of work period: 2010." explains nothing
            low = s.lower()
            about_q = any(all(t in low for t in n) for n in q_names)
            about_a = bool(a_terms) and all(t in low for t in a_terms)
            if q_names and not (about_q or about_a):
                continue
            score = query_coverage(question, s)
            if a_terms:
                score += 0.8 * sum(t in low for t in a_terms) / len(a_terms)
            if WHY.search(s):
                score += 0.35 if explain else 0.1
            if WHEN.search(s):
                score += 0.15
            score += 0.3 * e.weight - 0.02 * rank - 0.01 * i        # prefer strong sources and lead sentences
            if score > 0.3:
                cands.append((score, s, e))
    cands.sort(key=lambda x: -x[0])
    out, used = [], 0
    for score, s, e in cands:
        if any(T.jaccard(s, o["text"]) > 0.55 for o in out):        # same fact from two sources
            continue
        if used + len(s) > max_chars and out:
            continue
        out.append({"text": s, "title": e.title, "source": e.source,
                    "url": (e.provenance or {}).get("url"), "score": round(score, 3)})
        used += len(s)
        if len(out) >= max_items:
            break
    return out
