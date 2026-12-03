"""Lightweight text utilities: tokenisation, entity spotting, answer normalisation."""
from __future__ import annotations

import re
import string
from collections import Counter

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being
this that these those it its as into than then there their they them he she his her we you your our
what which who whom whose when where why how do does did done has have had not no yes can could
would should will shall may might must also such any all each both either neither more most other
some same so too very just only own about over under again further once here i me my mine us""".split())

NEGATIONS = {"not", "no", "never", "none", "neither", "nor", "cannot", "can't", "isn't", "wasn't",
             "aren't", "weren't", "doesn't", "didn't", "don't", "won't", "false", "without"}

WORD_RE = re.compile(r"[A-Za-z0-9_]+(?:'[a-z]+)?")
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
CAP_SEQ = re.compile(r"\b([A-Z][a-zA-Z0-9'\-]*(?:\s+(?:of|the|de|von|van|and|&)?\s*[A-Z][a-zA-Z0-9'\-]*)*)")


def tokens(text: str) -> list[str]:
    return [t.lower() for t in WORD_RE.findall(text or "")]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOP and len(t) > 1]


def sentences(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    return [s.strip() for s in SENT_RE.split(text) if s.strip()]


def entities(text: str, max_n: int = 12) -> list[str]:
    """Capitalised-span entity spotting (cheap stand-in for NER / entity linking)."""
    out: list[str] = []
    for m in CAP_SEQ.finditer(text or ""):
        span = m.group(1).strip()
        if span.lower() in STOP or len(span) < 2:
            continue
        if span not in out:
            out.append(span)
        if len(out) >= max_n:
            break
    for n in NUM_RE.findall(text or ""):
        if n not in out and len(out) < max_n:
            out.append(n)
    return out


def code_identifiers(code: str, max_n: int = 20) -> list[str]:
    ids = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", code or "")
    seen: list[str] = []
    for i in ids:
        if i not in seen and i not in {"if", "for", "while", "return", "print", "def", "elif"}:
            seen.append(i)
    return seen[:max_n]


def overlap(a: str, b: str) -> float:
    """Fraction of content tokens of ``a`` covered by ``b``."""
    ta, tb = set(content_tokens(a)), set(content_tokens(b))
    if not ta:
        return 0.0
    return len(ta & tb) / len(ta)


def jaccard(a: str, b: str) -> float:
    ta, tb = set(content_tokens(a)), set(content_tokens(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def normalize_answer(s) -> str:
    """SQuAD/HotpotQA answer normalisation."""
    s = str(s if s is not None else "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)


def f1_score(pred, gold) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(p), ns / len(g)
    return 2 * pr * rc / (pr + rc)


def qa_correct(pred, gold) -> bool:
    """Correct if EM, or gold contained in a short prediction, or token-F1 >= 0.8."""
    np_, ng = normalize_answer(pred), normalize_answer(gold)
    if not np_:
        return False
    if np_ == ng:
        return True
    if ng and len(np_.split()) <= len(ng.split()) + 4 and (f" {ng} " in f" {np_} "):
        return True
    return f1_score(pred, gold) >= 0.8


def to_bool(x) -> bool | None:
    if isinstance(x, bool):
        return x
    s = normalize_answer(x)
    if s.startswith("yes") or s in {"true", "1"}:
        return True
    if s.startswith("no") or s in {"false", "0"}:
        return False
    return None


def has_negation(text: str) -> bool:
    return any(t in NEGATIONS for t in tokens(text))


def numbers(text: str) -> set[str]:
    return set(NUM_RE.findall(text or ""))


def approx_tokens(text: str) -> int:
    """Token estimate (~4 chars/token) used when the backend does not report usage."""
    return max(1, len(text or "") // 4)
