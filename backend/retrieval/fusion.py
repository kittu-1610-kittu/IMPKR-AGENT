"""Evidence synchronisation (K+ = Sync(...)), evidence features x_E (Eq. 6),
scoring (Eq. 10) and softmax fusion (Eq. 11) -> K*."""
from __future__ import annotations

import math
import re
from datetime import date
from itertools import combinations

import numpy as np

from backend.core import formulas as F
from backend.core import text as T
from backend.core.types import Evidence


def _age_days(updated: str | None) -> float:
    if not updated:
        return 365.0
    try:
        y, m, d = (int(x) for x in str(updated)[:10].split("-"))
        return max(0.0, (date.today() - date(y, m, d)).days)
    except Exception:
        return 365.0


def lexical_conflict(a: str, b: str) -> bool:
    """Cheap contradiction detector for cross-source conflict X_E."""
    if T.jaccard(a, b) < 0.25:
        return False
    na, nb = T.numbers(a), T.numbers(b)
    ya = {n for n in na if re.fullmatch(r"\d{4}", n)}
    yb = {n for n in nb if re.fullmatch(r"\d{4}", n)}
    shared_ctx = set(T.content_tokens(a)) & set(T.content_tokens(b))
    if ya and yb and not (ya & yb) and len(shared_ctx) >= 3:
        return True
    return T.has_negation(a) != T.has_negation(b) and T.jaccard(a, b) > 0.5


def synchronize(raw: list[Evidence], kg_linker=None) -> list[Evidence]:
    """Deduplication, normalisation, entity alignment, provenance annotation."""
    out: list[Evidence] = []
    seen_keys: list[set] = []
    for e in sorted(raw, key=lambda x: -x.rel):
        e.text = re.sub(r"\s+", " ", e.text).strip()          # normalisation
        if not e.text:
            continue
        key = set(T.content_tokens(e.text)[:60])
        dup = next((i for i, k in enumerate(seen_keys) if key and len(key & k) / len(key | k) > 0.85), None)
        if dup is not None:                                     # deduplication (keep provenance)
            out[dup].provenance.setdefault("also_from", []).append(e.source)
            out[dup].conf = min(1.0, out[dup].conf + 0.05)
            continue
        ents = T.entities(e.title + ". " + e.text, 10)
        if kg_linker is not None:                               # entity alignment to KG keys
            e.provenance["kg_keys"] = kg_linker(ents)[:6]
        e.entities = ents
        e.provenance.setdefault("source", e.source)            # provenance annotation
        out.append(e)
        seen_keys.append(key)
    return out


def evidence_features(evs: list[Evidence], u_g: float, per_source_top: dict[str, list[Evidence]]) -> tuple[list[float], dict]:
    """x_E = [D_E, U_G, Q_E, X_E] (Eq. 6)."""
    # D_E: retrieval disagreement between sources' top results
    tops = {s: " ".join(e.text for e in v[:3]) for s, v in per_source_top.items() if v}
    pairs = list(combinations(tops.values(), 2))
    if pairs:
        agree = float(np.mean([T.jaccard(a, b) for a, b in pairs]))
        d_e = F.clip01(1.0 - 2.5 * agree)
    else:
        d_e = 1.0 if not tops else 0.5
    # Q_E: evidence quality = mean(rel * conf) of top items
    top = sorted(evs, key=lambda e: -e.rel)[:6]
    q_e = float(np.mean([e.rel * e.conf for e in top])) if top else 0.0
    q_e = F.clip01(q_e * 1.4)
    # X_E: cross-source conflict rate
    n_pairs, n_conf = 0, 0
    for a, b in combinations(evs[:12], 2):
        if a.source == b.source:
            continue
        n_pairs += 1
        if lexical_conflict(a.text, b.text):
            n_conf += 1
            a.conflicts_with.append(b.id)
            b.conflicts_with.append(a.id)
    x_e = F.clip01(3.0 * n_conf / n_pairs) if n_pairs else 0.0
    return [d_e, u_g, q_e, x_e], {"D_E": d_e, "U_G": u_g, "Q_E": q_e, "X_E": x_e,
                                  "conflict_pairs": n_conf, "cross_pairs": n_pairs}


def query_coverage(query: str, text: str) -> float:
    """Share of the query's content that the evidence covers; named entities count double
    (they are the most specific part of a question, e.g. 'Dom Cobb')."""
    from backend.verification.nli import _stem
    ents = [e.lower() for e in T.entities(query) if not e.isdigit()]
    words = [w for w in T.content_tokens(query) if not any(w in e for e in ents)]
    if not ents and not words:
        return 0.0
    low = text.lower()
    stems = {_stem(t) for t in T.content_tokens(text)}                 # 'meet' matches 'meets', 'rivers' 'river'
    got = 2.0 * sum(1 for e in ents if e in low) + sum(1 for w in words if _stem(w) in stems)
    return got / (2.0 * len(ents) + len(words))


def normalize_relevance(evs: list[Evidence], query: str) -> None:
    """Put Rel_i from different retrievers (BM25, cosine, KG path score) on one scale."""
    for e in evs:
        src = e.provenance.setdefault("source_score", e.rel)   # original retriever score, kept once
        e.rel = F.clip01(0.5 * src + 0.5 * query_coverage(query, f"{e.title} {e.text}"))


def fuse(evs: list[Evidence], weights: dict, staleness_days: float = 180, max_fused: int = 12,
         temperature: float = 0.1, encoder=None, query: str | None = None,
         x_e: dict | None = None) -> tuple[list[Evidence], np.ndarray | None]:
    """K* <- Fuse(K+; x_E)  (Algorithm 1, line 7): Eq. (10) scores, Eq. (11) softmax weights.

    x_E conditions the fusion: under source disagreement (D_E), cross-source conflict
    (X_E) or low evidence quality (Q_E) more evidence is kept, and every conflicting
    item that is kept brings its counterpart, so conflicts are retained with
    provenance for verification (Sec. III-C)."""
    if not evs:
        return [], None
    if query:
        normalize_relevance(evs, query)
    if x_e:
        widen = max(x_e.get("D_E", 0.0), x_e.get("X_E", 0.0), 1.0 - x_e.get("Q_E", 1.0))
        max_fused = int(round(max_fused * (1.0 + 0.5 * widen)))
    a, b, g, d, h = (weights.get(k, 0.2) for k in ("alpha", "beta", "gamma", "delta", "eta"))
    ranked = sorted(evs, key=lambda e: -e.rel)
    chosen: list[Evidence] = []
    for e in ranked:
        # Div_i: novelty w.r.t. higher-ranked evidence (MMR style)
        e.div = 1.0 - max((T.jaccard(e.text, c.text) for c in chosen), default=0.0)
        # Cons_i: corroboration by other sources
        others = [o for o in evs if o.source != e.source]
        if others:
            e.cons = sum(1 for o in others if T.overlap(e.text[:400], o.text) >= 0.35) / len(others)
            e.cons = F.clip01(e.cons * 3)
        # Fresh_i: exponential decay with document age
        e.fresh = math.exp(-_age_days(e.provenance.get("updated_at")) / max(1.0, staleness_days * 4))
        if e.conflicts_with:
            e.cons *= 0.5
        e.score = F.evidence_score(e.rel, e.conf, e.div, e.cons, e.fresh, a, b, g, d, h)
        chosen.append(e)
    chosen.sort(key=lambda e: -e.score)
    k_star = chosen[:max_fused]
    if x_e is not None:                                   # retain both sides of conflicts
        by_id = {e.id: e for e in chosen}
        for e in list(k_star):
            for oid in e.conflicts_with:
                o = by_id.get(oid)
                if o is not None and o not in k_star:
                    o.provenance["retained_conflict"] = True
                    k_star.append(o)
    w = F.softmax_weights([e.score for e in k_star], temperature)
    for e, wi in zip(k_star, w):
        e.weight = wi
    ef = None
    if encoder is not None:
        embs = encoder.encode([e.text[:512] for e in k_star])
        ef = F.fuse_embeddings(w, embs)
    return k_star, ef
