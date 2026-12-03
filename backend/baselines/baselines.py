"""Re-implemented baselines (Sec. IV-C, "Baseline Evaluation Protocol").

All baselines use the same datasets, instances, frozen backbone, decoding
configuration, retrievers and metrics as IMPKR-AGENT:

Vanilla LLM, CoT [6], RAG [3], Self-Consistency [7], ReAct [8], AutoGen [9],
Self-RAG [11], GraphRAG [5], RAPTOR [21], LightRAG [14], Graph of Thoughts [22].
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from backend.core import formulas as F
from backend.core import text as T
from backend.core.types import Candidate, Evidence, PipelineResult, TaskInstance, new_id
from backend.execution import sandbox
from backend.llm import track
from backend.retrieval.fusion import fuse, synchronize

CODE = ("codegen", "repair")


# --------------------------------------------------------------- helpers

def _gen(svc, inst, evs, seed, n=1, focus="", tried=None, feedback="") -> list[Candidate]:
    if inst.task_type in CODE:
        return svc.engine.code_candidates(inst, evs, seed, n, tried, feedback)
    return [svc.engine.answer(inst, evs, seed + 101 * i, focus) for i in range(n)]


def _vec(svc, q, inst, k=None) -> list[Evidence]:
    b = svc.retriever.retrieve(q, inst.task_type, inst.buggy_code, inst.language, strategy="sequential",
                               sources=("vector",))
    return b.k_star[: k or 10]


def _src(svc, q, inst, sources) -> list[Evidence]:
    return svc.retriever.retrieve(q, inst.task_type, inst.buggy_code, inst.language, strategy="sequential",
                                  sources=sources).k_star


def _vis_score(inst, c: Candidate) -> float:
    rep = sandbox.evaluate_code(inst, c.answer or "", "visible")
    c.exec_report = rep
    if rep.get("n_total"):
        return rep["n_pass"] / rep["n_total"]
    return 0.5 if rep.get("compiled") else 0.0


def _majority(cands: list[Candidate], inst) -> Candidate:
    if inst.task_type in CODE:
        for c in cands:
            _vis_score(inst, c)
        sig = [tuple(r is True for r in c.exec_report.get("results", [])) for c in cands]
        cnt = Counter(sig)
        best = max(range(len(cands)), key=lambda i: (sum(sig[i]), cnt[sig[i]], cands[i].model_conf))
        cands[best].agreement = cnt[sig[best]] / len(cands)
        return cands[best]
    keys = [T.normalize_answer(c.answer) for c in cands]
    cnt = Counter(keys)
    top = cnt.most_common(1)[0][0]
    best = max((c for c, k in zip(cands, keys) if k == top), key=lambda c: c.model_conf)
    best.agreement = cnt[top] / len(cands)
    return best


# --------------------------------------------------------------- methods

def vanilla(svc, inst, seed):
    return _gen(svc, inst, [], seed)[0], []


def cot(svc, inst, seed):
    c = _gen(svc, inst, [], seed, focus="Let's think step by step.")[0]
    return c, []


def rag(svc, inst, seed):
    evs = _vec(svc, inst.question if inst.task_type != "repair" else (inst.buggy_code or ""), inst)
    return _gen(svc, inst, evs, seed)[0], evs


def self_consistency(svc, inst, seed, n=5):
    evs = _vec(svc, inst.question if inst.task_type != "repair" else (inst.buggy_code or ""), inst)
    cands = _gen(svc, inst, evs, seed, n=n) if inst.task_type not in CODE else \
        [svc.engine.code_candidates(inst, evs, seed + 37 * i, 1)[0] for i in range(n)]
    return _majority(cands, inst), evs


def react(svc, inst, seed, max_steps=4):
    """Thought -> Action(search) -> Observation loop."""
    evs: list[Evidence] = []
    q = inst.question if inst.task_type != "repair" else (inst.buggy_code or inst.question)
    best = None
    tried: list[str] = []
    feedback = ""
    for step in range(max_steps):
        obs = svc.retriever.retrieve(q, inst.task_type, inst.buggy_code, inst.language, strategy="sequential",
                                     sources=("vector", "web")).k_star[:4]
        evs = synchronize(evs + obs)
        cand = _gen(svc, inst, evs, seed + step, tried=tried, feedback=feedback)[0]
        best = cand
        if inst.task_type in CODE:
            tried.append(cand.answer)
            if _vis_score(inst, cand) >= 1.0:
                break
            feedback = "; ".join(str(r) for r in cand.exec_report.get("results", []) if r is not True)[:300]
        else:
            if cand.model_conf >= 0.5 and T.normalize_answer(cand.answer) not in ("", "unknown"):
                break
            new_ents = [e for ev in obs for e in T.entities(ev.text) if e not in q][:3]
            q = inst.question + " " + " ".join(new_ents)
    return best, evs


def autogen(svc, inst, seed, rounds=3):
    """Assistant + critic/executor (user proxy) conversation."""
    evs = _vec(svc, inst.question if inst.task_type != "repair" else (inst.buggy_code or ""), inst)
    tried: list[str] = []
    cand = _gen(svc, inst, evs, seed)[0]
    for r in range(1, rounds):
        if inst.task_type in CODE:
            tried.append(cand.answer)
            if _vis_score(inst, cand) >= 1.0:
                break
            fb = "; ".join(str(x) for x in cand.exec_report.get("results", []) if x is not True)[:300]
            cand = _gen(svc, inst, evs, seed + r, tried=tried, feedback=fb)[0]
        else:
            texts = [e.text for e in evs]
            out = svc.llm.generate(f"Critique: {cand.answer}", purpose="verify", seed=seed + r,
                                   meta={"kind": "critique", "answer": str(cand.answer), "evidence": texts})
            if "UNSUPPORTED" not in out.text.upper():
                break
            evs = synchronize(evs + _src(svc, inst.question, inst, ("web", "relational")))
            cand = _gen(svc, inst, evs, seed + r)[0]
    return cand, evs


def self_rag(svc, inst, seed):
    """Retrieve, generate per passage, critique with reflection tokens
    (IsRel, IsSup, IsUse), select the best segment."""
    q = inst.question if inst.task_type != "repair" else (inst.buggy_code or "")
    evs = _vec(svc, q, inst, 5)
    scored = []
    for i, e in enumerate(evs or [None]):
        ctx = [e] if e else []
        c = _gen(svc, inst, ctx, seed + i)[0]
        if inst.task_type in CODE:
            is_sup = _vis_score(inst, c)
            is_rel = e.rel if e else 0.0
        else:
            is_rel = T.overlap(inst.question, e.text) if e else 0.0
            p_e, _, _ = svc.verifier.nli.score(f"{inst.question} {c.answer}", [e.text] if e else [""])
            is_sup = p_e
        is_use = c.model_conf
        scored.append((0.4 * is_sup + 0.3 * is_rel + 0.3 * is_use, c))
    best = max(scored, key=lambda x: x[0])[1]
    return best, evs


def graphrag(svc, inst, seed):
    """Entity-linked KG sub-graph -> community summaries -> answer."""
    q = inst.question if inst.task_type != "repair" else (inst.buggy_code or "")
    res = svc.kb.kg.retrieve(q, 20)
    facts = res["facts"]
    # communities: connected components of the retrieved sub-graph
    parent: dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f, _, _ in facts:
        parent[find(f.e_s.lower())] = find(f.e_o.lower())
    comms: dict[str, list] = {}
    for f, _, sc in facts:
        comms.setdefault(find(f.e_s.lower()), []).append((f, sc))
    evs = []
    for cid, fs in sorted(comms.items(), key=lambda kv: -sum(s for _, s in kv[1]))[:4]:
        summary = " ".join(f.as_text() for f, _ in fs[:8])
        evs.append(Evidence(id=new_id("g"), source="kg", title=f"community:{cid}", text=summary,
                            rel=min(1.0, sum(s for _, s in fs)), conf=float(np.mean([f.rho for f, _ in fs]))))
    evs += _vec(svc, q, inst, 3)
    evs, _ = fuse(synchronize(evs), svc.retriever.weights, max_fused=8)
    return _gen(svc, inst, evs, seed)[0], evs


def raptor(svc, inst, seed, k=3):
    """Recursive clustering tree with summary nodes; collapsed-tree retrieval."""
    q = inst.question if inst.task_type != "repair" else (inst.buggy_code or "")
    leaves = _vec(svc, q, inst, 20)
    if len(leaves) < 3:
        return _gen(svc, inst, leaves, seed)[0], leaves
    emb = svc.kb.encoder.encode([e.text[:400] for e in leaves])
    rng = np.random.default_rng(seed)
    cent = emb[rng.choice(len(leaves), k, replace=False)]
    for _ in range(8):  # k-means
        assign = np.argmax(emb @ cent.T, axis=1)
        for j in range(k):
            if (assign == j).any():
                v = emb[assign == j].mean(0)
                cent[j] = v / (np.linalg.norm(v) or 1)
    summaries = []
    for j in range(k):
        members = [leaves[i] for i in range(len(leaves)) if assign[i] == j]
        if not members:
            continue
        sents = sorted((s for m in members for s in (T.sentences(m.text) or [m.text])),
                       key=lambda s: -T.overlap(q, s))[:3]
        summaries.append(Evidence(id=new_id("s"), source="vector", title=f"summary-node-{j}", text=" ".join(sents),
                                  rel=float(np.mean([m.rel for m in members])), conf=0.8,
                                  provenance={"code": members[0].provenance.get("code")} if members[0].provenance.get("code") else {}))
    qv = svc.kb.encoder.encode([q])[0]
    nodes = leaves + summaries
    nemb = svc.kb.encoder.encode([n.text[:400] for n in nodes])
    order = np.argsort(-(nemb @ qv))[:8]
    evs = [nodes[i] for i in order]
    for e in evs:
        e.weight = 1.0 / len(evs)
    return _gen(svc, inst, evs, seed)[0], evs


def lightrag(svc, inst, seed):
    """Dual-level retrieval: low-level (entities/KG) + high-level (keywords/themes)."""
    q = inst.question if inst.task_type != "repair" else (inst.buggy_code or "")
    low = _src(svc, q, inst, ("kg", "vector"))[:6]
    keywords = " ".join(T.content_tokens(q)[:6])
    high = _src(svc, keywords, inst, ("web", "relational"))[:4]
    evs, _ = fuse(synchronize(low + high), svc.retriever.weights, max_fused=10)
    return _gen(svc, inst, evs, seed)[0], evs


def graph_of_thoughts(svc, inst, seed, k=3):
    """Generate -> aggregate -> refine -> score thought graph."""
    q = inst.question if inst.task_type != "repair" else (inst.buggy_code or "")
    evs = _vec(svc, q, inst)
    gen = [_gen(svc, inst, evs, seed + 11 * i)[0] for i in range(k)]
    if inst.task_type in CODE:
        for c in gen:
            _vis_score(inst, c)
        best = max(gen, key=lambda c: (c.exec_report.get("n_pass", 0), c.model_conf))
        if not best.exec_report.get("passed"):
            fb = "; ".join(str(r) for r in best.exec_report.get("results", []) if r is not True)[:300]
            ref = _gen(svc, inst, evs, seed + 99, tried=[c.answer for c in gen], feedback=fb)[0]
            if _vis_score(inst, ref) >= _vis_score(inst, best):
                best = ref
        return best, evs
    # aggregation: merge the reasoning of all thoughts as focus
    merged_focus = " ".join(s for c in gen for s in c.trace[:1])
    agg = svc.engine.answer(inst, evs, seed + 77, focus=merged_focus)
    pool = gen + [agg]
    texts = " ".join(e.text for e in evs)
    best = max(pool, key=lambda c: (T.normalize_answer(c.answer) in T.normalize_answer(texts), c.model_conf))
    return best, evs


BASELINES = {
    "Vanilla LLM": vanilla, "CoT": cot, "RAG": rag, "Self-Consistency": self_consistency, "ReAct": react,
    "AutoGen": autogen, "Self-RAG": self_rag, "GraphRAG": graphrag, "RAPTOR": raptor, "LightRAG": lightrag,
    "Graph of Thoughts": graph_of_thoughts,
}


def run_baseline(name: str, svc, inst: TaskInstance, seed: int = 42) -> PipelineResult:
    """Run a baseline and post-hoc assess it with the SAME evaluation verifier and
    Platt calibration (assessment cost is excluded from the method's latency/calls)."""
    fn = BASELINES[name]
    t0 = time.perf_counter()
    with track() as usage:
        cand, evs = fn(svc, inst, seed)
    lat = (time.perf_counter() - t0) * 1000
    with track():
        if not evs and inst.task_type not in CODE:
            evs = svc.retriever.retrieve(inst.question, inst.task_type, strategy="parallel").k_star
        svc.verifier.verify(inst, cand, evs, seed, deep=False)
        if not cand.agreement:
            cand.agreement = 0.5
        svc.controller.assess(inst, cand, inst.dataset)
    return PipelineResult(
        instance_id=inst.id, query=inst.question, final=cand, decision="Accept", answer=cand.answer,
        trust=cand.c_hat, mode="baseline", agents=[name], U_pre=0.0, U_post=0.0, iterations=1,
        latency_ms={"L_total": round(lat, 1)}, llm_calls=usage.as_dict(),
        tokens={"input": usage.input_tokens, "output": usage.output_tokens, "total": usage.n_tokens},
        evidence=evs, source_counts=dict(Counter(e.source for e in evs)),
        extra={"source_diversity": F.source_diversity([e.source for e in evs], 4), "method": name,
               "fallback_answer": cand.answer})
