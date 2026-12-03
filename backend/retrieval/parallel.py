"""Parallel heterogeneous retrieval  (K_vec, K_rel, K_web, K_kg) <-|| R(Q, S).

Also implements the alternative strategies compared in Table IX:
single-source, sequential RAG, hybrid, sequential heterogeneous, parallel heterogeneous.
"""
from __future__ import annotations

import contextvars
import time
from datetime import date
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from backend.core import formulas as F
from backend.core import text as T
from backend.core.types import Evidence, KGFact, new_id

from .fusion import evidence_features, fuse, synchronize

SOURCES = ("vector", "relational", "web", "kg")


@dataclass
class RetrievalBundle:
    k_star: list[Evidence]
    k_plus: list[Evidence]
    per_source: dict[str, list[Evidence]]
    timings: dict[str, float]
    x_e: list[float]
    x_e_named: dict
    kg_seeds: list[str] = field(default_factory=list)
    fused_vec: np.ndarray | None = None
    strategy: str = "parallel"

    @property
    def source_counts(self) -> dict:
        c = {s: 0 for s in SOURCES}
        for e in self.k_star:
            c[e.source] = c.get(e.source, 0) + 1
        return c


class HeterogeneousRetriever:
    _pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="retr")

    def __init__(self, kb, cfg):
        self.kb, self.cfg = kb, cfg
        self.k_vec = int(cfg.dget("retrieval.vector.top_k", 10))
        self.k_rel = int(cfg.dget("retrieval.relational.top_k", 8))
        self.k_web = int(cfg.dget("retrieval.web.top_k", 5))
        self.k_kg = int(cfg.dget("retrieval.kg.top_k", 10))
        self.weights = cfg.dget("retrieval.fusion_weights", {})
        self.max_fused = int(cfg.dget("retrieval.max_fused", 12))
        self.temp = float(cfg.dget("retrieval.fusion_temperature", 0.1))
        self.stale = float(cfg.dget("offline.staleness_days", 180))

    # -------------------------------------------------------- per source
    def r_vector(self, q: str, task_type: str) -> list[Evidence]:
        hits = self.kb.vector.search(q, self.k_vec * (2 if task_type in ("codegen", "repair") else 1))
        out = []
        for d, s in hits:
            st = d.get("source_type", "doc")
            if task_type in ("qa", "boolean") and st in ("code", "bug_pattern"):
                continue
            if task_type == "codegen" and st == "bug_pattern":
                continue
            out.append(Evidence(id=new_id("v"), source="vector", title=d.get("title", ""), text=d.get("text", ""),
                                rel=F.clip01(s), conf=float(d.get("reliability", 0.8)),
                                provenance={"doc_id": d.get("id"), "retriever": "FAISS cosine",
                                            "updated_at": d.get("updated_at"), "source_type": st,
                                            **({"code": d["code"]} if d.get("code") else {})}))
        return out[: self.k_vec]

    def r_relational(self, q: str, task_type: str, code: str | None = None, language: str = "python") -> list[Evidence]:
        out: list[Evidence] = []
        if task_type in ("qa", "boolean"):
            rows = self.kb.sql.search_documents(q, self.k_rel)
            mx = max((r["bm25"] for r in rows), default=1.0) or 1.0
            for r in rows:
                out.append(Evidence(id=new_id("r"), source="relational", title=r["title"], text=r["text"],
                                    rel=F.clip01(r["bm25"] / mx * 0.9), conf=float(r["reliability"]),
                                    provenance={"doc_id": r["id"], "retriever": "SQL FTS5/BM25",
                                                "updated_at": r["updated_at"], "table": "documents"}))
            for f in self.kb.sql.search_facts(T.entities(q), 4):
                txt = f"{f['subject']} {f['relation'].replace('_', ' ')} {f['object']}."
                out.append(Evidence(id=new_id("r"), source="relational", title=f["subject"], text=txt,
                                    rel=F.clip01(0.4 + T.overlap(q, txt) * 0.5), conf=float(f["reliability"]),
                                    provenance={"retriever": "SQL facts", "table": "facts", "updated_at": f["valid_from"]}))
        elif task_type == "codegen":
            for r in self.kb.sql.search_snippets(q, self.k_rel, language):
                out.append(Evidence(id=new_id("r"), source="relational", title=r["name"],
                                    text=f"{r['doc']}\n{r['code']}", rel=F.clip01(r["score"] * 2), conf=0.9,
                                    provenance={"retriever": "SQL code_snippets", "table": "code_snippets",
                                                "code": r["code"]}))
        else:  # repair
            for r in self.kb.sql.search_bug_patterns(code or q, self.k_rel, language):
                out.append(Evidence(id=new_id("r"), source="relational", title=r["pattern"],
                                    text=f"{r['description']} Fix: {r['fix_hint']}", rel=F.clip01(r["score"]),
                                    conf=0.85, provenance={"retriever": "SQL bug_patterns", "table": "bug_patterns"}))
        return out

    def r_web(self, q: str, task_type: str, sub_queries: list[str] | None = None) -> list[Evidence]:
        out = []
        if task_type in ("codegen", "repair"):
            hits = self.kb.web.local.search(q, self.k_web)   # code tasks: local documentation only
            mx = hits[0][1] if hits else 1.0
            hits = [(d, s / (mx or 1.0)) for d, s in hits]
        else:
            hits = self.kb.web.search(q, self.k_web, sub_queries)
        for d, s in hits:
            st = d.get("source_type", "doc")
            if task_type in ("qa", "boolean") and st in ("code", "bug_pattern"):
                continue
            out.append(Evidence(id=new_id("w"), source="web", title=d.get("title", ""), text=d.get("text", ""),
                                rel=F.clip01(s * 0.85), conf=float(d.get("reliability", 0.7)),
                                provenance={"doc_id": d.get("id"), "url": d.get("url"),
                                            "retriever": "Wikipedia API" if str(d.get("id", "")).startswith("wiki:") else "document BM25",
                                            "updated_at": d.get("updated_at")}))
        return out

    def r_kg(self, q: str, task_type: str, extra_entities=None, external: bool = False,
             ext_wait_s: float | None = None) -> tuple[list[Evidence], float, list[str]]:
        """KG retrieval: entity linking + bounded traversal of the local G_t, plus live
        Wikidata facts (external KG) which are validated into G_t -> G_{t+1}.
        ext_wait_s bounds the wait for Wikidata; a slower lookup finishes in the background
        and is served from the cache next time."""
        out = []
        wd_ents, wd_facts = [], []
        self.last_ext_timeout = False
        if external and task_type in ("qa", "boolean"):
            if ext_wait_s:
                fut = self.kb.external._pool.submit(self.kb.external.wikidata, q)
                try:
                    wd_ents, wd_facts = fut.result(timeout=ext_wait_s)
                except Exception:
                    self.last_ext_timeout = True
            else:
                wd_ents, wd_facts = self.kb.external.wikidata(q)
        res = self.kb.kg.retrieve(q, self.k_kg, (extra_entities or []) + [e["label"] for e in wd_ents])
        for f, hop, sc in res["facts"]:
            out.append(Evidence(id=new_id("k"), source="kg", title=f.e_s, text=f.as_text(),
                                rel=F.clip01(sc), conf=f.rho,
                                provenance={"retriever": f"KG {hop}-hop", "fact": f.to_dict(), "hop": hop,
                                            "updated_at": f.t_s}))
        if wd_facts:
            today = date.today().isoformat()
            new_facts = []
            for f in wd_facts:
                text = self.kb.external.fact_text(f)
                rho = 0.92 if f.get("current") or f["pid"] == "description" else 0.85
                # absolute (not batch-relative) relevance: a weak best fact must stay weak
                out.append(Evidence(id=new_id("k"), source="kg", title=f["s"], text=text,
                                    rel=F.clip01(0.3 + 0.12 * f["score"]), conf=rho,
                                    provenance={"retriever": "Wikidata (live)", "url": f"https://www.wikidata.org/wiki/{f['qid']}",
                                                "updated_at": today, "valid_from": f["start"], "valid_to": f["end"],
                                                "current": f.get("current")}))
                if f["pid"] != "description":
                    new_facts.append(KGFact(f["s"], str(f["p"]).replace(" ", "_"), str(f["v"]), f["start"], f["end"],
                                            rho, f"wikidata:{f['qid']}"))
            report = self.kb.kg.update(new_facts)          # dynamic, validated KG update (Sec. III-D)
            self.last_kg_update = report
            u_g = min(res["uncertainty"], 1.0 - 0.8 * min(1.0, len(wd_facts) / 4))
            return out, u_g, res["seeds"] + [e["id"] for e in wd_ents]
        return out, res["uncertainty"], res["seeds"]

    # ----------------------------------------------------------- driver
    def _timed(self, fn, *args):
        t0 = time.perf_counter()
        r = fn(*args)
        return r, (time.perf_counter() - t0) * 1000

    def retrieve(self, q: str, task_type: str = "qa", code: str | None = None, language: str = "python",
                 strategy: str = "parallel", sources: tuple[str, ...] = SOURCES,
                 extra_entities: list[str] | None = None, sub_queries: list[str] | None = None,
                 external: bool = False, ext_wait_s: float | None = None) -> RetrievalBundle:
        jobs = {
            "vector": (self.r_vector, q, task_type),
            "relational": (self.r_relational, q, task_type, code, language),
            "web": (self.r_web, q, task_type, sub_queries),
            "kg": (self.r_kg, q, task_type, extra_entities, external, ext_wait_s),
        }
        jobs = {k: v for k, v in jobs.items() if k in sources}
        results, timings = {}, {}
        t_start = time.perf_counter()
        if strategy == "parallel" and len(jobs) > 1:
            futs = {}
            for k, (fn, *args) in jobs.items():
                ctx = contextvars.copy_context()
                futs[k] = self._pool.submit(ctx.run, self._timed, fn, *args)
            for k, fu in futs.items():
                results[k], timings[k] = fu.result()
        else:
            for k, (fn, *args) in jobs.items():
                results[k], timings[k] = self._timed(fn, *args)
        wall = (time.perf_counter() - t_start) * 1000

        u_g, seeds = 1.0, []
        if "kg" in results:
            kg_ev, u_g, seeds = results["kg"]
            results["kg"] = kg_ev
        per_source = {k: results.get(k, []) for k in SOURCES}

        t_sync = time.perf_counter()
        raw = [e for v in per_source.values() for e in v]
        k_plus = synchronize(raw, self.kb.kg.link_entities)
        x_e, named = evidence_features(k_plus, u_g, per_source)
        k_star, ef = fuse(k_plus, self.weights, self.stale, self.max_fused, self.temp, None, query=q,
                          x_e=named)                                         # K* <- Fuse(K+; x_E)
        l_sync = (time.perf_counter() - t_sync) * 1000

        lat = {f"L_{s}": round(timings.get(s, 0.0), 2) for s in SOURCES}
        lat["L_sync"] = round(l_sync, 2)
        if strategy == "parallel":
            lat["L_par"] = round(F.parallel_latency(*(timings.get(s, 0.0) for s in SOURCES), l_sync), 2)  # Eq. 38
            lat["L_wall"] = round(wall + l_sync, 2)
        else:
            lat["L_par"] = round(sum(timings.values()) + l_sync, 2)
            lat["L_wall"] = lat["L_par"]
        return RetrievalBundle(k_star=k_star, k_plus=k_plus, per_source=per_source, timings=lat, x_e=x_e,
                               x_e_named=named, kg_seeds=seeds, fused_vec=ef, strategy=strategy)

    # --------------------------------------------------- Table IX variants
    def strategy(self, name: str, q: str, task_type: str = "qa", code: str | None = None) -> RetrievalBundle:
        if name == "single_source":
            return self.retrieve(q, task_type, code, strategy="sequential", sources=("vector",))
        if name == "sequential_rag":
            first = self.retrieve(q, task_type, code, strategy="sequential", sources=("vector",))
            follow = " ".join(e.title for e in first.k_star[:2])
            second = self.retrieve(q + " " + follow, task_type, code, strategy="sequential", sources=("vector",))
            merged = synchronize(first.k_plus + second.k_plus)
            k_star, _ = fuse(merged, self.weights, self.stale, self.max_fused, self.temp)
            t = {k: first.timings.get(k, 0) + second.timings.get(k, 0) for k in first.timings}
            return RetrievalBundle(k_star, merged, first.per_source, t, first.x_e, first.x_e_named, strategy=name)
        if name == "hybrid":
            return self.retrieve(q, task_type, code, strategy="sequential", sources=("vector", "web"))
        if name == "sequential_heterogeneous":
            b = self.retrieve(q, task_type, code, strategy="sequential")
            b.strategy = name
            return b
        return self.retrieve(q, task_type, code, strategy="parallel")
