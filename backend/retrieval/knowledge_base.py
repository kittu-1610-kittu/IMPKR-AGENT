"""Holds the four heterogeneous sources S = {S_vec, S_rel, S_web, G_t} and builds them."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from backend.config import ROOT
from backend.core.types import KGFact, TaskInstance
from backend.embeddings import get_encoder

from .extraction import extract_code_facts, extract_facts
from .kg_neo4j import KnowledgeGraph
from .relational_sql import SQLStore
from .vector_faiss import VectorStore
from .web_search import WebRetriever

log = logging.getLogger("impkr.kb")
KB_DIR = ROOT / "backend" / "datasets" / "kb"


class KnowledgeBase:
    def __init__(self, cfg):
        self.cfg = cfg
        self.encoder = get_encoder(cfg)
        self.vector = VectorStore(self.encoder)
        db = cfg.dget("retrieval.relational.db_path", ":memory:")
        self.sql = SQLStore(db if db == ":memory:" else cfg.path(db))
        self.web = WebRetriever(cfg)
        self.kg = KnowledgeGraph(cfg)
        from .external import ExternalKnowledge
        self.external = ExternalKnowledge(cfg)       # live Wikidata + DuckDuckGo
        self.web.external = self.external
        self.doc_ids: set[str] = set()
        self._lock = threading.RLock()
        self.version = 0

    # ---------------------------------------------------------------- build
    def ingest_documents(self, docs: list[dict], dataset: str, extract: bool = True) -> int:
        with self._lock:
            new = [d for d in docs if d["id"] not in self.doc_ids]
            if not new:
                return 0
            for d in new:
                self.doc_ids.add(d["id"])
                d.setdefault("dataset", dataset)
                d.setdefault("updated_at", "2024-01-01")
                d.setdefault("reliability", 0.85)
            self.vector.add(new)
            self.sql.add_documents(new)
            self.web.add_local(new)
            if extract:
                titles = [d.get("title", "") for d in new]
                facts: list[KGFact] = []
                for d in new:
                    facts += extract_facts(d.get("title", ""), d.get("text", ""), f"{dataset}:{d['id']}",
                                           known_titles=titles, t_s=d.get("updated_at"))
                self.kg.update(facts, bulk=True)
                self.sql.add_facts([f.to_dict() for f in facts])
            return len(new)

    def ingest_snippets(self, snippets: list[dict], source: str = "curated") -> None:
        docs = [{"id": f"code:{source}:{i}:{s['name']}", "title": s["name"],
                 "text": f"{s.get('doc', '')}\n{s['code']}", "source_type": "code", "code": s["code"],
                 "language": s.get("language", "python"), "reliability": 0.9} for i, s in enumerate(snippets)]
        docs = [d for d in docs if d["id"] not in self.doc_ids]
        for d in docs:
            self.doc_ids.add(d["id"])
        self.vector.add(docs)
        self.sql.add_snippets(snippets)
        facts = []
        for s in snippets:
            facts += extract_code_facts(s["name"], s["code"], f"{source}:{s['name']}")
        self.kg.update(facts, bulk=True)

    def ingest_bug_patterns(self, pats: list[dict]) -> None:
        self.sql.add_bug_patterns(pats)
        docs = [{"id": f"bug:{i}", "title": p["pattern"], "text": f"{p['description']} Fix: {p['fix_hint']}",
                 "source_type": "bug_pattern", "reliability": 0.85} for i, p in enumerate(pats)]
        docs = [d for d in docs if d["id"] not in self.doc_ids]
        for d in docs:
            self.doc_ids.add(d["id"])
        self.vector.add(docs)
        self.web.add_local(docs)

    def ingest_instances(self, instances: list[TaskInstance]) -> None:
        by_ds: dict[str, list[dict]] = {}
        for inst in instances:
            for j, c in enumerate(inst.context):
                by_ds.setdefault(inst.dataset, []).append({
                    "id": f"{inst.dataset}:{c.get('title', j)}", "title": c.get("title", ""),
                    "text": c.get("text", ""), "updated_at": c.get("updated_at", "2024-01-01"),
                    "reliability": c.get("reliability", 0.85)})
        for ds, docs in by_ds.items():
            self.ingest_documents(docs, ds)

    def build_default(self, instances: list[TaskInstance]) -> dict:
        """Bootstrap: curated KB + dataset contexts (the offline layer, Fig. 2)."""
        if (KB_DIR / "background_docs.json").exists():
            self.ingest_documents(json.loads((KB_DIR / "background_docs.json").read_text(encoding="utf-8")),
                                  "wikipedia")
        if (KB_DIR / "kg_seed.json").exists():
            seed = [KGFact(**f) for f in json.loads((KB_DIR / "kg_seed.json").read_text(encoding="utf-8"))]
            self.kg.update(seed, bulk=True)
            self.sql.add_facts([f.to_dict() for f in seed])
        if (KB_DIR / "code_snippets.json").exists() and self.sql.count("code_snippets") == 0:
            self.ingest_snippets(json.loads((KB_DIR / "code_snippets.json").read_text(encoding="utf-8")))
        elif (KB_DIR / "code_snippets.json").exists():
            snippets = json.loads((KB_DIR / "code_snippets.json").read_text(encoding="utf-8"))
            self.ingest_snippets_vector_only(snippets)
        if (KB_DIR / "bug_patterns.json").exists():
            pats = json.loads((KB_DIR / "bug_patterns.json").read_text(encoding="utf-8"))
            if self.sql.count("bug_patterns") == 0:
                self.ingest_bug_patterns(pats)
            else:
                self.ingest_bug_patterns_vector_only(pats)
        self.ingest_instances(instances)
        self.version += 1
        return self.stats()

    def ingest_snippets_vector_only(self, snippets: list[dict]) -> None:
        docs = [{"id": f"code:curated:{i}:{s['name']}", "title": s["name"], "text": f"{s.get('doc', '')}\n{s['code']}",
                 "source_type": "code", "code": s["code"], "language": s.get("language", "python"),
                 "reliability": 0.9} for i, s in enumerate(snippets)]
        docs = [d for d in docs if d["id"] not in self.doc_ids]
        for d in docs:
            self.doc_ids.add(d["id"])
        self.vector.add(docs)
        facts = []
        for s in snippets:
            facts += extract_code_facts(s["name"], s["code"], f"curated:{s['name']}")
        self.kg.update(facts, bulk=True)

    def ingest_bug_patterns_vector_only(self, pats: list[dict]) -> None:
        docs = [{"id": f"bug:{i}", "title": p["pattern"], "text": f"{p['description']} Fix: {p['fix_hint']}",
                 "source_type": "bug_pattern", "reliability": 0.85} for i, p in enumerate(pats)]
        docs = [d for d in docs if d["id"] not in self.doc_ids]
        for d in docs:
            self.doc_ids.add(d["id"])
        self.vector.add(docs)
        self.web.add_local(docs)

    def stats(self) -> dict:
        return {
            "vector": {"docs": len(self.vector), "backend": self.vector.backend, "encoder": self.encoder.name},
            "relational": {"documents": self.sql.count("documents"), "facts": self.sql.count("facts"),
                           "code_snippets": self.sql.count("code_snippets"),
                           "bug_patterns": self.sql.count("bug_patterns"), "fts5": self.sql.fts},
            "web": {"online": self.web.online, "local_docs": len(self.web.local.docs)},
            "kg": self.kg.stats(),
            "version": self.version,
        }


_KB: KnowledgeBase | None = None


def get_kb(cfg, instances: list[TaskInstance] | None = None) -> KnowledgeBase:
    global _KB
    if _KB is None:
        db_cfg = cfg.dget("retrieval.relational.db_path", ":memory:")
        db = cfg.path(db_cfg) if db_cfg != ":memory:" else None
        if db is not None and db.exists():  # rebuild cleanly each process start (deterministic runs)
            try:
                db.unlink()
            except OSError:
                pass
        _KB = KnowledgeBase(cfg)
        if instances is None:
            from backend.datasets.loaders import load_all
            instances = [i for v in load_all(cfg).values() for i in v]
        _KB.build_default(instances)
        log.info("Knowledge base ready: %s", _KB.stats())
    return _KB
