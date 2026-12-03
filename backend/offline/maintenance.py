"""Offline knowledge preparation and continuous maintenance layer (Fig. 2, Sec. III-E).

Data collection & assessment -> Data quality assessment (FAISS / SQL / Neo4j)
-> Embedding / index refresh -> Knowledge versioning -> Feedback aggregation
-> Updated evidence infrastructure -> Continuous monitoring & improvement (loop)

Runs independently of query-time inference: online agents only *read* the
resources this layer maintains.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from datetime import date, datetime
from pathlib import Path

from backend.core import text as T
from backend.core.types import KGFact
from backend.retrieval.extraction import extract_facts
from backend.retrieval.fusion import _age_days

STEPS = ["collection", "quality", "update", "refresh", "versioning", "feedback", "infrastructure", "monitoring"]


class OfflineMaintenance:
    def __init__(self, kb, cfg):
        self.kb, self.cfg = kb, cfg
        o = cfg.dget("offline", {})
        self.min_chars = int(o.get("min_doc_chars", 40))
        self.min_rel = float(o.get("min_reliability", 0.5))
        self.stale_days = float(o.get("staleness_days", 180))
        self.versions_dir = cfg.path(o.get("versions_dir", "artifacts/versions"))
        self.incoming = cfg.path(cfg.dget("project.data_dir", "data")) / "incoming"
        self.history: list[dict] = []

    def _step(self, emit, name: str, title: str, data: dict, t0: float) -> dict:
        rec = {"step": name, "title": title, "ms": round((time.perf_counter() - t0) * 1000, 1), **data}
        if emit:
            emit({"stage": "offline_step", "data": rec})
        return rec

    # -------------------------------------------------------------- steps
    def collect(self, new_docs: list[dict] | None) -> list[dict]:
        docs = list(new_docs or [])
        if self.incoming.exists():
            for p in sorted(self.incoming.glob("*.json")):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    docs += data if isinstance(data, list) else [data]
                except Exception:
                    continue
        # real-time freshness: pull Wikipedia pages for knowledge gaps if online
        if self.kb.web.online:
            gaps = self.knowledge_gaps()[:3]
            for g in gaps:
                try:
                    docs += [d for d in self.kb.web._wiki(g, 1)]
                except Exception:
                    pass
        for i, d in enumerate(docs):
            d.setdefault("id", "inc:" + hashlib.md5((d.get("title", "") + d.get("text", "")).encode()).hexdigest()[:10])
            d.setdefault("updated_at", date.today().isoformat())
            d.setdefault("reliability", 0.7)
            d.setdefault("source", "user")
        return docs

    def assess(self, docs: list[dict]) -> tuple[list[dict], list[dict]]:
        ok, rejected = [], []
        for d in docs:
            reasons = []
            txt = d.get("text", "")
            if len(txt) < self.min_chars:
                reasons.append(f"too short (<{self.min_chars} chars)")
            if float(d.get("reliability", 0)) < self.min_rel:
                reasons.append(f"reliability {d.get('reliability')} < {self.min_rel}")
            if d["id"] in self.kb.doc_ids:
                reasons.append("already indexed")
            else:
                hits = self.kb.vector.search(txt, 1)
                if hits and hits[0][1] > 0.97:
                    reasons.append(f"near-duplicate of {hits[0][0].get('id')}")
            if _age_days(d.get("updated_at")) > self.stale_days * 10:
                reasons.append("stale source")
            (rejected if reasons else ok).append({**d, "reasons": reasons})
        return ok, rejected

    def update(self, docs: list[dict]) -> dict:
        if not docs:
            return {"vector_added": 0, "sql_added": 0, "kg": {}}
        before_v = len(self.kb.vector)
        clean = [{k: v for k, v in d.items() if k != "reasons"} for d in docs]
        for d in clean:
            self.kb.doc_ids.add(d["id"])
        self.kb.vector.add(clean)
        sql_added = self.kb.sql.add_documents(clean)
        self.kb.web.add_local(clean)
        facts: list[KGFact] = []
        titles = [d.get("title", "") for d in clean]
        for d in clean:
            src = d.get("source", "user").split(":")[0]
            facts += extract_facts(d.get("title", ""), d.get("text", ""), f"{src}:{d['id']}",
                                   rho_scale=float(d.get("reliability", 0.7)), known_titles=titles,
                                   t_s=d.get("updated_at"))
        kg_report = self.kb.kg.update(facts)        # validated G_t -> G_{t+1}
        self.kb.sql.add_facts([f.to_dict() for f in facts])
        return {"vector_added": len(self.kb.vector) - before_v, "sql_added": sql_added,
                "facts_extracted": len(facts), "kg": kg_report}

    def refresh(self, force: bool = False) -> dict:
        stale = [d for d in self.kb.vector.docs if _age_days(d.get("updated_at")) > self.stale_days]
        t0 = time.perf_counter()
        rebuilt = False
        if force or (stale and len(stale) / max(1, len(self.kb.vector.docs)) > 0.5):
            self.kb.vector.rebuild()
            rebuilt = True
        return {"stale_docs": len(stale), "rebuilt": rebuilt, "index_size": len(self.kb.vector),
                "encoder": self.kb.encoder.name, "ms": round((time.perf_counter() - t0) * 1000, 1)}

    def version(self, summary: dict) -> dict:
        self.kb.version += 1
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"version": self.kb.version, "kg_version": self.kb.kg.version,
                    "created": datetime.now().isoformat(timespec="seconds"), "stats": self.kb.stats(),
                    "changelog": self.kb.kg.changelog[-5:], "summary": summary}
        digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode()).hexdigest()[:16]
        manifest["digest"] = digest
        path = self.versions_dir / f"kb_v{self.kb.version:04d}.json"
        path.write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
        return {"version": self.kb.version, "kg_version": self.kb.kg.version, "digest": digest, "path": str(path)}

    def knowledge_gaps(self) -> list[str]:
        rows = self.kb.sql.recent_failures(200)
        ents = Counter()
        for r in rows:
            if r["decision"] in ("Abstain", "Refine"):
                for e in T.entities(r["query"] or ""):
                    ents[e] += 1
        return [e for e, _ in ents.most_common(10)]

    def feedback(self) -> dict:
        rows = self.kb.sql.recent_failures(500)
        dec = Counter(r["decision"] for r in rows)
        fails = Counter(f for r in rows for f in (r["failures"] or "").split(",") if f)
        trust = [r["trust"] for r in rows if r["trust"] is not None]
        return {"queries_logged": len(rows), "decisions": dict(dec), "failure_types": dict(fails),
                "mean_trust": round(sum(trust) / len(trust), 4) if trust else None,
                "knowledge_gaps": self.knowledge_gaps()[:6]}

    def monitor(self, fb: dict) -> dict:
        n = len(self.kb.vector.docs) or 1
        stale = sum(1 for d in self.kb.vector.docs if _age_days(d.get("updated_at")) > self.stale_days)
        alerts = []
        if stale / n > 0.3:
            alerts.append(f"{100 * stale / n:.0f}% of indexed documents are older than {self.stale_days:.0f} days")
        abst = fb["decisions"].get("Abstain", 0) / max(1, fb["queries_logged"])
        if abst > 0.25:
            alerts.append(f"abstention rate {abst:.0%} - consider collecting evidence for: {', '.join(fb['knowledge_gaps'][:3])}")
        if self.kb.kg.quarantine:
            alerts.append(f"{len(self.kb.kg.quarantine)} KG updates quarantined for review")
        return {"staleness_ratio": round(stale / n, 4), "abstention_rate": round(abst, 4),
                "quarantined": len(self.kb.kg.quarantine), "alerts": alerts or ["all indicators nominal"]}

    # ------------------------------------------------------------- driver
    def run(self, new_docs: list[dict] | None = None, emit=None, force_refresh: bool = False) -> dict:
        report = {"started": datetime.now().isoformat(timespec="seconds"), "steps": []}
        t = time.perf_counter()
        docs = self.collect(new_docs)
        report["steps"].append(self._step(emit, "collection", "Data collection & assessment",
                                          {"collected": len(docs), "titles": [d.get("title", "") for d in docs][:10]}, t))
        t = time.perf_counter()
        ok, rejected = self.assess(docs)
        report["steps"].append(self._step(emit, "quality", "Data quality assessment",
                                          {"accepted": len(ok), "rejected": [{"title": d.get("title"), "reasons": d["reasons"]}
                                                                             for d in rejected],
                                           "targets": ["Vector index (FAISS)", "Database (SQL)", "Knowledge graph (Neo4j)"]}, t))
        t = time.perf_counter()
        up = self.update(ok)
        report["steps"].append(self._step(emit, "update", "Index / DB / KG update", up, t))
        t = time.perf_counter()
        rf = self.refresh(force_refresh)
        report["steps"].append(self._step(emit, "refresh", "Embedding / index refresh", rf, t))
        t = time.perf_counter()
        fb = self.feedback()
        vs = self.version({"accepted": len(ok), "rejected": len(rejected), **{k: v for k, v in up.items() if k != "kg"}})
        report["steps"].append(self._step(emit, "versioning", "Knowledge versioning", vs, t))
        t = time.perf_counter()
        report["steps"].append(self._step(emit, "feedback", "Feedback aggregation", fb, t))
        t = time.perf_counter()
        report["steps"].append(self._step(emit, "infrastructure", "Updated evidence infrastructure", self.kb.stats(), t))
        t = time.perf_counter()
        report["steps"].append(self._step(emit, "monitoring", "Continuous monitoring & improvement", self.monitor(fb), t))
        self.history.append(report)
        return report
