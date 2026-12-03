"""G_t: knowledge graph (Neo4j python driver 6.2.0, 4-hop traversal, 12 nodes/step).

Facts follow Eq. (12)  g = (e_s, r, e_o, t_s, t_e, rho).
Two interchangeable stores implement the same API:
  * Neo4jKG   - real Neo4j database via the official driver
  * MemoryKG  - in-process adjacency graph (used when Neo4j is not running)
Section III-D maintenance (entity alignment, provenance validation, conflict
detection, reliability assessment -> G_{t+1}) lives in ``KnowledgeGraph.update``.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from collections import defaultdict, deque
from datetime import date

from backend.core import text as T
from backend.core.types import KGFact

log = logging.getLogger("impkr.kg")

FUNCTIONAL_RELATIONS = {"born_in", "born_on", "died_on", "died_in", "capital_of", "located_in", "founded_in",
                        "directed_by", "nationality", "released_in", "invented_in", "returns_type",
                        # Wikidata relations with a single holder at any time
                        "officeholder", "chief_executive_officer", "head_of_government", "head_of_state", "capital",
                        "date_of_birth", "date_of_death", "place_of_birth", "inception"}


def norm_entity(e: str) -> str:
    """Entity alignment key: case/punct/article insensitive."""
    e = re.sub(r"[^\w\s]", "", e.lower()).strip()
    e = re.sub(r"^(the|a|an)\s+", "", e)
    return re.sub(r"\s+", " ", e)


def _overlaps(a_s, a_e, b_s, b_e) -> bool:
    lo = max(a_s or "0000", b_s or "0000")
    hi = min(a_e or "9999", b_e or "9999")
    return lo < hi          # windows that only touch (one ends as the next starts) do not overlap


NEGATED = re.compile(r"(?i)\b(not|never|no longer|isn't|wasn't|aren't|weren't|doesn't|didn't|cannot|can not|can't)\b")

class MemoryKG:
    backend = "in-memory graph"

    def __init__(self):
        self._lock = threading.RLock()
        self.facts: list[KGFact] = []
        self.adj: dict[str, list[int]] = defaultdict(list)
        self.names: dict[str, str] = {}

    def add(self, f: KGFact) -> None:
        with self._lock:
            i = len(self.facts)
            self.facts.append(f)
            for e in (f.e_s, f.e_o):
                k = norm_entity(e)
                self.adj[k].append(i)
                self.names.setdefault(k, e)

    def remove(self, f: KGFact) -> None:
        with self._lock:
            for i, g in enumerate(self.facts):
                if g is f:
                    self.facts[i] = KGFact("", "__deleted__", "", rho=0)
                    return

    def facts_about(self, entity: str) -> list[KGFact]:
        k = norm_entity(entity)
        return [self.facts[i] for i in self.adj.get(k, []) if self.facts[i].r != "__deleted__"]

    def link(self, mention: str) -> list[str]:
        """Entity linking: exact key, then token-containment match."""
        k = norm_entity(mention)
        if not k:
            return []
        if k in self.adj:
            return [k]
        toks = set(k.split())
        hits = [n for n in self.adj if toks and (toks <= set(n.split()) or set(n.split()) <= toks) and len(n) > 2]
        return sorted(hits, key=len)[:3]

    def traverse(self, seeds: list[str], max_hops: int, per_step: int, today: str) -> list[tuple[KGFact, int]]:
        """Bounded BFS: at most ``per_step`` new neighbour nodes expanded per hop."""
        seen_nodes = set(seeds)
        out: list[tuple[KGFact, int]] = []
        seen_f = set()
        frontier = deque(seeds)
        for hop in range(1, max_hops + 1):
            nxt = []
            for node in list(frontier):
                for i in self.adj.get(node, []):
                    f = self.facts[i]
                    if f.r == "__deleted__" or i in seen_f:
                        continue
                    if f.t_e and f.t_e < today:  # expired fact (validity window)
                        continue
                    seen_f.add(i)
                    out.append((f, hop))
                    for e in (norm_entity(f.e_s), norm_entity(f.e_o)):
                        if e not in seen_nodes and len(nxt) < per_step:
                            seen_nodes.add(e)
                            nxt.append(e)
            frontier = deque(nxt)
            if not frontier:
                break
        return out

    def stats(self) -> dict:
        live = [f for f in self.facts if f.r != "__deleted__"]
        return {"nodes": len(self.adj), "edges": len(live), "backend": self.backend}

    def subgraph(self, seeds: list[str], hops: int = 2, limit: int = 60) -> dict:
        facts = self.traverse(seeds, hops, 12, date.today().isoformat())[:limit]
        nodes, edges = {}, []
        for f, h in facts:
            for e in (f.e_s, f.e_o):
                nodes.setdefault(norm_entity(e), {"id": norm_entity(e), "label": e, "seed": norm_entity(e) in seeds})
            edges.append({"source": norm_entity(f.e_s), "target": norm_entity(f.e_o), "label": f.r, "rho": f.rho, "hop": h})
        return {"nodes": list(nodes.values()), "edges": edges}


class Neo4jKG(MemoryKG):
    """Neo4j-backed store. A local memory mirror keeps linking/traversal fast;
    every write is persisted to Neo4j and traversal runs as a Cypher query."""

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        super().__init__()
        from neo4j import GraphDatabase  # neo4j python driver 6.2.0

        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.driver.verify_connectivity()
        self.database = database
        import neo4j
        self.backend = f"neo4j (driver {getattr(neo4j, '__version__', '?')})"
        with self.driver.session(database=database) as s:
            s.run("CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE")
            res = s.run("MATCH (a:Entity)-[r:REL]->(b:Entity) RETURN a.name AS s, r.type AS r, b.name AS o, "
                        "r.t_s AS ts, r.t_e AS te, r.rho AS rho, r.source AS src")
            for rec in res:
                super().add(KGFact(rec["s"], rec["r"], rec["o"], rec["ts"], rec["te"], rec["rho"] or 0.8, rec["src"] or ""))

    def add(self, f: KGFact) -> None:
        super().add(f)
        with self.driver.session(database=self.database) as s:
            s.run("MERGE (a:Entity {key:$ks}) ON CREATE SET a.name=$s "
                  "MERGE (b:Entity {key:$ko}) ON CREATE SET b.name=$o "
                  "MERGE (a)-[r:REL {type:$r}]->(b) SET r.t_s=$ts, r.t_e=$te, r.rho=$rho, r.source=$src",
                  ks=norm_entity(f.e_s), s=f.e_s, ko=norm_entity(f.e_o), o=f.e_o, r=f.r,
                  ts=f.t_s, te=f.t_e, rho=f.rho, src=f.source)

    def remove(self, f: KGFact) -> None:
        super().remove(f)
        with self.driver.session(database=self.database) as s:
            s.run("MATCH (a:Entity {key:$ks})-[r:REL {type:$r}]->(b:Entity {key:$ko}) DELETE r",
                  ks=norm_entity(f.e_s), r=f.r, ko=norm_entity(f.e_o))

    def traverse(self, seeds, max_hops, per_step, today):
        try:
            q = (f"MATCH p=(a:Entity)-[:REL*1..{int(max_hops)}]-(b:Entity) WHERE a.key IN $seeds "
                 "WITH p LIMIT $lim UNWIND relationships(p) AS r "
                 "WITH DISTINCT r, startNode(r) AS x, endNode(r) AS y "
                 "WHERE r.t_e IS NULL OR r.t_e >= $today "
                 "RETURN x.name AS s, r.type AS r, y.name AS o, r.t_s AS ts, r.t_e AS te, r.rho AS rho, r.source AS src")
            with self.driver.session(database=self.database) as s:
                recs = list(s.run(q, seeds=seeds, lim=per_step * max_hops * 4, today=today))
            out = []
            for rec in recs:
                f = KGFact(rec["s"], rec["r"], rec["o"], rec["ts"], rec["te"], rec["rho"] or 0.8, rec["src"] or "")
                hop = 1 if norm_entity(f.e_s) in seeds or norm_entity(f.e_o) in seeds else 2
                out.append((f, hop))
            return out or super().traverse(seeds, max_hops, per_step, today)
        except Exception as e:  # pragma: no cover
            log.warning("Cypher traversal failed (%s) - memory mirror", e)
            return super().traverse(seeds, max_hops, per_step, today)


class KnowledgeGraph:
    """G_t with versioned, validated updates (Sec. III-D)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.max_hops = int(cfg.dget("retrieval.kg.max_hops", 4))
        self.per_step = int(cfg.dget("retrieval.kg.neighbors_per_step", 12))
        self.min_rel = float(cfg.dget("offline.min_reliability", 0.5))
        self.version = 0
        self.changelog: list[dict] = []
        self.quarantine: list[dict] = []
        self.store = self._connect(cfg)
        self.trusted_sources = {"hotpotqa", "strategyqa", "humaneval", "mbpp", "defects4j", "quixbugs",
                                "python-docs", "java-docs", "wikipedia", "wikidata", "curated", "user", "web"}

    @staticmethod
    def _connect(cfg) -> MemoryKG:
        mode = str(cfg.dget("retrieval.kg.backend", "auto")).lower()
        if mode in ("auto", "neo4j"):
            pwd = os.environ.get(cfg.dget("retrieval.kg.password_env", "NEO4J_PASSWORD"), "")
            if pwd or mode == "neo4j":
                try:
                    return Neo4jKG(cfg.dget("retrieval.kg.uri"), cfg.dget("retrieval.kg.user", "neo4j"), pwd,
                                   cfg.dget("retrieval.kg.database", "neo4j"))
                except Exception as e:
                    if mode == "neo4j":
                        raise
                    log.warning("Neo4j unavailable (%s) - using in-memory KG", e)
        return MemoryKG()

    # ------------------------------------------------- G_t -> G_{t+1}
    def update(self, candidates: list[KGFact], bulk: bool = False) -> dict:
        """Entity alignment, provenance validation, conflict detection and
        reliability assessment before activation (Sec. III-D)."""
        report = {"activated": 0, "aligned": 0, "rejected_provenance": 0, "rejected_reliability": 0,
                  "conflicts": 0, "superseded": 0, "duplicates": 0}
        for f in candidates:
            # 1. entity alignment to existing canonical names
            for attr in ("e_s", "e_o"):
                linked = self.store.link(getattr(f, attr))
                if linked and linked[0] in self.store.names and not bulk:
                    canon = self.store.names[linked[0]]
                    if canon != getattr(f, attr):
                        setattr(f, attr, canon)
                        report["aligned"] += 1
            # 2. provenance validation
            src = (f.source or "").split(":")[0].lower()
            if src not in self.trusted_sources:
                report["rejected_provenance"] += 1
                self.quarantine.append({"fact": f.to_dict(), "reason": "unknown provenance"})
                continue
            # 3. reliability assessment
            if f.rho < self.min_rel:
                report["rejected_reliability"] += 1
                self.quarantine.append({"fact": f.to_dict(), "reason": f"rho={f.rho:.2f} < {self.min_rel}"})
                continue
            existing = self.store.facts_about(f.e_s)
            dup = any(g.r == f.r and norm_entity(g.e_o) == norm_entity(f.e_o) for g in existing)
            if dup:
                report["duplicates"] += 1
                continue
            if bulk:
                self.store.add(f)
                report["activated"] += 1
                continue
            # 4. conflict detection for functional relations with overlapping validity
            conflict = [g for g in existing if g.r == f.r and f.r in FUNCTIONAL_RELATIONS
                        and norm_entity(g.e_s) == norm_entity(f.e_s)
                        and norm_entity(g.e_o) != norm_entity(f.e_o) and _overlaps(g.t_s, g.t_e, f.t_s, f.t_e)]
            if conflict:
                report["conflicts"] += 1
                worst = min(conflict, key=lambda g: g.rho)
                if f.rho > worst.rho + 0.1:  # newer, more reliable evidence supersedes
                    worst.t_e = date.today().isoformat()
                    report["superseded"] += 1
                else:
                    self.quarantine.append({"fact": f.to_dict(), "reason": f"conflicts with {worst.as_text()}"})
                    continue
            self.store.add(f)
            report["activated"] += 1
        if report["activated"]:
            self.version += 1
            self.changelog.append({"version": self.version, "date": date.today().isoformat(), **report})
        return report

    # ------------------------------------------------------- retrieval
    def link_entities(self, mentions: list[str]) -> list[str]:
        seeds: list[str] = []
        for m in mentions:
            for k in self.store.link(m):
                if k not in seeds:
                    seeds.append(k)
        return seeds

    def retrieve(self, query: str, k: int = 10, extra_entities: list[str] | None = None) -> dict:
        mentions = T.entities(query) + (extra_entities or [])
        mentions += [w for w in T.content_tokens(query) if len(w) > 3][:6]
        seeds = self.link_entities(mentions)
        if not seeds:
            return {"facts": [], "seeds": [], "uncertainty": 1.0}
        today = date.today().isoformat()
        facts = self.store.traverse(seeds, self.max_hops, self.per_step, today)
        q_toks = set(T.content_tokens(query))
        scored = []
        for f, hop in facts:
            rel = len(q_toks & set(T.content_tokens(f.as_text()))) / (len(q_toks) or 1)
            scored.append((f, hop, f.rho * (0.5 + rel) / hop))
        scored.sort(key=lambda x: -x[2])
        top = scored[:k]
        # U_G: KG uncertainty = 1 - coverage of query entities x mean reliability
        coverage = len(seeds) / max(1, len(set(T.entities(query))) or 1)
        mean_rho = sum(f.rho for f, _, _ in top) / len(top) if top else 0.0
        u_g = max(0.0, min(1.0, 1.0 - min(1.0, coverage) * mean_rho))
        return {"facts": top, "seeds": seeds, "uncertainty": u_g}

    def support(self, claim: str) -> tuple[float, list[KGFact], bool]:
        """S_KG(c): support of a claim by KG paths; also detects KG contradiction."""
        ents = T.entities(claim)
        seeds = self.link_entities(ents)
        if not seeds:
            return 0.0, [], False
        facts = self.store.traverse(seeds, 2, self.per_step, date.today().isoformat())
        c_toks = {t[:6] for t in T.content_tokens(claim)}          # crude stems: penguins ~ penguin, discovered ~ discoverer
        best, path, contra = 0.0, [], False
        for f, hop in facts:
            ft = {t[:6] for t in T.content_tokens(f.as_text())}
            if not ft:
                continue
            cov = len(c_toks & ft) / len(ft)
            sc = f.rho * cov / (1 + 0.3 * (hop - 1))
            if sc > best:
                best, path = sc, [f]
            # functional relation, same subject, the claim states a *different* value -> contradiction
            # a negated claim ("Paris is not the capital of Germany") with a different value agrees with the KG
            if f.r in FUNCTIONAL_RELATIONS and norm_entity(f.e_s) in norm_entity(claim) and cov >= 0.5                     and not NEGATED.search(claim):
                if norm_entity(f.e_o) not in norm_entity(claim):
                    rel_words = [w for w in f.r.split("_") if len(w) > 2]
                    if all(w in claim.lower() for w in rel_words):
                        obj_nums, claim_nums = T.numbers(f.e_o), T.numbers(claim)
                        if obj_nums and claim_nums and not (obj_nums & claim_nums):
                            contra = True
                        elif not obj_nums:
                            m = re.search(r"\b(?:%s)\s+(?:in|by|of|on)?\s*([A-Z][\w\s.'-]+)" % "|".join(rel_words), claim)
                            if m and norm_entity(m.group(1)) and norm_entity(m.group(1)) != norm_entity(f.e_o) \
                                    and norm_entity(m.group(1)) not in norm_entity(f.e_s):
                                contra = True
        return min(1.0, best), path, contra

    def stats(self) -> dict:
        return {**self.store.stats(), "version": self.version, "quarantined": len(self.quarantine)}
