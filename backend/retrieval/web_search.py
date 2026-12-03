"""S_web: Web / document retrieval.

online=true  -> Wikipedia search + extracts API (real-time retrieval for freshness)
online=false -> Okapi-BM25 document search over the local document collection
"""
from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter

from backend.core import text as T

log = logging.getLogger("impkr.web")


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: list[dict] = []
        self.tf: list[Counter] = []
        self.df: Counter = Counter()
        self.avgdl = 0.0
        self._lock = threading.RLock()

    def add(self, docs: list[dict]) -> None:
        with self._lock:
            for d in docs:
                toks = T.content_tokens(f"{d.get('title', '')} {d.get('text', '')}")
                c = Counter(toks)
                self.docs.append(d)
                self.tf.append(c)
                self.df.update(c.keys())
            self.avgdl = sum(sum(c.values()) for c in self.tf) / max(1, len(self.tf))

    def search(self, q: str, k: int = 5) -> list[tuple[dict, float]]:
        qt = T.content_tokens(q)
        N = len(self.docs)
        if not N or not qt:
            return []
        scores = []
        with self._lock:
            for i, tf in enumerate(self.tf):
                dl = sum(tf.values()) or 1
                s = 0.0
                for t in qt:
                    if t not in tf:
                        continue
                    idf = math.log(1 + (N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    s += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                if s > 0:
                    scores.append((i, s))
        scores.sort(key=lambda x: -x[1])
        return [(self.docs[i], s) for i, s in scores[:k]]


_SEARCH_CACHE: dict = {}
_PAGES_POOL = None
EXPLAIN_Q = re.compile(r"(?i)^\s*(why|how (do|does|did|is|are|can|was|were))\b")

# abbreviations that search engines match poorly ("Palnadu MP" finds no member of parliament)
ABBREV = {"MP": "Member of Parliament", "MLA": "Member of the Legislative Assembly", "CM": "Chief Minister",
          "PM": "Prime Minister", "CEO": "chief executive officer", "MLC": "Member of the Legislative Council",
          "VP": "Vice President", "UN": "United Nations", "UK": "United Kingdom", "USA": "United States",
          "US": "United States"}
ROLE_Q = re.compile(r"(?i)\b(member of parliament|member of the legislative (assembly|council)|chief minister|"
                    r"prime minister|governor|mayor|minister|president|chairman|chairperson|collector|"
                    r"chief executive officer|ceo|founder|captain|head coach|speaker)\b")


def expand_abbrev(q: str) -> str:
    """'who is Palnadu MP' -> 'who is Palnadu Member of Parliament' (upper-case abbreviations only)."""
    return re.sub(r"\b(" + "|".join(ABBREV) + r")s?\b", lambda m: ABBREV[m.group(1)], q)
SEARCH_K = 6          # fixed so the Web branch and Wikidata linking issue the identical (shared) request


def question_titles(q: str) -> list[str]:
    """Page titles to try directly: names written in the question, then its multi-word phrases."""
    from .external import ExternalKnowledge
    out = [e for e in T.entities(q) if not e.isdigit()][:2]
    for p in [m for m in ExternalKnowledge.mentions(q) if len(m.split()) >= 2][:3]:
        if p.lower() not in (o.lower() for o in out):
            out.append(p)
    return out


def _parse_pages(data: dict) -> tuple[dict, dict]:
    q = data.get("query", {})
    redirect = {r["from"]: r["to"] for r in q.get("normalized", []) + q.get("redirects", [])}
    pages = {}
    for p in q.get("pages", {}).values():
        if "missing" in p or "invalid" in p:
            continue
        pages[p["title"]] = {"title": p["title"], "pageid": p.get("pageid"),
                             "qid": p.get("pageprops", {}).get("wikibase_item"),
                             "extract": (p.get("extract") or "").strip(), "touched": p.get("touched", "")[:10],
                             "index": p.get("index", 99)}
    return pages, redirect


def wiki_pages(search: str | None, titles: list[str], timeout: float) -> dict:
    """Wikipedia in one round trip: a generator search returning each hit's intro extract and
    Wikidata id, and (concurrently) the same for explicit titles.  Replaces the former
    search -> extracts -> pageprops chain (three sequential requests)."""
    global _PAGES_POOL
    from concurrent.futures import ThreadPoolExecutor
    from .external import _get
    if _PAGES_POOL is None:
        _PAGES_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="wiki")
    common = {"action": "query", "prop": "pageprops|extracts|info", "ppprop": "wikibase_item", "exintro": 1,
              "explaintext": 1, "exlimit": "max", "redirects": 1, "format": "json"}
    fs = _PAGES_POOL.submit(_get, WebRetriever.WIKI, {**common, "generator": "search", "gsrsearch": search,
                                                       "gsrlimit": SEARCH_K}, timeout) if search else None
    ft = _PAGES_POOL.submit(_get, WebRetriever.WIKI, {**common, "titles": "|".join(titles[:8])}, timeout) if titles else None
    out = {"search": [], "titles": []}
    if fs is not None:
        try:
            pages, _ = _parse_pages(fs.result(timeout=timeout + 2))
            out["search"] = sorted(pages.values(), key=lambda p: p["index"])
        except Exception as e:
            log.warning("Wikipedia search failed for %r: %s", search, e)
    if ft is not None:
        try:
            pages, redirect = _parse_pages(ft.result(timeout=timeout + 2))
            for t in titles[:8]:
                final = redirect.get(redirect.get(t, t), redirect.get(t, t))
                p = pages.get(final)
                out["titles"].append({**p, "requested": t} if p else None)
        except Exception as e:
            log.warning("Wikipedia title lookup failed: %s", e)
    return out


def wiki_search(query: str, k: int, timeout: float) -> list[str]:
    """Cached Wikipedia title search shared by the Web branch and Wikidata entity linking."""
    key = (query.lower(), k)
    if key not in _SEARCH_CACHE:
        from .external import _get
        try:
            data = _get(WebRetriever.WIKI, {"action": "query", "list": "search", "srsearch": query, "srlimit": k,
                                            "format": "json"}, timeout)
            _SEARCH_CACHE[key] = [h["title"] for h in data.get("query", {}).get("search", [])]
        except Exception as e:
            log.warning("Wikipedia search failed for %r: %s", query, e)
            return []
    return _SEARCH_CACHE[key]


class WebRetriever:
    WIKI = "https://en.wikipedia.org/w/api.php"

    def __init__(self, cfg):
        self.online = bool(cfg.dget("retrieval.web.online", False))
        self.timeout = float(cfg.dget("retrieval.web.timeout_s", 6))
        self.ddg_grace_s = float(cfg.dget("retrieval.web.ddg_grace_s", 0.4))
        self.local = BM25()

    def add_local(self, docs: list[dict]) -> None:
        self.local.add(docs)

    @staticmethod
    def keywords(q: str) -> str:
        """Search-engine query: named entities first, then content words."""
        ents = [e for e in T.entities(q) if not e.isdigit()]
        words = [w for w in T.content_tokens(q) if not any(w in e.lower() for e in ents)]
        return " ".join(ents + words[:6]).strip() or q

    @staticmethod
    def second_hop(q: str, pages: list[dict]) -> str | None:
        """Search for the office holder of a place that the first page links to the question's place:
        a result title that the top page's text mentions (and the question does not)."""
        role = ROLE_Q.search(expand_abbrev(q))
        if not role or not pages:
            return None
        top = pages[0]
        text, ql = (top.get("extract") or "").lower(), q.lower()
        for p in pages[1:10]:
            name = re.sub(r"\s*\(.*?\)\s*", "", p["title"]).strip()
            if name and name.lower() in text and name.lower() not in ql and name != top["title"]:
                return f"{name} {role.group(0)}"
        return None

    def _wiki(self, q: str, k: int, extra: list[str] | None = None) -> list[dict]:
        """Live Wikipedia: names written in the question, the keyword search (both in one round
        trip, shared with Wikidata linking) and, in the full pipeline, one sub-question search."""
        named = question_titles(q)
        # "Palnadu MP" is not a page; the place without the role abbreviation is ("Palnadu")
        bare = [re.sub(r"\s*\b(" + "|".join(ABBREV) + r")s?\b\s*", " ", t).strip() for t in named]
        named = list(dict.fromkeys(b if b else t for t, b in zip(named, bare)))
        n_named = len([e for e in T.entities(q) if not e.isdigit()][:2])
        # why/how questions: the full question ranks explanatory pages first ("Why is the sky blue" ->
        # Diffuse sky radiation); its keywords alone find names ("sky blue" -> a Wilco album)
        search = q.strip().rstrip("?") if EXPLAIN_Q.search(q) else self.keywords(q)
        search = expand_abbrev(search)
        res = wiki_pages(search, named, self.timeout)
        tp = res["titles"]
        pages = [p for p in tp[:n_named] if p] + res["search"] + [p for p in tp[n_named:] if p]
        hop = self.second_hop(q, pages)
        if hop:
            # office-holder questions often name a district or region whose representative is listed
            # under another place ("Palnadu MP" -> Palnadu district, HQ Narasaraopet -> Narasaraopet's MP)
            try:
                hop_pages = [dict(p, hop=hop) for p in wiki_pages(hop, [], self.timeout)["search"][:3]]
                pages = pages[:3] + hop_pages + pages[3:]
            except Exception as e:                                              # pragma: no cover
                log.debug("second hop failed (%s)", e)
        for x in (extra or [])[:1]:
            pages += wiki_pages(self.keywords(x), [], self.timeout)["search"][:2]
        out, seen = [], set()
        for p in pages:
            if p["title"] in seen or not p["extract"]:
                continue
            seen.add(p["title"])
            out.append({"id": f"wiki:{p['pageid']}", "title": p["title"], "text": p["extract"][:1500],
                        "url": f"https://en.wikipedia.org/wiki/{p['title'].replace(' ', '_')}",
                        "updated_at": p["touched"], "reliability": 0.75, "hop": p.get("hop")})
        return out[: k + 3]

    def search(self, q: str, k: int = 5, extra: list[str] | None = None) -> list[tuple[dict, float]]:
        out: list[tuple[dict, float]] = []
        if self.online:
            ext = getattr(self, "external", None)
            ddg = None
            if ext is not None:                      # DuckDuckGo runs concurrently with Wikipedia
                from .external import ExternalKnowledge
                ddg = ExternalKnowledge._pool.submit(ext.duckduckgo, q)
            try:
                docs = self._wiki(q, k, extra)
                # live pages are ranked by search order and topical overlap with the question
                # (abbreviations spelled out: "MP" is written "Member of Parliament" in the pages); a
                # second-hop page is scored against its own search, which the first page led to
                qx = expand_abbrev(q)
                out += [(d, min(1.0, 0.55 + 0.5 * T.overlap(d.get("hop") or qx, d["title"] + " " + d["text"][:400])
                                - 0.04 * i)) for i, d in enumerate(docs)]
            except Exception as e:
                log.warning("Wikipedia search failed (%s) - local documents only", e)
            if ddg is not None:
                try:
                    # short grace period after Wikipedia: a slow DuckDuckGo answer is not waited for
                    # (it still completes in the background and is cached for the next question)
                    out += [(d, 0.7 - 0.1 * i) for i, d in enumerate(ddg.result(timeout=self.ddg_grace_s))]
                except Exception as e:
                    log.debug("DuckDuckGo skipped: %s", e)
        hits = self.local.search(q, k)
        if hits:
            mx = hits[0][1] or 1.0
            out += [(d, 0.9 * s / mx) for d, s in hits]
        out.sort(key=lambda x: -x[1])
        return out[: k + 3]
