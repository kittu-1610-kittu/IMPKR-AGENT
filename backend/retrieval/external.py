"""Live external knowledge for real-time, up-to-date retrieval.

* Wikidata (external structured knowledge base / KG): entity linking with
  ``wbsearchentities`` and complete statements with ``wbgetentities``,
  including validity qualifiers (start/end time) so that *current* facts are
  distinguished from past ones (Eq. 12: g = (e_s, r, e_o, t_s, t_e, rho)).
* DuckDuckGo Instant Answers (external Web abstract).

Wikipedia search/extracts live in ``web_search.py``.  All calls time out
quickly and fail soft so that retrieval never blocks on a slow service.
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from backend.core import text as T

log = logging.getLogger("impkr.external")
HEADERS = {"User-Agent": "IMPKR-Agent-research/1.0 (evidence-grounded QA)"}
WD_API = "https://www.wikidata.org/w/api.php"
DDG_API = "https://api.duckduckgo.com/"

# properties that usually answer factual questions about an entity
CORE_PROPS = {"P1308": "officeholder", "P6": "head of government", "P35": "head of state", "P36": "capital",
              "P17": "country", "P57": "director", "P58": "screenwriter", "P161": "cast member", "P569": "date of birth",
              "P570": "date of death", "P19": "place of birth", "P20": "place of death", "P571": "inception",
              "P577": "publication date", "P1082": "population", "P50": "author", "P131": "located in",
              "P112": "founded by", "P169": "chief executive officer", "P488": "chairperson", "P26": "spouse",
              "P106": "occupation", "P69": "educated at", "P27": "country of citizenship", "P39": "position held",
              "P102": "member of political party", "P31": "instance of", "P159": "headquarters location",
              "P176": "manufacturer", "P178": "developer", "P286": "head coach", "P1037": "director / manager",
              "P206": "located in or next to body of water", "P2046": "area", "P38": "currency", "P37": "official language",
              "P166": "award received", "P175": "performer", "P86": "composer", "P136": "genre", "P495": "country of origin"}
PERSON_PROPS = {"P1308", "P6", "P35", "P169", "P488", "P57", "P58", "P50", "P112", "P26", "P286", "P175", "P86",
                "P161", "P1037", "P178"}
TIME_PROPS = {"P569", "P570", "P571", "P577", "P580", "P582"}
PLACE_PROPS = {"P19", "P20", "P131", "P36", "P159", "P17", "P206", "P27", "P495"}
QUANT_PROPS = {"P1082", "P2046"}
# generic facts that rarely answer a question; kept only when the question asks for them
LOW_INFO_PROPS = {"P31", "P17", "P131", "P27", "P495", "P37", "P38"}
SKIP_PROP = re.compile(r"(?i)category|commons|label|\blist\b|identifier|\bid\b|image|logo|website|url|template|audio|"
                       r"pronunciation|described by|said to be the same|different from|topic's main|flag|coat of arms|"
                       r"locator map|hashtag|username|subreddit|signature|icon|banner|page|portal|gallery|video|"
                       r"official name|short name|demonym|subclass of|part of the series|studied by|on focus list")
QWORDS = {"who", "whom", "whose", "what", "which", "when", "where", "why", "how", "is", "are", "was", "were", "do",
          "does", "did", "can", "could", "the", "a", "an", "current", "currently", "latest", "present", "today",
          "now", "name", "tell", "me", "please", "list"}


import hashlib
import json
import sqlite3
import threading
import time as _time
from pathlib import Path

_CACHE_TTL_S = 24 * 3600          # live knowledge is re-fetched at most once a day
_MIN_GAP_S = 0.2                  # polite spacing between request starts, per host (avoids HTTP 429 bursts)
_rate_lock = threading.Lock()
_host_next: dict[str, float] = {}
_host_cool: dict[str, float] = {}               # host -> time until which it is cooling down after HTTP 429
_host_sem: dict[str, threading.Semaphore] = {}
_db_lock = threading.Lock()
_db = None
_mem: dict[str, tuple[float, object]] = {}      # parsed responses (a 400 KB Wikidata entity parses in ~10 ms)
_inflight: dict[str, threading.Event] = {}
_inflight_lock = threading.Lock()
_label_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="wd-labels")


def _cache_db():
    global _db
    if _db is None:
        p = Path(__file__).resolve().parents[2] / "data" / "external_cache.sqlite"
        p.parent.mkdir(parents=True, exist_ok=True)
        _db = sqlite3.connect(str(p), check_same_thread=False)
        _db.execute("CREATE TABLE IF NOT EXISTS http(k TEXT PRIMARY KEY, ts REAL, body TEXT)")
    return _db


def _cache_get(key: str):
    m = _mem.get(key)
    if m and _time.time() - m[0] < _CACHE_TTL_S:
        return m[1]
    with _db_lock:
        row = _cache_db().execute("SELECT ts, body FROM http WHERE k=?", (key,)).fetchone()
    if row and _time.time() - row[0] < _CACHE_TTL_S:
        body = json.loads(row[1])
        _mem[key] = (row[0], body)
        return body
    return None


def _cache_put(key: str, body) -> None:
    if len(_mem) > 512:
        _mem.clear()
    _mem[key] = (_time.time(), body)
    with _db_lock:
        _cache_db().execute("INSERT OR REPLACE INTO http VALUES(?,?,?)", (key, _time.time(), json.dumps(body)))
        _cache_db().commit()


def _get(url: str, params: dict, timeout: float, tries: int = 3):
    """Cached, rate-limited GET. Wikimedia APIs answer bursts with HTTP 429; request starts are
    spaced per host, Retry-After is honoured (capped), repeated requests come from a 24 h cache,
    and concurrent identical requests (Web branch and KG linking ask the same thing) share one fetch."""
    key = hashlib.sha1((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    hit = _cache_get(key)
    if hit is not None:
        return hit
    with _inflight_lock:
        ev = _inflight.get(key)
        owner = ev is None
        if owner:
            ev = _inflight[key] = threading.Event()
    if not owner:
        ev.wait(timeout * tries + 5)
        hit = _cache_get(key)
        if hit is not None:
            return hit
    try:
        return _fetch(url, params, timeout, tries, key)
    finally:
        if owner:
            with _inflight_lock:
                _inflight.pop(key, None)
            ev.set()


def _fetch(url: str, params: dict, timeout: float, tries: int, key: str):
    """At most 2 requests in flight per host, starts spaced by _MIN_GAP_S; after HTTP 429 the
    whole host cools down (Retry-After, capped), so a burst is not answered with more requests."""
    import requests
    from urllib.parse import urlparse
    host = urlparse(url).netloc
    with _rate_lock:
        sem = _host_sem.setdefault(host, threading.Semaphore(2))
    last = None
    for k in range(min(tries, 2)):
        with _rate_lock:                                      # reserve a start slot for this host
            now = _time.time()
            slot = max(now, _host_next.get(host, 0.0), _host_cool.get(host, 0.0))
            _host_next[host] = slot + _MIN_GAP_S
        if slot - now > 3.0:                                  # host is cooling down: fail fast
            raise RuntimeError(f"{host} rate-limited; cooling down")
        if slot > now:
            _time.sleep(slot - now)
        try:
            with sem:
                r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                ra = r.headers.get("retry-after", "")
                delay = min(3.0, float(ra)) if ra.replace(".", "", 1).isdigit() else 1.0 * (k + 1)
                with _rate_lock:
                    _host_cool[host] = max(_host_cool.get(host, 0.0), _time.time() + delay)
                last = RuntimeError(f"HTTP {r.status_code}")
                continue
            r.raise_for_status()
            body = r.json()
            _cache_put(key, body)
            return body
        except Exception as e:
            last = e
            if isinstance(e, requests.exceptions.Timeout):
                break                                         # a timed-out service is not retried
            _time.sleep(0.4 * (k + 1))
    raise last


def _fmt_time(v: str | None) -> str | None:
    if not v:
        return None
    m = re.match(r"[+-]?(\d{4})-(\d{2})-(\d{2})", v)
    if not m:
        return None
    y, mo, d = m.groups()
    return f"{y}" if mo == "00" else f"{y}-{mo}" if d == "00" else f"{y}-{mo}-{d}"


class ExternalKnowledge:
    _pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="ext")   # Wikidata throttles bursts
    _cache: dict = {}

    def __init__(self, cfg):
        self.online = bool(cfg.dget("retrieval.web.online", False))
        self.timeout = float(cfg.dget("retrieval.web.timeout_s", 6))
        contact = str(cfg.dget("retrieval.web.contact", "") or "").strip()
        if contact:            # Wikimedia gives identified clients higher rate limits (User-Agent policy)
            HEADERS["User-Agent"] = f"IMPKR-Agent-research/1.0 ({contact})"
        self.max_entities = int(cfg.dget("retrieval.external.max_entities", 3))
        self.max_facts = int(cfg.dget("retrieval.external.max_facts", 6))

    # ------------------------------------------------------------ linking
    @staticmethod
    def mentions(question: str) -> list[str]:
        """Candidate entity mentions: capitalised spans, then n-grams of the question core
        (works for lower-case questions such as 'who is current prime minister of india')."""
        out = [e for e in T.entities(question) if not e.isdigit()]
        toks = [t for t in re.findall(r"[A-Za-z0-9'\-]+", question)]
        core = [t for t in toks if t.lower() not in QWORDS]
        for n in (4, 3, 2, 1):
            for i in range(len(core) - n + 1):
                gram = core[i:i + n]
                if gram[0].lower() in T.STOP or gram[-1].lower() in T.STOP:
                    continue
                if n == 1 and (gram[0].lower() in T.STOP or len(gram[0]) < 3):
                    continue
                phrase = " ".join(gram)
                if phrase.lower() not in (o.lower() for o in out):
                    out.append(phrase)
        return out[:8]

    def _search(self, phrase: str) -> list[dict]:
        key = ("search", phrase.lower())
        if key in self._cache:
            return self._cache[key]
        import time as _t
        for attempt in range(2):
            try:
                data = _get(WD_API, {"action": "wbsearchentities", "search": phrase, "language": "en", "limit": 2,
                                     "format": "json"}, self.timeout)
                hits = [{"id": h["id"], "label": h.get("label", ""), "description": h.get("description", ""),
                         "phrase": phrase} for h in data.get("search", [])]
                self._cache[key] = hits
                return hits
            except Exception as e:
                log.debug("wikidata search failed for %s (attempt %d): %s", phrase, attempt + 1, e)
                _t.sleep(0.5)
        return []

    @staticmethod
    def _same_case(label: str, question: str) -> bool:
        """The title's capitalised words (after a leading article) are capitalised in the question
        too.  A question written in lower case gives no signal and always passes."""
        if not any(ch.isupper() for ch in question):       # "who is current prime minister of india"
            return True
        words = re.sub(r"\s*\(.*?\)\s*", " ", label).split()
        if words and words[0].lower() in ("the", "a", "an"):
            words = words[1:]
        for w in words:
            if len(w) > 2 and w[0].isupper():
                m = re.search(rf"\b{re.escape(w)}\b", question, flags=re.I)
                if m and not m.group(0)[0].isupper() and m.start() > 0:
                    return False
        return True

    def link(self, question: str) -> list[dict]:
        """Entity linking through Wikipedia search (robust to lower-case, paraphrased
        questions), then page -> Wikidata item via pageprops.  Two requests in total."""
        key = ("link", question.lower())
        if key in self._cache:
            return self._cache[key]
        from .web_search import question_titles, wiki_pages, WebRetriever
        # names and phrases written in the question first, then Wikipedia's best pages for it.
        # One shared lookup (two concurrent requests) gives titles, Wikidata ids and intros,
        # the same lookup the Web branch uses, so linking costs no extra round trip.
        res = wiki_pages(WebRetriever.keywords(question), question_titles(question), self.timeout)
        pages = [p for p in res["titles"] if p] + res["search"]
        nq = f" {T.normalize_answer(question)} "
        ents, seen = [], set()
        for rank, p in enumerate(pages[:10]):
            label, qid = p["title"], p.get("qid")
            if qid and qid not in seen and "(disambiguation)" not in label:
                seen.add(qid)
                core = T.normalize_answer(re.sub(r"\s*\(.*?\)\s*", " ", label))
                # entities whose name is written in the question are the ones it is about; a title
                # capitalised where the question is not names something else ("A Walk on the Moon" for
                # "...walk on the Moon", the band "The Vaccines" for "vaccines")
                named = bool(core) and f" {core} " in nq and self._same_case(label, question)
                ents.append({"id": qid, "label": label, "phrase": p.get("requested", label), "rank": rank, "named": named,
                             "core_len": len(core), "qualified": "(" in label})
        # the longest name written in the question first ("Taj Mahal" over "Taj"); for the same name the
        # main article before a qualified one ("Romeo and Juliet", not "Romeo and Juliet (1954 film)")
        ents.sort(key=lambda e: (not e["named"], -e["core_len"] if e["named"] else 0,
                                 e["qualified"] if e["named"] else False, e["rank"]))
        ents = ents[: self.max_entities]
        self._cache[key] = ents
        return ents

    # -------------------------------------------------------------- facts
    @staticmethod
    def _stems(text: str) -> set[str]:
        """Crude stems (first 6 letters) so that 'discovered' matches the property 'discoverer or
        inventor', 'directed' matches 'director' and 'invented' matches 'inventor'."""
        return {t[:6] for t in T.content_tokens(text)}

    def facts(self, entities: list[dict], question: str) -> list[dict]:
        if not entities:
            return []
        named = {e["id"] for e in entities if e.get("named")}

        def one(qid):                 # one request per entity, concurrently (the largest one sets the time)
            try:
                return _get(WD_API, {"action": "wbgetentities", "ids": qid, "props": "claims|labels|descriptions",
                                     "languages": "en", "format": "json"}, self.timeout).get("entities", {})
            except Exception as e:
                log.debug("wikidata entity %s failed: %s", qid, e)
                return {}
        data = {"entities": {}}
        for part in _label_pool.map(one, [e["id"] for e in entities]):
            data["entities"].update(part)
        raw, need, pending = [], set(), []
        q_toks = set(T.content_tokens(question))
        q_stems = self._stems(question)
        for qid, ent in data.get("entities", {}).items():
            label = ent.get("labels", {}).get("en", {}).get("value", qid)
            desc = ent.get("descriptions", {}).get("en", {}).get("value", "")
            if desc:
                raw.append({"s": label, "qid": qid, "p": "description", "pid": "description", "v": desc, "vid": None,
                            "start": None, "end": None, "rank": "normal"})
            noncore = 0
            for pid, stmts in ent.get("claims", {}).items():
                if pid not in CORE_PROPS:
                    # other properties only for the entity the question names (label lookups are rate-limited)
                    if qid not in named and named:
                        continue
                    noncore += 1
                    if noncore > 30:
                        continue
                # long lists (cast, awards, twin towns) are capped: every value needs a label lookup;
                # preferred-rank (current) statements are kept first
                stmts = sorted(stmts, key=lambda s: s.get("rank") != "preferred")
                for st in stmts[:6 if pid in CORE_PROPS else 3]:
                    if st.get("rank") == "deprecated":
                        continue
                    snak = st.get("mainsnak", {})
                    dv = snak.get("datavalue", {})
                    typ, val = dv.get("type"), dv.get("value")
                    if typ == "wikibase-entityid":
                        v, vid = None, val.get("id")
                        if pid in CORE_PROPS:
                            need.add(vid)
                        else:
                            pending.append((pid, vid))
                    elif typ == "time":
                        v, vid = _fmt_time(val.get("time")), None
                    elif typ == "quantity":
                        if pid not in CORE_PROPS:
                            continue
                        v, vid = val.get("amount", "").lstrip("+"), None
                    elif typ == "monolingualtext":
                        v, vid = val.get("text"), None
                    elif typ == "string" and pid in CORE_PROPS:
                        v, vid = val, None
                    else:
                        continue
                    quals = st.get("qualifiers", {})
                    start = _fmt_time(quals.get("P580", [{}])[0].get("datavalue", {}).get("value", {}).get("time")) if "P580" in quals else None
                    end = _fmt_time(quals.get("P582", [{}])[0].get("datavalue", {}).get("value", {}).get("time")) if "P582" in quals else None
                    raw.append({"s": label, "qid": qid, "p": CORE_PROPS.get(pid), "pid": pid, "v": v, "vid": vid,
                                "start": start, "end": end, "rank": st.get("rank", "normal")})
                    need.add(pid) if pid not in CORE_PROPS else None
        # phase 1: core values + names of the other properties; phase 2: values of the other
        # properties only when the property's name matches a word of the question
        labels = self._labels(list(need))
        rel_pids = {p for p, _ in pending
                    if labels.get(p) and self._stems(labels[p]) & q_stems and not SKIP_PROP.search(labels[p])}
        if rel_pids:
            labels.update(self._labels([v for p, v in pending if p in rel_pids]))
        ql = question.lower()
        wants = (PERSON_PROPS if re.search(r"\b(who|whom|whose)\b", ql) else
                 TIME_PROPS if re.search(r"\b(when|what year|which year|what date)\b", ql) else
                 PLACE_PROPS if re.search(r"\bwhere\b", ql) else
                 QUANT_PROPS if re.search(r"\bhow (many|much|large|big)\b", ql) else set())
        wants_now = bool(re.search(r"\b(current|currently|now|present|today|latest|incumbent)\b", ql))
        out = []
        for f in raw:
            if f["vid"]:
                f["v"] = labels.get(f["vid"])
            if not f["p"]:
                f["p"] = labels.get(f["pid"], f["pid"])
            if not f["v"] or not f["p"] or (f["pid"] not in CORE_PROPS and f["pid"] != "description"
                                            and (SKIP_PROP.search(f["p"]) or re.fullmatch(r"P\d+", f["p"]))):
                continue
            subj = set(T.content_tokens(f["s"]))
            asked = q_toks - subj                                  # question words not already in the subject
            # informative overlap: words the property/value add beyond the subject's own name
            rel = len({t[:6] for t in asked} & (self._stems(f"{f['p']} {f['v']}") - {t[:6] for t in subj}))
            rel += 1.0 if f["pid"] in CORE_PROPS else 0.0
            rel += 2.0 if f["pid"] in wants else 0.0
            if f["pid"] in LOW_INFO_PROPS and f["pid"] not in wants:
                rel -= 2.0                                         # 'instance of', 'country': low information
            rel += 0.8 if f["pid"] == "description" else 0.0
            rel += 1.5 if f["qid"] in named else 0.0             # the entity the question names
            current = (f["start"] is not None and f["end"] is None) or f["rank"] == "preferred"
            if f["end"] is not None:
                rel -= 1.5 if wants_now else 0.3                   # ended facts are not "current"
            elif current:
                rel += 1.5 if wants_now else 0.3
            f["current"] = current
            f["score"] = rel
            out.append(f)
        out.sort(key=lambda f: (-f["score"], f["end"] is not None))
        # only facts that carry information for this question (score > 0) are evidence
        return [f for f in out if f["score"] > 0][: self.max_facts]

    def _labels(self, ids: list[str]) -> dict[str, str]:
        labels: dict[str, str] = {}
        todo = sorted({i for i in ids if i and ("label", i) not in self._cache})

        def batch(chunk):
            try:
                data = _get(WD_API, {"action": "wbgetentities", "ids": "|".join(chunk), "props": "labels",
                                     "languages": "en", "format": "json"}, self.timeout)
                for k, e in data.get("entities", {}).items():
                    self._cache[("label", k)] = e.get("labels", {}).get("en", {}).get("value")
            except Exception as e:
                log.warning("wikidata labels failed: %s", e)

        # batches of 50 ids, fetched concurrently (one round trip instead of one per batch)
        list(_label_pool.map(batch, [todo[i:i + 50] for i in range(0, len(todo), 50)]))
        for i in ids:
            labels[i] = self._cache.get(("label", i))
        return labels

    @staticmethod
    def fact_text(f: dict) -> str:
        if f["pid"] == "description":
            return f"{f['s']} is {f['v']}."
        when = ""
        if f["start"] and f["end"]:
            when = f" (from {f['start']} until {f['end']})"
        elif f["start"]:
            when = f" (since {f['start']}; current)"
        elif f["end"]:
            when = f" (until {f['end']})"
        return f"{f['s']} {f['p']}: {f['v']}{when}."

    def wikidata(self, question: str) -> tuple[list[dict], list[dict]]:
        """Returns (linked entities, ranked facts)."""
        if not self.online:
            return [], []
        try:
            ents = self.link(question)
            return ents, self.facts(ents, question)
        except Exception as e:
            log.warning("Wikidata retrieval failed: %s", e)
            return [], []

    # --------------------------------------------------------- DuckDuckGo
    def duckduckgo(self, question: str) -> list[dict]:
        if not self.online:
            return []
        try:
            d = _get(DDG_API, {"q": question, "format": "json", "no_html": 1, "skip_disambig": 1}, self.timeout, tries=1)
        except Exception as e:
            log.debug("DuckDuckGo failed: %s", e)
            return []
        out = []
        text = d.get("AbstractText") or d.get("Answer") or ""
        if text:
            out.append({"id": f"ddg:{d.get('AbstractURL') or question}", "title": d.get("Heading") or "DuckDuckGo",
                        "text": text[:1200], "url": d.get("AbstractURL"), "updated_at": date.today().isoformat(),
                        "reliability": 0.75, "source_type": "web"})
        for rt in (d.get("RelatedTopics") or [])[:2]:
            if isinstance(rt, dict) and rt.get("Text"):
                out.append({"id": f"ddg:{rt.get('FirstURL')}", "title": rt.get("Text", "")[:60], "text": rt["Text"],
                            "url": rt.get("FirstURL"), "updated_at": date.today().isoformat(), "reliability": 0.6,
                            "source_type": "web"})
        return out
