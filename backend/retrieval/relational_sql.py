"""S_rel: relational retrieval over an SQL database (SQLite + FTS5/BM25).

Tables
  documents(id, title, text, dataset, source_type, reliability, updated_at)
  facts(subject, relation, object, valid_from, valid_to, reliability, source)
  code_snippets(name, doc, code, language, tags)
  bug_patterns(pattern, description, fix_hint, language)
"""
from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path

from backend.core import text as T

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, title TEXT, text TEXT, dataset TEXT,
  source_type TEXT, reliability REAL DEFAULT 0.8, updated_at TEXT);
CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT, relation TEXT,
  object TEXT, valid_from TEXT, valid_to TEXT, reliability REAL DEFAULT 0.8, source TEXT);
CREATE TABLE IF NOT EXISTS code_snippets(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, doc TEXT,
  code TEXT, language TEXT, tags TEXT);
CREATE TABLE IF NOT EXISTS bug_patterns(id INTEGER PRIMARY KEY AUTOINCREMENT, pattern TEXT,
  description TEXT, fix_hint TEXT, language TEXT);
CREATE TABLE IF NOT EXISTS query_log(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, query TEXT,
  decision TEXT, trust REAL, failures TEXT);
CREATE INDEX IF NOT EXISTS ix_facts_s ON facts(subject);
"""


class SQLStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.fts = self._try_fts()

    def _try_fts(self) -> bool:
        try:
            self.conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(id UNINDEXED, title, text)")
            return True
        except sqlite3.OperationalError:
            return False

    # ------------------------------------------------------------ writes
    def add_documents(self, docs: list[dict]) -> int:
        with self._lock:
            n = 0
            for d in docs:
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO documents VALUES(?,?,?,?,?,?,?)",
                    (d["id"], d.get("title", ""), d.get("text", ""), d.get("dataset", ""),
                     d.get("source_type", "doc"), d.get("reliability", 0.8), d.get("updated_at", "2024-01-01")))
                if cur.rowcount and self.fts:
                    self.conn.execute("INSERT INTO documents_fts VALUES(?,?,?)", (d["id"], d.get("title", ""), d.get("text", "")))
                n += cur.rowcount
            self.conn.commit()
            return n

    def add_facts(self, facts: list[dict]) -> None:
        with self._lock:
            self.conn.executemany(
                "INSERT INTO facts(subject,relation,object,valid_from,valid_to,reliability,source) VALUES(?,?,?,?,?,?,?)",
                [(f["e_s"], f["r"], f["e_o"], f.get("t_s"), f.get("t_e"), f.get("rho", 0.8), f.get("source", ""))
                 for f in facts])
            self.conn.commit()

    def add_snippets(self, snippets: list[dict]) -> None:
        with self._lock:
            self.conn.executemany("INSERT INTO code_snippets(name,doc,code,language,tags) VALUES(?,?,?,?,?)",
                                  [(s["name"], s.get("doc", ""), s["code"], s.get("language", "python"),
                                    ",".join(s.get("tags", []))) for s in snippets])
            self.conn.commit()

    def add_bug_patterns(self, pats: list[dict]) -> None:
        with self._lock:
            self.conn.executemany("INSERT INTO bug_patterns(pattern,description,fix_hint,language) VALUES(?,?,?,?)",
                                  [(p["pattern"], p["description"], p["fix_hint"], p.get("language", "python"))
                                   for p in pats])
            self.conn.commit()

    def log_query(self, ts: str, query: str, decision: str, trust: float, failures: str) -> None:
        with self._lock:
            self.conn.execute("INSERT INTO query_log(ts,query,decision,trust,failures) VALUES(?,?,?,?,?)",
                              (ts, query, decision, trust, failures))
            self.conn.commit()

    def count(self, table: str) -> int:
        with self._lock:
            return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def is_empty(self) -> bool:
        return self.count("documents") == 0 and self.count("code_snippets") == 0

    # ------------------------------------------------------------- reads
    def _fts_query(self, q: str) -> str:
        toks = [t for t in T.content_tokens(q) if re.fullmatch(r"[a-z0-9_]+", t)][:12]
        return " OR ".join(f'"{t}"' for t in toks)

    def search_documents(self, q: str, k: int = 8) -> list[dict]:
        with self._lock:
            rows = []
            if self.fts and self._fts_query(q):
                rows = self.conn.execute(
                    "SELECT d.*, bm25(documents_fts) AS s FROM documents_fts f JOIN documents d ON d.id=f.id "
                    "WHERE documents_fts MATCH ? ORDER BY s LIMIT ?", (self._fts_query(q), k)).fetchall()
                rows = [dict(r) | {"bm25": -r["s"]} for r in rows]
            if not rows:
                toks = T.content_tokens(q)[:6]
                if not toks:
                    return []
                where = " OR ".join(["text LIKE ? OR title LIKE ?"] * len(toks))
                args = [a for t in toks for a in (f"%{t}%", f"%{t}%")]
                rows = [dict(r) for r in self.conn.execute(f"SELECT * FROM documents WHERE {where} LIMIT 200", args)]
                for r in rows:
                    r["bm25"] = T.overlap(q, r["title"] + " " + r["text"]) * 10
                rows.sort(key=lambda r: -r["bm25"])
                rows = rows[:k]
            return rows

    def search_facts(self, entities: list[str], k: int = 8) -> list[dict]:
        if not entities:
            return []
        with self._lock:
            out = []
            for e in entities[:6]:
                out += [dict(r) for r in self.conn.execute(
                    "SELECT * FROM facts WHERE subject LIKE ? OR object LIKE ? ORDER BY reliability DESC LIMIT ?",
                    (f"%{e}%", f"%{e}%", k))]
            seen, uniq = set(), []
            for r in out:
                if r["id"] not in seen:
                    seen.add(r["id"])
                    uniq.append(r)
            return uniq[:k]

    def search_snippets(self, q: str, k: int = 8, language: str | None = None) -> list[dict]:
        with self._lock:
            rows = [dict(r) for r in self.conn.execute(
                "SELECT * FROM code_snippets" + (" WHERE language=?" if language else ""),
                ((language,) if language else ()))]
        for r in rows:
            r["score"] = T.jaccard(q, f"{r['name'].replace('_', ' ')} {r['doc']} {r['tags'].replace(',', ' ')}")
        rows.sort(key=lambda r: -r["score"])
        return rows[:k]

    def search_bug_patterns(self, code: str, k: int = 5, language: str | None = None) -> list[dict]:
        with self._lock:
            rows = [dict(r) for r in self.conn.execute(
                "SELECT * FROM bug_patterns" + (" WHERE language=?" if language else ""),
                ((language,) if language else ()))]
        for r in rows:
            r["score"] = T.overlap(r["pattern"], code) + 0.3 * T.jaccard(r["description"], code)
        rows.sort(key=lambda r: -r["score"])
        return rows[:k]

    def recent_failures(self, limit: int = 200) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                "SELECT * FROM query_log ORDER BY id DESC LIMIT ?", (limit,))]
