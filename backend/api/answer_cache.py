"""Verified-answer cache.

Only answers that passed the acceptance test (Eq. 24: decision Accept or Refine) are stored,
keyed by the normalised question.  A repeated question is answered from the cache in a few
milliseconds and is clearly marked as such (with the time it was verified).  Entries expire
after `ttl_hours` (24 h, the same freshness window as the live-knowledge cache), and after
1 hour for questions about the present ("current", "latest", "today", "now").
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path

from backend.core.text import normalize_answer

VOLATILE = re.compile(r"(?i)\b(current|currently|latest|today|now|present|this (year|month|week)|recent|newest)\b")


class AnswerCache:
    def __init__(self, path: Path, ttl_hours: float = 24.0, enabled: bool = True):
        self.enabled = enabled
        self.ttl = ttl_hours * 3600
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS answers(k TEXT PRIMARY KEY, ts REAL, question TEXT, body TEXT)")

    @staticmethod
    def key(question: str) -> str:
        return normalize_answer(question)

    def ttl_for(self, question: str) -> float:
        return min(self.ttl, 3600.0) if VOLATILE.search(question or "") else self.ttl

    def get(self, question: str) -> dict | None:
        if not self.enabled or not question:
            return None
        with self._lock:
            row = self.db.execute("SELECT ts, body FROM answers WHERE k=?", (self.key(question),)).fetchone()
        if not row or time.time() - row[0] > self.ttl_for(question):
            return None
        return {"verified_at": row[0], **json.loads(row[1])}

    def put(self, question: str, out: dict, metrics: dict | None) -> bool:
        if not self.enabled or not question or out.get("decision") not in ("Accept", "Refine"):
            return False
        body = json.dumps({"out": out, "metrics": metrics}, default=str)
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO answers VALUES(?,?,?,?)",
                            (self.key(question), time.time(), question[:500], body))
            self.db.commit()
        return True

    def clear(self) -> int:
        with self._lock:
            n = self.db.execute("DELETE FROM answers").rowcount
            self.db.commit()
        return n
