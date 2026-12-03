"""Shared blackboard B (Sec. III-A): evidence, hypotheses, claims, verification state.

Every write is also emitted as an event so the frontend can animate the
pipeline in real time (Server-Sent Events).
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable


class Blackboard:
    def __init__(self, emit: Callable[[dict], None] | None = None):
        self._lock = threading.RLock()
        self.store: dict[str, Any] = {
            "evidence": [], "hypotheses": [], "candidates": [], "claims": [],
            "verification": [], "agents": [], "messages": [],
        }
        self.events: list[dict] = []
        self._emit = emit
        self.t0 = time.perf_counter()

    # B <- B U {...}
    def add(self, key: str, value: Any) -> None:
        with self._lock:
            self.store.setdefault(key, [])
            if isinstance(value, list):
                self.store[key].extend(value)
            else:
                self.store[key].append(value)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self.store[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.store.get(key, default)

    def post(self, agent: str, content: str, **kw) -> None:
        """An agent message on the shared board (multi-agent coordination)."""
        msg = {"agent": agent, "content": content, **kw}
        self.add("messages", msg)
        self.event("agent_message", msg)

    def event(self, stage: str, payload: dict | None = None) -> None:
        ev = {"stage": stage, "t_ms": round((time.perf_counter() - self.t0) * 1000, 1),
              "data": payload or {}}
        with self._lock:
            self.events.append(ev)
        if self._emit:
            try:
                self._emit(ev)
            except Exception:
                pass
