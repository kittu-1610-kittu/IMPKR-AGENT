"""CodeLlama-13B-Instruct served by a local Ollama daemon (``ollama pull codellama:13b-instruct``).

Tokens are streamed so the UI can show generation live; M(O_i) is the
geometric-mean token probability when the server returns log-probabilities.

When a response deadline is set (``backend.llm.base.deadline``) the request is cut at the
deadline: a watchdog closes the socket at the deadline (during prompt evaluation or generation),
which makes Ollama cancel the request.  The partial text is returned,
flagged ``truncated``.
"""
from __future__ import annotations

import base64
import http.client
import json
import math
import os
import socket
import threading
import time
from urllib.parse import unquote, urlparse

import requests

from .base import LLM, SYSTEM_PROMPT, LLMOutput, current_deadline, current_stream


class OllamaLLM(LLM):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.url, self.headers = self.endpoint(cfg)
        self.model = cfg.dget("llm.ollama_model", "codellama:13b-instruct")
        self.timeout = int(cfg.dget("llm.request_timeout_s", 900))
        self.keep_alive = cfg.dget("llm.ollama_keep_alive", "60m")
        self.num_ctx = int(cfg.dget("llm.ollama_num_ctx", 4096))
        # CPU threads for llama.cpp. Every request must use the same value: a different one reloads the model.
        self.num_thread = int(cfg.dget("llm.ollama_num_thread", 0) or 0)
        self.name = f"{self.model} (ollama)"

    @staticmethod
    def endpoint(cfg) -> tuple[str, dict]:
        """(base URL, auth headers). OLLAMA_URL (set on a hosted deployment) overrides llm.ollama_url.
        A tunnel URL may carry credentials, https://user:password@host, sent as HTTP Basic auth
        (Ollama itself has no authentication, so a public tunnel must be protected by the tunnel)."""
        raw = (os.environ.get("OLLAMA_URL") or cfg.dget("llm.ollama_url", "http://localhost:11434")).strip().rstrip("/")
        u = urlparse(raw)
        headers: dict = {}
        if u.username:
            tok = base64.b64encode(f"{unquote(u.username)}:{unquote(u.password or '')}".encode()).decode()
            headers["Authorization"] = f"Basic {tok}"
            raw = u._replace(netloc=(u.hostname or "") + (f":{u.port}" if u.port else "")).geturl()
        return raw, headers

    @staticmethod
    def available(cfg) -> bool:
        url, headers = OllamaLLM.endpoint(cfg)
        want = cfg.dget("llm.ollama_model", "codellama:13b-instruct")
        try:
            r = requests.get(f"{url}/api/tags", headers=headers, timeout=5 if url.startswith("https") else 1.5)
            names = [m.get("name", "") for m in r.json().get("models", [])]
            return any(n == want or n == f"{want}:latest" or n.startswith(want) for n in names)
        except Exception:
            return False

    def _options(self, temperature, top_p, max_tokens, seed) -> dict:
        o = {"temperature": temperature, "top_p": top_p, "num_predict": max_tokens, "num_ctx": self.num_ctx}
        if self.num_thread > 0:
            o["num_thread"] = self.num_thread
        if seed is not None:
            o["seed"] = seed
        return o

    def warm(self, prefix: str = "") -> float:
        """Load the model into memory (and cache the system prompt + a static prompt prefix in the
        KV cache) so the first question does not pay the 15-30 s model load. Returns seconds."""
        t = time.perf_counter()
        body = {"model": self.model, "prompt": prefix or "Hello", "system": SYSTEM_PROMPT, "stream": False,
                "keep_alive": self.keep_alive, "options": self._options(0.0, 1.0, 1, 0)}
        requests.post(f"{self.url}/api/generate", json=body, headers=self.headers, timeout=self.timeout).raise_for_status()
        return time.perf_counter() - t

    def loaded(self) -> bool:
        try:
            r = requests.get(f"{self.url}/api/ps", headers=self.headers, timeout=5)
            return any(m.get("name", "").startswith(self.model) for m in r.json().get("models", []))
        except Exception:
            return False

    def _generate(self, prompt, system, temperature, top_p, max_tokens, seed, meta) -> LLMOutput:
        body = {
            "model": self.model, "prompt": prompt, "system": system, "stream": True, "keep_alive": self.keep_alive,
            "options": self._options(temperature, top_p, max_tokens, seed),
            "logprobs": True,
        }
        prefill = (meta or {}).get("prefill")
        if prefill:
            # the reply is started for the model (e.g. with "```python\n") so it writes code at once
            # instead of explaining first; raw mode applies the CodeLlama-Instruct template here
            body["raw"] = True
            body["prompt"] = self.codellama_prompt(system, prompt) + " " + prefill
            body.pop("system", None)
        cb = current_stream.get()
        dl = current_deadline.get()
        parts: list[str] = []
        lps: list[float] = []
        n_in = n_out = 0
        truncated = False
        if dl is not None and dl - time.perf_counter() <= 0.5:
            return LLMOutput(text="", input_tokens=0, output_tokens=0, confidence=0.0, truncated=True)
        # http.client instead of requests: we own the socket, so a watchdog can close it at the
        # deadline. That unblocks a read that is waiting for a busy / slow prompt evaluation (a
        # socket read timeout proved unreliable), and Ollama cancels the request when the client goes.
        u = urlparse(self.url)
        secure = u.scheme == "https"                       # a tunnel to a remote Ollama host
        conn = (http.client.HTTPSConnection if secure else http.client.HTTPConnection)(
            u.hostname or "localhost", u.port or (443 if secure else 80), timeout=self.timeout)
        cut = threading.Event()

        def kill():
            cut.set()
            try:
                if conn.sock is not None:
                    conn.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        timer = threading.Timer(max(0.0, dl - time.perf_counter()), kill) if dl is not None else None
        try:
            if timer:
                timer.daemon = True
                timer.start()
            conn.request("POST", u.path.rstrip("/") + "/api/generate", body=json.dumps(body),
                         headers={"Content-Type": "application/json", **self.headers})
            r = conn.getresponse()
            if r.status != 200:
                raise RuntimeError(f"Ollama HTTP {r.status}: {r.read(300)!r}")
            for line in r:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                delta = chunk.get("response", "")
                if delta:
                    parts.append(delta)
                    n_out += 1
                    if cb:
                        cb("delta", {"text": delta})
                for t in chunk.get("logprobs") or []:
                    if t.get("logprob") is not None:
                        lps.append(t["logprob"])
                if chunk.get("done"):
                    n_in = int(chunk.get("prompt_eval_count") or 0)
                    n_out = int(chunk.get("eval_count") or n_out)
                    break
                if cut.is_set():
                    truncated = True
                    break
        except (OSError, http.client.HTTPException, ValueError):
            if not cut.is_set():
                raise
            truncated = True
        finally:
            if timer:
                timer.cancel()
            conn.close()
        truncated = truncated or (cut.is_set() and not n_in)
        conf = float(math.exp(sum(lps) / len(lps))) if lps else (0.5 if parts else 0.0)
        return LLMOutput(text=(prefill or "") + "".join(parts), input_tokens=n_in, output_tokens=n_out, confidence=conf,
                         truncated=truncated)
