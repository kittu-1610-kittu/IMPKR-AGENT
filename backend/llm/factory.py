"""Backend selection for the single frozen CodeLlama-13B-Instruct backbone.

Real models are the default. The offline simulator is used only when it is
requested explicitly (llm.backend: simulated / IMPKR_LLM=simulated) or when
llm.allow_simulator is true and no real backend is reachable.
"""
from __future__ import annotations

import logging
import os

from .base import LLM
from .simulated import SimulatedLLM

log = logging.getLogger("impkr.llm")
_INSTANCE: LLM | None = None


class LLMUnavailable(RuntimeError):
    pass


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def get_llm(cfg, force: str | None = None) -> LLM:
    global _INSTANCE
    if _INSTANCE is not None and force is None:
        return _INSTANCE
    choice = (force or os.environ.get("IMPKR_LLM") or cfg.dget("llm.backend", "ollama")).lower()
    allow_sim = bool(cfg.dget("llm.allow_simulator", False))
    llm: LLM | None = None
    if choice == "simulated":
        llm = SimulatedLLM(cfg)
    if llm is None and choice in ("auto", "ollama"):
        from .ollama_backend import OllamaLLM
        if OllamaLLM.available(cfg):
            llm = OllamaLLM(cfg)
        elif choice == "ollama":
            raise LLMUnavailable(
                f"CodeLlama is not being served by Ollama at {cfg.dget('llm.ollama_url')}. "
                f"Install Ollama, then run: ollama pull {cfg.dget('llm.ollama_model')}")
    if llm is None and (choice == "hf" or (choice == "auto" and _cuda())):
        from .codellama_hf import CodeLlamaHF
        llm = CodeLlamaHF(cfg)
    if llm is None:
        if not allow_sim:
            raise LLMUnavailable("No real LLM backend is available and llm.allow_simulator is false.")
        llm = SimulatedLLM(cfg)
    log.info("LLM backend: %s", llm.name)
    if force is None:
        _INSTANCE = llm
    return llm
