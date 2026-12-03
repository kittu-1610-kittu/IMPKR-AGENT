"""Fast path and verified-answer cache (no model downloads: the reader is stubbed)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from backend.config import get_config, override  # noqa: E402
from backend.core import formulas as F  # noqa: E402
from backend.datasets.loaders import make_custom  # noqa: E402


class StubReader:
    """Extracts a fixed span from passages that contain it (like an extractive QA model would)."""
    name = "stub-reader"

    def __init__(self, span):
        self.span = span

    def load(self):
        return self

    def read(self, question, passages):
        out = []
        for i, p in enumerate(passages):
            hit = self.span.lower() in p.lower()
            out.append({"text": self.span if hit else "", "p": 0.9 if hit else 0.0, "p_null": 0.05, "i": i})
        return out


@pytest.fixture(scope="module")
def agent():
    from backend.llm.factory import get_llm
    from backend.orchestrator.orchestrator import IMPKRAgent
    cfg = override(get_config(), {"embeddings.use_transformer": False, "verification.use_nli_model": False,
                                  "retrieval.kg.backend": "memory", "llm.backend": "simulated",
                                  "retrieval.web.online": False, "fast_path.enabled": True})
    return IMPKRAgent(cfg, llm=get_llm(cfg, force="simulated"))


def test_fast_path_routing():
    from backend.orchestrator.fast_path import FastPath
    fp = FastPath.__new__(FastPath)
    yes = ["Who directed Inception?", "When was Albert Einstein born?", "Which river flows through Rome?",
           "How many moons does Mars have?"]
    no = ["Why is the sky blue?", "Explain how a transformer works", "def add(a, b):\n    return a+b"]
    for q in yes:
        assert fp.applicable(make_custom(q)), q
    for q in no:
        assert not fp.applicable(make_custom(q)), q
    assert not fp.applicable(make_custom("Did Aristotle use a laptop?"))      # boolean -> full pipeline


def test_fast_path_accepts_only_through_eq24(agent):
    """Whatever the fast path returns must satisfy the manuscript acceptance test (Eq. 24);
    otherwise the question must escalate to the full pipeline."""
    agent.fast.reader = StubReader("Christopher Nolan")
    events = []
    r = agent.run(make_custom("Who directed the film Inception?"), 42, emit=events.append)
    stages = [e["stage"] for e in events]
    assert "fast_read" in stages
    if r.mode == "Fast":
        m, c = r.extra["metrics"], r.final
        assert r.decision == "Accept" and m["accept"]["value"] is True
        V = F.verification_score([cl.support for cl in c.claims])
        assert abs(m["V"]["value"] - V) < 1e-9 and V >= agent.controller.tau_V
        assert m["c_hat"]["value"] >= agent.controller.tau_c and m["R"]["value"] <= agent.controller.tau_R
        assert c.claims[0].kind == "answer" and c.claims[0].status == "E" and c.claims[0].s_cove >= 0.5
        assert r.llm_calls.get("N_LLM", 0) == 0                                   # no CodeLlama call
    else:
        assert "escalate" in stages and r.mode in ("CoT", "ToT")
        assert r.latency_ms.get("L_fast_attempt") is not None                     # counted in L_total


def test_fast_path_escalates_unsupported_answer(agent):
    """A span the evidence does not support must never be accepted by the fast path."""
    agent.fast.reader = StubReader("Steven Spielberg")                            # not in any evidence
    events = []
    r = agent.run(make_custom("Who directed the film Inception?"), 42, emit=events.append)
    assert r.mode != "Fast"
    assert any(e["stage"] == "escalate" for e in events)


def test_present_tense_downweights_ended_facts():
    from backend.core.types import Evidence
    from backend.orchestrator.fast_path import FastPath
    old = Evidence(id="a", source="kg", title="Microsoft", text="Microsoft chief executive officer: Steve Ballmer (from 2000 until 2014).",
                   weight=0.5, provenance={"valid_to": "2014"})
    new = Evidence(id="b", source="kg", title="Microsoft", text="Microsoft chief executive officer: Satya Nadella (since 2014; current).",
                   weight=0.5)
    chunks = [([old], old.text), ([new], new.text)]
    outs = [{"text": "Steve Ballmer", "p": 0.9, "p_null": 0.0, "i": 0}, {"text": "Satya Nadella", "p": 0.8, "p_null": 0.0, "i": 1}]
    assert FastPath.aggregate(outs, chunks, 0.1, True, present=True)[0]["answer"] == "Satya Nadella"
    assert FastPath.aggregate(outs, chunks, 0.1, True, present=False)[0]["answer"] == "Steve Ballmer"


def test_answer_cache(tmp_path):
    from backend.api.answer_cache import AnswerCache
    c = AnswerCache(tmp_path / "a.sqlite", ttl_hours=24)
    assert not c.put("Who wrote Hamlet?", {"decision": "Abstain", "answer": None}, None)   # only verified answers
    assert c.put("Who wrote Hamlet?", {"decision": "Accept", "answer": "William Shakespeare"}, {"T": {"value": 0.9}})
    hit = c.get("who wrote hamlet")                                               # normalised key
    assert hit["out"]["answer"] == "William Shakespeare" and hit["verified_at"] <= time.time()
    assert c.ttl_for("Who is the current prime minister of India?") <= 3600        # volatile: 1 h
    assert c.ttl_for("Who wrote Hamlet?") == 24 * 3600
