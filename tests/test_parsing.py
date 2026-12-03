"""Parsing of real-LLM outputs and the live token stream contract."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import get_config, override  # noqa: E402
from backend.llm.base import LLM, LLMOutput, current_stream, extract_answer, extract_code, extract_list  # noqa: E402


def test_extract_answer_strips_citations_and_prefixes():
    assert extract_answer("Reasoning: see [1].\nAnswer: Christopher Nolan [2].") == "Christopher Nolan"
    assert extract_answer("Final answer: The answer is Paris [1, 3]") == "Paris"
    assert extract_answer("Answer: \"yes\"") == "yes"
    assert extract_answer("Reasoning: X.\nTherefore, the answer is James Cameron.") == "James Cameron"
    assert extract_answer("Some steps.\nThe answer is: Paris") == "Paris"


def test_extract_code_and_list():
    assert extract_code("Here:\n```python\ndef f():\n    return 1\n```") == "def f():\n    return 1"
    assert extract_list("Claims:\n- A is B.\n2. C is D.") == ["A is B.", "C is D."]


class _Echo(LLM):
    name = "echo"

    def _generate(self, prompt, system, temperature, top_p, max_tokens, seed, meta):
        self.seen_max = max_tokens
        return LLMOutput(text="Answer: ok", input_tokens=3, output_tokens=2)


def test_stream_events_and_per_kind_token_caps():
    cfg = override(get_config(), {"llm.max_tokens_by_kind": {"thought": 80}})
    llm, events = _Echo(cfg), []
    tok = current_stream.set(lambda kind, payload: events.append(kind))
    try:
        llm.generate("p", meta={"kind": "thought"})
    finally:
        current_stream.reset(tok)
    assert events == ["start", "end"] and llm.seen_max == 80
    llm.generate("p", meta={"kind": "unknown-kind"})
    assert llm.seen_max == 2048
