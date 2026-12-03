"""Budgeted pipeline: answers within latency_budget.seconds (simulated / stub LLMs, no downloads)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from backend.config import get_config, override  # noqa: E402
from backend.datasets.loaders import make_custom  # noqa: E402
from backend.llm.base import LLM, LLMOutput, current_deadline  # noqa: E402

BASE = {"embeddings.use_transformer": False, "verification.use_nli_model": False,
        "retrieval.kg.backend": "memory", "llm.backend": "simulated", "retrieval.web.online": False,
        "fast_path.enabled": False, "latency_budget.enabled": True}


class StubReader:
    name = "stub-reader"

    def load(self):
        return self

    def read(self, question, passages):
        return [{"text": "", "p": 0.0, "p_null": 0.9, "i": i} for i in range(len(passages))]


def make_agent(extra=None, llm=None):
    from backend.llm.factory import get_llm
    from backend.orchestrator.orchestrator import IMPKRAgent
    cfg = override(get_config(), {**BASE, **(extra or {})})
    a = IMPKRAgent(cfg, llm=llm or get_llm(cfg, force="simulated"))
    a.fast.reader = StubReader()
    return a


@pytest.fixture(scope="module")
def agent():
    return make_agent()


def test_budget_qa_one_llm_call(agent):
    res = agent.run(make_custom("Why did the Roman Empire build roads?"), 42)
    assert res.extra.get("budget") is not None
    assert res.llm_calls["N_LLM"] <= 2                      # one candidate (+ at most one refinement)
    assert res.decision in ("Accept", "Refine", "Abstain")
    assert res.final is not None and res.final.claims       # verified with Eqs. 15-19
    assert res.final.claims[-1].kind == "answer"
    stages = [e["stage"] for e in res.events]
    for s in ("retrieval", "fusion", "routing_post", "verification", "calibration", "control", "done"):
        assert s in stages


def test_budget_boolean_has_independent_judge(agent):
    res = agent.run(make_custom("Is Paris the capital of France?"), 42)
    assert res.extra["budget"]["seconds"] == 30
    assert "NLI judge" in res.agents
    assert res.llm_calls["N_LLM"] <= 2


def test_full_pipeline_still_available(agent):
    res = agent.run(make_custom("Is Paris the capital of France?"), 42, budget=False)
    assert res.extra.get("budget") is None
    assert res.llm_calls["N_LLM"] > 2                       # Planner / CoT samples / CoVe ...


class SlowLLM(LLM):
    """Behaves like CodeLlama on a slow CPU: never finishes before the deadline."""
    name = "slow-stub"

    def _generate(self, prompt, system, temperature, top_p, max_tokens, seed, meta):
        dl = current_deadline.get()
        assert dl is not None, "the budgeted pipeline must set a deadline"
        time.sleep(max(0.0, dl - time.perf_counter()))
        return LLMOutput(text="", input_tokens=0, output_tokens=0, confidence=0.0, truncated=True)


def test_deadline_bounds_response_time():
    from backend.config import get_config
    a = make_agent({"latency_budget.seconds": 4, "latency_budget.verify_reserve_s": 1.0,
                    "latency_budget.safety_s": 0.5}, llm=SlowLLM(get_config()))
    t = time.perf_counter()
    res = a.run(make_custom("Is the Eiffel Tower located in Berlin?"), 42)
    took = time.perf_counter() - t
    assert took < 4.5, took
    assert res.extra["budget"]["llm_truncated"]
    assert res.decision == "Abstain" or res.final.agent == "NLI judge"


def test_ungrounded_question_entity_blocks_entailment():
    from backend.core.types import Evidence
    from backend.orchestrator.budget_path import BudgetPath
    ev = [Evidence(id="e1", source="web", title="Titanic (1997 film)",
                   text="Titanic is a 1997 film directed by James Cameron, starring Leonardo DiCaprio.")]
    q = "Who directed the film in which Leonardo DiCaprio played Dom Cobb?"
    assert BudgetPath.ungrounded(q, ev) == ["Dom Cobb"]
    assert BudgetPath.ungrounded("Is Mount Everest taller than K2?",
                                 [Evidence(id="e2", source="web", title="K2", text="K2 is lower than Mount Everest.")]) == []


def test_reason_sentences_are_complete_and_clean():
    from backend.orchestrator.budget_path import BudgetPath
    cut = "[1] Rosencrantz and Guildenstern (play) was first published in Fun magazine in 1874, which suggests tha"
    assert BudgetPath.complete_sentences(cut, True) == []                 # a half sentence is not a claim
    assert BudgetPath.complete_sentences("Penguins are flightless birds, as stated in evidence 1 and 2.", False) \
        == ["Penguins are flightless birds."]
    assert BudgetPath.complete_sentences("The evidence suggests that Rayleigh scattering makes the sky blue.", False) \
        == ["Rayleigh scattering makes the sky blue."]


def test_negated_claim_is_not_a_kg_contradiction():
    from backend.retrieval.kg_neo4j import NEGATED
    assert NEGATED.search("Paris is not the capital of Germany.")
    assert not NEGATED.search("Berlin is the capital of Germany.")
    assert not NEGATED.search("Nothing in this sentence is negated.")


def test_wikidata_property_matching_uses_stems():
    from backend.retrieval.external import ExternalKnowledge
    assert ExternalKnowledge._stems("discoverer or inventor") & ExternalKnowledge._stems("Who discovered penicillin?")
    assert ExternalKnowledge._stems("director") & ExternalKnowledge._stems("Who directed Inception?")


def test_remote_ollama_url_with_credentials(monkeypatch):
    from backend.config import get_config
    from backend.llm.ollama_backend import OllamaLLM
    monkeypatch.setenv("OLLAMA_URL", "https://impkr:s%40cret@abc.ngrok-free.app/")
    url, headers = OllamaLLM.endpoint(get_config())
    assert url == "https://abc.ngrok-free.app"
    assert headers["Authorization"] == "Basic aW1wa3I6c0BjcmV0"      # impkr:s@cret
    monkeypatch.delenv("OLLAMA_URL")
    assert OllamaLLM.endpoint(get_config()) == ("http://localhost:11434", {})


def test_details_quote_who_what_when_why_from_evidence():
    from backend.control.details import build_details
    from backend.core.types import Evidence
    ev = [Evidence(id="e1", source="web", title="Penicillin", weight=0.6, provenance={"url": "https://en.wikipedia.org/wiki/Penicillin"},
                   text="Penicillin was discovered in 1928 by Scottish scientist Alexander Fleming. "
                        "He noticed that a mould killed the bacteria because it released an antibacterial substance. "
                        "Ok."),
          Evidence(id="e2", source="vector", title="Paris", weight=0.1, text="Paris is the capital of France and its largest city.")]
    d = build_details("Who discovered penicillin?", "Alexander Fleming", ev)
    assert d and d[0]["text"].startswith("Penicillin was discovered in 1928")      # who + when first
    assert d[0]["url"].endswith("/Penicillin") and all("Paris" not in x["text"] for x in d)
    assert all(len(x["text"]) >= 30 for x in d)                                     # no fragments
    why = build_details("Why did the mould kill the bacteria?", "it released an antibacterial substance", ev)
    assert any("because" in x["text"] for x in why)


def test_multi_document_premise_needs_a_real_bridge():
    from backend.orchestrator.budget_path import BudgetPath as B
    titanic = "Titanic (1997 film). Titanic is a 1997 film directed by James Cameron in which Leonardo DiCaprio played Jack Dawson."
    inception = "Inception. In Inception Leonardo DiCaprio plays Dom Cobb, a thief who steals secrets."
    joined = ("Titanic is a 1997 film directed by James Cameron in which Leonardo DiCaprio played Jack Dawson. "
              "In Inception Leonardo DiCaprio plays Dom Cobb, a thief who steals secrets.")
    q = "Who directed the film in which Leonardo DiCaprio played Dom Cobb?"
    assert B.unbridged(q, "James Cameron", joined, [titanic, inception])          # linked only by DiCaprio
    rome = "The Colosseum is an amphitheatre located in Rome. The Tiber river flows through Rome."
    assert not B.unbridged("Which river flows through the city where the Colosseum is located?", "Tiber", rome,
                           ["Colosseum. The Colosseum is an amphitheatre located in Rome.", "Tiber. The Tiber river flows through Rome."])
    nolan = "Inception was directed by Christopher Nolan. Christopher Nolan was born in 1970 in London."
    assert not B.unbridged("In what year was the director of Inception born?", "1970", nolan,
                           ["Inception. Inception was directed by Christopher Nolan.", "Nolan. Christopher Nolan was born in 1970 in London."])
    assert not B.unbridged(q, "Christopher Nolan", inception, [inception])         # one document: not this check


def test_details_skip_off_topic_and_bare_facts():
    from backend.control.details import build_details
    from backend.core.types import Evidence
    ev = [Evidence(id="e1", source="web", title="Harry Potter", weight=0.5,
                   text="The first Harry Potter book was first published in 1997 by Bloomsbury in London."),
          Evidence(id="e2", source="web", title="Apollo 11", weight=0.4,
                   text="Neil Armstrong became the first person to walk on the Moon on 20 July 1969.")]
    d = build_details("Who was the first person to walk on the Moon?", "Neil Armstrong", ev)
    assert [x["title"] for x in d] == ["Apollo 11"]
    band = [Evidence(id="k1", source="kg", title="The Vaccines", weight=0.6, text="The Vaccines start of work period: 2010."),
            Evidence(id="w1", source="web", title="Vaccine", weight=0.4,
                     text="A vaccine works by training the immune system to recognise a pathogen, so that it can fight it later.")]
    d = build_details("How do vaccines work?", None, band)
    assert [x["title"] for x in d] == ["Vaccine"]


def test_entity_titles_must_match_the_question_capitalisation():
    from backend.retrieval.external import ExternalKnowledge as X
    assert not X._same_case("A Walk on the Moon", "Who was the first person to walk on the Moon?")
    assert not X._same_case("The Vaccines", "How do vaccines work?")
    assert X._same_case("Moon", "Who was the first person to walk on the Moon?")
    assert X._same_case("Romeo and Juliet (1968 film)", "Who wrote Romeo and Juliet?")
    assert X._same_case("Prime Minister of India", "who is current prime minister of india")   # all lower case


def test_abbreviations_and_office_holder_second_hop():
    from backend.retrieval.web_search import WebRetriever, expand_abbrev
    assert expand_abbrev("who is Palnadu MP") == "who is Palnadu Member of Parliament"
    assert expand_abbrev("Who is the CM of Kerala?") == "Who is the Chief Minister of Kerala?"
    assert expand_abbrev("Is a map useful?") == "Is a map useful?"                      # lower case: not an abbreviation
    pages = [{"title": "Palnadu", "extract": "Palnadu is a region spread over the revenue divisions of Gurazala and Narasaraopeta."},
             {"title": "Narasaraopet", "extract": "Narasaraopeta is a town."},
             {"title": "Guntur district", "extract": "Guntur district is in Andhra Pradesh."}]
    assert WebRetriever.second_hop("who is Palnadu MP", pages) == "Narasaraopet Member of Parliament"
    assert WebRetriever.second_hop("Who discovered penicillin?", pages) is None         # not an office-holder question


def test_pages_about_a_longer_name_are_set_aside():
    from backend.core.types import Evidence
    from backend.orchestrator.budget_path import BudgetPath as B
    ev = [Evidence(id="w1", source="web", title="Taj Mahal", text="The Taj Mahal is a mausoleum built 1632-1653."),
          Evidence(id="w2", source="web", title="Taj Mahal Palace Hotel", text="It opened in 1903 as the Taj Mahal Hotel."),
          Evidence(id="w3", source="web", title="Taj Mahal (1963 film)", text="Taj Mahal is a 1963 film."),
          Evidence(id="r1", source="relational", title="Taj Mahal (fact 1)", text="Taj Mahal commissioned by Shah Jahan.")]
    assert [e.id for e in B.unshadowed("When was the Taj Mahal built and by whom?", ev)] == ["w1", "r1"]
    pac = [Evidence(id="w1", source="web", title="Pacific Ocean", text="The Pacific Ocean is the largest ocean."),
           Evidence(id="r1", source="relational", title="Pacific Ocean (fact 1)", text="largest ocean")]
    assert len(B.unshadowed("Is the Pacific Ocean the largest ocean on Earth?", pac)) == 2
    inc = [Evidence(id="w1", source="web", title="Inception (film)", text="Inception is a 2010 film by Christopher Nolan.")]
    assert len(B.unshadowed("Who directed Inception?", inc)) == 1
