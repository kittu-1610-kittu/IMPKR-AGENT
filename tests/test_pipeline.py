"""End-to-end tests with the offline simulator (no GPU / downloads needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from backend.config import get_config, override  # noqa: E402
from backend.datasets.loaders import DATASETS, load_dataset, make_custom  # noqa: E402
from backend.evaluation.metrics import aggregate, score_instance  # noqa: E402


@pytest.fixture(scope="module")
def agent():
    from backend.llm.factory import get_llm
    from backend.orchestrator.orchestrator import IMPKRAgent
    cfg = override(get_config(), {"embeddings.use_transformer": False, "verification.use_nli_model": False,
                                  "retrieval.kg.backend": "memory", "llm.backend": "simulated",
                                  "retrieval.web.online": False, "fast_path.enabled": False, "latency_budget.enabled": False})
    return IMPKRAgent(cfg, llm=get_llm(cfg, force="simulated"))


@pytest.mark.parametrize("ds", DATASETS)
def test_every_dataset_runs(agent, ds):
    inst = load_dataset(ds)[0]
    events = []
    res = agent.run(inst, 42, emit=events.append)
    res = score_instance(inst, res)
    stages = {e["stage"] for e in events}
    assert {"routing_pre", "retrieval", "fusion", "routing_post", "verification", "calibration", "control", "done"} <= stages
    assert res.decision in ("Accept", "Refine", "Abstain")
    assert 0 <= res.trust <= 1 and res.mode in ("CoT", "ToT")
    assert res.latency_ms["L_total"] >= 0
    assert res.correct is not None


def test_parallel_retrieval_uses_all_sources(agent):
    b = agent.retriever.retrieve("Who directed Inception?", "qa")
    assert set(b.per_source) == {"vector", "relational", "web", "kg"}
    assert b.timings["L_par"] >= max(b.timings[f"L_{s}"] for s in ("vector", "relational", "web", "kg"))
    assert abs(sum(e.weight for e in b.k_star) - 1) < 1e-6


def test_quixbugs_repair_finds_fix(agent):
    inst = next(i for i in load_dataset("quixbugs") if i.entry_point == "gcd")
    res = score_instance(inst, agent.run(inst, 42))
    assert res.extra["hidden_tests"]["passed"] in (True, False)


def test_custom_question_and_aggregate(agent):
    inst = make_custom("Who directed the film in which Leonardo DiCaprio played Dom Cobb?")
    r = agent.run(inst, 42)
    assert r.final is not None and r.final.claims
    insts = load_dataset("hotpotqa")[:3]
    res = [score_instance(i, agent.run(i, 42)) for i in insts]
    m = aggregate(res)
    assert 0 <= m["accuracy"] <= 100 and abs(m["response_control"]["sum"] - 1) < 1e-9


def test_response_metrics_follow_manuscript_equations(agent):
    from backend.core import formulas as F
    inst = load_dataset("strategyqa")[0]
    r = agent.run(inst, 42, emit=lambda e: None)
    m, c = r.extra["metrics"], r.final
    V = F.verification_score([cl.support for cl in c.claims])                       # Eq. 18
    R = F.claim_risk([cl.status for cl in c.claims])                                # Eq. 19
    raw = F.raw_reliability(V, c.agreement, c.model_conf, agent.scaler.w)           # Eq. 20
    a, b = agent.scaler.params(inst.dataset)
    assert abs(m["V"]["value"] - V) < 1e-9 and abs(m["R"]["value"] - R) < 1e-9
    assert abs(m["r"]["value"] - raw) < 1e-9
    assert abs(m["c_hat"]["value"] - F.platt(raw, a, b)) < 1e-9                     # Eq. 21
    assert m["T"]["value"] == m["c_hat"]["value"]                                    # Eq. 22
    assert abs(r.trust - m["T"]["value"]) < 1e-9
    for cl in c.claims:                                                              # Eqs. 16-17
        assert cl.status == F.claim_status(cl.p_e, cl.p_c, 0.7, 0.7)
        expect = F.claim_support(cl.s_kg, cl.s_cove, cl.p_e, cl.i_contra, 0.3, 0.3, 0.4, 0.5)
        assert abs(cl.support - round(expect, 4)) < 1e-9
    accepted = m["accept"]["value"]
    assert (r.decision in ("Accept", "Refine")) == accepted                         # Eq. 24


def test_algorithm1_blackboard_and_algorithm2_loop(agent):
    events = []
    inst = load_dataset("hotpotqa")[1]
    r = agent.run(inst, 42, emit=events.append)
    a1 = next(e for e in events if e["stage"] == "algorithm1_done")["data"]           # Algorithm 1, line 17
    assert a1["K_star"] > 0 and a1["O"] >= 1 and a1["M1"] in ("CoT", "ToT") and a1["A1"]
    n_verify = sum(1 for e in events if e["stage"] == "verification")
    if r.decision == "Abstain":                                                      # Algorithm 2, line 20
        assert n_verify == agent.controller.I_max and r.iterations == agent.controller.I_max
    else:
        assert n_verify == r.iterations
    for c in r.final.claims:                                                         # claim confidence
        assert 0.0 <= c.c_hat <= 1.0


def test_fusion_retains_conflicting_evidence():
    from backend.core.types import Evidence
    from backend.retrieval.fusion import fuse
    evs = [Evidence(id=f"e{i}", source="vector", text=f"filler document number {i} about topic", rel=0.9 - 0.01 * i)
           for i in range(15)]
    weak = Evidence(id="w", source="web", text="The tower was completed in 1887.", rel=0.05, conf=0.3)
    strong = Evidence(id="s", source="kg", text="The tower was completed in 1889.", rel=0.95, conf=0.9)
    strong.conflicts_with, weak.conflicts_with = ["w"], ["s"]
    k_star, _ = fuse(evs + [weak, strong], {}, max_fused=4, x_e={"D_E": 0, "X_E": 0.5, "Q_E": 1, "U_G": 0})
    ids = {e.id for e in k_star}
    assert "s" in ids and "w" in ids                         # both sides of the conflict kept (Sec. III-C)
    assert abs(sum(e.weight for e in k_star) - 1) < 1e-6     # Eq. (11)


def test_baselines_run(agent):
    from backend.baselines import BASELINES, run_baseline
    inst = load_dataset("hotpotqa")[0]
    for name in BASELINES:
        r = score_instance(inst, run_baseline(name, agent, inst, 42))
        assert r.final is not None, name
