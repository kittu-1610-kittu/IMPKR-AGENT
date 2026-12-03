"""Unit tests for every equation in backend/core/formulas.py."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from backend.calibration.platt import PlattScaler  # noqa: E402
from backend.core import formulas as F  # noqa: E402


def test_sigmoid_and_uncertainty():
    assert F.sigmoid(0) == 0.5
    assert abs(F.sigmoid(50) - 1) < 1e-9 and F.sigmoid(-800) >= 0
    assert F.u_pre([1, 0], [2, 0], -2) == 0.5


def test_cosine():
    assert abs(F.cosine(np.array([1, 0]), np.array([1, 0])) - 1) < 1e-9
    assert F.cosine(np.array([1, 0]), np.array([0, 1])) == 0


def test_evidence_score_and_fusion():
    s = F.evidence_score(1, 1, 1, 1, 1, .35, .2, .15, .2, .1)
    assert abs(s - 1) < 1e-9
    w = F.softmax_weights([1, 2, 3])
    assert abs(sum(w) - 1) < 1e-9 and w[2] > w[1] > w[0]
    ef = F.fuse_embeddings([0.5, 0.5], np.array([[1, 0], [0, 1]]))
    assert np.allclose(ef, [0.5, 0.5])


def test_claim_status_support_risk():
    assert F.claim_status(.8, .1, .7, .7) == "E"
    assert F.claim_status(.1, .9, .7, .7) == "C"
    assert F.claim_status(.6, .2, .7, .7) == "U"
    assert F.claim_support(1, 1, 1, 1, .3, .3, .4, .5) == 0.5
    assert F.claim_support(1, 1, 1, 0, .5, .5, .5, .5) == 1.0  # clipped
    assert F.verification_score([0.5, 1.0]) == 0.75
    assert F.claim_risk(["E", "C", "U", "E"]) == 0.5


def test_control():
    r = F.raw_reliability(1, 1, 1, [.5, .3, .2])
    assert abs(r - 1) < 1e-9
    c = F.platt(r, 7, -3.6)
    assert F.confidence_band(c, .7, .4) == "High"
    assert F.confidence_band(.5, .7, .4) == "Intermediate"
    assert F.confidence_band(.2, .7, .4) == "Low"
    assert F.accept(.8, .8, .1, 1, .7, .7, .2)
    assert not F.accept(.8, .8, .3, 1, .7, .7, .2)
    assert not F.accept(.8, .8, .1, 0, .7, .7, .2)


def test_metrics():
    assert F.decision_accuracy([True, False]) == .5
    assert F.hallucination_rate([True, False, False, False]) == 25
    assert F.knowledge_grounding_score(9, 10) == .9
    p, r, f = F.precision_recall_f1([1, 1, 0, 0], [1, 0, 1, 0])
    assert (p, r, f) == (.5, .5, .5)
    assert F.expected_calibration_error([1, 1], [1, 1]) == 0
    assert F.brier_score([1, 0], [1, 0]) == 0
    assert F.coverage([.9, .5], .7) == .5
    assert F.risk([.9, .8, .1], [1, 0, 0], .7) == .5
    assert F.parallel_latency(10, 20, 30, 5, 2) == 32
    assert F.total_latency(1, 2, 3, 4, 5) == 15
    assert F.llm_calls(1, 2, 3) == 6 and F.token_total(4, 5) == 9
    assert abs(F.source_diversity(["a", "b", "c", "d"], 4) - 1) < 1e-9
    assert F.source_diversity(["a", "a"], 1) == 0
    assert F.response_control_proportions(["Accept", "Refine", "Abstain", "Accept"])["sum"] == 1
    mean, sd, lo, hi = F.ci95([1, 2, 3, 4, 5])
    assert mean == 3 and abs(hi - (3 + 2.776 * sd / math.sqrt(5))) < 1e-9


def test_platt_fit_is_monotone_and_calibrating():
    rng = np.random.default_rng(0)
    r = rng.uniform(0, 1, 400)
    y = (rng.uniform(0, 1, 400) < r).astype(int)  # true P(y=1|r) = r
    a, b = PlattScaler.fit_ab(r.tolist(), y.tolist())
    assert a > 0
    assert abs(F.platt(0.5, a, b) - 0.5) < 0.12
