"""Experiment runner: five seeds {42,52,62,72,82}, validation-set Platt fitting,
benchmark table (VII), baseline comparison (VIII), retrieval strategies (IX),
adaptive orchestration (X), ablations (XI), refinement ablation, threshold
sensitivity, risk-coverage and calibration analyses."""
from __future__ import annotations

import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from backend.baselines import BASELINES, run_baseline
from backend.core import formulas as F
from backend.datasets.loaders import DATASETS, load_dataset, split
from backend.orchestrator.orchestrator import ABLATIONS, IMPKRAgent

from .metrics import aggregate, across_seeds, score_instance

log = logging.getLogger("impkr.eval")

# Literature-reported / manuscript-reported values (contextual, not controlled measurements)
PAPER = {
    "table_vii": {
        "HotpotQA": {"accuracy": 91.2, "hr_ci": [9.6, 10.0], "kgs": 0.91, "ece": 0.071, "trust_ci": [0.85, 0.93], "latency": 980},
        "StrategyQA": {"accuracy": 91.3, "hr_ci": [9.2, 10.0], "kgs": 0.90, "ece": 0.068, "trust_ci": [0.85, 0.93], "latency": 900},
        "HumanEval": {"accuracy": 87.0, "hr_ci": [6.8, 8.4], "kgs": 0.88, "ece": 0.079, "trust_ci": [0.84, 0.96], "latency": 880},
        "MBPP": {"accuracy": 85.0, "hr_ci": [8.0, 8.8], "kgs": 0.86, "ece": 0.086, "trust_ci": [0.84, 0.92], "latency": 850},
        "Defects4J": {"accuracy": 94.8, "hr_ci": [5.0, 7.4], "kgs": 0.94, "ece": 0.058, "trust_ci": [0.86, 0.92], "latency": 1000},
        "QuixBugs": {"accuracy": 92.5, "hr_ci": [6.4, 7.8], "kgs": 0.92, "ece": 0.063, "trust_ci": [0.86, 0.90], "latency": 910},
    },
    "table_viii": [
        {"method": "Vanilla RAG", "accuracy": 74.2, "hr": 14.2, "latency": 1120, "f1": 0.765, "trust": 0.585},
        {"method": "ReAct", "accuracy": 78.5, "hr": 11.8, "latency": 1350, "f1": 0.804, "trust": 0.650},
        {"method": "Self-RAG", "accuracy": 83.4, "hr": 8.5, "latency": 1580, "f1": 0.851, "trust": 0.742},
        {"method": "GraphRAG", "accuracy": 85.6, "hr": 6.8, "latency": 1940, "f1": 0.870, "trust": 0.795},
        {"method": "RAPTOR-RAG", "accuracy": 86.2, "hr": 6.4, "latency": 2100, "f1": 0.878, "trust": 0.804},
        {"method": "LightRAG", "accuracy": 86.8, "hr": 6.2, "latency": 1910, "f1": 0.881, "trust": 0.812},
        {"method": "AgentVerse", "accuracy": 83.9, "hr": 8.1, "latency": 2980, "f1": 0.845, "trust": 0.748},
        {"method": "Graph-of-Thought", "accuracy": 85.5, "hr": 7.1, "latency": 3410, "f1": 0.869, "trust": 0.781},
        {"method": "IMPKR-AGENT", "accuracy": 90.3, "hr": 8.1, "latency": 920, "f1": 0.942, "trust": 0.912},
    ],
    "table_ix": [
        {"strategy": "Single Source", "p": 0.71, "r": 0.65, "f1": 0.68, "sd": 0.52, "time": 520},
        {"strategy": "Sequential RAG", "p": 0.74, "r": 0.69, "f1": 0.71, "sd": 0.60, "time": 780},
        {"strategy": "Hybrid Retrieval", "p": 0.79, "r": 0.74, "f1": 0.76, "sd": 0.68, "time": 820},
        {"strategy": "Sequential Heterogeneous Retrieval", "p": 0.82, "r": 0.77, "f1": 0.79, "sd": 0.73, "time": 880},
        {"strategy": "Parallel Heterogeneous Retrieval", "p": 0.85, "r": 0.81, "f1": 0.83, "sd": 0.83, "time": 640},
    ],
    "table_x": [
        {"config": "Fixed CoT", "tot": 0, "agents": 3.0, "accuracy": 76.5, "latency": 920},
        {"config": "Fixed ToT", "tot": 100, "agents": 5.0, "accuracy": 88.0, "latency": 1650},
        {"config": "Fixed Multi-Agent", "tot": 100, "agents": 5.0, "accuracy": 89.1, "latency": 1820},
        {"config": "Sequential Multi-Agent", "tot": 100, "agents": 5.0, "accuracy": 85.4, "latency": 1780},
        {"config": "IMPKR-AGENT", "tot": 38, "agents": 3.7, "accuracy": 90.3, "latency": 920},
    ],
    "table_xi": [
        {"component": "Parallel Retrieval", "d_acc": -5.1, "d_hr": 4.7, "d_lat": 260, "d_trust": -0.06},
        {"component": "Multi-Agent Reasoning", "d_acc": -8.2, "d_hr": 8.0, "d_lat": 30, "d_trust": -0.09},
        {"component": "Claim Verification", "d_acc": -12.9, "d_hr": 12.8, "d_lat": -10, "d_trust": -0.15},
        {"component": "Confidence-Aware Selection", "d_acc": -10.4, "d_hr": 9.9, "d_lat": 15, "d_trust": -0.18},
        {"component": "Consensus Mechanism", "d_acc": -7.6, "d_hr": 6.5, "d_lat": 20, "d_trust": -0.11},
    ],
    "headline": {"decision_accuracy": 90.3, "hallucination_rate": 8.1, "trust": 0.912, "latency_ms": 920,
                 "consensus_agreement": 0.87, "reasoning_consistency": 0.89, "error_propagation": 0.11},
}

PRETTY = {"hotpotqa": "HotpotQA", "strategyqa": "StrategyQA", "humaneval": "HumanEval", "mbpp": "MBPP",
          "defects4j": "Defects4J", "quixbugs": "QuixBugs"}


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


class ExperimentRunner:
    def __init__(self, cfg, agent: IMPKRAgent | None = None, progress=None):
        self.cfg = cfg
        self.agent = agent or IMPKRAgent(cfg)
        self.seeds = list(cfg.dget("project.seeds", [42, 52, 62, 72, 82]))
        self.progress = progress or (lambda *_: None)
        # benchmark tables measure the manuscript pipeline (CodeLlama for every item) unless the
        # fast path is requested explicitly (evaluation.fast_path / run_experiments --fast-path)
        self.fast = bool(cfg.dget("evaluation.fast_path", False))
        self.budget = bool(cfg.dget("evaluation.latency_budget", False))   # experiments run the full pipeline
        self.out_dir = cfg.path(cfg.dget("project.artifacts_dir", "artifacts")) / "results"
        self.out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------- primitives
    def _run_method(self, method: str, instances, seed: int):
        _seed_all(seed)
        out = []
        for i, inst in enumerate(instances):
            if method in BASELINES:
                res = run_baseline(method, self.agent, inst, seed)
            else:
                res = self.agent.run(inst, seed, ablation=ABLATIONS[method], fast=self.fast, budget=self.budget)
            out.append(score_instance(inst, res))
            self.progress({"method": method, "seed": seed, "i": i + 1, "n": len(instances), "dataset": inst.dataset})
        return out

    def evaluate(self, method: str, instances, seeds=None) -> dict:
        per_seed = [aggregate(self._run_method(method, instances, s)) for s in (seeds or self.seeds)]
        return across_seeds(per_seed)

    # ------------------------------------------------------- calibration
    def calibrate(self, datasets=None, limit=None) -> dict:
        """Fit Platt (a, b) per dataset and globally on the validation split (Eq. 21)."""
        fits = {}
        all_r, all_y = [], []
        for ds in datasets or DATASETS:
            val = split(load_dataset(ds, self.cfg, limit), "val")
            r, y = [], []
            for s in self.seeds[:2]:
                for inst in val:
                    res = score_instance(inst, self.agent.run(inst, s, fast=self.fast, budget=self.budget))
                    if res.final:
                        r.append(res.final.r)
                        y.append(int(res.reliable or 0))
            if r:
                fits[ds] = self.agent.scaler.fit(r, y, ds)
                all_r += r
                all_y += y
        if all_r:
            fits["global"] = self.agent.scaler.fit(all_r, all_y)
        path = self.cfg.path(self.cfg.dget("calibration.params_path", "artifacts/platt_params.json"))
        self.agent.scaler.save(path)
        return {k: {"a": v[0], "b": v[1]} for k, v in fits.items()}

    # ------------------------------------------------------------ tables
    def table_vii(self, datasets=None, limit=None) -> dict:
        rows = {}
        for ds in datasets or DATASETS:
            test = split(load_dataset(ds, self.cfg, limit), "test")
            rows[PRETTY[ds]] = self.evaluate("full", test)
        return rows

    def table_viii(self, datasets=None, limit=None, methods=None) -> dict:
        methods = methods or list(BASELINES) + ["full"]
        rows = {}
        for m in methods:
            per_seed = []
            for s in self.seeds:
                res = []
                for ds in datasets or DATASETS:
                    res += self._run_method(m, split(load_dataset(ds, self.cfg, limit), "test"), s)
                per_seed.append(aggregate(res))
            rows["IMPKR-AGENT" if m == "full" else m] = across_seeds(per_seed)
        return rows

    def table_ix(self, datasets=("hotpotqa", "strategyqa"), limit=None) -> dict:
        strategies = {"single_source": "Single Source", "sequential_rag": "Sequential RAG", "hybrid": "Hybrid Retrieval",
                      "sequential_heterogeneous": "Sequential Heterogeneous Retrieval",
                      "parallel": "Parallel Heterogeneous Retrieval"}
        rows = {}
        insts = [i for ds in datasets for i in load_dataset(ds, self.cfg, limit)]
        for key, name in strategies.items():
            P, R, SD, TT = [], [], [], []
            for inst in insts:
                gold = {g.lower() for g in inst.supporting_facts}
                b = self.agent.retriever.strategy(key, inst.question, inst.task_type)
                titles = [e.title.lower() for e in b.k_star[:10]]

                def hit(t):
                    return any(g in t or t in g for g in gold if g) if t else False

                rel = [hit(t) or any(g in (e.text or "").lower()[:80] for g in gold) for t, e in zip(titles, b.k_star)]
                p = sum(rel) / len(rel) if rel else 0.0
                covered = sum(1 for g in gold if any(g in t or t in g for t in titles) or
                              any(g.split(" (")[0] in e.text.lower() for e in b.k_star))
                r = covered / len(gold) if gold else 0.0
                P.append(p)
                R.append(r)
                SD.append(F.source_diversity([e.source for e in b.k_star], 4))
                TT.append(b.timings.get("L_wall", b.timings.get("L_par", 0)))
            p, r = float(np.mean(P)), float(np.mean(R))
            rows[name] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                          "source_diversity": float(np.mean(SD)), "time_ms": float(np.mean(TT))}
        return rows

    def table_x(self, datasets=None, limit=None) -> dict:
        cfgs = {"fixed_cot": "Fixed CoT", "fixed_tot": "Fixed ToT", "fixed_multi_agent": "Fixed Multi-Agent",
                "sequential_multi_agent": "Sequential Multi-Agent", "full": "IMPKR-AGENT"}
        rows = {}
        insts = [i for ds in datasets or DATASETS for i in split(load_dataset(ds, self.cfg, limit), "test")]
        for key, name in cfgs.items():
            rows[name] = self.evaluate(key, insts)
        return rows

    def table_xi(self, datasets=None, limit=None) -> dict:
        comps = {"no_parallel_retrieval": "Parallel Retrieval", "no_multi_agent": "Multi-Agent Reasoning",
                 "no_claim_verification": "Claim Verification", "no_confidence_selection": "Confidence-Aware Selection",
                 "no_consensus": "Consensus Mechanism", "no_refinement": "Refinement (closed loop)"}
        insts = [i for ds in datasets or DATASETS for i in split(load_dataset(ds, self.cfg, limit), "test")]
        full = self.evaluate("full", insts)
        rows = {"_full": full}
        for key, name in comps.items():
            ab = self.evaluate(key, insts)
            rows[name] = {"d_acc": ab["accuracy"]["mean"] - full["accuracy"]["mean"],
                          "d_hr": ab["hr"]["mean"] - full["hr"]["mean"],
                          "d_latency": ab["latency_ms"]["mean"] - full["latency_ms"]["mean"],
                          "d_trust": ab["trust"]["mean"] - full["trust"]["mean"],
                          "d_ece": ab["ece"]["mean"] - full["ece"]["mean"],
                          "d_llm_calls": ab["llm_calls"]["mean"] - full["llm_calls"]["mean"], "ablated": ab}
        return rows

    def threshold_sensitivity(self, datasets=None, limit=None, taus=(0.5, 0.6, 0.7, 0.8, 0.9), tau_abs=(0.3, 0.4, 0.5)) -> list:
        insts = [i for ds in datasets or DATASETS for i in split(load_dataset(ds, self.cfg, limit), "test")]
        ctl = self.agent.controller
        saved = (ctl.tau_c, ctl.tau_abs)
        rows = []
        try:
            for tc in taus:
                for ta in tau_abs:
                    if ta >= tc:
                        continue
                    ctl.tau_c, ctl.tau_abs = tc, ta
                    m = self.evaluate("full", insts, self.seeds[:2])
                    rows.append({"tau_c": tc, "tau_abs": ta, "accuracy": m["accuracy"]["mean"], "hr": m["hr"]["mean"],
                                 "trust": m["trust"]["mean"], "ece": m["ece"]["mean"],
                                 "latency": m["latency_ms"]["mean"], **m["response_control"]})
        finally:
            ctl.tau_c, ctl.tau_abs = saved
        return rows

    # ----------------------------------------------------------- driver
    def run_all(self, datasets=None, limit=None, include=("calibrate", "vii", "viii", "ix", "x", "xi", "sens")) -> dict:
        t0 = time.time()
        res = {"meta": {"started": datetime.now().isoformat(timespec="seconds"), "seeds": self.seeds,
                        "llm": self.agent.llm.name, "simulated": self.agent.llm.is_simulated,
                        "encoder": self.agent.kb.encoder.name, "nli": self.agent.verifier.nli.name,
                        "vector": self.agent.kb.vector.backend, "kg": self.agent.kb.kg.stats().get("backend"),
                        "datasets": datasets or DATASETS, "limit": limit}, "paper": PAPER}
        steps = {"calibrate": lambda: self.calibrate(datasets, limit), "vii": lambda: self.table_vii(datasets, limit),
                 "viii": lambda: self.table_viii(datasets, limit), "ix": lambda: self.table_ix(limit=limit),
                 "x": lambda: self.table_x(datasets, limit), "xi": lambda: self.table_xi(datasets, limit),
                 "sens": lambda: self.threshold_sensitivity(datasets, limit)}
        for k in include:
            self.progress({"stage": k})
            res[k] = steps[k]()
        res["meta"]["seconds"] = round(time.time() - t0, 1)
        self.save(res)
        return res

    def save(self, res: dict, name: str = "latest") -> Path:
        p = self.out_dir / f"{name}.json"
        p.write_text(json.dumps(res, indent=1, default=_json_default), encoding="utf-8")
        stamp = self.out_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        stamp.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        return p


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
