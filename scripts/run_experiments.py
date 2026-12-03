"""Run the full evaluation protocol from the command line.

  python scripts/run_experiments.py                         # everything, all items, 5 seeds
  python scripts/run_experiments.py --limit 5 --only vii x  # quick subset
  python scripts/run_experiments.py --calibrate-only

Results: artifacts/results/latest.json (+ timestamped copy); the web UI reads it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import get_config  # noqa: E402
from backend.evaluation.runner import PRETTY, ExperimentRunner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="items per dataset")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--only", nargs="*", default=["calibrate", "vii", "viii", "ix", "x", "xi", "sens"],
                    choices=["calibrate", "vii", "viii", "ix", "x", "xi", "sens"])
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--fast-path", action="store_true",
                    help="evaluate the deployed configuration (fast path first, CodeLlama when not accepted)")
    a = ap.parse_args()
    cfg = get_config()
    last = {"k": None}

    def prog(p):
        key = (p.get("stage"), p.get("method"), p.get("seed"), p.get("dataset"))
        if key != last["k"]:
            last["k"] = key
            print("  ", p, flush=True)

    r = ExperimentRunner(cfg, progress=prog)
    r.fast = a.fast_path
    if a.seeds:
        r.seeds = a.seeds
    print(f"LLM: {r.agent.llm.name} | encoder: {r.agent.kb.encoder.name} | NLI: {r.agent.verifier.nli.name}")
    if a.calibrate_only:
        print(r.calibrate(a.datasets, a.limit))
        return
    res = r.run_all(a.datasets, a.limit, tuple(a.only))
    if "vii" in res:
        print("\nTable VII (measured, mean over seeds)")
        print(f"{'Dataset':<12}{'Acc':>8}{'HR':>8}{'KGS':>8}{'ECE':>8}{'Trust':>8}{'ms':>9}")
        for ds, m in res["vii"].items():
            print(f"{ds:<12}{m['accuracy']['mean']:>8.1f}{m['hr']['mean']:>8.1f}{m['kgs']['mean']:>8.2f}"
                  f"{m['ece']['mean']:>8.3f}{m['trust']['mean']:>8.3f}{m['latency_ms']['mean']:>9.0f}")
    print(f"\nSaved to {r.out_dir / 'latest.json'} ({res['meta']['seconds']}s)")
    _ = PRETTY


if __name__ == "__main__":
    main()
