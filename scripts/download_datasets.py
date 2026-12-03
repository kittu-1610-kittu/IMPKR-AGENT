"""Download the full benchmarks into data/<name>.jsonl (same schema as the samples).

  python scripts/download_datasets.py --all
  python scripts/download_datasets.py --hotpotqa --limit 500
  python scripts/download_datasets.py --defects4j --d4j-bugs Lang-1,Lang-6,Math-5   (needs the defects4j CLI + JDK)

Sources
  HotpotQA   : HF "hotpotqa/hotpot_qa", config "distractor", split "validation"
  StrategyQA : HF "ChilleD/StrategyQA" (test split; facts + boolean answer)
  HumanEval  : HF "openai/openai_humaneval", split "test"
  MBPP       : HF "google-research-datasets/mbpp", config "full", split "test"
  QuixBugs   : git clone https://github.com/jkoppel/QuixBugs (python_programs + json_testcases)
  Defects4J  : defects4j checkout / export (https://github.com/rjust/defects4j)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def write(name: str, rows: list[dict]) -> None:
    DATA.mkdir(exist_ok=True)
    p = DATA / f"{name}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows):>6} rows -> {p}")


def hf(path, config=None, split="validation", limit=None):
    from datasets import load_dataset
    ds = load_dataset(path, config, split=split) if config else load_dataset(path, split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return [dict(r) for r in ds]


def hotpotqa(limit):
    rows = hf("hotpotqa/hotpot_qa", "distractor", "validation", limit)
    write("hotpotqa", [{"_id": r["id"], "type": r["type"], "level": r["level"], "question": r["question"],
                        "answer": r["answer"], "supporting_facts": r["supporting_facts"], "context": r["context"]} for r in rows])


def strategyqa(limit):
    rows = hf("ChilleD/StrategyQA", None, "test", limit)
    write("strategyqa", [{"qid": r.get("qid", i), "term": r.get("term"), "question": r["question"], "answer": r["answer"],
                          "facts": r.get("facts", []), "decomposition": r.get("decomposition", [])} for i, r in enumerate(rows)])


def humaneval(limit):
    write("humaneval", hf("openai/openai_humaneval", None, "test", limit))


def mbpp(limit):
    write("mbpp", hf("google-research-datasets/mbpp", "full", "test", limit))


def quixbugs(limit):
    tmp = Path(tempfile.mkdtemp(prefix="quixbugs_"))
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/jkoppel/QuixBugs", str(tmp / "q")], check=True)
    q = tmp / "q"
    rows = []
    for bug in sorted((q / "python_programs").glob("*.py")):
        name = bug.stem
        if name.endswith("_test") or name in ("node",):
            continue
        fixed = q / "correct_python_programs" / bug.name
        cases = q / "json_testcases" / f"{name}.json"
        if not fixed.exists() or not cases.exists():
            continue  # graph programs use pytest fixtures; skipped here
        tests = []
        for line in cases.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            inp, out = json.loads(line)
            args = inp if isinstance(inp, list) else [inp]
            call = f"{name}({', '.join(repr(a) for a in args)})"
            tests.append(f"assert (lambda r: list(r) if hasattr(r, '__next__') else r)({call}) == {out!r}")
        doc = bug.read_text(encoding="utf-8")
        desc = doc.split('"""')[1].strip().splitlines()[0] if '"""' in doc else f"QuixBugs program {name}"
        strip = lambda s: s.split('\n"""')[0] if '\n"""' in s else s
        rows.append({"name": name, "description": desc, "buggy": strip(doc), "fixed": strip(fixed.read_text(encoding="utf-8")),
                     "tests": tests[:12]})
        if limit and len(rows) >= limit:
            break
    write("quixbugs", rows)
    shutil.rmtree(tmp, ignore_errors=True)


def defects4j(bugs: list[str]):
    """Check out buggy/fixed versions with the defects4j CLI and record the
    modified class.  The agent then patches that file and evaluation runs
    ``defects4j test`` (see backend/execution/defects4j.py)."""
    if not shutil.which("defects4j"):
        sys.exit("defects4j CLI not found. Install it: https://github.com/rjust/defects4j#setting-up-defects4j")
    work = DATA / "defects4j_work"
    rows = []
    for b in bugs:
        proj, num = b.split("-")
        d_b, d_f = work / f"{b}b", work / f"{b}f"
        for d, v in ((d_b, "b"), (d_f, "f")):
            if not d.exists():
                subprocess.run(["defects4j", "checkout", "-p", proj, "-v", f"{num}{v}", "-w", str(d)], check=True)
        cls = subprocess.run(["defects4j", "export", "-p", "classes.modified", "-w", str(d_b)], capture_output=True,
                             text=True, check=True).stdout.strip().splitlines()[0]
        src = subprocess.run(["defects4j", "export", "-p", "dir.src.classes", "-w", str(d_b)], capture_output=True,
                             text=True, check=True).stdout.strip()
        rel = Path(src) / (cls.replace(".", "/") + ".java")
        rows.append({"bug_id": num, "project": proj, "class_name": cls.split(".")[-1],
                     "description": f"Defects4J {proj}-{num}: failing tests in {cls}",
                     "buggy": (d_b / rel).read_text(encoding="utf-8", errors="replace"),
                     "fixed": (d_f / rel).read_text(encoding="utf-8", errors="replace"),
                     "work_dir": str(d_b), "file": str(rel), "test_main": None})
    write("defects4j", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for n in ("hotpotqa", "strategyqa", "humaneval", "mbpp", "quixbugs", "defects4j", "all"):
        ap.add_argument(f"--{n}", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--d4j-bugs", default="Lang-1,Lang-6,Math-5,Math-50,Chart-1")
    a = ap.parse_args()
    if a.all or a.hotpotqa:
        hotpotqa(a.limit)
    if a.all or a.strategyqa:
        strategyqa(a.limit)
    if a.all or a.humaneval:
        humaneval(a.limit)
    if a.all or a.mbpp:
        mbpp(a.limit)
    if a.all or a.quixbugs:
        quixbugs(a.limit)
    if a.defects4j:
        defects4j(a.d4j_bugs.split(","))
