"""Loaders for the six benchmarks (Sec. IV-A).

Family                      Dataset      Task type   Metric
knowledge-intensive QA      HotpotQA     qa          Decision Accuracy (EM / F1>=0.8)
compositional reasoning     StrategyQA   boolean     Decision Accuracy
code generation             HumanEval    codegen     Pass@1 (official check())
code generation             MBPP         codegen     Pass@1 (test_list)
program repair              Defects4J    repair      Pass@1 (regression tests)
program repair              QuixBugs     repair      Pass@1 (test cases)

Full benchmarks are read from ``data/<name>.jsonl`` (created by
``scripts/download_datasets.py``); otherwise the bundled samples in
``backend/datasets/samples`` are used so the system works offline.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from backend.config import ROOT
from backend.core.types import TaskInstance

SAMPLES = Path(__file__).resolve().parent / "samples"
DATASETS = ["hotpotqa", "strategyqa", "humaneval", "mbpp", "defects4j", "quixbugs"]
FAMILY = {"hotpotqa": "Question answering", "strategyqa": "Compositional reasoning", "humaneval": "Code generation",
          "mbpp": "Code generation", "defects4j": "Program repair", "quixbugs": "Program repair"}


def _read(name: str, data_dir: Path, limit: int | None) -> tuple[list[dict], str]:
    full = data_dir / f"{name}.jsonl"
    if full.exists():
        rows = [json.loads(l) for l in full.read_text(encoding="utf-8").splitlines() if l.strip()]
        return rows[:limit] if limit else rows, "full"
    rows = json.loads((SAMPLES / f"{name}.json").read_text(encoding="utf-8"))
    return rows[:limit] if limit else rows, "sample"


# ------------------------------------------------------------------ QA


def _hotpot(r: dict, src: str) -> TaskInstance:
    ctx = r["context"]
    if isinstance(ctx, dict):  # HF format
        paras = list(zip(ctx["title"], ctx["sentences"]))
    else:
        paras = [(t, s) for t, s in ctx]
    sf = r.get("supporting_facts", [])
    sf_titles = list(dict.fromkeys(sf["title"])) if isinstance(sf, dict) else list(dict.fromkeys(t for t, _ in sf))
    return TaskInstance(id=str(r.get("_id", r.get("id"))), dataset="hotpotqa", task_type="qa", question=r["question"],
                        answer=r["answer"], context=[{"title": t, "text": "".join(s).strip()} for t, s in paras],
                        supporting_facts=sf_titles, meta={"type": r.get("type"), "level": r.get("level"), "source": src})


def _strategy(r: dict, src: str) -> TaskInstance:
    facts = r.get("facts", [])
    if isinstance(facts, str):
        facts = [f.strip() for f in re.split(r"(?<=\.)\s+", facts) if f.strip()]
    term = r.get("term") or (re.findall(r"[A-Z][\w']+(?: [A-Z][\w']+)*", r["question"]) or ["fact"])[0]
    ctx = [{"title": f"{term} (fact {i + 1})", "text": f} for i, f in enumerate(facts)]
    ans = r["answer"]
    if isinstance(ans, str):
        ans = ans.strip().lower() in ("true", "yes", "1")
    return TaskInstance(id=str(r.get("qid", r.get("id"))), dataset="strategyqa", task_type="boolean",
                        question=r["question"], answer="yes" if ans else "no", context=ctx,
                        supporting_facts=[c["title"] for c in ctx],
                        meta={"decomposition": r.get("decomposition", []), "source": src})


# ---------------------------------------------------------------- code


def _docstring(prompt: str) -> str:
    m = re.search(r'"""(.*?)(?:>>>|""")', prompt, re.S) or re.search(r"'''(.*?)(?:>>>|''')", prompt, re.S)
    return " ".join((m.group(1) if m else prompt).split())


def _humaneval(r: dict, src: str) -> TaskInstance:
    return TaskInstance(id=r["task_id"], dataset="humaneval", task_type="codegen", question=_docstring(r["prompt"]),
                        answer=r["prompt"] + r["canonical_solution"], entry_point=r["entry_point"], prompt=r["prompt"],
                        tests=r["test"], meta={"source": src})


def _mbpp(r: dict, src: str) -> TaskInstance:
    code = r["code"].replace("\r\n", "\n")
    name, args = "solution", ""
    try:
        fn = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
        name, args = fn.name, ", ".join(a.arg for a in fn.args.args)
    except Exception:
        m = re.search(r"def (\w+)\((.*?)\)", code)
        if m:
            name, args = m.group(1), m.group(2)
    tests = list(r.get("test_list", []))
    setup = r.get("test_setup_code") or ""
    if setup:
        tests = [setup + "\n" + t for t in tests]
    imports = "\n".join(l for l in code.splitlines() if l.startswith(("import ", "from ")))
    prompt = (imports + "\n\n" if imports else "") + f'def {name}({args}):\n    """{r["text"]}\n    Example: {tests[0] if tests else ""}\n    """\n'
    return TaskInstance(id=f"MBPP/{r['task_id']}", dataset="mbpp", task_type="codegen",
                        question=f"{r['text']} Your code should pass: {tests[0] if tests else ''}", answer=code,
                        entry_point=name, prompt=prompt, meta={"test_list": tests, "source": src})


def _quixbugs(r: dict, src: str) -> TaskInstance:
    tests = r["tests"]
    return TaskInstance(id=f"QuixBugs/{r['name']}", dataset="quixbugs", task_type="repair",
                        question=f"Fix the bug in `{r['name']}`: {r['description']}", answer=r["fixed"],
                        entry_point=r["name"], buggy_code=r["buggy"], prompt=r["buggy"],
                        meta={"test_list": tests, "visible_tests": tests[:3], "source": src})


def _defects4j(r: dict, src: str) -> TaskInstance:
    return TaskInstance(id=f"Defects4J/{r.get('project', '')}-{r['bug_id']}", dataset="defects4j", task_type="repair",
                        language="java", question=f"Fix the bug in {r['class_name']}: {r['description']}",
                        answer=r["fixed"], entry_point=r["class_name"], buggy_code=r["buggy"], prompt=r["buggy"],
                        meta={"test_main": r.get("test_main"), "class_name": r["class_name"], "note": r.get("note", ""),
                              "d4j_project": r.get("project"), "d4j_dir": r.get("work_dir"), "file": r.get("file"),
                              "source": src})


PARSERS = {"hotpotqa": _hotpot, "strategyqa": _strategy, "humaneval": _humaneval, "mbpp": _mbpp,
           "quixbugs": _quixbugs, "defects4j": _defects4j}


def load_dataset(name: str, cfg=None, limit: int | None = None) -> list[TaskInstance]:
    data_dir = cfg.path(cfg.dget("project.data_dir", "data")) if cfg else ROOT / "data"
    rows, src = _read(name, data_dir, limit)
    return [PARSERS[name](r, src) for r in rows]


def load_all(cfg=None, limit: int | None = None) -> dict[str, list[TaskInstance]]:
    return {n: load_dataset(n, cfg, limit) for n in DATASETS}


def split(instances: list[TaskInstance], part: str = "test") -> list[TaskInstance]:
    """Deterministic validation/test split: every third item is held out for
    validation (threshold selection and Platt fitting)."""
    if part == "all":
        return list(instances)
    val = [x for i, x in enumerate(instances) if i % 3 == 0]
    test = [x for i, x in enumerate(instances) if i % 3 != 0]
    return val if part == "val" else test


def make_custom(question: str, task_type: str | None = None) -> TaskInstance:
    """Free-form query from the UI/API."""
    q = question.strip()
    if task_type is None:
        if re.search(r"^\s*(def |class |public |import )", q, re.M) and re.search(r"\bfix|bug\b", q, re.I):
            task_type = "repair"
        elif re.search(r"^\s*def \w+\(", q, re.M):
            task_type = "codegen"
        elif q.split() and q.split()[0].lower() in ("is", "are", "was", "were", "do", "does", "did", "can", "could", "has", "have"):
            task_type = "boolean"
        else:
            task_type = "qa"
    inst = TaskInstance(id=None, dataset="custom", task_type=task_type, question=q)
    if task_type == "codegen":
        m = re.search(r"def (\w+)\(", q)
        inst.entry_point = m.group(1) if m else None
        inst.prompt = q[q.find("def "):] if "def " in q else q
        imports = "\n".join(l for l in q.splitlines() if l.startswith(("import ", "from ")))
        if imports and imports not in inst.prompt:
            inst.prompt = imports + "\n" + inst.prompt
        inst.question = _docstring(q) or q
    elif task_type == "repair":
        code = re.sub(r"^.*?(?=(def |public |class |import ))", "", q, flags=re.S)
        inst.buggy_code = code
        inst.prompt = code
        inst.language = "java" if "public " in code else "python"
        m = re.search(r"def (\w+)\(|class (\w+)", code)
        inst.entry_point = (m.group(1) or m.group(2)) if m else None
    return inst
