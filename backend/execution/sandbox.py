"""Isolated test execution for HumanEval / MBPP / QuixBugs (Python) and
Defects4J-style Java repairs.  Each run happens in a fresh subprocess with a
timeout, in a temporary directory, with ``python -I`` (isolated mode)."""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HARNESS = r'''
import json, sys, io, contextlib
prog = open(sys.argv[1], encoding="utf-8").read()
tests = json.load(open(sys.argv[2], encoding="utf-8"))
g = {"__name__": "solution"}
out = {"compiled": True, "results": [], "error": None}
try:
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(prog, "solution.py", "exec"), g)
except BaseException as e:
    out["compiled"] = False
    out["error"] = type(e).__name__ + ": " + str(e)[:300]
    print(json.dumps(out)); sys.exit(0)
for t in tests:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(t, "test.py", "exec"), g)
        out["results"].append(True)
    except BaseException as e:
        out["results"].append(type(e).__name__ + ": " + str(e)[:200])
print(json.dumps(out))
'''

DANGEROUS = re.compile(r"\b(os\.system|subprocess|shutil\.rmtree|os\.remove|os\.unlink|socket|__import__\(['\"]os|"
                       r"eval\(input|exec\(input|requests\.|urllib)\b")


def is_safe(code: str) -> bool:
    return not DANGEROUS.search(code or "")


def syntax_ok(code: str, language: str = "python") -> bool:
    if language != "python":
        return code.count("{") == code.count("}") and bool(code.strip())
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def defines(code: str, entry_point: str | None) -> bool:
    if not entry_point:
        return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == entry_point for n in ast.walk(tree))


def doctest_asserts(prompt: str, entry_point: str | None) -> list[str]:
    """Turn ``>>> f(x)`` / expected-output pairs from a docstring into asserts."""
    lines = (prompt or "").splitlines()
    out = []
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith(">>>") and i + 1 < len(lines):
            expr = s[3:].strip()
            exp = lines[i + 1].strip()
            if exp and not exp.startswith(">>>") and (not entry_point or entry_point in expr):
                out.append(f"assert ({expr}) == ({exp})")
        m = re.match(r"\s*(?:for example|example|e\.g\.)?[:\s]*(%s\(.*\))\s*(?:==|->|➞|=>)\s*(.+)$" % re.escape(entry_point or "@@"), line, re.I)
        if m and not s.startswith(">>>"):
            out.append(f"assert ({m.group(1)}) == ({m.group(2).strip().rstrip('.')})")
    return out


def run_python(code: str, tests: list[str], timeout: float = 4.0) -> dict:
    if not is_safe(code):
        return {"compiled": False, "results": [], "error": "blocked by guardrail", "passed": False,
                "n_pass": 0, "n_total": len(tests)}
    with tempfile.TemporaryDirectory(prefix="impkr_") as td:
        tdp = Path(td)
        (tdp / "prog.py").write_text(code, encoding="utf-8")
        (tdp / "tests.json").write_text(json.dumps(tests), encoding="utf-8")
        (tdp / "harness.py").write_text(HARNESS, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", str(tdp / "harness.py"), str(tdp / "prog.py"),
                                str(tdp / "tests.json")], capture_output=True, text=True, timeout=timeout, cwd=td)
            lines = [l for l in p.stdout.strip().splitlines() if l.startswith("{")]
            res = json.loads(lines[-1]) if lines else {"compiled": False, "results": [],
                                                        "error": (p.stderr or "no output")[-300:]}
        except subprocess.TimeoutExpired:
            res = {"compiled": True, "results": ["Timeout"] * len(tests), "error": "timeout"}
    n_pass = sum(1 for r in res["results"] if r is True)
    res.update(n_pass=n_pass, n_total=len(tests),
               passed=bool(res["compiled"]) and n_pass == len(tests) and len(tests) > 0)
    return res


def java_available() -> bool:
    return shutil.which("javac") is not None and shutil.which("java") is not None


def run_java(code: str, test_main: str, class_name: str, timeout: float = 30.0) -> dict:
    """Compile the patched class plus a test driver (``TestMain`` with a main
    method that throws on failure) and run it."""
    if not java_available():
        return {"compiled": None, "passed": None, "error": "javac/java not found", "n_pass": 0, "n_total": 1}
    with tempfile.TemporaryDirectory(prefix="impkr_j_") as td:
        tdp = Path(td)
        (tdp / f"{class_name}.java").write_text(code, encoding="utf-8")
        (tdp / "TestMain.java").write_text(test_main, encoding="utf-8")
        try:
            c = subprocess.run(["javac", f"{class_name}.java", "TestMain.java"], cwd=td, capture_output=True,
                               text=True, timeout=timeout)
            if c.returncode != 0:
                return {"compiled": False, "passed": False, "error": c.stderr[-400:], "n_pass": 0, "n_total": 1}
            r = subprocess.run(["java", "-cp", ".", "TestMain"], cwd=td, capture_output=True, text=True, timeout=timeout)
            ok = r.returncode == 0
            return {"compiled": True, "passed": ok, "error": None if ok else (r.stderr or r.stdout)[-400:],
                    "n_pass": int(ok), "n_total": 1}
        except subprocess.TimeoutExpired:
            return {"compiled": True, "passed": False, "error": "timeout", "n_pass": 0, "n_total": 1}


def evaluate_code(inst, code: str, which: str = "hidden") -> dict:
    """Run either the visible tests (used by the agent for verification) or the
    full/hidden tests (used only for scoring Pass@1)."""
    lang = inst.language
    if lang == "java":
        if inst.meta.get("d4j_dir") and inst.meta.get("file"):
            from . import defects4j
            r = defects4j.run_patch(inst.meta["d4j_dir"], inst.meta["file"], code)
            r.setdefault("results", [True if r.get("passed") else (r.get("error") or "not executed")])
            return r
        tm = inst.meta.get("test_main")
        r = run_java(code, tm, inst.meta.get("class_name", "Solution")) if tm else \
            {"compiled": syntax_ok(code, "java"), "passed": None, "error": "no test driver", "n_pass": 0, "n_total": 0}
        r.setdefault("results", [True if r.get("passed") else (r.get("error") or "not executed")])
        return r
    tests = visible_tests(inst) if which == "visible" else hidden_tests(inst)
    if not tests:
        return {"compiled": syntax_ok(code), "passed": None, "results": [], "n_pass": 0, "n_total": 0, "error": None}
    return run_python(code, tests)


def visible_tests(inst) -> list[str]:
    """Tests the agent may use: docstring examples (HumanEval), first listed test
    (MBPP, as shown in the prompt), and the provided failing tests for repair."""
    if inst.dataset == "humaneval":
        return doctest_asserts(inst.prompt or "", inst.entry_point)
    if inst.dataset == "mbpp":
        return list(inst.meta.get("test_list", []))[:1]
    if inst.task_type == "repair":
        return list(inst.meta.get("visible_tests", inst.meta.get("test_list", [])))
    return []


def hidden_tests(inst) -> list[str]:
    if inst.meta.get("test_list"):
        return list(inst.meta["test_list"])
    if inst.tests:
        return [inst.tests + f"\ncheck({inst.entry_point})"] if "def check" in inst.tests else [inst.tests]
    return []
