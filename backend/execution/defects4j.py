"""Real Defects4J evaluation through the official CLI.

For instances created by ``scripts/download_datasets.py --defects4j`` the
patched source file is written into the checked-out buggy working copy,
then ``defects4j compile`` and ``defects4j test`` are run; a patch passes when
no test fails (``Failing tests: 0``).  The original file is restored afterwards.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path


def available() -> bool:
    return shutil.which("defects4j") is not None


def run_patch(work_dir: str, rel_file: str, patched_source: str, timeout: int = 1800) -> dict:
    if not available():
        return {"compiled": None, "passed": None, "error": "defects4j CLI not found", "n_pass": 0, "n_total": 1}
    target = Path(work_dir) / rel_file
    original = target.read_text(encoding="utf-8", errors="replace")
    try:
        target.write_text(patched_source, encoding="utf-8")
        c = subprocess.run(["defects4j", "compile", "-w", work_dir], capture_output=True, text=True, timeout=timeout)
        if c.returncode != 0:
            return {"compiled": False, "passed": False, "error": c.stderr[-500:], "n_pass": 0, "n_total": 1}
        t = subprocess.run(["defects4j", "test", "-w", work_dir], capture_output=True, text=True, timeout=timeout)
        m = re.search(r"Failing tests:\s*(\d+)", t.stdout)
        failing = int(m.group(1)) if m else 1
        return {"compiled": True, "passed": failing == 0, "error": None if failing == 0 else t.stdout[-500:],
                "n_pass": int(failing == 0), "n_total": 1, "failing_tests": failing}
    except subprocess.TimeoutExpired:
        return {"compiled": True, "passed": False, "error": "timeout", "n_pass": 0, "n_total": 1}
    finally:
        target.write_text(original, encoding="utf-8")
