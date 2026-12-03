"""Configuration loading (Tables II, IV, V, VI)."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("IMPKR_CONFIG", ROOT / "config" / "config.yaml"))


class Config(dict):
    """dict with attribute access and dotted ``get``."""

    def __getattr__(self, item: str) -> Any:
        try:
            v = self[item]
        except KeyError as e:
            raise AttributeError(item) from e
        return Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v

    def dget(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else ROOT / p


def _minimal_yaml(text: str) -> dict:
    """Tiny fallback YAML reader (only used if PyYAML is absent)."""
    import json
    import re

    root: dict = {}
    stack = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split(" #")[0].rstrip() if not raw.strip().startswith("#") else ""
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, val = line.strip().partition(":")
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        val = val.strip()
        if not val:
            parent[key] = {}
            stack.append((indent, parent[key]))
            continue
        if val.startswith("{"):
            val = re.sub(r"(\w+):", r'"\1":', val)
        try:
            parent[key] = json.loads(val)
        except Exception:
            low = val.lower()
            parent[key] = {"true": True, "false": False}.get(low, val)
    return root


def load_config(path: Path | str | None = None) -> Config:
    p = Path(path) if path else CONFIG_PATH
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text) if yaml else _minimal_yaml(text)
    return Config(data)


_CFG: Config | None = None


def get_config() -> Config:
    global _CFG
    if _CFG is None:
        _CFG = load_config()
    return _CFG


def override(cfg: Config, updates: dict) -> Config:
    """Return a deep copy of ``cfg`` with dotted-key overrides applied."""
    new = Config(copy.deepcopy(dict(cfg)))
    for dotted, value in updates.items():
        cur = new
        parts = dotted.split(".")
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value
    return new
