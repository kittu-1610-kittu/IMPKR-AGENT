"""Platt scaling (Sec. III-H, ref. [17]).

r_i   = w1 V(O_i) + w2 A(O_i) + w3 M(O_i)      (Eq. 20)
c_hat = sigma(a r_i + b)                        (Eq. 21)
T_i   = c_hat                                   (Eq. 22)

(a, b) are fitted on held-out validation data by maximum likelihood with
Platt's smoothed targets  t+ = (N+ + 1)/(N+ + 2),  t- = 1/(N- + 2),
solved by Newton-Raphson with Levenberg damping (Lin, Lin & Weng 2007).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from backend.core import formulas as F


class PlattScaler:
    def __init__(self, a: float = 7.0, b: float = -3.6, w=(0.5, 0.3, 0.2)):
        self.a, self.b = float(a), float(b)
        self.w = list(w)
        self.fitted = False
        self.per_dataset: dict[str, tuple[float, float]] = {}

    @classmethod
    def from_config(cls, cfg) -> "PlattScaler":
        c = cfg.dget("calibration", {})
        ps = cls(c.get("a", 7.0), c.get("b", -3.6), c.get("w", [0.5, 0.3, 0.2]))
        path = cfg.path(c.get("params_path", "artifacts/platt_params.json"))
        if path.exists():
            ps.load(path)
        return ps

    def raw(self, V: float, A: float, M: float) -> float:
        return F.raw_reliability(V, A, M, self.w)

    def params(self, dataset: str | None = None) -> tuple[float, float]:
        if dataset and dataset in self.per_dataset:
            return self.per_dataset[dataset]
        return self.a, self.b

    def calibrate(self, r: float, dataset: str | None = None) -> float:
        a, b = self.params(dataset)
        return F.platt(r, a, b)

    @staticmethod
    def fit_ab(r: list[float], y: list[int], max_iter: int = 100) -> tuple[float, float]:
        n_pos = sum(y)
        n_neg = len(y) - n_pos
        if n_pos == 0 or n_neg == 0:
            # degenerate validation set - keep a monotone mapping centred on the data
            m = sum(r) / len(r) if r else 0.5
            return 6.0, -6.0 * m + (2.0 if n_neg == 0 else -2.0)
        hi, lo = (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0)
        t = [hi if yi else lo for yi in y]
        a, b = 0.0, math.log((n_neg + 1.0) / (n_pos + 1.0))
        a, b = -a, -b  # we parametrise as sigma(a r + b)
        lam = 1e-3
        def nll(a_, b_):
            s = 0.0
            for ri, ti in zip(r, t):
                z = a_ * ri + b_
                # log(1+e^z) stable
                lse = z + math.log1p(math.exp(-z)) if z > 0 else math.log1p(math.exp(z))
                s += lse - ti * z
            return s
        cur = nll(a, b)
        for _ in range(max_iter):
            g_a = g_b = h_aa = h_ab = h_bb = 0.0
            for ri, ti in zip(r, t):
                p = F.sigmoid(a * ri + b)
                d = p - ti
                w = p * (1 - p)
                g_a += d * ri
                g_b += d
                h_aa += w * ri * ri
                h_ab += w * ri
                h_bb += w
            h_aa += lam
            h_bb += lam
            det = h_aa * h_bb - h_ab * h_ab
            if abs(det) < 1e-12:
                break
            da = -(h_bb * g_a - h_ab * g_b) / det
            db = -(-h_ab * g_a + h_aa * g_b) / det
            step = 1.0
            while step > 1e-6:
                na, nb = a + step * da, b + step * db
                new = nll(na, nb)
                if new < cur + 1e-4 * step * (g_a * da + g_b * db):
                    break
                step /= 2
            if step <= 1e-6:
                break
            a, b, prev = na, nb, cur
            cur = new
            if abs(prev - cur) < 1e-9 or (abs(da) + abs(db)) * step < 1e-7:
                break
        return float(a), float(b)

    def fit(self, r: list[float], y: list[int], dataset: str | None = None) -> tuple[float, float]:
        a, b = self.fit_ab(r, y)
        if not (0.0 < a <= 20.0) or len(r) < 8 or len(set(y)) < 2:
            # Platt scaling must be monotone increasing; with a degenerate fit (too few points,
            # or one class only) keep the current parameters instead of inverting trust.
            return self.params(dataset)
        if dataset:
            self.per_dataset[dataset] = (a, b)
        else:
            self.a, self.b = a, b
        self.fitted = True
        return a, b

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"a": self.a, "b": self.b, "w": self.w,
                                    "per_dataset": {k: list(v) for k, v in self.per_dataset.items()}}, indent=2))

    def load(self, path: Path) -> None:
        d = json.loads(path.read_text())
        self.a, self.b = d.get("a", self.a), d.get("b", self.b)
        self.w = d.get("w", self.w)
        self.per_dataset = {k: tuple(v) for k, v in d.get("per_dataset", {}).items()}
        self.fitted = True
