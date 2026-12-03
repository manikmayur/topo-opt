"""The parts every design study shares: a Design, a Level (a model that scores a design), profiling.

A Design is what a parameterisation (a space) produces and a level scores: named fields on the case's grid (e.g. a
density "rho" and a "depth" on a plan grid) and/or a closed solid (triangles) when the geometry itself changes. A Level
turns one design of one case into named metrics; when it can, also the exact gradient of a metric with respect to the
design's fields, which a parameterisation's Jacobian chains to its parameters (topo_opt.optim).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------- designs
@dataclass
class Design:
    """One candidate. fields: {name: flat array on the case grid}; solid: (n, 3, 3) triangles when the design brings
    its own geometry (None: the case's own solid); meta: what produced it (parameters, edits, source file)."""
    name: str
    fields: dict = field(default_factory=dict)
    solid: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def key(self):
        """Content hash: the same design scores the same (levels cache on it)."""
        import hashlib
        h = hashlib.sha256()
        for k in sorted(self.fields):
            h.update(k.encode())
            h.update(np.ascontiguousarray(self.fields[k], "<f8").tobytes())
        if self.solid is not None:
            h.update(np.ascontiguousarray(self.solid, "<f8").tobytes())
        return h.hexdigest()[:16]


# ---------------------------------------------------------------- levels
@dataclass
class Level:
    """A model that scores designs. status: "validated" (usable as objective or constraint), "experimental" (refused
    unless the caller allows it), "catalogue" (listed with why_not; cannot score)."""
    key: str
    model: str
    code: str
    simulates: str
    domain: str
    solidification: str
    cost: str
    metrics: dict = field(default_factory=dict)        # name -> (unit, meaning)
    gradient: tuple = ()                               # metrics with an exact gradient on the design fields
    status: str = "validated"
    why_not: str = ""

    def score(self, case, design: Design, *, grad=False, context="check"):
        """{metric: value} (+ "_grad": {metric: {field: array}} with grad=True for metrics in self.gradient).
        context: "loop" (inside an optimizer: a level may use its faster settings) or "check"."""
        raise NotImplementedError(f"{self.key} ({self.model}) cannot score a design: {self.why_not}")


# ---------------------------------------------------------------- profiling
class Timer:
    """Wall time and call count per named stage; nested stages are named "outer/inner"."""

    def __init__(self):
        self.t, self.n, self._stack = {}, {}, []

    @contextmanager
    def __call__(self, name):
        key = "/".join([*self._stack, name])
        self._stack.append(name)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._stack.pop()
            self.t[key] = self.t.get(key, 0.0) + time.perf_counter() - t0
            self.n[key] = self.n.get(key, 0) + 1

    def add(self, key, seconds, n=1):
        self.t[key] = self.t.get(key, 0.0) + seconds
        self.n[key] = self.n.get(key, 0) + n

    def here(self, name):
        return "/".join([*self._stack, name])

    def snapshot(self):
        return dict(self.t), dict(self.n)

    def since(self, snap):
        t0, n0 = snap
        return {k: dict(s=v - t0.get(k, 0.0), n=self.n[k] - n0.get(k, 0)) for k, v in self.t.items()
                if self.n[k] - n0.get(k, 0) > 0}

    def table(self):
        return {k: dict(s=v, n=self.n[k]) for k, v in sorted(self.t.items())}


def instrument_linsolver(ls, tm: Timer):
    """Time every factorisation and linear solve of a sparse direct backend with methods factor(A) and solve(b,
    trans). A backend that factorises lazily inside its first solve books the factorisation under the solve stage."""
    if getattr(ls, "_timed", False):
        return
    f0, s0 = ls.factor, ls.solve

    def factor(A):
        t0 = time.perf_counter()
        r = f0(A)
        tm.add(tm.here("factorise"), time.perf_counter() - t0)
        return r

    def solve(b, trans="N"):
        t0 = time.perf_counter()
        r = s0(b, trans=trans)
        tm.add(tm.here("linear solve" + (" (transposed)" if trans == "T" else "")), time.perf_counter() - t0)
        return r
    ls.factor, ls.solve, ls._timed = factor, solve, True


def git_version(root):
    """Short commit and whether src/ has uncommitted changes (recorded with every run)."""
    import subprocess
    c = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    d = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "src"], capture_output=True, text=True)
    return c.stdout.strip() + (" + uncommitted src changes" if d.stdout.strip() else "")
