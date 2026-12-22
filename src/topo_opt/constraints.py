"""Constraints a study is assembled with: caps on metrics and guardrails on the parameters.

Cap        "metric<=factor*ref": ref "baseline" (the case's own design, alias asbuilt), "start" (the
           parameterisation's starting design, alias fit) or a value in the metric's unit ("metric<=0.05").
Guardrail  a constraint on the parameters themselves, g(x) <= 0 with its Jacobian when it has one (a manufacturing
           rule a parameterisation brings).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REF_ALIASES = {"asbuilt": "baseline", "baseline": "baseline", "fit": "start", "start": "start"}


@dataclass
class Cap:
    metric: str
    factor: float
    ref: str            # "baseline", "start" or "abs"
    value: float = np.nan   # resolved limit in the metric's unit

    def label(self):
        return f"{self.metric} <= {self.value:.4g}" + ("" if self.ref == "abs" else f" ({self.factor:g} x {self.ref})")


def parse_cap(s):
    """"metric<=factor*ref" | "metric<=ref" | "metric<=value" -> Cap."""
    m, rhs = s.replace(" ", "").split("<=")
    if "*" in rhs:
        f, ref = rhs.split("*")
        return Cap(m, float(f), REF_ALIASES[ref])
    if rhs in REF_ALIASES:
        return Cap(m, 1.0, REF_ALIASES[rhs])
    if not np.isfinite(float(rhs)):
        raise ValueError(f"cap {s!r}: the limit must be a finite number")
    return Cap(m, float(rhs), "abs", float(rhs))


class Guardrail:
    """g(x) <= 0 on the unit-scaled parameters x; jac(x) or None (derivative-free optimizers only)."""
    names: list = []

    def values(self, x):
        raise NotImplementedError

    def jac(self, x):
        return None
