"""COBYLA (NLopt LN_COBYLA): derivative-free on a continuous space, for metrics without an exact gradient."""
from __future__ import annotations

import numpy as np

from .mma import _finish

STEP = 0.05      # [F] initial step on the [0, 1] scale
FAILED = 1e3     # a failed evaluation reads as far infeasible / bad


def run(study, iters=40, step=STEP):
    import nlopt
    sp = study.space
    x0 = np.asarray(sp.x0, float)
    f0 = max(abs(study.ref_value(study.objective)), 1e-12)

    def f(x, grad):
        rec, _ = study.evaluate(x)
        return float(rec["values"][study.objective] / f0) if rec["ok"] else FAILED

    def cap(c):
        den = max(abs(c.value), 1e-12)

        def h(x, grad):
            rec, _ = study.evaluate(x)
            return float((rec["values"][c.metric] - c.value) / den) if rec["ok"] else FAILED
        return h

    opt = nlopt.opt(nlopt.LN_COBYLA, sp.n)
    opt.set_lower_bounds(np.zeros(sp.n))
    opt.set_upper_bounds(np.ones(sp.n))
    opt.set_min_objective(f)
    for c in study.caps:
        opt.add_inequality_constraint(cap(c), 1e-6)
    for gr in study.guardrails:
        def m(result, x, grad, gr=gr):
            result[:] = gr.values(x)
        opt.add_inequality_mconstraint(m, np.full(len(gr.names), 1e-6))
    opt.set_maxeval(iters)
    opt.set_initial_step(step)
    return _finish(study, opt, x0)
