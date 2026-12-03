"""Gradient methods (NLopt) on a continuous space with exact gradients of every metric and guardrail.

algorithm "mma" (LD_MMA, Svanberg), "ccsaq" (LD_CCSAQ) or "slsqp" (LD_SLSQP). On a 2-parameter toy with one linear
cap (tests/test_topo_opt.py, 3 Dec 2026), started from an INFEASIBLE point: MMA stalls short of the optimum at every
initial step tried (0.36-0.39 each vs 0.2, 0.6), CCSAQ reaches it at steps none / 0.03 but not 0.1, SLSQP reaches it
at all three. From a feasible start all three reach it. A recipe should use slsqp when the start breaks a cap."""
from __future__ import annotations

import numpy as np

MOVE = 0.03      # [F] initial step on the [0, 1] scale


def run(study, iters=60, move=MOVE, algorithm="mma"):
    import nlopt
    if not study.grad:
        raise ValueError("MMA needs an exact gradient of every metric on a space with a Jacobian; use cobyla")
    sp = study.space
    x0 = np.asarray(sp.x0, float)
    f0 = max(abs(study.ref_value(study.objective)), 1e-12)

    def f(x, grad):
        rec, g = study.evaluate(x)
        if not rec["ok"]:
            raise RuntimeError(rec["error"])
        if grad.size:
            grad[:] = g[study.objective] / f0
        return float(rec["values"][study.objective] / f0)

    def cap(c):
        den = max(abs(c.value), 1e-12)

        def h(x, grad):
            rec, g = study.evaluate(x)
            if grad.size:
                grad[:] = g[c.metric] / den
            return float((rec["values"][c.metric] - c.value) / den)
        return h

    opt = nlopt.opt({"mma": nlopt.LD_MMA, "ccsaq": nlopt.LD_CCSAQ, "slsqp": nlopt.LD_SLSQP}[algorithm], sp.n)
    opt.set_lower_bounds(np.zeros(sp.n))
    opt.set_upper_bounds(np.ones(sp.n))
    opt.set_min_objective(f)
    for c in study.caps:
        opt.add_inequality_constraint(cap(c), 1e-6)
    for gr in study.guardrails:
        def m(result, x, grad, gr=gr):
            result[:] = gr.values(x)
            if grad.size:
                grad[:] = gr.jac(x)
        opt.add_inequality_mconstraint(m, np.full(len(gr.names), 1e-6))
    opt.set_maxeval(iters)
    opt.set_initial_step(move)
    return _finish(study, opt, x0)


def _finish(study, opt, x0):
    import nlopt
    stop = "evaluation limit"
    with study.case.tm("optimizer"):
        try:
            x = opt.optimize(x0)
        except (nlopt.RoundoffLimited, RuntimeError) as e:
            stop, x = repr(e), study.best.get("x", x0)
    if "x" in study.best and not np.array_equal(np.asarray(study.best["x"]), np.asarray(x)):
        stop += f"; returned the best feasible evaluation ({study.best['eval']})"
        x = study.best["x"]
    return np.asarray(x, float), stop
