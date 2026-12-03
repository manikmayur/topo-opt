"""Coordinate search over a discrete space (space.neighbours): each sweep tries every one-step move; a move is kept when
the result is feasible and lowers the objective, or, while infeasible, lowers the largest cap excess. Stops when a
sweep keeps nothing or after `iters` evaluations."""
from __future__ import annotations


def run(study, iters=40):
    sp = study.space
    x = sp.x0
    rec, _ = study.evaluate(x, "start")
    if not rec["ok"]:
        raise RuntimeError(f"the starting design does not score: {rec['error']}")
    cur = rec
    stop, sweep = "a sweep kept no move", 0
    with study.case.tm("optimizer"):
        while len(study.hist) < iters:
            sweep += 1
            kept = 0
            for label, y in sp.neighbours(x):
                if len(study.hist) >= iters:
                    break
                r, _ = study.evaluate(y, f"sweep {sweep}: {label}")
                if r["ok"] and _better(study, r, cur):
                    x, cur, kept = y, r, kept + 1
            if len(study.hist) >= iters:
                stop = "evaluation limit"
            if not kept:
                break
    return x, stop


def _better(study, r, cur):
    from .study import FEAS_TOL
    if cur["excess"] > FEAS_TOL:
        return r["excess"] < cur["excess"] - 1e-9
    return r["feasible"] and r["values"][study.objective] < cur["values"][study.objective] - 1e-9
