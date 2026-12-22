"""A Study is one optimization problem assembled from parts: a case, a parameterisation (space), the metric to
minimize, caps on other metrics and the space's guardrails. It scores designs at the levels the metrics need, chains
exact field gradients through the space's Jacobian when every metric has one, caches the last point, keeps the
history with a per-evaluation profile, and tracks the best feasible design. The search methods (mma, cobyla,
coordinate, enumerate) only decide where to evaluate."""
from __future__ import annotations

import copy
import time

import numpy as np

from ..core import Design

FEAS_TOL = 0.01          # [F] relative slack on a cap / guardrail when a design is called feasible


class Study:
    def __init__(self, case, space, objective, caps=(), guardrails=None, allow_experimental=False, log=print, *,
                 registry):
        """registry: the application's topo_opt.Registry of levels."""
        self.case, self.space, self.objective, self.caps, self.log = case, space, objective, list(caps), log
        self.registry = registry
        level_of = registry.level_of
        self.metrics = [objective] + [c.metric for c in self.caps]
        keys = sorted({level_of(m) for m in self.metrics})
        self.levels = {lv.key: lv for lv in registry.select(keys, allow_experimental)}
        self.guardrails = space.guardrails() if guardrails is None else guardrails
        self.grad = bool(getattr(space, "gradient", False)) and all(m in registry[level_of(m)].gradient
                                                                    for m in self.metrics)
        self.hist, self.best, self.refs, self._cache = [], {}, {}, (None, None)

    # -- scoring a design at levels (the design's own solid -> the case derived for it)
    def score(self, design: Design, levels, grad=False, context="check"):
        c = self.case.for_design(design)
        if design.solid is not None and not design.fields:
            design = Design(design.name, c.baseline().fields, solid=design.solid, meta=design.meta)
        res = {}
        for k in levels:
            with self.case.tm(f"score {k}"):
                t0 = time.perf_counter()
                res[k] = self.registry[k].score(c, design, grad=grad and k in self.levels, context=context)
                res[k]["_s"] = time.perf_counter() - t0
        return res, c, design

    def resolve_caps(self):
        """Score the references the caps name (baseline, start) and fix each cap's value."""
        need = {c.ref for c in self.caps if c.ref != "abs"} | {"start"}
        for ref in sorted(need):
            d = self.case.baseline() if ref == "baseline" else self.space.start()
            with self.case.tm("references"):
                self.refs[ref] = self.score(d, list(self.levels), context="loop")[0]
            if ref == "baseline" and hasattr(self.case, "reset_anchor"):
                self.case.reset_anchor()
        for c in self.caps:
            if c.ref != "abs":
                c.value = c.factor * self.refs[c.ref][self.registry.level_of(c.metric)][c.metric]
            if not np.isfinite(c.value):
                raise ValueError(f"cap on {c.metric}: its limit is {c.value} ({c.factor:g} x {c.ref}); give a finite "
                                 "value, or a reference design this metric can score")
        for c in self.caps:
            self.log(f"[cap] {c.label()}")
        return self.refs

    def ref_value(self, metric, ref="start"):
        return self.refs[ref][self.registry.level_of(metric)][metric]

    # -- one evaluation
    def evaluate(self, x, label=None):
        key = repr(x) if isinstance(x, dict) else tuple(np.round(np.asarray(x, float), 12))
        if self._cache[0] == key:
            return self._cache[1]
        tm = self.case.tm
        snap = tm.snapshot()
        t0 = time.perf_counter()
        ok, err = True, None
        with tm("evaluation"):
            try:
                d = self.space.to_design(x, label or f"eval {len(self.hist) + 1}")
                res, c, d = self.score(d, list(self.levels), grad=self.grad, context="loop")
                vals = {m: res[self.registry.level_of(m)][m] for m in self.metrics}
                grads = None
                if self.grad:
                    with tm("parameter Jacobian"):
                        J = self.space.jacobian(x)
                    grads = {m: sum(J[f].T @ g for f, g in res[self.registry.level_of(m)]["_grad"][m].items())
                             for m in self.metrics}
                gv = (np.concatenate([np.atleast_1d(g.values(x)) for g in self.guardrails]) if self.guardrails
                      else np.zeros(0))
                self._require_finite(vals, grads, gv)
            except (ValueError, RuntimeError) as e:
                ok, err, vals, grads, res = False, str(e), {m: np.nan for m in self.metrics}, None, {}
                gv = np.zeros(0)
        excess = max([(vals[c.metric] - c.value) / max(abs(c.value), 1e-12) for c in self.caps]
                     + [float(gv.max(initial=-1.0))] + [0.0]) if ok else np.inf
        feas = ok and excess <= FEAS_TOL
        rec = dict(eval=len(self.hist) + 1, label=label, values=vals, ok=ok, error=err, feasible=feas,
                   excess=float(excess), guardrail_max=float(gv.max(initial=-1.0)), wall_s=time.perf_counter() - t0,
                   profile=tm.since(snap), x=(copy.deepcopy(x) if isinstance(x, dict) else list(map(float, x))),
                   extra={k: {m: v for m, v in r.items() if m.startswith("_") and m not in ("_grad",)}
                          for k, r in res.items()})
        self.hist.append(rec)
        if feas and ("f" not in self.best or vals[self.objective] < self.best["f"]):
            # a copy: NLopt hands the same array back and overwrites it with the next point
            self.best = dict(f=vals[self.objective], eval=rec["eval"],
                             x=(copy.deepcopy(x) if isinstance(x, dict) else np.array(x, float)))
        self.log(f"  eval {rec['eval']:3d}{' ' + label if label else ''}: "
                 + ("  ".join(f"{m} {v:.4g}" for m, v in vals.items()) if ok else f"FAILED ({err})")
                 + (f"  guardrail max {rec['guardrail_max']:+.3f}" if self.guardrails else "")
                 + f"  {'feasible' if feas else 'infeasible'}  {rec['wall_s']:.0f} s")
        out = (rec, grads)
        self._cache = (key, out)
        return out

    @staticmethod
    def _require_finite(vals, grads, gv):
        """A NaN or infinite metric, gradient or guardrail fails the evaluation: every comparison with NaN is false, so
        it would otherwise pass as feasible and, once the best, never be replaced."""
        bad = [f"{m} = {v}" for m, v in vals.items() if not np.isfinite(v)]
        bad += [f"gradient of {m}" for m, g in (grads or {}).items() if not np.all(np.isfinite(g))]
        bad += ["a guardrail"] if not np.all(np.isfinite(gv)) else []
        if bad:
            raise ValueError("not finite: " + ", ".join(bad))

    def record(self):
        return dict(objective=self.objective, metrics=self.metrics, levels=list(self.levels), gradient=self.grad,
                    caps=[dict(metric=c.metric, factor=c.factor, ref=c.ref, value=c.value) for c in self.caps],
                    guardrails=[n for g in self.guardrails for n in g.names],
                    references={r: {k: {m: v for m, v in d.items() if not m.startswith("_")} for k, d in res.items()}
                                for r, res in self.refs.items()},
                    evals=len(self.hist), best_eval=self.best.get("eval"), hist=self.hist)
