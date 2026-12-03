# topo-opt

Design and topology optimisation assembled from interchangeable parts. The physics lives in the application; this
package holds what every study shares.

| part | module | what it is |
|---|---|---|
| design | `topo_opt.core.Design` | named fields on a grid and/or a closed solid |
| level | `topo_opt.core.Level` | a model that scores a design into named metrics (optionally with field gradients); status validated / experimental / catalogue |
| registry | `topo_opt.registry.Registry` | an application's levels in order of fidelity; refuses catalogue entries and unvalidated models |
| caps, guardrails | `topo_opt.constraints` | `"metric<=factor*baseline|start|value"`; `g(x) <= 0` on the parameters |
| study | `topo_opt.optim.Study` | evaluate, cache, history, per-evaluation profile, feasibility, best design |
| searches | `topo_opt.optim` | `mma` (NLopt MMA / CCSAQ / SLSQP, exact gradients), `cobyla`, `coordinate` (discrete moves), `enumerate` (finite sets) |
| figures | `topo_opt.viz` | plan-grid design, velocity field with streamlines, per-cell fields |

An application supplies a **case** (`baseline()`, `for_design(d)`, `tm`, `log`), **levels** and **spaces**
(`x0`, `start()`, `to_design(x)`, `guardrails()`, plus `jacobian(x)` for gradient searches, `neighbours(x)` for
discrete ones, `candidates()` for finite ones). `tests/test_topo_opt.py` is a complete toy application.

Lesson recorded in `optim/mma.py`: NLopt's MMA stalls from an infeasible start; SLSQP does not.

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

First application: HPDC runner and gate design (`hpdc_shotcurve.designopt`: plan steady flow, priming, lamina
transient fill, 3-D fill and solidification as levels; runner stations, gate moves and gate count as spaces).
