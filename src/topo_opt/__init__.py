"""topo_opt: design optimisation assembled from interchangeable parts.

  core         Design, Level (a model that scores a design), Timer, linear-solver profiling
  registry     Registry: an application's levels in order of fidelity (validated / experimental / catalogue)
  constraints  Cap ("metric<=factor*baseline|start|value"), Guardrail (g(x) <= 0 on the parameters)
  optim        Study (evaluate, cache, history, profile, feasibility) + mma / cobyla / coordinate / enumerate
  viz          plan-grid figures (design, velocity field, per-cell fields)

An application supplies a case (its geometry and baseline design), levels (models that score designs) and spaces
(parameterisations: to_design(x), x0, start(), and jacobian(x) for gradient methods, neighbours(x) for discrete ones,
candidates() for finite ones). See tests/test_topo_opt.py for a complete toy application.
"""
from .constraints import Cap, Guardrail, parse_cap
from .core import Design, Level, Timer
from .registry import Registry

__all__ = ["Cap", "Design", "Guardrail", "Level", "Registry", "Timer", "parse_cap"]
__version__ = "0.1.0"
