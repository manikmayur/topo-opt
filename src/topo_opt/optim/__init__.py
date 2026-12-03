"""Search methods over a Study: gradient (mma: MMA / CCSAQ / SLSQP), derivative-free (cobyla), discrete
(coordinate), finite (enumerate)."""
from . import cobyla, coordinate, enumerate, mma
from .study import FEAS_TOL, Study

__all__ = ["FEAS_TOL", "Study", "cobyla", "coordinate", "enumerate", "mma"]
