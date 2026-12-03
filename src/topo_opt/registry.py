"""The levels a study can use: one registry per application, filled with Level objects in order of fidelity.

    reg = Registry([Geometry(), Rules(), SteadyFlow(), ...])
    reg.select(["L0", "L2"])         # the scorable ones; catalogue entries and (unless allowed) experimental refused
    reg.level_of("pressure_bar")     # which level computes a metric
"""
from __future__ import annotations


class Registry(dict):
    """{key: Level} in the order given, with the metric -> level map. A dict, so dict.get keeps its meaning; select()
    is the checked lookup."""

    def __init__(self, levels=(), order=None):
        lv = {x.key: x for x in levels}
        keys = order if order is not None else list(lv)
        super().__init__((k, lv[k]) for k in keys)

    @property
    def metric_level(self):
        return {m: k for k, lv in self.items() for m in lv.metrics}

    def select(self, keys, allow_experimental=False):
        """The levels named, refusing catalogue entries and (unless allowed) experimental ones, with the reason."""
        out = []
        for k in keys:
            if k not in self:
                raise ValueError(f"unknown level {k!r}; levels: {list(self)}")
            lv = self[k]
            if lv.status == "catalogue":
                raise ValueError(f"{k} ({lv.model}) cannot score a design: {lv.why_not}")
            if lv.status == "experimental" and not allow_experimental:
                raise ValueError(f"{k} ({lv.model}) is experimental ({lv.why_not}); pass allow_experimental to use it")
            out.append(lv)
        return out

    def level_of(self, metric):
        ml = self.metric_level
        if metric not in ml:
            raise ValueError(f"unknown metric {metric!r}; known: {sorted(ml)}")
        return ml[metric]
