"""Enumerate a finite space (space.candidates): score every candidate at the given levels, the case's baseline first
as the like-for-like reference, and rank the scored ones by a metric. A case may describe itself per candidate with
summary() (recorded with the scores)."""
from __future__ import annotations

import math


def run(study, levels, rank_by=None):
    out = {}
    base = getattr(study.space, "reference", study.case.baseline)()     # a space may bring its own like-for-like one
    for nm, d in [("reference: " + base.name, base)] + [(n, d) for n, d, _ in study.space.candidates()]:
        if d is None:
            out[nm] = dict(status="rejected", why=study.space.items[nm][1])
            continue
        try:
            res, c, _ = study.score(d, levels)
        except (ValueError, RuntimeError) as e:
            study.log(f"[enumerate] {nm}: rejected ({e})")
            out[nm] = dict(status="rejected", why=str(e))
            continue
        out[nm] = dict(status="scored", case=(c.summary() if hasattr(c, "summary") else {}),
                       scores={k: {m: v for m, v in r.items() if not m.startswith("_") or m == "_s"}
                               for k, r in res.items()})
        study.log(f"[enumerate] {nm}: " + "  ".join(f"{m} {v:.4g}" for k, r in res.items() for m, v in r.items()
                                                    if not m.startswith("_")))
    if rank_by:
        lv = study.registry.level_of(rank_by)
        ranked = sorted((v["scores"][lv][rank_by], k) for k, v in out.items()
                        if v["status"] == "scored" and math.isfinite(v["scores"][lv][rank_by]))   # NaN has no rank
        return out, [k for _, k in ranked]
    return out, None
