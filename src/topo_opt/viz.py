"""Figures of a study on a plan grid: the design (density and depth), a plan velocity field (speed and streamlines),
any per-cell field, and per-element values mapped back to the grid.

Plain functions; matplotlib only. `pr` is any object with x0, y0, h, nx, ny (the grid origin, cell size, cell counts).
"""
from __future__ import annotations

import numpy as np


def extent(pr):
    return (pr.x0, pr.x0 + pr.nx * pr.h, pr.y0, pr.y0 + pr.ny * pr.h)


def plan(ax, pr, rho, depth, vmax=None, cmap="Blues", title=None):
    """Runner depth over the plan (steel blank)."""
    m = np.asarray(rho).reshape(pr.ny, pr.nx) > 0.5
    d = np.where(m, np.asarray(depth).reshape(pr.ny, pr.nx), np.nan)
    im = ax.imshow(d, origin="lower", extent=extent(pr), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_facecolor("#f2f2f2")
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, loc="left", fontsize=9)
    return im


def flow(ax, pr, rho, ux, uy, vmax=None, title=None, density=1.4):
    """Speed and streamlines of the plan flow inside the runner."""
    m = np.asarray(rho).reshape(pr.ny, pr.nx) > 0.5
    sp = np.where(m, np.hypot(ux, uy), np.nan)
    im = ax.imshow(sp, origin="lower", extent=extent(pr), cmap="magma", vmin=0, vmax=vmax, interpolation="bilinear")
    x = pr.x0 + (np.arange(pr.nx) + 0.5) * pr.h
    y = pr.y0 + (np.arange(pr.ny) + 0.5) * pr.h
    ax.streamplot(x, y, np.where(m, ux, 0.0), np.where(m, uy, 0.0), color="#e6f0ff", linewidth=0.5,
                  density=density, arrowsize=0.5)
    ax.set_facecolor("#2b2b2b")
    ax.set_xlim(extent(pr)[:2]), ax.set_ylim(extent(pr)[2:])
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, loc="left", fontsize=9)
    return im


def to_grid(pr, cell_ij, v):
    """Per-triangle values -> (ny, nx) plan grid (mean of a cell's two triangles; NaN outside the runner)."""
    v = np.asarray(v, float)
    if v.ndim > 1:
        v = np.nanmean(v, axis=tuple(range(1, v.ndim)))
    s, n = np.zeros((pr.ny, pr.nx)), np.zeros((pr.ny, pr.nx))
    ok = np.isfinite(v)
    np.add.at(s, (cell_ij[ok, 0], cell_ij[ok, 1]), v[ok])
    np.add.at(n, (cell_ij[ok, 0], cell_ij[ok, 1]), 1)
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def field(ax, pr, g, cmap, vmin=None, vmax=None, title=None):
    im = ax.imshow(g, origin="lower", extent=extent(pr), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_facecolor("#f2f2f2")
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, loc="left", fontsize=9)
    return im
