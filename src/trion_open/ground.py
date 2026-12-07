"""Ground classification written from scratch: iterative surface refinement.

Idea (a simplified progressive TIN densification):
  1. Seed with the lowest point in each coarse cell.
  2. Rasterise the seeds into a surface (gaps filled by inverse-distance weighting).
  3. Accept every point within `dz` above (and `dz_below` below) that surface.
  4. Re-seed from the accepted points on a finer cell and repeat.

Known limits, to be stated in the video: dense low vegetation, steep breaks in slope and
scan noise below the surface can be misclassified. PDAL's SMRF is the cross-check.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def _lowest_per_cell(xyz: np.ndarray, idx: np.ndarray, cell: float) -> np.ndarray:
    """Indices (into xyz) of the lowest point in each `cell`-sized square, among idx."""
    sub = xyz[idx]
    ij = np.floor((sub[:, :2] - sub[:, :2].min(0)) / cell).astype(np.int64)
    key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
    order = np.lexsort((sub[:, 2], key))          # by cell, then by height
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    return idx[order[first]]


def surface_from(xyz: np.ndarray, seeds: np.ndarray, res: float = 0.5):
    """Callable (xy) -> z. Seeds are rasterised (lowest z per cell), gaps are filled by
    inverse-distance weighting, and points sample the raster bilinearly. Cost grows linearly
    with the number of points.
    """
    from .rasters import Grid, fill_gaps, grid_stat

    grid = Grid.covering(xyz, res)
    surf = fill_gaps(grid_stat(xyz[seeds], grid, "min"))
    xs = grid.x0 + (np.arange(grid.nx) + 0.5) * res
    ys = grid.y0 - (np.arange(grid.ny) + 0.5) * res
    # RegularGridInterpolator wants ascending axes: flip rows so y increases.
    interp = RegularGridInterpolator((ys[::-1], xs), surf[::-1], method="linear",
                                     bounds_error=False, fill_value=None)
    return lambda xy: interp(np.column_stack([xy[:, 1], xy[:, 0]]))


def classify_ground(xyz: np.ndarray, coarse_cell: float = 2.0, fine_cell: float = 0.5,
                    dz: float = 0.15, dz_below: float = 0.5, iterations: int = 4) -> np.ndarray:
    """Return a boolean mask of ground points (ASPRS class 2)."""
    everything = np.arange(len(xyz))
    seeds = _lowest_per_cell(xyz, everything, coarse_cell)
    if len(seeds) < 4:
        raise ValueError("Too few points to build a ground surface.")
    mask = np.zeros(len(xyz), dtype=bool)
    for it in range(iterations):
        surf = surface_from(xyz, seeds)
        resid = xyz[:, 2] - surf(xyz[:, :2])
        mask = (resid <= dz) & (resid >= -dz_below)
        idx = np.flatnonzero(mask)
        if len(idx) < 4:
            break
        seeds = _lowest_per_cell(xyz, idx, fine_cell)
    return mask
