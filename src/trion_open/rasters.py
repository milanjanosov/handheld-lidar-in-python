"""Gridding: DTM, DSM, CHM from points, with explicit grid definition and GeoTIFF output."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Grid:
    """North-up grid. (x0, y0) is the top-left corner; rows run downward in y."""
    x0: float
    y0: float
    res: float
    nx: int
    ny: int

    @classmethod
    def covering(cls, xyz: np.ndarray, res: float) -> "Grid":
        x_min, y_min = xyz[:, :2].min(0)
        x_max, y_max = xyz[:, :2].max(0)
        nx = int(np.ceil((x_max - x_min) / res)) + 1
        ny = int(np.ceil((y_max - y_min) / res)) + 1
        return cls(x_min, y_min + ny * res, res, nx, ny)

    def cell_index(self, xy: np.ndarray):
        col = np.floor((xy[:, 0] - self.x0) / self.res).astype(np.int64)
        row = np.floor((self.y0 - xy[:, 1]) / self.res).astype(np.int64)
        ok = (col >= 0) & (col < self.nx) & (row >= 0) & (row < self.ny)
        return row, col, ok

    def centers(self):
        xs = self.x0 + (np.arange(self.nx) + 0.5) * self.res
        ys = self.y0 - (np.arange(self.ny) + 0.5) * self.res
        return np.meshgrid(xs, ys)


def grid_stat(xyz: np.ndarray, grid: Grid, stat: str = "max") -> np.ndarray:
    """Per-cell max, min or mean of z. Empty cells are NaN."""
    row, col, ok = grid.cell_index(xyz[:, :2])
    z = xyz[ok, 2]
    r, c = row[ok], col[ok]
    out = np.full((grid.ny, grid.nx), np.nan)
    if stat == "max":
        out_f = np.full(out.shape, -np.inf)
        np.maximum.at(out_f, (r, c), z)
        out = np.where(np.isinf(out_f), np.nan, out_f)
    elif stat == "min":
        out_f = np.full(out.shape, np.inf)
        np.minimum.at(out_f, (r, c), z)
        out = np.where(np.isinf(out_f), np.nan, out_f)
    elif stat == "mean":
        s = np.zeros(out.shape)
        n = np.zeros(out.shape)
        np.add.at(s, (r, c), z)
        np.add.at(n, (r, c), 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(n > 0, s / n, np.nan)
    else:
        raise ValueError(stat)
    return out


def fill_gaps(raster: np.ndarray, grid: Grid | None = None) -> np.ndarray:
    """Fill NaN cells by inverse-distance weighting (GDAL fillnodata), searching the whole raster.

    Used instead of a Delaunay interpolation because that is slow and fragile on large rasters.
    `grid` is accepted for call-site symmetry and not needed.
    """
    from rasterio.fill import fillnodata

    valid = ~np.isnan(raster)
    if valid.all():
        return raster
    if not valid.any():
        raise ValueError("Raster has no valid cells to fill from.")
    filled = fillnodata(np.where(valid, raster, 0.0).astype("float32"), mask=valid.astype("uint8"),
                        max_search_distance=max(raster.shape), smoothing_iterations=0)
    return filled.astype(raster.dtype)


def make_dtm(ground_xyz: np.ndarray, grid: Grid) -> np.ndarray:
    return fill_gaps(grid_stat(ground_xyz, grid, "mean"), grid)


def make_dsm(xyz: np.ndarray, grid: Grid) -> np.ndarray:
    return fill_gaps(grid_stat(xyz, grid, "max"), grid)


def make_chm(dsm: np.ndarray, dtm: np.ndarray) -> np.ndarray:
    """Canopy height model. Negative values (noise, interpolation) are clipped to 0."""
    return np.clip(dsm - dtm, 0, None)


def write_geotiff(path: str | Path, arr: np.ndarray, grid: Grid, crs: str | None) -> None:
    import rasterio
    from rasterio.transform import from_origin

    with rasterio.open(
        str(path), "w", driver="GTiff", height=grid.ny, width=grid.nx, count=1,
        dtype="float32", crs=crs, transform=from_origin(grid.x0, grid.y0, grid.res, grid.res),
        nodata=np.nan, compress="deflate",
    ) as dst:
        dst.write(arr.astype("float32"), 1)
