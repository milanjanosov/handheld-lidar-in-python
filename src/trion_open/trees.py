"""Simple tree detection on a canopy height model: local maxima plus watershed crowns."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from .rasters import Grid


def detect_trees(chm: np.ndarray, grid: Grid, min_height: float = 2.0, smooth_sigma_m: float = 0.5,
                 min_separation_m: float = 3.0):
    """Return (treetop table as list of dicts, crown label raster).

    Treetops are local maxima of the lightly smoothed CHM that are at least `min_height`
    tall and the highest cell within `min_separation_m`. Crowns are watershed basins of
    the inverted CHM, restricted to cells above 0.5 * min_height.
    Leaf-off caveat: branch tips are thin, so crown extent is a lower bound on leaf-on crown.
    """
    smooth = ndi.gaussian_filter(chm, sigma=smooth_sigma_m / grid.res)
    size = max(3, int(round(2 * min_separation_m / grid.res)) | 1)
    is_max = (smooth == ndi.maximum_filter(smooth, size=size)) & (smooth >= min_height)
    markers, n = ndi.label(is_max)
    mask = smooth >= 0.5 * min_height
    crowns = watershed(-smooth, markers, mask=mask)
    xx, yy = grid.centers()
    trees = []
    for lab in range(1, n + 1):
        m = crowns == lab
        if not m.any():
            continue
        r, c = np.unravel_index(np.argmax(np.where(m, chm, -np.inf)), chm.shape)
        area = m.sum() * grid.res**2
        trees.append({
            "tree_id": lab,
            "x": float(xx[r, c]), "y": float(yy[r, c]),
            "height_m": float(chm[r, c]),
            "crown_area_m2": float(area),
            "crown_diameter_m": float(2 * np.sqrt(area / np.pi)),
        })
    return trees, crowns


def isolate_tree(xyz, hag, centre_xy, radius, min_hag=0.3, vox=0.4):
    """Indices of one tree: the largest connected blob inside a cylinder.

    Crop a cylinder around the treetop, drop near-ground points, then run
    connected components on a coarse occupancy grid and keep the largest
    component. That sheds neighbouring crowns, stray returns and birds.
    Returns (point indices into xyz, number of components found).
    """
    xyz = np.asarray(xyz)
    near = (np.hypot(xyz[:, 0] - centre_xy[0], xyz[:, 1] - centre_xy[1]) < radius) & (hag > min_hag)
    crop = xyz[near]
    k = np.floor((crop - crop.min(0)) / vox).astype(int)
    occ = np.zeros(k.max(0) + 1, dtype=bool)
    occ[tuple(k.T)] = True
    labels, n_comp = ndi.label(occ, structure=np.ones((3, 3, 3)))
    point_lab = labels[tuple(k.T)]
    keep = point_lab == np.bincount(point_lab[point_lab > 0]).argmax()
    return np.flatnonzero(near)[keep], n_comp
