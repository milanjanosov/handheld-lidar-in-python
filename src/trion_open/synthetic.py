"""A synthetic leaf-off scene with known truth, used to test the pipeline before real data exists."""
from __future__ import annotations

import numpy as np


def terrain(x, y):
    return 0.03 * x + 0.02 * y + 0.15 * np.sin(x / 6.0)


def make_scene(seed: int = 0, size: float = 40.0, ground_density: float = 60.0, noise: float = 0.02):
    """Gently sloping meadow with one large tree (height 12 m) and one small tree (5 m).

    Returns (xyz, truth) where truth lists the trees' base x, y, height. Branch points are
    sparse shells (leaf-off), trunks are cylinders.
    """
    rng = np.random.default_rng(seed)
    n = int(size * size * ground_density)
    gx, gy = rng.uniform(0, size, n), rng.uniform(0, size, n)
    pts = [np.column_stack([gx, gy, terrain(gx, gy)])]
    trees = [(15.0, 20.0, 12.0, 4.5), (30.0, 10.0, 5.0, 2.0)]   # x, y, height, crown radius
    for tx, ty, h, r in trees:
        base = terrain(tx, ty)
        m = 4000
        tz = rng.uniform(0, 0.4 * h, m)
        ang = rng.uniform(0, 2 * np.pi, m)
        pts.append(np.column_stack([tx + 0.15 * np.cos(ang), ty + 0.15 * np.sin(ang), base + tz]))
        k = 12000
        u = rng.normal(size=(k, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        shell = np.abs(rng.normal(1.0, 0.05, k))[:, None] * u
        crown_c = base + 0.65 * h
        zc = crown_c + shell[:, 2] * 0.35 * h
        pts.append(np.column_stack([tx + shell[:, 0] * r, ty + shell[:, 1] * r, zc]))
    xyz = np.vstack(pts)
    xyz[:, 2] += rng.normal(0, noise, len(xyz))
    truth = [{"x": tx, "y": ty, "height_m": h} for tx, ty, h, _ in trees]
    return xyz, truth
