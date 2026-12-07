"""Local neighbourhood shape features: the classic eigenvalue trio.

For each point, look at its k nearest neighbours and fit a tiny PCA. The
eigenvalues say what shape the neighbourhood is: one dominant eigenvalue means
a line (a branch), two mean a surface, three similar ones mean a scatter
(twigs, leaves). These are the same features most published tree-segmentation
methods start from.
"""
import numpy as np
from scipy.spatial import cKDTree


def local_shape(P, k=20):
    """Per-point (linearity, verticality) from the k-neighbour PCA.

    linearity   in [0, 1]: 1 = perfect line, 0 = no dominant direction.
    verticality in [0, 1]: |z| of the principal direction (1 = vertical).
    """
    P = np.asarray(P)
    _, nn = cKDTree(P).query(P, k=k)
    d = P[nn] - P[nn].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", d, d) / k
    w, v = np.linalg.eigh(cov)                 # eigenvalues ascending
    linearity = (w[:, 2] - w[:, 1]) / np.maximum(w[:, 2], 1e-12)
    verticality = np.abs(v[:, 2, 2])
    return linearity, verticality
