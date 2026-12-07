"""One consistent 3D plotting style for the notebook.

Every interactive cloud in the notebook goes through these three helpers, so a
viewer learns the pattern once: thin to a budget, make point traces, show.
"""
import numpy as np
import plotly.graph_objects as go


def thin(xyz, budget=150_000, sizes=(0.03, 0.05, 0.10, 0.25, 0.5), seed=0):
    """Indices of a display subset: the finest voxel size that fits the budget.

    Plotly keeps every point in the page, so big clouds need thinning for
    display (the analysis always runs on the full data).
    """
    xyz = np.asarray(xyz)
    if len(xyz) <= budget:
        return np.arange(len(xyz))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(xyz))
    idx = order
    for s in sizes:
        key = np.floor((xyz[order] - xyz.min(0)) / s).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        idx = order[first]
        if len(idx) <= budget:
            return idx
    return rng.choice(idx, budget, replace=False)


def points(xyz, color=None, name=None, size=1.4, colorscale="Viridis", colorbar=None,
           opacity=None):
    """A Scatter3d trace with coordinates rounded to centimetres (smaller files).

    A small opacity (0.05-0.1) with a light colour on a dark figure gives the
    "x-ray" look of point-cloud viewers: density builds up brightness.
    """
    p = np.round(np.asarray(xyz), 2)
    marker = dict(size=size)
    if opacity is not None:
        marker["opacity"] = opacity
    if color is not None:
        if isinstance(color, (list, np.ndarray)) and not isinstance(color[0], str):
            marker.update(color=np.round(np.asarray(color, float), 3), colorscale=colorscale)
            if colorbar:
                marker["colorbar"] = dict(title=colorbar)
        else:
            marker["color"] = color
    return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers",
                        marker=marker, name=name or "")


def figure(*traces, title="", height=680, dark=False):
    """The notebook's standard 3D layout; dark=True for show-off views."""
    fig = go.Figure(list(traces))
    fig.update_layout(height=height, title=title, scene_aspectmode="data",
                      margin=dict(l=0, r=0, t=40, b=0), legend=dict(itemsizing="constant"))
    if dark:
        fig.update_layout(paper_bgcolor="black", font_color="white",
                          scene=dict(xaxis_visible=False, yaxis_visible=False,
                                     zaxis_visible=False, bgcolor="black"))
    return fig
