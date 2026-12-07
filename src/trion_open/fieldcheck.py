"""Quick on-site check of a fresh Trion export: newest ZIP in, a few numbers and one picture out."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .ziploader import load_zip


def newest_zips(root: str | Path = ".", n: int = 3) -> list[Path]:
    root = Path(root)
    found = {}
    for p in sorted(list((root / "data").glob("*.zip")) + list((root / "data" / "raw").glob("*.zip")),
                    key=lambda p: p.stat().st_mtime):
        found[p.stem] = p
    return sorted(found.values(), key=lambda p: p.stat().st_mtime, reverse=True)[:n]


def field_check(name: str | None = None, root: str | Path = ".", voxel: float = 0.10, show: bool = True,
                max_3d: int = 40_000):
    """Check a scan. name=None uses the newest ZIP. Returns the thinned PointCloud."""
    try:
        import laspy  # noqa: F401
    except ImportError as e:
        raise ImportError("This kernel has no laspy: run  pip install laspy  in this environment, "
                          "or switch the notebook kernel to the GEO environment.") from e
    import matplotlib.pyplot as plt

    root = Path(root)
    latest = newest_zips(root)
    if not latest:
        raise FileNotFoundError(f"No ZIP files in {root / 'data'}")
    print("3 newest uploads:", *[p.name for p in latest], sep="\n  ")
    target = name or latest[0]
    pc = load_zip(target, voxel=voxel, zip_dir=root / "data", raw_dir=root / "data" / "raw")
    xyz = pc.xyz
    ext = xyz.max(0) - xyz.min(0)
    print(f"\nScan: {Path(pc.extra['folder']).name}")
    print(f"Points: {pc.extra['n_original']:,} read, {len(pc):,} kept at {voxel} m")
    print(f"Extent: {ext[0]:.1f} x {ext[1]:.1f} m, height {ext[2]:.1f} m")
    rtk = pc.extra.get("rtk")
    if rtk is not None:
        print("RTK: fix recorded" if rtk["has_fix"] else "RTK: NO FIX (scan is not georeferenced)")
    z = xyz[:, 2] - xyz[:, 2].min()
    edges = np.arange(0, z.max() + 2, 2.0)
    counts, _ = np.histogram(z, edges)
    print("Points per 2 m height band (thin top = weak crown coverage):")
    for lo, c in zip(edges[:-1], counts):
        print(f"  {lo:4.0f}-{lo + 2:<3.0f} m {c:>9,}  {'#' * int(40 * c / max(counts.max(), 1))}")
    # area worked: 1 m cells that hold points, plus the hull of the footprint
    cells = np.unique(np.floor(xyz[:, :2]).astype(np.int64), axis=0)
    hull_area = None
    try:
        from scipy.spatial import ConvexHull
        hull_area = ConvexHull(xyz[::20, :2]).volume
    except Exception:
        pass
    dens = len(pc) / max(len(cells), 1)
    print(f"Area worked: {len(cells):,} m2 of 1 m cells with points"
          + (f", footprint hull {hull_area:,.0f} m2" if hull_area else "") + f"; about {dens:,.0f} kept pts per m2")
    if show:
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        h = ax[0].hist2d(xyz[:, 0], xyz[:, 1], bins=[np.arange(xyz[:, 0].min(), xyz[:, 0].max() + 1, 1.0),
                                                    np.arange(xyz[:, 1].min(), xyz[:, 1].max() + 1, 1.0)],
                         cmap="magma", norm=__import__("matplotlib.colors").colors.LogNorm())
        ax[0].set_aspect("equal"); ax[0].set_title("Area worked: points per 1 m cell (top view)")
        plt.colorbar(h[3], ax=ax[0], shrink=0.7)
        c = xyz - xyz.mean(0)
        ax[1].scatter(c[:, 0], c[:, 2], c=z, s=0.3, cmap="viridis", linewidths=0)
        ax[1].set_aspect("equal"); ax[1].set_title("Front view (x-z), colour = height")
        plt.tight_layout(); plt.show()
        try:
            import plotly.graph_objects as go
            rng = np.random.default_rng(0)
            k = rng.choice(len(xyz), size=min(max_3d, len(xyz)), replace=False)
            c3 = xyz[k] - xyz.mean(0)
            f3 = go.Figure(go.Scatter3d(x=c3[:, 0], y=c3[:, 1], z=c3[:, 2], mode="markers",
                                         marker=dict(size=1.5, color=z[k], colorscale="Viridis")))
            f3.update_layout(scene=dict(aspectmode="data"), height=650, margin=dict(l=0, r=0, t=30, b=0),
                             title=f"3D view, random {len(k):,} of {len(xyz):,} points")
            try:
                f3.show()
            except Exception:
                return pc, f3  # no notebook renderer here; display f3 yourself
        except ImportError:
            print("plotly not installed: pip install plotly")
    return pc
