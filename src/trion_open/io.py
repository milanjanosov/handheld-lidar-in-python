"""Load and inspect LAS/LAZ point clouds exported from Trion Model."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class PointCloud:
    xyz: np.ndarray                     # (N, 3) float64, in the cloud's CRS
    crs: str | None = None              # e.g. "EPSG:23700", None if the file has no CRS
    classification: np.ndarray | None = None
    intensity: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.xyz)


def load_las(path: str | Path) -> PointCloud:
    """Read a LAS/LAZ file. Coordinates are kept in float64 with scale/offset applied."""
    import laspy

    las = laspy.read(str(path))
    xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])
    crs = None
    try:
        parsed = las.header.parse_crs()
        if parsed is not None:
            epsg = parsed.to_epsg()
            crs = f"EPSG:{epsg}" if epsg else parsed.to_wkt()
    except Exception:
        crs = None
    names = set(las.point_format.dimension_names)
    return PointCloud(
        xyz=xyz,
        crs=crs,
        classification=np.asarray(las.classification) if "classification" in names else None,
        intensity=np.asarray(las.intensity) if "intensity" in names else None,
        extra={"dimensions": sorted(names), "las_version": str(las.header.version)},
    )


def inspect(pc: PointCloud) -> dict:
    """Summary used in the notebook: CRS, extent, density, and sanity flags.

    Density is points per square metre of the occupied footprint (1 m cells that hold at
    least one point), not of the bounding box, so an irregular scan path is not penalised.
    """
    xyz = pc.xyz
    mins, maxs = xyz.min(0), xyz.max(0)
    ij = np.floor(xyz[:, :2]).astype(np.int64)
    occupied = len(np.unique(ij, axis=0))
    finite = bool(np.isfinite(xyz).all())
    return {
        "n_points": len(pc),
        "crs": pc.crs,
        "min": mins.tolist(),
        "max": maxs.tolist(),
        "extent_m": (maxs - mins).tolist(),
        "occupied_area_m2": occupied,
        "density_pts_m2": len(pc) / max(occupied, 1),
        "all_finite": finite,
        "has_classification": pc.classification is not None,
        "has_intensity": pc.intensity is not None,
        "warnings": _warnings(pc, mins, maxs, finite),
    }


def _warnings(pc, mins, maxs, finite) -> list[str]:
    w = []
    if pc.crs is None:
        w.append("No CRS in file header: the cloud may be in a local SLAM frame, not georeferenced.")
    if not finite:
        w.append("Non-finite coordinates present.")
    if abs(mins[0]) < 1e4 and abs(mins[1]) < 1e4:
        w.append("Coordinates are small numbers: probably a local frame, not a projected CRS.")
    return w


def write_las(path: str | Path, xyz: np.ndarray, classification: np.ndarray | None = None,
              epsg: int | None = None) -> None:
    """Write a LAS file (used for tests and for saving the ground-classified cloud)."""
    import laspy

    header = laspy.LasHeader(point_format=3, version="1.4")
    header.offsets = xyz.min(0)
    header.scales = np.array([0.001, 0.001, 0.001])
    if epsg is not None:
        from pyproj import CRS
        header.add_crs(CRS.from_epsg(epsg))
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if classification is not None:
        las.classification = classification.astype(np.uint8)
    las.write(str(path))
