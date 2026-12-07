"""Load a freshly exported Trion scan straight from its ZIP, thinned while it is read.

    from trion_open.ziploader import load_zip
    pc = load_zip("2026-11-14-12-17-20", voxel=0.05)

The ZIP is looked up in `zip_dir` (default `data/`), the LAS, .fjdata and .fjdrtk are
extracted to `raw_dir/<name>/` (the large .fjdslamv4e recording is skipped), and the LAS is
read in chunks. Each chunk is reduced to one point per voxel immediately, so the full cloud
is never held in memory. The kept point is the first one seen in each voxel (a real
measured point, not a centroid).
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

from .io import PointCloud
from .readers import read_fjdata_config, read_fjdrtk

KEEP_SUFFIXES = (".las", ".laz", ".fjdata", ".fjdrtk")


def _find_zip(name: str | Path, zip_dir: Path) -> Path:
    p = Path(name)
    cands = [p, zip_dir / p, zip_dir / (p.name + ".zip"), p.with_suffix(p.suffix + ".zip")]
    for c in cands:
        if c.is_file() and c.suffix == ".zip":
            return c
    raise FileNotFoundError(f"No ZIP for '{name}'. Looked in: {', '.join(str(c) for c in cands)}")


def extract_scan(zip_path: Path, raw_dir: Path) -> Path:
    """Extract the files the Python workflow needs; returns the target folder."""
    out = raw_dir / zip_path.stem
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.lower().endswith(KEEP_SUFFIXES):
                continue
            target = out / Path(info.filename).name
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            with z.open(info) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 22):
                    dst.write(chunk)
    return out


def read_las_thinned(path: str | Path, voxel: float | None = 0.05, chunk: int = 1_000_000):
    """Stream a LAS file, keeping one point per voxel. voxel=None or 0 keeps everything."""
    import laspy

    xyz_parts, rgb_parts, int_parts = [], [], []
    seen = np.empty(0, dtype=np.int64)
    n_total = 0
    with laspy.open(str(path)) as f:
        hdr = f.header
        origin = np.array(hdr.mins)
        names = set(f.header.point_format.dimension_names)
        for pts in f.chunk_iterator(chunk):
            xyz = np.column_stack([np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)])
            n_total += len(xyz)
            if voxel:
                ijk = np.floor((xyz - origin) / voxel).astype(np.int64)
                key = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
                key_u, first = np.unique(key, return_index=True)
                new = ~np.isin(key_u, seen, assume_unique=True)
                idx = np.sort(first[new])
                seen = np.union1d(seen, key_u[new])
            else:
                idx = np.arange(len(xyz))
            xyz_parts.append(xyz[idx])
            if {"red", "green", "blue"} <= names:
                rgb_parts.append(np.column_stack([pts.red, pts.green, pts.blue])[idx])
            if "intensity" in names:
                int_parts.append(np.asarray(pts.intensity)[idx])
    xyz = np.vstack(xyz_parts)
    rgb = np.vstack(rgb_parts) if rgb_parts else None
    inten = np.concatenate(int_parts) if int_parts else None
    return xyz, rgb, inten, n_total


def load_zip(name: str | Path, voxel: float | None = 0.05, zip_dir: str | Path = "data",
             raw_dir: str | Path = "data/raw", chunk: int = 1_000_000) -> PointCloud:
    """Extract a Trion export ZIP and return a thinned PointCloud (see module docstring)."""
    zp = _find_zip(name, Path(zip_dir))
    folder = extract_scan(zp, Path(raw_dir))
    las = sorted(folder.glob("*.las")) + sorted(folder.glob("*.laz"))
    if not las:
        raise FileNotFoundError(f"No .las/.laz in {zp}")
    xyz, rgb, inten, n_total = read_las_thinned(las[0], voxel, chunk)
    pc = PointCloud(xyz=xyz, intensity=inten)
    pc.extra.update({"folder": str(folder), "n_original": n_total, "voxel_m": voxel, "rgb": rgb,
                     "notes": [f"Thinned while reading: {n_total:,} -> {len(xyz):,} points "
                               f"(one per {voxel} m voxel)." if voxel else "No thinning."]})
    fj = sorted(folder.glob("*.fjdata"))
    if fj:
        try:
            pc.extra["config"] = read_fjdata_config(fj[0])
        except Exception as e:
            pc.extra["notes"].append(f"Could not parse .fjdata config: {e!r}")
    rtk = sorted(folder.glob("*.fjdrtk"))
    if rtk:
        pc.extra["rtk"] = read_fjdrtk(rtk[0])
    return pc
