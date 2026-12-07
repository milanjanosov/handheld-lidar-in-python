"""Extra readers for files exported by Trion Model, next to io.load_las.

load_las_full     LAS/LAZ like io.load_las, plus RGB (with a colour-source check) and GPS time.
classify_rgb      Is the stored RGB camera colour or a height ramp painted by the software?
load_scan         One call for a whole export folder: LAS + .fjdata config/IMU + .fjdrtk.
read_fjdata_*     Config, IMU and (when present) trajectory poses from the vendor .fjdata file.
read_fjdrtk       RTK records from the .fjdrtk file, with a has-fix check.

The .fjdata layout is not documented by FJD. What is implemented here was worked out by
reading one file (test_scan_01, 2026-11-11) and checking that two copies of the same
trajectory inside it agree. Treat it as provisional and check it on every new export.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import PointCloud, load_las


def load_las_full(path: str | Path) -> PointCloud:
    """io.load_las plus colour and time.

    extra["rgb"]      (N, 3) uint8, or absent if the file has no colour. LAS stores colour
                      as 16-bit; Trion Model writes 0-255 values into those fields, so they
                      are kept as is when the maximum is <= 255 and divided by 256 otherwise.
    extra["gps_time"] (N,) float64, or absent. Absent too when every point has the same
                      value (the first export had gps_time = 1.0 everywhere, a placeholder).
    Intensity and classification are set to None when they are constant (all zero), so
    later code does not mistake an empty field for a measurement.
    """
    import laspy

    pc = load_las(path)
    las = laspy.read(str(path))
    names = set(las.point_format.dimension_names)
    if {"red", "green", "blue"} <= names:
        rgb = np.column_stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)])
        if rgb.max() > 255:
            rgb = rgb // 256
        pc.extra["rgb"] = rgb.astype(np.uint8)
        pc.extra["rgb_source"] = classify_rgb(pc.xyz, pc.extra["rgb"])
    if "gps_time" in names:
        t = np.asarray(las.gps_time)
        if t.min() != t.max():
            pc.extra["gps_time"] = t
    for attr in ("intensity", "classification"):
        arr = getattr(pc, attr)
        if arr is not None and arr.min() == arr.max():
            pc.extra[f"{attr}_constant_value"] = arr.flat[0].item()
            setattr(pc, attr, None)
    return pc


def read_fjdata_poses(path: str | Path) -> dict:
    """Read the device trajectory from a .fjdata file.

    The file holds a text block whose first line is a Unix start time in seconds and whose
    other lines are: t_rel_s x y z qw qx qy qz (metres, same frame as the exported LAS).
    The quaternion order (w first) was inferred: with w first it reproduces the
    roll/pitch/yaw values stored in the file's binary pose block, with w last it does not.

    Returns {"start_unix_s": int, "t": (M,), "xyz": (M, 3), "quat_wxyz": (M, 4)}.
    """
    raw = Path(path).read_bytes()
    lines = _text_block_with_poses(raw)
    start = int(lines[0])
    rows = np.array([[float(v) for v in ln.split()] for ln in lines[1:] if ln.strip()])
    return {"start_unix_s": start, "t": rows[:, 0], "xyz": rows[:, 1:4], "quat_wxyz": rows[:, 4:8]}


def level_with_pose(xyz: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    """Rotate a cloud so that gravity points along -z, keeping its heading (yaw).

    Use when the export is in the device's start frame rather than a levelled one (the first
    export was tilted by about 20 degrees). `quat_wxyz` is one pose from read_fjdata_poses,
    normally the first. The pose rotation maps cloud axes to a gravity-aligned frame, so the
    true up direction in cloud axes is R^T (0, 0, 1). We rotate that vector onto (0, 0, 1)
    with the smallest rotation (Rodrigues formula) about the origin.
    """
    w, x, y, z = np.asarray(quat_wxyz, dtype=float) / np.linalg.norm(quat_wxyz)
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    up = rot.T @ np.array([0.0, 0.0, 1.0])
    target = np.array([0.0, 0.0, 1.0])
    axis = np.cross(up, target)
    s, c = np.linalg.norm(axis), float(up @ target)
    if s < 1e-12:
        return xyz.copy()
    k = axis / s
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    align = np.eye(3) + s * kx + (1 - c) * (kx @ kx)
    return xyz @ align.T


def classify_rgb(xyz: np.ndarray, rgb: np.ndarray, n_bins: int = 64) -> dict:
    """Decide whether stored RGB looks like camera colour or a height ramp.

    Trion exports can carry a rainbow ramp over elevation in the RGB fields instead of the
    phone camera's colours. Two measured signs separate them: how much of the colour variance
    is explained by height alone (bins of z), and how many distinct colours exist.
    On the two exports seen so far: camera colour 40 percent and 83,285 colours; height ramp
    99.8 percent and 1,440 colours. Returns {"label", "z_explains", "n_colours"}; label is
    "height_ramp", "camera" or "unclear". The thresholds are judgement calls, so look at the picture.
    """
    z = xyz[:, 2]
    edges = np.quantile(z, np.linspace(0, 1, n_bins + 1)[1:-1])
    b = np.digitize(z, edges)
    c = rgb.astype(float)
    total = c.var(0).sum()
    within = sum(c[b == k].var(0).sum() * (b == k).mean() for k in range(n_bins) if (b == k).sum() > 1)
    z_explains = float(1 - within / total) if total > 0 else 1.0
    n_colours = int(len(np.unique(rgb.reshape(-1, 3), axis=0)))
    if z_explains > 0.95 and n_colours < 5000:
        label = "height_ramp"
    elif z_explains < 0.7 and n_colours > 20000:
        label = "camera"
    else:
        label = "unclear"
    return {"label": label, "z_explains": z_explains, "n_colours": n_colours}


def read_fjdata_config(path: str | Path) -> dict:
    """Parse the YAML text block inside a .fjdata file (calibration, camera, work mode).

    Keys seen: product_type, lidar_imu_draft_r (3x3), control_point_extrinsic_T, rtk_calib_xyz,
    phone_cam.calib_with_lidar (4x4 lidar-to-camera, row-major), phone_cam.visual_data_folder_name
    (the name of the camera image folder used for colouring), work_mode, breakpoint.ref_id.
    """
    import yaml

    raw = Path(path).read_bytes()
    i = raw.find(b"product_type")
    if i < 0:
        raise ValueError("No config block (product_type) found in this .fjdata file.")
    start = i
    for key in (b"rtk_calib_xyz", b"control_point_extrinsic_T"):
        k = raw.rfind(key, 0, i)
        if k >= 0:
            start = min(start, k)
    end = raw.find(b"ref_breakpoint_index", i)
    end = raw.find(b"\n", end) if end >= 0 else i + 3000
    cfg = yaml.safe_load(raw[start:end].decode("ascii", "replace"))
    cam = cfg.get("phone_cam", {}) or {}
    mat = cam.get("calib_with_lidar")
    if mat is not None and len(mat) == 16:
        cam["calib_with_lidar_4x4"] = np.array(mat, dtype=float).reshape(4, 4)
    return cfg


def read_fjdata_imu(path: str | Path) -> dict:
    """IMU-like records in a .fjdata file: lines of 11 numbers (time, 0 0 0 1, six values).

    The six values are presumably gyro and accelerometer, but their meaning and units are not
    documented; they are returned unlabelled as columns 0-5 of "values".
    """
    import re

    raw = Path(path).read_bytes()
    rows = []
    for m in re.finditer(rb"(?<![\d.])1\d{9}\.\d+(?: -?\d+\.\d+){10}", raw):
        rows.append([float(v) for v in m.group().split()])
    if not rows:
        raise ValueError("No 11-column IMU records found in this .fjdata file.")
    a = np.array(rows)
    return {"t_unix": a[:, 0], "constant_cols": a[:, 1:5], "values": a[:, 5:11]}


def read_fjdrtk(path: str | Path) -> dict:
    """Read the binary .fjdrtk file: a header (record length, column count) and float64 records.

    Layout inferred from the exports seen so far: int32 header (n_records, 11), then records of
    11 float64. Column 0 is a Unix time; when a fix exists, columns 4 and 5 are latitude and
    longitude in **radians** (checked against the known capture sites), column 6 a height in
    metres (close to local mean-sea-level values), column 7 a constant 1.0 (probably fix
    status), column 8 the satellite count, column 9 HDOP-like (0.5-0.6 on good scans) and
    column 10 the geoid undulation (44.03 m at Budapest matches EGM values there). Columns
    1-3 have only ever been zero. None of this is documented by FJD; `has_fix` is False when
    every column except time is zero (receiver not connected, or no fix).

    When a fix exists the returned dict also has "lat_deg", "lon_deg", "h" (column 6 as is),
    "n_sat" and "hdop" arrays alongside "t_unix", "values", "has_fix" and "n_records".
    """
    raw = Path(path).read_bytes()
    n_rec, n_col = np.frombuffer(raw[:8], "<i4")
    body = np.frombuffer(raw[8:8 + 8 * n_rec * n_col], "<f8") if len(raw) >= 8 + 8 * n_rec * n_col else None
    if body is None:
        # fall back: the whole file as float64 (header of 8 bytes is one double)
        body = np.frombuffer(raw[: len(raw) // 8 * 8], "<f8")[: n_rec * n_col]
    rec = body.reshape(-1, n_col)
    # Use the time column to confirm the layout: it must look like a Unix time (about 1.7e9 to 1.9e9).
    # If the straight reading fails, try the inferred alignment seen on the first export.
    if not np.all((rec[:, 0] > 1.7e9) & (rec[:, 0] < 1.9e9)):
        flat = np.frombuffer(raw[: len(raw) // 8 * 8], "<f8")
        idx = np.flatnonzero((flat > 1.7e9) & (flat < 1.9e9))
        if len(idx) >= n_rec:
            first = idx[0]
            rec = flat[first:first + n_rec * n_col].reshape(-1, n_col)
    other = rec[:, 1:]
    out = {"t_unix": rec[:, 0], "values": other, "has_fix": bool(np.any(np.abs(other) > 1e-12)),
           "n_records": int(len(rec))}
    lat_rad, lon_rad = other[:, 3], other[:, 4]
    if out["has_fix"] and np.all(np.abs(lat_rad) <= np.pi / 2) and np.all(np.abs(lon_rad) <= np.pi) \
            and np.any(lat_rad != 0):
        out.update(lat_deg=np.degrees(lat_rad), lon_deg=np.degrees(lon_rad),
                   h=other[:, 5], n_sat=other[:, 7], hdop=other[:, 8])
    return out


def load_scan(folder: str | Path) -> PointCloud:
    """Load one Trion Model export folder (the unzipped scan).

    Reads the .las (RGB with source check, intensity, GPS time), and when present the
    .fjdata (config, IMU) and .fjdrtk (RTK records). Everything else goes in pc.extra:
      rgb, rgb_source, gps_time, config, imu, rtk, files, notes (plain-language findings).
    """
    folder = Path(folder)
    las = sorted(folder.glob("*.las")) + sorted(folder.glob("*.laz"))
    if not las:
        raise FileNotFoundError(f"No .las/.laz in {folder}")
    pc = load_las_full(las[0])
    pc.extra["files"] = {p.suffix.lstrip("."): p.name for p in sorted(folder.iterdir()) if p.is_file()}
    notes = pc.extra.setdefault("notes", [])
    src = pc.extra.get("rgb_source")
    if src and src["label"] == "height_ramp":
        notes.append("RGB in the LAS is a height ramp (not camera colour): "
                     f"height explains {100 * src['z_explains']:.1f}% of colour variance, {src['n_colours']} distinct colours.")
    fj = sorted(folder.glob("*.fjdata"))
    if fj:
        try:
            cfg = read_fjdata_config(fj[0])
            pc.extra["config"] = cfg
            img = (cfg.get("phone_cam") or {}).get("visual_data_folder_name")
            if img and not (folder / img).exists():
                notes.append(f"Config names a camera image folder '{img}' that is not in this export.")
        except Exception as e:
            notes.append(f"Could not parse .fjdata config: {e!r}")
        try:
            pc.extra["imu"] = read_fjdata_imu(fj[0])
        except ValueError:
            pass
        try:
            pc.extra["poses"] = read_fjdata_poses(fj[0])
        except ValueError:
            notes.append("No trajectory pose block in the .fjdata (raw recording, not a processed pose export).")
    rtk = sorted(folder.glob("*.fjdrtk"))
    if rtk:
        pc.extra["rtk"] = read_fjdrtk(rtk[0])
        r = pc.extra["rtk"]
        if not r["has_fix"]:
            notes.append(f"RTK file has {r['n_records']} records but every field except time is zero: no RTK solution recorded.")
        elif "lat_deg" in r:
            notes.append(f"RTK fix recorded: mean position {r['lat_deg'].mean():.6f} N, {r['lon_deg'].mean():.6f} E, "
                         f"{r['n_records']} records, {int(r['n_sat'].min())}-{int(r['n_sat'].max())} satellites, "
                         f"HDOP {r['hdop'].min():.1f}-{r['hdop'].max():.1f}.")
    return pc


def _text_block_with_poses(raw: bytes) -> list[str]:
    """Find the printable-ASCII run that is one integer line followed by 8-column lines."""
    import re

    for m in re.finditer(rb"[\x0a\x0d -~]{200,}", raw):
        lines = m.group().decode("ascii").strip().splitlines()
        if len(lines) > 2 and lines[0].strip().isdigit() and all(
                len(ln.split()) == 8 for ln in lines[1:] if ln.strip()):
            return lines
    raise ValueError("No pose block (start time + 8-column lines) found in this .fjdata file. "
                     "Raw recordings carry IMU and RTK records instead (see read_fjdata_imu, read_fjdrtk).")
