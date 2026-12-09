# Handheld LiDAR in Python

From a handheld LiDAR scan of real trees to a full, reproducible point-cloud analysis in Python - ground classification, terrain and canopy height models, individual trees and trunk diameters - and a tree-by-tree comparison with Meta's AI-generated global canopy height maps.

> **Sponsored project.** This project and the accompanying video were sponsored by FJD Trion, who provided the FJD Trion V4e Go handheld LiDAR scanner, the FJD Trion V4e Pro RTK receiver and the FJD Trion Model software. The analysis, code and conclusions are my own.

Video walkthrough: https://youtu.be/t1nQ6mCLn2M

## What is inside

- `notebooks/handheld_lidar_in_python.ipynb` - the notebook, with outputs from the full-resolution scans.
- `notebooks/handheld_lidar_in_python.html` - the same notebook as a web page, no Python needed. Download it and open it in a browser.
- `src/trion_open/` - a small helper package the notebook imports: readers for the scanner's export files, ground classification, rasters and tree detection. Plain, readable functions rather than one-call black boxes.
- `data/scans/` - downsampled copies of the two scans used in the notebook (see below).
- `requirements.txt` - the tested package versions.

The notebook is large, so GitHub may not render it in the browser. Use the HTML file, or view it on nbviewer:
https://nbviewer.org/github/milanjanosov/handheld-lidar-in-python/blob/main/notebooks/handheld_lidar_in_python.ipynb

## Run it

Python 3.11 or newer.

```bash
git clone https://github.com/milanjanosov/handheld-lidar-in-python.git
cd handheld-lidar-in-python
pip install -r requirements.txt
cd notebooks && jupyter lab handheld_lidar_in_python.ipynb
```

On the downsampled data the notebook runs end to end. The numbers shift slightly from the printed full-resolution values; the trunk diameter of the test tree is unchanged at 85.7 cm. Part 2 needs an internet connection, because it reads the Meta canopy height tiles over HTTP.

## The data

Two scans, captured with the FJD Trion V4e Go and the FJD Trion V4e Pro RTK receiver:

- `2026-11-14-12-28-36` - park trees in Városliget, Budapest. Downsampled to 1.19 M points, with the lowest 4 m of the target trunk kept at full density so the trunk-diameter slice still works.
- `2026-11-21-15-00-17` - the arboretum in Siklós, Hungary. Downsampled to 1.0 M points.

Each scan folder holds the point cloud (`.las`) and the scanner's own export files (`.fjdata` metadata, `.fjdrtk` RTK trajectory). The readers for the two FJD formats are in `src/trion_open/readers.py`; their layout was inferred from the files, not from a published specification.

## Licences and attribution

- Code: MIT, see `LICENSE`.
- Scan data in `data/scans/`: CC BY 4.0, (c) 2026 Milan Janosov. Please credit "Milan Janosov, handheld LiDAR scans (FJD Trion V4e Go)" when you reuse them.
- Canopy height maps (read on demand, not redistributed here): Meta and World Resources Institute, High Resolution Canopy Height Maps, AWS Open Data registry, v1 licensed CC BY 4.0, source imagery (c) 2016 Maxar. Tolan et al. 2024, *Remote Sensing of Environment* 300, 113888.
- Basemap tiles in the interactive maps: Esri World Imagery.

## Gear

FJD Trion store (affiliate link - I earn a commission if you buy through it, at no extra cost to you):
https://store.fjdtrion.com/?ref=zhqlplwc

## Author

Milan Janosov - Geospatial Data Consulting Kft., Budapest.
