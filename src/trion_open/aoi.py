"""Area of interest: one square around the site, defined in EOV (EPSG:23700).

Hungary's national grid is used so that the AOI is a true metric square. Fetch scripts convert
its bounding box to each layer's native CRS and clip with a small margin; exact alignment to a
common grid happens later, in the comparison step.
"""
from __future__ import annotations

from dataclasses import dataclass

from pyproj import Transformer
from rasterio.warp import transform_bounds

# Pear tree, Siklos (WGS84), supplied by Milan on 2026-11-11 ("most likely"): confirm on site.
SITE_LON = 18.291991870107225
SITE_LAT = 45.87910032781328
EOV = "EPSG:23700"


@dataclass(frozen=True)
class AOI:
    lon: float = SITE_LON
    lat: float = SITE_LAT
    half_size_m: float = 250.0

    @property
    def center_eov(self) -> tuple[float, float]:
        return Transformer.from_crs("EPSG:4326", EOV, always_xy=True).transform(self.lon, self.lat)

    @property
    def bounds_eov(self) -> tuple[float, float, float, float]:
        x, y = self.center_eov
        h = self.half_size_m
        return (x - h, y - h, x + h, y + h)

    def bounds_in(self, crs, margin_m: float = 0.0) -> tuple[float, float, float, float]:
        """Bounding box of the AOI (plus a margin in metres) expressed in another CRS."""
        x0, y0, x1, y1 = self.bounds_eov
        m = margin_m
        return transform_bounds(EOV, crs, x0 - m, y0 - m, x1 + m, y1 + m, densify_pts=21)
