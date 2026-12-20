"""Vectorized Saronic Gulf geographic feature enrichment for the v2 AIS pipeline.

Computes harbour proximity/relative bearing, Piraeus port containment, and
island polygon proximity/relative bearing in a local equirectangular km frame
around (37.75°N, 23.50°E) using Shapely 2.x vectorized primitives and STRtree.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import shapefile
import shapely
from shapely.geometry import LineString, shape

from ais.config import EXTERNAL, HARBOUR_TYPE_MAP

EARTH_RADIUS_KM = 6371.0088
SARONIC_REF_LAT = 37.75
SARONIC_REF_LON = 23.50
KM_PER_DEG_LAT = 111.32
KM_PER_DEG_LON = KM_PER_DEG_LAT * math.cos(math.radians(SARONIC_REF_LAT))
_BOUNDARY_CHUNK_VERTS = 8


def _project_coords_to_km(coords: np.ndarray) -> np.ndarray:
    """Project (N, 2+) lon/lat coordinates to local equirectangular km."""
    x = (coords[:, 0] - SARONIC_REF_LON) * KM_PER_DEG_LON
    y = (coords[:, 1] - SARONIC_REF_LAT) * KM_PER_DEG_LAT
    return np.column_stack([x, y])


def _load_harbours() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load harbour coordinates, names, and integer type codes."""
    path = EXTERNAL / "geodata" / "harbours" / "harbours.shp"
    reader = shapefile.Reader(str(path))
    field_names = [f[0] for f in reader.fields[1:]]
    recs = [dict(zip(field_names, rec)) for rec in reader.records()]
    if not recs:
        raise ValueError(f"harbours shapefile is empty: {path}")

    h_lat = np.array([float(r["Lat"]) for r in recs], dtype=np.float64)
    h_lon = np.array([float(r["Lon"]) for r in recs], dtype=np.float64)
    h_names = np.array([str(r["Port Name"]) for r in recs], dtype=object)
    h_types = np.array(
        [HARBOUR_TYPE_MAP.get(str(r["type"]), -1) for r in recs],
        dtype=np.int8,
    )
    return h_lat, h_lon, h_names, h_types


def _load_shapefile_wkb(path: Path) -> list[bytes]:
    """Read all geometries from a shapefile as WKB byte strings."""
    reader = shapefile.Reader(str(path))
    shapes = reader.shapes()
    if not shapes:
        raise ValueError(f"shapefile has no shapes: {path}")
    return [shapely.to_wkb(shape(s.__geo_interface__)) for s in shapes]


def _build_boundary_chunks(
    polys_km: np.ndarray,
    chunk_verts: int = _BOUNDARY_CHUNK_VERTS,
) -> np.ndarray:
    """Split polygon exterior/interior rings into short LineString chunks.

    Indexing short boundary segments in an STRtree avoids large bounding-box
    overlap on detailed coastline polygons while preserving exact polygon
    boundary distances when paired with an interior intersection check.
    """
    step = max(1, int(chunk_verts) - 1)
    chunks: list[LineString] = []
    for poly in polys_km:
        geoms = poly.geoms if hasattr(poly, "geoms") else (poly,)
        for geom in geoms:
            rings = (geom.exterior, *geom.interiors)
            for ring in rings:
                coords = np.asarray(ring.coords, dtype=np.float64)
                for i in range(0, len(coords) - 1, step):
                    seg = coords[i : i + chunk_verts]
                    if len(seg) >= 2:
                        chunks.append(LineString(seg))
    return np.array(chunks, dtype=object)


def load_geo_bundle() -> dict[str, Any]:
    """Load all Saronic Gulf geodata into a serializable bundle.

    Returns pure NumPy arrays and WKB byte strings so PySpark workers can
    construct :class:`GeoEnricher` from a broadcast variable without reading
    shapefiles from disk on every task.
    """
    h_lat, h_lon, h_names, h_types = _load_harbours()
    islands_wkb = _load_shapefile_wkb(EXTERNAL / "geodata" / "islands" / "islands.shp")
    piraeus_wkbs = _load_shapefile_wkb(
        EXTERNAL / "geodata" / "piraeus_port" / "piraeus_port.shp"
    )
    if len(piraeus_wkbs) == 1:
        piraeus_wkb = piraeus_wkbs[0]
    else:
        piraeus_wkb = shapely.to_wkb(
            shapely.union_all([shapely.from_wkb(w) for w in piraeus_wkbs])
        )

    return {
        "harbour_lat": h_lat,
        "harbour_lon": h_lon,
        "harbour_names": h_names,
        "harbour_types": h_types,
        "islands_wkb": islands_wkb,
        "piraeus_port_wkb": piraeus_wkb,
    }


class GeoEnricher:
    """Vectorized Saronic Gulf geographic feature enricher."""

    def __init__(self, bundle: dict[str, Any] | None = None) -> None:
        if bundle is None:
            bundle = load_geo_bundle()

        self._h_lat = np.asarray(bundle["harbour_lat"], dtype=np.float64)
        self._h_lon = np.asarray(bundle["harbour_lon"], dtype=np.float64)
        self._h_names = np.asarray(bundle["harbour_names"], dtype=object)
        self._h_types = np.asarray(bundle["harbour_types"], dtype=np.int8)
        self._h_lat_rad = np.radians(self._h_lat)
        self._h_lon_rad = np.radians(self._h_lon)
        self._h_cos_lat = np.cos(self._h_lat_rad)

        self._piraeus_poly = shapely.from_wkb(bundle["piraeus_port_wkb"])
        shapely.prepare(self._piraeus_poly)

        islands_raw = [shapely.from_wkb(w) for w in bundle["islands_wkb"]]
        self._islands_km = np.array(
            [shapely.transform(p, _project_coords_to_km) for p in islands_raw],
            dtype=object,
        )
        shapely.prepare(self._islands_km)
        self._island_poly_tree = shapely.STRtree(self._islands_km)

        self._island_chunks = _build_boundary_chunks(self._islands_km)
        self._island_boundary_tree = shapely.STRtree(self._island_chunks)

        # Warm up GEOS STRtree indexes once in __init__ rather than on first chunk.
        dummy = shapely.points(0.0, 0.0)
        self._island_poly_tree.query(dummy, predicate="intersects")
        self._island_boundary_tree.nearest(dummy)

    def _nearest_harbours(
        self,
        lat_arr: np.ndarray,
        lon_arr: np.ndarray,
        course_rad: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact Haversine distance, identity, and relative bearing."""
        p1 = np.radians(lat_arr)[:, None]
        l1 = np.radians(lon_arr)[:, None]
        dp = self._h_lat_rad[None, :] - p1
        dl = self._h_lon_rad[None, :] - l1
        a = (
            np.sin(dp * 0.5) ** 2
            + np.cos(p1) * self._h_cos_lat[None, :] * np.sin(dl * 0.5) ** 2
        )

        best_i = np.argmin(a, axis=1)
        best_a = np.clip(a[np.arange(len(lat_arr)), best_i], 0.0, 1.0)
        dist_km = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(best_a))

        p1_flat = p1[:, 0]
        p2_best = self._h_lat_rad[best_i]
        dl_best = self._h_lon_rad[best_i] - l1[:, 0]
        by = np.sin(dl_best) * np.cos(p2_best)
        bx = np.cos(p1_flat) * np.sin(p2_best) - np.sin(p1_flat) * np.cos(p2_best) * np.cos(dl_best)
        bearing_rad = np.arctan2(by, bx)

        rel_rad = bearing_rad - course_rad
        return (
            dist_km,
            self._h_names[best_i],
            self._h_types[best_i],
            np.sin(rel_rad),
            np.cos(rel_rad),
        )

    def _nearest_islands(
        self,
        lat_arr: np.ndarray,
        lon_arr: np.ndarray,
        course_rad: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute local-km distance and relative bearing to nearest island."""
        xs = (lon_arr - SARONIC_REF_LON) * KM_PER_DEG_LON
        ys = (lat_arr - SARONIC_REF_LAT) * KM_PER_DEG_LAT
        pts = shapely.points(xs, ys)

        chunk_idx = self._island_boundary_tree.nearest(pts)
        lines = shapely.shortest_line(pts, self._island_chunks[chunk_idx])
        coords = shapely.get_coordinates(lines)
        dx = coords[1::2, 0] - coords[0::2, 0]
        dy = coords[1::2, 1] - coords[0::2, 1]
        dist_km = np.hypot(dx, dy)

        inside_pairs = self._island_poly_tree.query(pts, predicate="intersects")
        if inside_pairs.shape[1] > 0:
            inside_pts = inside_pairs[0]
            dist_km[inside_pts] = 0.0
            dx[inside_pts] = 0.0
            dy[inside_pts] = 0.0

        bearing_rad = np.arctan2(dx, dy)
        rel_rad = bearing_rad - course_rad
        nonzero = dist_km > 0.0
        rel_sin = np.where(nonzero, np.sin(rel_rad), 0.0)
        rel_cos = np.where(nonzero, np.cos(rel_rad), 1.0)
        return dist_km, rel_sin, rel_cos

    def enrich(self, lat: Any, lon: Any, course_deg: Any) -> dict[str, np.ndarray]:
        """Compute vectorized geographic features for arrays of positions.

        Parameters
        ----------
        lat, lon : array-like of shape (N,)
            WGS-84 latitudes and longitudes in degrees.
        course_deg : array-like of shape (N,)
            Vessel course over ground in degrees clockwise from true North.
            NaN values are treated as 0.0 degrees so relative bearing vectors
            always have unit norm.
        """
        lat_arr = np.asarray(lat, dtype=np.float64)
        lon_arr = np.asarray(lon, dtype=np.float64)
        course_arr = np.asarray(course_deg, dtype=np.float64)

        if lat_arr.ndim != 1 or lon_arr.ndim != 1 or course_arr.ndim != 1:
            raise ValueError("lat, lon, and course_deg must be 1-D arrays")
        n = len(lat_arr)
        if len(lon_arr) != n or len(course_arr) != n:
            raise ValueError("lat, lon, and course_deg must have equal length")

        if n == 0:
            return {
                "dist_nearest_harbour_km": np.empty(0, dtype=np.float64),
                "nearest_harbour": np.empty(0, dtype=object),
                "nearest_harbour_type": np.empty(0, dtype=np.int8),
                "harbour_rel_sin": np.empty(0, dtype=np.float64),
                "harbour_rel_cos": np.empty(0, dtype=np.float64),
                "in_piraeus_port": np.empty(0, dtype=np.int8),
                "dist_nearest_island_km": np.empty(0, dtype=np.float64),
                "island_rel_sin": np.empty(0, dtype=np.float64),
                "island_rel_cos": np.empty(0, dtype=np.float64),
            }

        course_rad = np.radians(np.where(np.isfinite(course_arr), course_arr, 0.0))
        valid = np.isfinite(lat_arr) & np.isfinite(lon_arr)

        if bool(np.all(valid)):
            dist_h, name_h, type_h, sin_h, cos_h = self._nearest_harbours(
                lat_arr, lon_arr, course_rad
            )
            in_pir = shapely.contains_xy(self._piraeus_poly, lon_arr, lat_arr).astype(
                np.int8
            )
            dist_i, sin_i, cos_i = self._nearest_islands(lat_arr, lon_arr, course_rad)
            return {
                "dist_nearest_harbour_km": dist_h,
                "nearest_harbour": name_h,
                "nearest_harbour_type": type_h,
                "harbour_rel_sin": sin_h,
                "harbour_rel_cos": cos_h,
                "in_piraeus_port": in_pir,
                "dist_nearest_island_km": dist_i,
                "island_rel_sin": sin_i,
                "island_rel_cos": cos_i,
            }

        # Safe fallback if any coordinates are NaN/inf.
        dist_h = np.full(n, np.nan, dtype=np.float64)
        name_h = np.full(n, "", dtype=object)
        type_h = np.full(n, -1, dtype=np.int8)
        sin_h = np.zeros(n, dtype=np.float64)
        cos_h = np.ones(n, dtype=np.float64)
        in_pir = np.zeros(n, dtype=np.int8)
        dist_i = np.full(n, np.nan, dtype=np.float64)
        sin_i = np.zeros(n, dtype=np.float64)
        cos_i = np.ones(n, dtype=np.float64)

        if bool(np.any(valid)):
            v_lat = lat_arr[valid]
            v_lon = lon_arr[valid]
            v_cr = course_rad[valid]
            dh, nh, th, sh, ch = self._nearest_harbours(v_lat, v_lon, v_cr)
            dist_h[valid] = dh
            name_h[valid] = nh
            type_h[valid] = th
            sin_h[valid] = sh
            cos_h[valid] = ch
            in_pir[valid] = shapely.contains_xy(
                self._piraeus_poly, v_lon, v_lat
            ).astype(np.int8)
            di, si, ci = self._nearest_islands(v_lat, v_lon, v_cr)
            dist_i[valid] = di
            sin_i[valid] = si
            cos_i[valid] = ci

        return {
            "dist_nearest_harbour_km": dist_h,
            "nearest_harbour": name_h,
            "nearest_harbour_type": type_h,
            "harbour_rel_sin": sin_h,
            "harbour_rel_cos": cos_h,
            "in_piraeus_port": in_pir,
            "dist_nearest_island_km": dist_i,
            "island_rel_sin": sin_i,
            "island_rel_cos": cos_i,
        }
