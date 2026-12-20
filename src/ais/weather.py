"""Cross-month GFS weather loading and vessel-relative wind projection.

Provides deterministic weather grid loading from the monthly NOAA GFS
shapefiles, including the trailing 2 slots from the preceding calendar month
so backward-only as-of joins at month boundaries and 3-hour barometric tendency
(``dprmsl_3h``) at 00:00 UTC on day 1 have valid data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shapefile

from ais.config import EXTERNAL, GFS_TOLERANCE_MS

MONTH_ABBR: dict[int, str] = {
    1: "jan", 2: "feb", 3: "mar", 4: "apr", 5: "may", 6: "jun",
    7: "jul", 8: "aug", 9: "sep", 10: "oct", 11: "nov", 12: "dec",
}

GFS_STEP_MS: int = 10_800_000  # exact 3-hour GFS cadence (ms)

_MONTHLY_COLUMNS: list[str] = [
    "point_id", "t_ms", "lon_r", "lat_r",
    "tmp_c", "wspd", "ugrd", "vgrd", "gust",
    "prmsl", "rh", "apcp", "vis_km",
]
_WITH_TENDENCY_COLUMNS: list[str] = [
    "point_id", "t_ms", "lon_r", "lat_r",
    "tmp_c", "wspd", "ugrd", "vgrd", "gust",
    "prmsl", "dprmsl_3h", "rh", "apcp", "vis_km",
]


def weather_path(year: int, month: int) -> Path:
    """Return the path of a monthly GFS shapefile under ``EXTERNAL/weather``."""
    m = int(month)
    if m not in MONTH_ABBR:
        raise ValueError(f"month must be in 1..12, got {month!r}")
    abbr = MONTH_ABBR[m]
    y = int(year)
    return (
        EXTERNAL / "weather" / "noaa_weather" / str(y) / abbr
        / f"noaa_weather_{abbr}{y}_v2.shp"
    )


def _assign_deterministic_point_ids(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign deterministic ``point_id`` sorted by ``(lon_r, lat_r)``."""
    points_df = (
        df[["lon_r", "lat_r"]]
        .drop_duplicates()
        .sort_values(["lon_r", "lat_r"], kind="mergesort")
        .reset_index(drop=True)
    )
    points_df["point_id"] = np.arange(len(points_df), dtype=np.int64)
    points_df = points_df[["point_id", "lon_r", "lat_r"]]

    clean_df = df.drop(columns=["point_id"], errors="ignore").merge(
        points_df, on=["lon_r", "lat_r"], how="left", validate="many_to_one"
    )
    clean_df["point_id"] = clean_df["point_id"].astype("int64")
    return clean_df, points_df


def load_monthly_weather(year: int, month: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one monthly GFS shapefile into normalized records and grid points.

    Returns ``(wx_df, points_df)`` where ``points_df`` has columns
    ``['point_id', 'lon_r', 'lat_r']`` sorted deterministically by rounded
    ``(lon_r, lat_r)``. Missing ``GUST`` or ``VIS`` columns (e.g. ``VIS`` in
    2017 shapefiles) are filled with ``NaN``.
    """
    path = weather_path(year, month)
    reader = shapefile.Reader(str(path))
    fields = [f[0] for f in reader.fields[1:]]
    records = [
        rec.as_dict() if hasattr(rec, "as_dict") else dict(zip(fields, rec))
        for rec in reader.records()
    ]
    raw = pd.DataFrame(records)
    if raw.empty:
        raise ValueError(f"empty weather shapefile: {path}")

    required = ["timestamp_", "lon", "lat", "TMP", "WSPD", "UGRD", "VGRD", "PRMSL", "RH", "APCP"]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"weather shapefile {path} missing columns {missing}")

    n = len(raw)
    wx = pd.DataFrame({
        "t_ms": pd.to_numeric(raw["timestamp_"], errors="raise").astype("int64") * 1000,
        "lon_r": pd.to_numeric(raw["lon"], errors="raise").round(4).astype("float64"),
        "lat_r": pd.to_numeric(raw["lat"], errors="raise").round(4).astype("float64"),
        "tmp_c": (pd.to_numeric(raw["TMP"], errors="coerce") - 273.15).astype("float64"),
        "wspd": pd.to_numeric(raw["WSPD"], errors="coerce").astype("float64"),
        "ugrd": pd.to_numeric(raw["UGRD"], errors="coerce").astype("float64"),
        "vgrd": pd.to_numeric(raw["VGRD"], errors="coerce").astype("float64"),
        "gust": (
            pd.to_numeric(raw["GUST"], errors="coerce").astype("float64")
            if "GUST" in raw.columns
            else np.full(n, np.nan, dtype=np.float64)
        ),
        "prmsl": pd.to_numeric(raw["PRMSL"], errors="coerce").astype("float64"),
        "rh": pd.to_numeric(raw["RH"], errors="coerce").astype("float64"),
        "apcp": pd.to_numeric(raw["APCP"], errors="coerce").astype("float64"),
        "vis_km": (
            (pd.to_numeric(raw["VIS"], errors="coerce") / 1000.0).astype("float64")
            if "VIS" in raw.columns
            else np.full(n, np.nan, dtype=np.float64)
        ),
    })

    wx, points_df = _assign_deterministic_point_ids(wx)
    wx = (
        wx.sort_values(["point_id", "t_ms"], kind="mergesort")
        .drop_duplicates(["point_id", "t_ms"], keep="last")
        .reset_index(drop=True)
    )
    return wx[_MONTHLY_COLUMNS], points_df


def load_weather_with_prev_tail(
    year: int, month: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load monthly GFS weather prepended with the previous month's final 2 slots.

    Prepending the previous calendar month's final two 3-hour slots (when that
    shapefile exists) ensures backward-only as-of joins at ``00:00-02:59 UTC``
    and 3-hour barometric tendency ``dprmsl_3h`` at ``00:00 UTC`` on day 1 have
    valid values.
    """
    y, m = int(year), int(month)
    cur_wx, _ = load_monthly_weather(y, m)

    prev_y, prev_m = (y - 1, 12) if m == 1 else (y, m - 1)
    prev_path = weather_path(prev_y, prev_m)
    if prev_path.is_file():
        prev_wx, _ = load_monthly_weather(prev_y, prev_m)
        tail_ts = np.sort(prev_wx["t_ms"].unique())[-2:]
        prev_tail = prev_wx[prev_wx["t_ms"].isin(tail_ts)]
        wx = pd.concat([prev_tail, cur_wx], ignore_index=True)
    else:
        wx = cur_wx.copy()

    wx, points_df = _assign_deterministic_point_ids(wx)
    wx = (
        wx.sort_values(["point_id", "t_ms"], kind="mergesort")
        .drop_duplicates(["point_id", "t_ms"], keep="last")
        .reset_index(drop=True)
    )

    dt_ms = wx.groupby("point_id", sort=False)["t_ms"].diff()
    dprmsl = wx.groupby("point_id", sort=False)["prmsl"].diff()
    wx["dprmsl_3h"] = np.where(dt_ms == GFS_STEP_MS, dprmsl, np.nan).astype("float64")
    return wx[_WITH_TENDENCY_COLUMNS], points_df


def project_wind_to_course(
    ugrd: Any,
    vgrd: Any,
    course_deg: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Project GFS wind ``(ugrd, vgrd)`` onto vessel course (deg CW from North).

    Wind blows toward ``(east=ugrd, north=vgrd)``. Returns
    ``(headwind_ms, crosswind_ms)`` where positive ``headwind_ms`` opposes
    forward motion and positive ``crosswind_ms`` blows toward starboard. Rows
    with ``NaN`` (or non-finite) ``course_deg`` return ``NaN``.
    """
    u = np.asarray(ugrd, dtype=np.float64)
    v = np.asarray(vgrd, dtype=np.float64)
    c = np.asarray(course_deg, dtype=np.float64)

    with np.errstate(invalid="ignore"):
        theta = np.radians(c)
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        tailwind_ms = u * sin_t + v * cos_t
        headwind_ms = -tailwind_ms
        crosswind_ms = u * cos_t - v * sin_t

    invalid = ~np.isfinite(c) | ~np.isfinite(u) | ~np.isfinite(v)
    if np.ndim(headwind_ms) == 0:
        if bool(invalid):
            return (
                np.asarray(np.nan, dtype=np.float64),
                np.asarray(np.nan, dtype=np.float64),
            )
        return headwind_ms, crosswind_ms

    headwind_ms = np.where(invalid, np.nan, headwind_ms).astype(np.float64)
    crosswind_ms = np.where(invalid, np.nan, crosswind_ms).astype(np.float64)
    return headwind_ms, crosswind_ms


__all__ = [
    "GFS_STEP_MS",
    "GFS_TOLERANCE_MS",
    "MONTH_ABBR",
    "load_monthly_weather",
    "load_weather_with_prev_tail",
    "project_wind_to_course",
    "weather_path",
]
