"""Uniform 3-minute trajectory resampling and split-specific sampling for AIS v2.

Transforms variable-cadence fused segments into an exact 180-second UTC grid
without interpolating across gaps > 10 minutes, computes contiguous grid-step
kinematics, local Europe/Athens cyclical time features, strict window-validity
flags, dead-reckoning residual targets, and provides training-only adaptive
kinematic sampling vs. uniform non-overlapping test sampling.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ais import config

KM_PER_DEG = 111.32
M_PER_DEG = 111320.0
KN_TO_MS = 1852.0 / 3600.0

_BACKWARD_STATIC_GEO_WEATHER_COLS: tuple[str, ...] = (
    "vessel_id",
    "segment_id",
    "year",
    "month",
    "shiptype",
    "shiptype_group",
    "is_greek_flag",
    "dist_nearest_harbour_km",
    "nearest_harbour",
    "nearest_harbour_type",
    "harbour_rel_sin",
    "harbour_rel_cos",
    "in_piraeus_port",
    "dist_nearest_island_km",
    "island_rel_sin",
    "island_rel_cos",
    "tmp_c",
    "wspd",
    "ugrd",
    "vgrd",
    "gust",
    "prmsl",
    "dprmsl_3h",
    "rh",
    "apcp",
    "vis_km",
    "_wx_t_ms",
)

_INT_FILL_DEFAULTS: dict[str, int] = {
    "shiptype_group": 0,
    "is_greek_flag": 0,
    "nearest_harbour_type": -1,
    "in_piraeus_port": 0,
    "_wx_t_ms": -1,
    "is_maneuver": 0,
    "valid_hist": 0,
    "valid_p900": 0,
    "valid_p1800": 0,
    "valid_p3600": 0,
}


def wrap_angle_diff_deg(prev_deg, curr_deg) -> np.ndarray:
    """Return signed angular difference ``curr - prev`` wrapped into ``(-180, 180]``.

    Exact half-turns (e.g. ``180 -> 0`` or ``0 -> 180``) resolve to ``+180.0``.
    Non-finite inputs are preserved as ``NaN``.
    """
    prev = np.asarray(prev_deg, dtype=np.float64)
    curr = np.asarray(curr_deg, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        diff = (curr - prev + 180.0) % 360.0 - 180.0
    diff = np.where(diff <= -180.0, 180.0, diff)
    invalid = ~(np.isfinite(prev) & np.isfinite(curr))
    if np.any(invalid):
        diff = np.where(invalid, np.nan, diff)
    return diff


def circular_interp_deg(t_grid, t_src, angle_deg) -> np.ndarray:
    """Interpolate degree angles via ``np.interp`` on ``sin`` and ``cos``.

    Returns angles in ``[0, 360)``, or all-NaN when no valid finite source
    points exist.
    """
    tg = np.asarray(t_grid, dtype=np.float64)
    ts = np.asarray(t_src, dtype=np.float64)
    ang = np.asarray(angle_deg, dtype=np.float64)

    valid = np.isfinite(ts) & np.isfinite(ang)
    if not np.any(valid):
        return np.full(tg.shape, np.nan, dtype=np.float64)

    tv = ts[valid]
    av = ang[valid]
    if tv.size > 1 and np.any(np.diff(tv) < 0):
        order = np.argsort(tv, kind="mergesort")
        tv = tv[order]
        av = av[order]

    t_ref = tv[0]
    rad = np.radians(av)
    sin_i = np.interp(tg - t_ref, tv - t_ref, np.sin(rad))
    cos_i = np.interp(tg - t_ref, tv - t_ref, np.cos(rad))
    out = np.degrees(np.arctan2(sin_i, cos_i)) % 360.0
    return np.where(out >= 360.0, 0.0, out)


def _empty_resampled_df() -> pd.DataFrame:
    """Return an empty DataFrame conforming to ``RESAMPLED_COLUMNS`` and dtypes."""
    cols = {
        col: pd.Series(dtype=dtype)
        for col, dtype in config.RESAMPLED_DTYPES.items()
    }
    return pd.DataFrame(cols)[config.RESAMPLED_COLUMNS]


def _bracketing_gap_ok(
    t_query: np.ndarray, t_valid: np.ndarray, max_gap_ms: int
) -> np.ndarray:
    """Return True where ``t_query`` is hit or bracketed in ``t_valid`` within ``max_gap_ms``."""
    n_src = len(t_valid)
    if n_src == 0:
        return np.zeros(len(t_query), dtype=bool)
    idx = np.searchsorted(t_valid, t_query, side="right") - 1
    in_bounds = idx >= 0
    idx_safe = np.maximum(idx, 0)
    exact = in_bounds & (t_valid[idx_safe] == t_query)
    has_right = in_bounds & ((idx + 1) < n_src)
    idx_next = np.minimum(idx_safe + 1, n_src - 1)
    gap_ok = has_right & ((t_valid[idx_next] - t_valid[idx_safe]) <= max_gap_ms)
    return exact | gap_ok


def _interp_linear_with_gap(
    t_kept: np.ndarray, t_src: np.ndarray, values: np.ndarray, max_gap_ms: int
) -> np.ndarray:
    """Linearly interpolate ``values`` onto ``t_kept``, leaving gaps > ``max_gap_ms`` as NaN."""
    vals = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(vals)
    if not np.any(valid):
        return np.full(len(t_kept), np.nan, dtype=np.float64)
    tv = t_src[valid]
    vv = vals[valid]
    out = np.interp(
        (t_kept - tv[0]).astype(np.float64),
        (tv - tv[0]).astype(np.float64),
        vv,
    )
    ok = _bracketing_gap_ok(t_kept, tv, max_gap_ms)
    out[~ok] = np.nan
    return out


def _interp_circular_with_gap(
    t_kept: np.ndarray, t_src: np.ndarray, values: np.ndarray, max_gap_ms: int
) -> np.ndarray:
    """Circularly interpolate degree angles onto ``t_kept``, masking gaps > ``max_gap_ms``."""
    vals = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(vals)
    if not np.any(valid):
        return np.full(len(t_kept), np.nan, dtype=np.float64)
    tv = t_src[valid]
    vv = vals[valid]
    out = circular_interp_deg(
        (t_kept - tv[0]).astype(np.float64),
        (tv - tv[0]).astype(np.float64),
        vv,
    )
    ok = _bracketing_gap_ok(t_kept, tv, max_gap_ms)
    out[~ok] = np.nan
    return out


def _rolling_mean_subruns(
    values: np.ndarray, contig: np.ndarray, window: int = 5
) -> np.ndarray:
    """Compute trailing rolling mean reset at every non-contiguous grid step."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    starts = np.flatnonzero(~contig)
    ends = np.append(starts[1:], n)
    for s, e in zip(starts, ends):
        out[s:e] = (
            pd.Series(values[s:e])
            .rolling(window, min_periods=1)
            .mean()
            .to_numpy(dtype=np.float64)
        )
    return out


def _dead_reckon_and_residual(
    lat: np.ndarray,
    lon: np.ndarray,
    speed: np.ndarray,
    course: np.ndarray,
    fut_lat: np.ndarray,
    fut_lon: np.ndarray,
    horizon_s: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute flat-earth dead-reckoning position and (north, east) residual in km."""
    spd = np.where(np.isfinite(speed), speed, 0.0)
    crs = np.where(np.isfinite(course), course, 0.0)
    dist_m = spd * KN_TO_MS * float(horizon_s)
    theta = np.radians(crs)
    north_m = dist_m * np.cos(theta)
    east_m = dist_m * np.sin(theta)
    cos_lat = np.cos(np.radians(lat))
    dr_lat = lat + north_m / M_PER_DEG
    dr_lon = lon + east_m / (M_PER_DEG * cos_lat)
    res_north_km = (fut_lat - dr_lat) * KM_PER_DEG
    res_east_km = (fut_lon - dr_lon) * KM_PER_DEG * cos_lat
    return dr_lat, dr_lon, res_north_km, res_east_km


def resample_segment_pdf(pdf: pd.DataFrame) -> pd.DataFrame:
    """Resample one fused AIS segment onto a strict 3-minute UTC grid.

    Preserves gaps strictly larger than ``MAX_INTERP_GAP_S`` (600 s), derives
    contiguous grid-step kinematics, ``Europe/Athens`` cyclical time features,
    10-step history and horizon validity flags, and dead-reckoning targets.
    """
    if pdf.empty:
        return _empty_resampled_df()

    if not pdf["t"].is_monotonic_increasing:
        pdf = pdf.sort_values("t", kind="mergesort")

    t_src = pdf["t"].to_numpy(dtype=np.int64)
    step_ms = int(config.RESAMPLE_STEP_MS)
    step_s = int(config.RESAMPLE_STEP_S)
    max_gap_ms = int(config.MAX_INTERP_GAP_S) * 1000

    t_min = int(t_src[0])
    t_max = int(t_src[-1])
    t_start = -((-t_min) // step_ms) * step_ms
    t_end = (t_max // step_ms) * step_ms
    if t_start > t_end:
        return _empty_resampled_df()

    t_grid = np.arange(t_start, t_end + 1, step_ms, dtype=np.int64)
    keep_grid = _bracketing_gap_ok(t_grid, t_src, max_gap_ms)
    t_kept = t_grid[keep_grid]
    n = len(t_kept)
    if n == 0:
        return _empty_resampled_df()

    # Nearest-backward raw message index for static, geography, and weather fields
    bw_idx = np.searchsorted(t_src, t_kept, side="right") - 1

    data: dict[str, object] = {}
    data["t"] = t_kept
    data["step_idx"] = ((t_kept - t_grid[0]) // step_ms).astype(np.int32)

    for col in _BACKWARD_STATIC_GEO_WEATHER_COLS:
        data[col] = pdf[col].to_numpy()[bw_idx]

    # Interpolated state variables
    lat = _interp_linear_with_gap(t_kept, t_src, pdf["lat"].to_numpy(), max_gap_ms)
    lon = _interp_linear_with_gap(t_kept, t_src, pdf["lon"].to_numpy(), max_gap_ms)
    speed = _interp_linear_with_gap(t_kept, t_src, pdf["speed"].to_numpy(), max_gap_ms)
    course = _interp_circular_with_gap(t_kept, t_src, pdf["course"].to_numpy(), max_gap_ms)
    heading = _interp_circular_with_gap(t_kept, t_src, pdf["heading"].to_numpy(), max_gap_ms)

    data["lat"] = lat
    data["lon"] = lon
    data["speed"] = speed
    data["course"] = course
    data["heading"] = heading

    course_rad = np.radians(course)
    heading_rad = np.radians(heading)
    data["sin_course"] = np.sin(course_rad)
    data["cos_course"] = np.cos(course_rad)
    data["sin_heading"] = np.sin(heading_rad)
    data["cos_heading"] = np.cos(heading_rad)

    # Recompute vessel-relative wind from interpolated course and backward (ugrd, vgrd)
    ugrd = np.asarray(data["ugrd"], dtype=np.float64)
    vgrd = np.asarray(data["vgrd"], dtype=np.float64)
    data["headwind_ms"] = -(ugrd * np.sin(course_rad) + vgrd * np.cos(course_rad))
    data["crosswind_ms"] = ugrd * np.cos(course_rad) - vgrd * np.sin(course_rad)

    # Contiguous grid-step kinematics (NaN at row 0 and immediately after any gap > 180 s)
    contig = np.zeros(n, dtype=bool)
    if n > 1:
        contig[1:] = (t_kept[1:] - t_kept[:-1]) == step_ms

    dlat_km = np.full(n, np.nan, dtype=np.float64)
    dlon_km = np.full(n, np.nan, dtype=np.float64)
    emp_speed_kn = np.full(n, np.nan, dtype=np.float64)
    dspeed_kn = np.full(n, np.nan, dtype=np.float64)
    dcourse_deg_wrapped = np.full(n, np.nan, dtype=np.float64)

    if n > 1:
        c_idx = np.flatnonzero(contig)
        if c_idx.size > 0:
            p_idx = c_idx - 1
            dlat_c = (lat[c_idx] - lat[p_idx]) * KM_PER_DEG
            dlon_c = (
                (lon[c_idx] - lon[p_idx])
                * KM_PER_DEG
                * np.cos(np.radians(lat[c_idx]))
            )
            dlat_km[c_idx] = dlat_c
            dlon_km[c_idx] = dlon_c
            emp_speed_kn[c_idx] = (
                np.hypot(dlat_c, dlon_c) * 1000.0 / float(step_s) * 3600.0 / 1852.0
            )
            dspeed_kn[c_idx] = speed[c_idx] - speed[p_idx]
            dcourse_deg_wrapped[c_idx] = wrap_angle_diff_deg(
                course[p_idx], course[c_idx]
            )

    speed_roll5 = _rolling_mean_subruns(speed, contig, window=5)
    turn_rate_roll5 = _rolling_mean_subruns(np.abs(dcourse_deg_wrapped), contig, window=5)

    data["dlat_km"] = dlat_km
    data["dlon_km"] = dlon_km
    data["emp_speed_kn"] = emp_speed_kn
    data["dspeed_kn"] = dspeed_kn
    data["dcourse_deg_wrapped"] = dcourse_deg_wrapped
    data["speed_roll5"] = speed_roll5
    data["turn_rate_roll5"] = turn_rate_roll5

    # Local Europe/Athens cyclical time features
    dt_local = pd.to_datetime(t_kept, unit="ms", utc=True).tz_convert(config.LOCAL_TZ)
    hour_frac = dt_local.hour.to_numpy(dtype=np.float64) + (
        dt_local.minute.to_numpy(dtype=np.float64) / 60.0
    )
    dow = dt_local.dayofweek.to_numpy(dtype=np.float64)
    hour_ang = 2.0 * np.pi * hour_frac / 24.0
    dow_ang = 2.0 * np.pi * dow / 7.0
    data["sin_hour_local"] = np.sin(hour_ang)
    data["cos_hour_local"] = np.cos(hour_ang)
    data["sin_dow_local"] = np.sin(dow_ang)
    data["cos_dow_local"] = np.cos(dow_ang)

    # Maneuver flag (strictly for moving vessels so berthed GPS course flicker is excluded)
    with np.errstate(invalid="ignore"):
        maneuver = (speed > 0.5) & (
            (np.abs(dcourse_deg_wrapped) > 10.0)
            | (np.abs(dspeed_kn) > 1.0)
            | (turn_rate_roll5 > 5.0)
        )
    data["is_maneuver"] = maneuver.astype(np.int8)

    # Strict 10-step contiguous history validity
    step_idx = np.asarray(data["step_idx"], dtype=np.int32)
    hist_span = int(config.HISTORY_STEPS) - 1
    valid_hist = np.zeros(n, dtype=np.int8)
    if n >= int(config.HISTORY_STEPS):
        valid_hist[hist_span:] = (
            (step_idx[hist_span:] - step_idx[: n - hist_span]) == hist_span
        ).astype(np.int8)
    data["valid_hist"] = valid_hist

    # Horizon targets, validity flags, and dead-reckoning residuals
    for h_label, h_steps in config.HORIZON_STEPS.items():
        target_steps = step_idx + int(h_steps)
        pos = np.searchsorted(step_idx, target_steps)
        pos_safe = np.minimum(pos, n - 1)
        found = (pos < n) & (step_idx[pos_safe] == target_steps)

        fut_lat = np.full(n, np.nan, dtype=np.float64)
        fut_lon = np.full(n, np.nan, dtype=np.float64)
        fut_lat[found] = lat[pos_safe[found]]
        fut_lon[found] = lon[pos_safe[found]]

        dr_lat, dr_lon, res_n_km, res_e_km = _dead_reckon_and_residual(
            lat, lon, speed, course, fut_lat, fut_lon, int(h_steps) * step_s
        )
        data[f"valid_{h_label}"] = ((valid_hist == 1) & found).astype(np.int8)
        data[f"{h_label}_lat"] = fut_lat
        data[f"{h_label}_lon"] = fut_lon
        data[f"dr_{h_label}_lat"] = dr_lat
        data[f"dr_{h_label}_lon"] = dr_lon
        data[f"res_{h_label}_north_km"] = res_n_km
        data[f"res_{h_label}_east_km"] = res_e_km

    out = pd.DataFrame(data)[config.RESAMPLED_COLUMNS]
    for col, dtype in config.RESAMPLED_DTYPES.items():
        if col in _INT_FILL_DEFAULTS and out[col].isna().any():
            out[col] = out[col].fillna(_INT_FILL_DEFAULTS[col])
        if str(out[col].dtype) != dtype:
            out[col] = out[col].astype(dtype)
    return out


def adaptive_sample_train(
    df: pd.DataFrame,
    keep_rates: dict[str, float] | None = None,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Training-only adaptive kinematic sampling by maneuver and motion state.

    Keeps ``100%`` of maneuver rows, ``~50%`` of straight-moving rows
    (``speed > 0.5`` kn), and ``~10%`` of berthed/slow rows (``speed <= 0.5`` kn)
    by default.
    """
    if df.empty:
        return df.copy()

    rates = dict(config.ADAPTIVE_KEEP_RATES if keep_rates is None else keep_rates)
    speed = df["speed"].to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore"):
        is_maneuver = (df["is_maneuver"].to_numpy(dtype=np.int8) == 1) & (speed > 0.5)
        is_moving = (~is_maneuver) & (speed > 0.5)

    keep_prob = np.where(
        is_maneuver,
        float(rates.get("maneuver", 1.0)),
        np.where(
            is_moving,
            float(rates.get("straight_moving", 0.5)),
            float(rates.get("berthed", 0.1)),
        ),
    )
    rng = np.random.default_rng(seed)
    keep = rng.random(len(df)) < keep_prob
    return df.loc[keep].reset_index(drop=True)


def uniform_sample_train(
    df: pd.DataFrame,
    stride_steps: int = 1,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Uniformly subsample training rows by ``step_idx % stride_steps == 0``."""
    del seed  # deterministic stride sampling; kept for uniform API parity
    stride = int(stride_steps)
    if stride < 1:
        raise ValueError(f"stride_steps must be >= 1, got {stride_steps}")
    if df.empty:
        return df.copy()
    mask = (df["step_idx"].to_numpy(dtype=np.int64) % stride) == 0
    return df.loc[mask].reset_index(drop=True)


def uniform_sample_test(
    df: pd.DataFrame,
    stride_steps: int = config.TEST_STRIDE_STEPS,
) -> pd.DataFrame:
    """Return non-overlapping test rows where ``step_idx % stride_steps == 0``.

    Sorted by ``['segment_id', 'step_idx']``.
    """
    stride = int(stride_steps)
    if stride < 1:
        raise ValueError(f"stride_steps must be >= 1, got {stride_steps}")
    if df.empty:
        return df.copy()
    mask = (df["step_idx"].to_numpy(dtype=np.int64) % stride) == 0
    return (
        df.loc[mask]
        .sort_values(["segment_id", "step_idx"], kind="mergesort")
        .reset_index(drop=True)
    )
