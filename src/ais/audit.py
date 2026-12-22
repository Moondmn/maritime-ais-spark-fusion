"""DuckDB/PyArrow invariant audit for a resampled Parquet month partition."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def audit_resampled_partition(part_dir: Path) -> dict:
    """Fast DuckDB/PyArrow audit on one written month partition."""
    import duckdb

    con = duckdb.connect()
    try:
        glob_path = str(part_dir / "*.parquet").replace("'", "''")
        q = f"""
            SELECT
                COUNT(*) AS rows,
                COUNT(DISTINCT vessel_id) AS vessels,
                COUNT(DISTINCT segment_id) AS segments,
                MAX(speed) AS max_speed,
                MIN(speed) AS min_speed,
                SUM(CASE WHEN speed = 60.0 THEN 1 ELSE 0 END) AS n_speed_60,
                SUM(CASE WHEN speed IS NULL THEN 1 ELSE 0 END) AS n_speed_null,
                MAX(ABS(dcourse_deg_wrapped)) AS max_abs_dcourse,
                STDDEV(dist_nearest_island_km) AS std_island_km,
                STDDEV(dist_nearest_harbour_km) AS std_harbour_km,
                AVG(in_piraeus_port) AS pct_piraeus_port,
                AVG(CASE WHEN vis_km IS NOT NULL THEN 1.0 ELSE 0.0 END) AS vis_cov,
                AVG(CASE WHEN gust IS NOT NULL THEN 1.0 ELSE 0.0 END) AS gust_cov,
                MIN(t - _wx_t_ms) AS min_wx_age_ms,
                MAX(t - _wx_t_ms) AS max_wx_age_ms,
                SUM(valid_hist) AS n_valid_hist,
                SUM(valid_p900) AS n_valid_p900,
                SUM(valid_p1800) AS n_valid_p1800,
                SUM(valid_p3600) AS n_valid_p3600,
                SUM(CASE WHEN valid_p3600 = 1 AND speed > 0.5 THEN 1 ELSE 0 END) AS n_p3600_underway,
                SUM(is_maneuver) AS n_maneuver
            FROM read_parquet('{glob_path}')
        """
        row = con.execute(q).fetchone()
        cols = [d[0] for d in con.description]
        d = dict(zip(cols, row))
        for k, v in list(d.items()):
            if isinstance(v, (np.generic,)):
                d[k] = v.item()
            elif isinstance(v, float) and not np.isfinite(v):
                d[k] = None
        return d
    finally:
        con.close()
