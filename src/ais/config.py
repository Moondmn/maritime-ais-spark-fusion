"""Central paths, constants and feature-set definitions for the AIS project.

The project root is discovered by walking upward from this file (and then
the current working directory) until a directory containing ``pyproject.toml``
is found.  Setting the ``AIS_ROOT`` environment variable overrides discovery,
which keeps the same code usable from another checkout or a hosted notebook.

Everything that downstream stages need to agree on lives here: the study
bounding box, segmentation rules, prediction horizons, guide days, speed cap,
random seed, GFS tolerance and the feature-set ablation definitions.
"""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Return the project root directory.

    ``AIS_ROOT`` wins when set.  Otherwise walk up from this module's location
    first (so direct script execution works from any cwd) and then from cwd.
    """
    override = os.environ.get("AIS_ROOT")
    if override:
        return Path(override).expanduser().resolve()

    starts: list[Path] = [Path(__file__).resolve()]
    try:
        starts.append(Path.cwd().resolve())
    except OSError:
        pass

    seen: set[Path] = set()
    for start in starts:
        here = start if start.is_dir() else start.parent
        for candidate in (here, *here.parents):
            if candidate in seen:
                continue
            seen.add(candidate)
            if (candidate / "pyproject.toml").is_file():
                return candidate

    raise RuntimeError(
        "project root not found: no ancestor contains pyproject.toml; "
        "set the AIS_ROOT environment variable instead"
    )


ROOT = project_root()
PROJECT_ROOT = ROOT  # alias for callers that prefer the explicit name

DATA = ROOT / "data"
RAW = DATA / "raw"
EXTERNAL = DATA / "external"
WORK = DATA / "work"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"

# Read-only reference artifacts from the original guide experiment.
GUIDE = DATA / "guide"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

# ---------------------------------------------------------------------------
# Dataset / experiment constants
# ---------------------------------------------------------------------------
YEAR = 2017
# Whole consecutive days: May trains, June validates, July tests.
GUIDE_DAYS = {5: (10, 11), 6: (5, 6), 7: (5, 6)}
BBOX = {"lon": (22.99, 24.03), "lat": (37.44, 38.05)}
SEGMENT_GAP_S = 600            # a gap strictly greater than this starts a segment
MIN_SEGMENT_MSGS = 5
HORIZONS_S = (900, 1800, 3600)  # 15, 30 and 60 minutes
HORIZON_LABELS = {900: "p900", 1800: "p1800", 3600: "p3600"}
SPEED_CAP_KN = 60.0
GUIDE_SPEED_CAP_KN = SPEED_CAP_KN  # compatibility with old config name
SEED = 42
RANDOM_SEED = SEED
TARGET_TOLERANCE_S = 60        # forward-only target matching tolerance
TARGET_TOLERANCE_MS = TARGET_TOLERANCE_S * 1000
GFS_TOLERANCE_S = 3 * 3600     # one full 3-hour GFS cadence, backward-only
GFS_TOLERANCE_H = 3
GFS_TOLERANCE_MS = GFS_TOLERANCE_S * 1000
CADENCE_TOLERANCE_MS = GFS_TOLERANCE_MS
ZENODO_RECORD = "6323416"

# Manifest and raw files (offline verification; the PDF listed in the Zenodo
# manifest is not part of the copied raw zip set).
MANIFEST_PATH = RAW / "_zenodo_manifest.json"

# Raw zip names that must exist and match the Zenodo manifest MD5 checksums.
RAW_ZIP_NAMES = (
    "ais_static.zip",
    "geodata.zip",
    "noaa_weather.zip",
    "unipi_ais_dynamic_2017.zip",
    "unipi_ais_dynamic_2018.zip",
    "unipi_ais_dynamic_2019.zip",
    "unipi_ais_dynamic_synopses.zip",
)

# ---------------------------------------------------------------------------
# Feature sets shared with downstream ablation models
# ---------------------------------------------------------------------------
SETS: dict[str, list[str]] = {
    "A": [
        "speed", "course", "heading", "dlat", "dlon", "dspeed", "dcourse",
        "dt_prev", "speed_roll5", "msg_idx", "hour", "lat", "lon",
    ],
    "B": ["shiptype"],
    "C": ["dist_nearest_harbour_km", "in_territorial_waters"],
    "D": ["tmp_c", "wspd", "ugrd", "vgrd", "rh", "prmsl", "apcp"],
}
SETS["E"] = SETS["A"] + SETS["B"] + SETS["C"] + SETS["D"]


def set_features(name: str) -> list[str]:
    """Return the ordered feature list for ablation set ``name``.

    A is AIS kinematics only; B/C/D add vessel type, geography and weather
    columns respectively on top of A; E is all groups together.  A fresh list
    is returned so callers cannot mutate :data:`SETS`.
    """
    key = str(name).strip().upper()
    if key == "A" or key == "E":
        return list(SETS[key])
    if key in ("B", "C", "D"):
        return list(SETS["A"]) + list(SETS[key])
    raise KeyError(f"unknown feature set {name!r}; expected one of A, B, C, D, E")


# ---------------------------------------------------------------------------
# Work-tree paths
# ---------------------------------------------------------------------------
WORK_RAW = WORK / "raw"
WORK_CLEAN = WORK / "clean"
WORK_FUSED = WORK / "fused"
WORK_SAMPLES = WORK / "samples"

SUBSET_PATH = WORK_RAW / "subset.parquet"
CLEAN_PATH = WORK_CLEAN / "clean.parquet"
FUSED_PATH = WORK_FUSED / "fused.parquet"


def samples_path() -> Path:
    """Canonical path of the feature/target samples table."""
    return WORK_SAMPLES / "samples.parquet"


def staging_paths() -> dict[str, Path]:
    """All pipeline work-tree artifact paths keyed by stage name."""
    return {
        "subset": SUBSET_PATH,
        "clean": CLEAN_PATH,
        "fuse": FUSED_PATH,
        "samples": samples_path(),
    }
