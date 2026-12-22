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
from dataclasses import dataclass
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

# ---------------------------------------------------------------------------
# Dataset / experiment constants
# ---------------------------------------------------------------------------
BBOX = {"lon": (22.99, 24.03), "lat": (37.44, 38.05)}
SEED = 42
GFS_TOLERANCE_S = 3 * 3600     # one full 3-hour GFS cadence, backward-only
GFS_TOLERANCE_MS = GFS_TOLERANCE_S * 1000
ZENODO_RECORD = "6323416"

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
# Multi-Season / Multi-Year Architecture Contracts
# ---------------------------------------------------------------------------
WORK_V2 = DATA / "work"
WORK_V2_CLEAN = WORK_V2 / "clean"
WORK_V2_RESAMPLED = WORK_V2 / "resampled"

@dataclass(frozen=True)
class ProfileConfig:
    """Temporal splits and row caps for one named run profile."""

    name: str
    train: tuple[tuple[int, int], ...]
    val: tuple[tuple[int, int], ...]
    test: tuple[tuple[int, int], ...]
    lgb_cap: int | None
    spark_cap: int | None
    dl_cap: int | None
    dl_epochs: int
    events_caps: tuple[int | None, int | None, int | None]

    def split(self) -> dict[str, tuple[tuple[int, int], ...]]:
        return {"train": self.train, "val": self.val, "test": self.test}

    def split_labels(self) -> dict[str, list[str]]:
        return {
            key: [f"{year}-{month:02d}" for year, month in months]
            for key, months in self.split().items()
        }

    def months(self) -> list[tuple[int, int]]:
        return sorted(set(self.train + self.val + self.test))


# Run profiles: temporal splits (zero overlap between train, val, and test)
PROFILES: dict[str, ProfileConfig] = {
    "dev_local": ProfileConfig(
        name="dev_local",
        train=((2018, 1), (2018, 6)),
        val=((2018, 7),),
        test=((2018, 8),),
        lgb_cap=400_000,
        spark_cap=150_000,
        dl_cap=350_000,
        dl_epochs=12,
        events_caps=(60_000, 40_000, 40_000),
    ),
    "full_16m": ProfileConfig(
        name="full_16m",
        train=tuple((2018, m) for m in range(1, 11)),
        val=((2018, 11), (2018, 12)),
        test=((2019, 1), (2019, 4), (2019, 7), (2019, 10)),
        lgb_cap=1_500_000,
        spark_cap=250_000,
        dl_cap=1_000_000,
        dl_epochs=15,
        events_caps=(250_000, 150_000, 150_000),
    ),
    "full_31m": ProfileConfig(
        name="full_31m",
        train=tuple((2017, m) for m in range(5, 13)) + tuple((2018, m) for m in range(1, 11)),
        val=((2018, 11), (2018, 12)),
        test=tuple((2019, m) for m in range(1, 13) if m != 6),
        lgb_cap=None,
        spark_cap=1_000_000,
        dl_cap=None,
        dl_epochs=15,
        events_caps=(1_000_000, 300_000, 300_000),
    ),
}

# Unified 3-minute uniform grid & kinematics validation constants
SEGMENT_GAP_S_V2 = 1800         # 30 min gap starts a new segment
MIN_SEGMENT_MSGS_V2 = 5
RESAMPLE_STEP_S = 180           # exact 3-minute uniform grid
RESAMPLE_STEP_MS = RESAMPLE_STEP_S * 1000
MAX_INTERP_GAP_S = 600          # never interpolate across raw gaps > 10 min
HISTORY_STEPS = 10              # 10 consecutive 3-min steps = exact 30-min history
HORIZON_STEPS: dict[str, int] = {"p900": 5, "p1800": 10, "p3600": 20}
HORIZONS_V2: list[tuple[str, int]] = [("p900", 15), ("p1800", 30), ("p3600", 60)]
TEST_STRIDE_STEPS = 10          # 30-min non-overlapping test windows
SPEED_MAX_VALID_KN = 50.0       # reject NULL/negative/>50 kn (incl. 102.2 sentinel)
EMPIRICAL_SPEED_MAX_KN = 50.0   # reject GPS teleport jumps >= 5 s with >50 kn
EMPIRICAL_SPEED_MIN_DT_S = 5.0
LOCAL_TZ = "Europe/Athens"
STATIC_UNIQUE_VESSELS = 6228    # verified from unipi_ais_static.csv

# Training-only adaptive kinematic sampling retention rates
ADAPTIVE_KEEP_RATES: dict[str, float] = {
    "maneuver": 1.0,
    "straight_moving": 0.5,
    "berthed": 0.1,
}

# Model hyperparameters shared across runners
LGB_V2_PARAMS: dict[str, object] = {
    "objective": "regression_l1",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 20,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "n_jobs": 8,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}

SPARK_GBT_V2_PARAMS: dict[str, object] = {
    "maxDepth": 5,
    "maxIter": 40,
    "seed": SEED,
}

LGB_EVENT_PARAMS: dict[str, object] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 20,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "n_jobs": 8,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}

# Categorical encodings
SHIPTYPE_GROUP_NAMES: dict[int, str] = {
    0: "unknown",
    1: "fishing",
    2: "tug_towing",
    3: "sailing",
    4: "pleasure",
    5: "hsc",
    6: "passenger",
    7: "cargo",
    8: "tanker",
    9: "other",
}
HARBOUR_TYPE_MAP: dict[str, int] = {"Port": 0, "Marine": 1, "Canal": 2}
HARBOUR_TYPE_NAMES: dict[int, str] = {0: "Port", 1: "Marine", 2: "Canal", -1: "unknown"}

# Canonical, non-confounded feature groups (NO doy, NO msg_idx, NO constant cols)
SETS_V2: dict[str, list[str]] = {
    "A": [
        "lat", "lon", "speed", "emp_speed_kn",
        "sin_course", "cos_course", "sin_heading", "cos_heading",
        "dlat_km", "dlon_km", "dspeed_kn", "dcourse_deg_wrapped",
        "speed_roll5", "turn_rate_roll5",
    ],
    "T": [
        "sin_hour_local", "cos_hour_local", "sin_dow_local", "cos_dow_local",
    ],
    "B": ["shiptype_group", "is_greek_flag"],
    "C": [
        "dist_nearest_harbour_km", "harbour_rel_sin", "harbour_rel_cos",
        "nearest_harbour_type", "in_piraeus_port",
        "dist_nearest_island_km", "island_rel_sin", "island_rel_cos",
    ],
    "D": [
        "tmp_c", "wspd", "gust", "headwind_ms", "crosswind_ms",
        "prmsl", "dprmsl_3h", "rh", "apcp", "vis_km",
    ],
}
FEATURE_SET_NAMES_V2: tuple[str, ...] = ("A", "A_T", "B", "C", "D", "E_nowx", "E")
CATEGORICAL_COLS_V2: list[str] = ["shiptype_group", "nearest_harbour_type"]


def set_features_v2(name: str) -> list[str]:
    """Return ordered feature list for additive ablation set ``name``.

    * ``A``      : pure AIS kinematics (14)
    * ``A_T``    : A + local Europe/Athens cyclical time (18)
    * ``B``      : A + vessel static metadata (16)
    * ``C``      : A + domain-engineered geography representation (22)
    * ``D``      : A + full-year GFS weather + vessel-relative wind (24)
    * ``E_nowx`` : A + T + B + C (28)
    * ``E``      : A + T + B + C + D (38)
    """
    key = str(name).strip()
    if key == "A":
        return list(SETS_V2["A"])
    if key in ("A_T", "AT"):
        return list(SETS_V2["A"]) + list(SETS_V2["T"])
    if key == "B":
        return list(SETS_V2["A"]) + list(SETS_V2["B"])
    if key == "C":
        return list(SETS_V2["A"]) + list(SETS_V2["C"])
    if key == "D":
        return list(SETS_V2["A"]) + list(SETS_V2["D"])
    if key in ("E_nowx", "E_NOWX"):
        return (
            list(SETS_V2["A"])
            + list(SETS_V2["T"])
            + list(SETS_V2["B"])
            + list(SETS_V2["C"])
        )
    if key == "E":
        return (
            list(SETS_V2["A"])
            + list(SETS_V2["T"])
            + list(SETS_V2["B"])
            + list(SETS_V2["C"])
            + list(SETS_V2["D"])
        )
    raise KeyError(
        f"unknown feature set {name!r}; expected one of {FEATURE_SET_NAMES_V2}"
    )


def map_shiptype_group(code) -> int:
    """Map an AIS numeric shiptype code to compact group id 0..9."""
    try:
        if code is None or (isinstance(code, float) and code != code):
            return 0
        v = int(round(float(code)))
    except (TypeError, ValueError):
        return 0
    if v <= 0:
        return 0
    if v == 30:
        return 1
    if v in (31, 32, 52):
        return 2
    if v == 36:
        return 3
    if v == 37:
        return 4
    if 40 <= v <= 49:
        return 5
    if 60 <= v <= 69:
        return 6
    if 70 <= v <= 79:
        return 7
    if 80 <= v <= 89:
        return 8
    return 9


# Frozen Parquet schema contracts for inter-module safety
FUSED_V2_COLUMNS: list[str] = [
    "t", "vessel_id", "segment_id", "year", "month",
    "lat", "lon", "speed", "course", "heading",
    "shiptype", "shiptype_group", "is_greek_flag",
    "dist_nearest_harbour_km", "nearest_harbour", "nearest_harbour_type",
    "harbour_rel_sin", "harbour_rel_cos", "in_piraeus_port",
    "dist_nearest_island_km", "island_rel_sin", "island_rel_cos",
    "tmp_c", "wspd", "ugrd", "vgrd", "gust", "headwind_ms", "crosswind_ms",
    "prmsl", "dprmsl_3h", "rh", "apcp", "vis_km", "_wx_t_ms",
]

RESAMPLED_DTYPES: dict[str, str] = {
    "t": "int64",
    "vessel_id": "string",
    "segment_id": "string",
    "year": "int32",
    "month": "int32",
    "step_idx": "int32",
    # Set A kinematics
    "lat": "float64",
    "lon": "float64",
    "speed": "float64",
    "emp_speed_kn": "float64",
    "course": "float64",
    "heading": "float64",
    "sin_course": "float64",
    "cos_course": "float64",
    "sin_heading": "float64",
    "cos_heading": "float64",
    "dlat_km": "float64",
    "dlon_km": "float64",
    "dspeed_kn": "float64",
    "dcourse_deg_wrapped": "float64",
    "speed_roll5": "float64",
    "turn_rate_roll5": "float64",
    # Set T local time (Europe/Athens)
    "sin_hour_local": "float64",
    "cos_hour_local": "float64",
    "sin_dow_local": "float64",
    "cos_dow_local": "float64",
    # Set B static
    "shiptype": "float64",
    "shiptype_group": "int16",
    "is_greek_flag": "int8",
    # Set C geography
    "dist_nearest_harbour_km": "float64",
    "nearest_harbour": "string",
    "nearest_harbour_type": "int8",
    "harbour_rel_sin": "float64",
    "harbour_rel_cos": "float64",
    "in_piraeus_port": "int8",
    "dist_nearest_island_km": "float64",
    "island_rel_sin": "float64",
    "island_rel_cos": "float64",
    # Set D weather
    "tmp_c": "float64",
    "wspd": "float64",
    "ugrd": "float64",
    "vgrd": "float64",
    "gust": "float64",
    "headwind_ms": "float64",
    "crosswind_ms": "float64",
    "prmsl": "float64",
    "dprmsl_3h": "float64",
    "rh": "float64",
    "apcp": "float64",
    "vis_km": "float64",
    "_wx_t_ms": "int64",
    # Flags
    "is_maneuver": "int8",
    "valid_hist": "int8",
    "valid_p900": "int8",
    "valid_p1800": "int8",
    "valid_p3600": "int8",
    # Horizon targets & DR residuals (unified target across all models)
    "p900_lat": "float64",
    "p900_lon": "float64",
    "dr_p900_lat": "float64",
    "dr_p900_lon": "float64",
    "res_p900_north_km": "float64",
    "res_p900_east_km": "float64",
    "p1800_lat": "float64",
    "p1800_lon": "float64",
    "dr_p1800_lat": "float64",
    "dr_p1800_lon": "float64",
    "res_p1800_north_km": "float64",
    "res_p1800_east_km": "float64",
    "p3600_lat": "float64",
    "p3600_lon": "float64",
    "dr_p3600_lat": "float64",
    "dr_p3600_lon": "float64",
    "res_p3600_north_km": "float64",
    "res_p3600_east_km": "float64",
}
RESAMPLED_COLUMNS: list[str] = list(RESAMPLED_DTYPES.keys())


def profile_months(profile: str) -> list[tuple[int, int]]:
    """Return sorted unique (year, month) tuples for a named run profile."""
    if profile not in PROFILES:
        raise KeyError(f"unknown profile {profile!r}; expected one of {list(PROFILES)}")
    return PROFILES[profile].months()
