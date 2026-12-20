# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Colab Bootstrap (v2) — Piraeus AIS Big-Data Project
#
# Prepares a fresh Google Colab (or local) runtime for the v2 Piraeus AIS
# pipeline (`full_16m` profile) and modeling stack:
#
# 1. Clones or updates the repository checkout.
# 2. On Colab (`IS_COLAB`), installs `openjdk-17-jdk-headless` via `apt-get` if
#    `java` is missing, and installs the Python dependencies (`pyshp`, `shapely`,
#    `lightgbm`, `duckdb`, `pyspark`, `pandas>=2.2,<3`, `pyarrow`, `matplotlib`,
#    `plotly`, `scikit-learn`, `jupytext`, `ipykernel`), reusing Colab's CUDA
#    PyTorch build.
# 3. Mounts Google Drive and configures **fast local SSD scratch**
#    (`/content/work_v2`) linked at `data/work_v2` so Spark ETL and model
#    training never hammer slow Drive FUSE directly.
# 4. Supports two modes via `RUN_ETL`:
#    - `RUN_ETL=0` (default): copies prebuilt compact `resampled/` Parquet from
#      `DRIVE_ROOT/data/work_v2/resampled/` into `/content/work_v2/resampled/`.
#    - `RUN_ETL=1` (fallback): stages raw Zenodo archives (`data/raw/*.zip`,
#      from Drive or Zenodo record 6323416 with MD5 verification) so the full
#      Spark ETL can run on Colab.
#
# Locally (`IS_COLAB=False`), system/pip installation and Drive mounting are
# skipped so this script doubles as a safe environment smoke check.

# %%
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

try:
    from google.colab import drive, userdata  # type: ignore

    IS_COLAB = True
except ImportError:
    drive = None
    userdata = None
    IS_COLAB = False

REPO_URL = os.environ.get("REPO_URL", "https://github.com/<owner>/bigData-AIS-project.git")
REPO_DIR = Path(os.environ.get("REPO_DIR", "/content/bigData-AIS-project"))
BRANCH = os.environ.get("BRANCH", "main")
PRIVATE_REPO = os.environ.get("PRIVATE_REPO", "0") == "1"
DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/bigData-AIS"))
LOCAL_WORK_V2 = Path(os.environ.get("LOCAL_WORK_V2", "/content/work_v2"))
RUN_ETL = os.environ.get("RUN_ETL", "0") == "1"
ZENODO_RECORD = "6323416"

print(f"colab={IS_COLAB}  python={sys.version.split()[0]}  RUN_ETL={int(RUN_ETL)}")


def run(cmd, **kwargs):
    """Run a subprocess command, echoing it first."""
    print("$", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, text=True, **kwargs)


def find_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise RuntimeError(f"pyproject.toml not found from {start}")


def dir_stats(path: Path) -> tuple[int, float]:
    """Return (file_count, total_mb) recursively under path."""
    if not path.exists():
        return 0, 0.0
    files = [p for p in path.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in files) / 1e6
    return len(files), total_mb


# %% [markdown]
# ## 1. Clone or update the repository

# %%
if IS_COLAB:
    if REPO_DIR.exists() and (REPO_DIR / "pyproject.toml").exists():
        if "<owner>" not in REPO_URL and "CHANGE-ME" not in REPO_URL:
            run(["git", "-C", str(REPO_DIR), "fetch", "--all", "--prune"], check=False)
            run(["git", "-C", str(REPO_DIR), "checkout", BRANCH], check=False)
            run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)
        else:
            print("using existing checkout at", REPO_DIR)
    else:
        if "<owner>" in REPO_URL or "CHANGE-ME" in REPO_URL:
            raise SystemExit("Set REPO_URL before cloning on Colab.")
        clone_url = REPO_URL
        if PRIVATE_REPO and userdata is not None:
            token = userdata.get("GH_TOKEN")  # Colab Secrets; never print or persist
            clone_url = REPO_URL.replace("https://", f"https://{token}@")
        run(["git", "clone", "--branch", BRANCH, clone_url, str(REPO_DIR)], check=True)
    os.chdir(REPO_DIR)
    print("repo at", Path.cwd())
else:
    root = find_root(Path.cwd())
    os.chdir(root)
    print("local run: repo at", Path.cwd())

ROOT = Path.cwd()
os.environ["AIS_ROOT"] = str(ROOT)

# %% [markdown]
# ## 2. System Java 17 & Python dependencies (Colab only)

# %%
COLAB_PACKAGES = [
    "pyshp",
    "shapely",
    "lightgbm",
    "duckdb",
    "pyspark",
    "pandas>=2.2,<3",
    "pyarrow",
    "matplotlib",
    "plotly",
    "scikit-learn",
    "jupytext",
    "ipykernel",
]

if IS_COLAB:
    if shutil.which("java") is None:
        print("java missing — installing openjdk-17-jdk-headless via apt-get...")
        run(["apt-get", "update", "-qq"], check=True)
        run(["apt-get", "install", "-y", "-qq", "openjdk-17-jdk-headless"], check=True)
    jdk17 = Path("/usr/lib/jvm/java-17-openjdk-amd64")
    if jdk17.exists() and not os.environ.get("JAVA_HOME"):
        os.environ["JAVA_HOME"] = str(jdk17)

    # Keep Colab's CUDA-enabled PyTorch intact; install the project runtime stack.
    r = run(
        [sys.executable, "-m", "pip", "install", "-q", *COLAB_PACKAGES],
        check=False,
    )
    print("pip install rc:", r.returncode)
    if r.returncode != 0:
        raise SystemExit(f"pip install failed with code {r.returncode}")
else:
    print("local: dependencies come from uv.lock (`uv sync`)")

# %% [markdown]
# ## 3. Mount Drive & configure fast local SSD scratch (`/content/work_v2`)
#
# All Spark ETL reads/writes and model training run against local SSD
# (`/content/work_v2`, symlinked at `data/work_v2`) rather than Drive FUSE.
# With `RUN_ETL=0` (default), compact prebuilt `resampled/` Parquet files are
# copied once from `DRIVE_ROOT/data/work_v2/resampled/` into `/content/work_v2/resampled/`.

# %%
if IS_COLAB:
    if drive is not None and not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive", force_remount=False)

    LOCAL_WORK_V2.mkdir(parents=True, exist_ok=True)
    (LOCAL_WORK_V2 / "resampled").mkdir(parents=True, exist_ok=True)

    repo_work_v2 = ROOT / "data" / "work_v2"
    repo_work_v2.parent.mkdir(parents=True, exist_ok=True)
    if repo_work_v2.is_symlink():
        if repo_work_v2.resolve() != LOCAL_WORK_V2.resolve():
            repo_work_v2.unlink()
            repo_work_v2.symlink_to(LOCAL_WORK_V2)
    elif repo_work_v2.exists():
        # Preserve any existing local files if non-empty, otherwise replace with symlink
        if not any(repo_work_v2.iterdir()):
            repo_work_v2.rmdir()
            repo_work_v2.symlink_to(LOCAL_WORK_V2)
        else:
            print(f"note: {repo_work_v2} is a non-empty directory; using it directly")
    else:
        repo_work_v2.symlink_to(LOCAL_WORK_V2)

    print("AIS_ROOT     =", os.environ["AIS_ROOT"])
    print("DRIVE_ROOT   =", DRIVE_ROOT, "exists =", DRIVE_ROOT.exists())
    print("LOCAL_WORK_V2=", LOCAL_WORK_V2, "-> data/work_v2")

    drive_resampled = DRIVE_ROOT / "data" / "work_v2" / "resampled"
    local_resampled = LOCAL_WORK_V2 / "resampled"
    local_has_parquet = any(local_resampled.rglob("*.parquet"))

    if not RUN_ETL:
        if local_has_parquet:
            n_files, mb = dir_stats(local_resampled)
            print(f"ok: local resampled/ ready ({n_files} files, {mb:.1f} MB)")
        elif drive_resampled.exists() and any(drive_resampled.rglob("*.parquet")):
            print(f"copying prebuilt resampled/ from {drive_resampled} -> {local_resampled} ...")
            shutil.copytree(drive_resampled, local_resampled, dirs_exist_ok=True)
            n_files, mb = dir_stats(local_resampled)
            print(f"copied resampled/: {n_files} files ({mb:.1f} MB)")
        else:
            print(
                f"WARNING: {drive_resampled} not found or empty and RUN_ETL=0. "
                "Upload resampled/ to Drive or set RUN_ETL=1."
            )
else:
    local_resampled = ROOT / "data" / "work_v2" / "resampled"
    print("AIS_ROOT     =", os.environ["AIS_ROOT"])
    print("local resampled exists:", local_resampled.exists())

# %% [markdown]
# ## 4. Stage raw Zenodo archives (only when `RUN_ETL=1` on Colab)

# %%
def fetch_zenodo(record: str, dest: Path, only=None, do_verify: bool = True) -> None:
    """Download files of a Zenodo record into dest, verifying MD5 when present."""
    dest.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        f"https://zenodo.org/api/records/{record}",
        headers={"User-Agent": "bigdata-ais-project/0.2"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    files = meta.get("files", [])
    if only is not None:
        files = [f for f in files if f.get("key") in set(only)]
    for f in files:
        key = f["key"]
        target = dest / key
        checksum = (f.get("checksum") or "").split(":")[-1]
        if target.exists() and checksum and do_verify:
            digest = hashlib.md5(target.read_bytes()).hexdigest()
            if digest == checksum:
                print(f"ok (cached) {key}")
                continue
        url = f.get("links", {}).get("self")
        if not url:
            print(f"skip {key}: no download link")
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        print(f"downloading {key} ({f.get('size', 0) / 1e6:.1f} MB) ...")
        with urllib.request.urlopen(url, timeout=300) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, length=1 << 20)
        if checksum and do_verify:
            digest = hashlib.md5(tmp.read_bytes()).hexdigest()
            if digest != checksum:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"md5 mismatch for {key}: {digest} != {checksum}")
        tmp.replace(target)


RAW = ROOT / "data" / "raw"
if IS_COLAB and RUN_ETL:
    drive_raw = DRIVE_ROOT / "data" / "raw"
    if not any(RAW.glob("*.zip")) and drive_raw.exists() and any(drive_raw.glob("*.zip")):
        RAW.mkdir(parents=True, exist_ok=True)
        print(f"copying raw zips from {drive_raw} -> {RAW} ...")
        for z in sorted(drive_raw.glob("*")):
            if z.is_file():
                shutil.copy2(z, RAW / z.name)
    if not any(RAW.glob("*.zip")):
        fetch_zenodo(ZENODO_RECORD, RAW)
    else:
        zips = sorted(p.name for p in RAW.glob("*.zip"))
        print(f"raw zips ready ({len(zips)}): {zips}")
else:
    zips = sorted(p.name for p in RAW.glob("*.zip")) if RAW.exists() else []
    print(f"raw download skipped (RUN_ETL={int(RUN_ETL)}); raw zips present: {len(zips)}")

# %% [markdown]
# ## 5. Verify environment: Java, Spark, GPU, Python packages

# %%
print("python :", platform.python_version(), "|", platform.platform())
print("cpu    :", os.cpu_count(), "threads")
try:
    for line in Path("/proc/meminfo").read_text().splitlines()[:3]:
        print("mem    :", line)
except OSError:
    pass

java = shutil.which("java")
if java:
    r = run([java, "-version"], capture_output=True)
    first_line = (r.stderr or r.stdout).splitlines()[0] if (r.stderr or r.stdout) else "found"
    print("java   :", first_line)
else:
    print("java   : NOT FOUND (Spark needs JDK 17; on Colab: `apt-get install -y openjdk-17-jdk-headless`)")

try:
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"gpu    : {props.name} {props.total_memory / 1e9:.1f} GB (cuda {torch.version.cuda})")
    else:
        print("gpu    : not available (CPU training fallback)")
    print("torch  :", torch.__version__)
except ImportError:
    print("torch  : not installed")

CHECK_PKGS = [
    ("shapefile", "pyshp"),
    ("shapely", "shapely"),
    ("lightgbm", "lightgbm"),
    ("duckdb", "duckdb"),
    ("pyspark", "pyspark"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("matplotlib", "matplotlib"),
    ("plotly", "plotly"),
    ("sklearn", "scikit-learn"),
    ("jupytext", "jupytext"),
]
for mod_name, pkg_label in CHECK_PKGS:
    try:
        mod = __import__(mod_name)
        print(f"{pkg_label:<13}:", getattr(mod, "__version__", "ok"))
    except ImportError:
        print(f"{pkg_label:<13}: MISSING")

# %% [markdown]
# ## 6. Locate project artifacts (read-only smoke check)

# %%
REPORTS = ROOT / "reports"
EXPECTED_REPORTS = [
    "pipeline.json",
    "metrics_trajectory.json",
    "events.json",
    "anomalies.json",
    "scaling.json",
    "model-summary.md",
]
present = [n for n in EXPECTED_REPORTS if (REPORTS / n).exists()]
missing = [n for n in EXPECTED_REPORTS if not (REPORTS / n).exists()]
print("reports present:", present)
print("reports missing:", missing or "none")

n_res, mb_res = dir_stats(ROOT / "data" / "work_v2" / "resampled")
print(f"data/work_v2/resampled: {n_res} files ({mb_res:.1f} MB)")

print("\nNext steps (v2 full_16m):")
print("  full runner : colab/run_full.ipynb")
print("  pipeline    : PYTHONPATH=src python -m ais.pipeline --profile full_16m --stage all --resume")
print("  experiments : PYTHONPATH=src python -m ais.run_experiments_v2 --profile full_16m --stage all")
print("  report      : PYTHONPATH=src python -m ais.report")
