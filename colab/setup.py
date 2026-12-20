# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Colab bootstrap — Piraeus AIS big-data project
#
# Brings the repository into a fresh Colab runtime, installs the locked
# dependencies, optionally mounts Drive, points the project at a data root,
# and verifies Java/Spark and the GPU.
#
# The cell is idempotent and also runs locally (Colab-only steps skip
# themselves), so it doubles as a layout smoke test. **Never author code in
# Colab**: edit locally, push, and pull here.
#
# Environment variables (all optional, sensible defaults below):
# - `REPO_URL` — git remote (default: the public project repository)
# - `REPO_DIR` — checkout directory (default `/content/bigData-AIS-project`)
# - `BRANCH` — branch to clone/checkout (default `main`)
# - `PRIVATE_REPO` — `1` to read `GH_TOKEN` from Colab Secrets for cloning
# - `DRIVE_ROOT` — Drive folder that mirrors `data/` and `reports/`
# - `RUN_DOWNLOAD` — `1` to fetch the Zenodo bundle when `data/raw` is empty

# %%
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

try:
    from google.colab import drive, userdata  # type: ignore

    IS_COLAB = True
except ImportError:
    IS_COLAB = False

REPO_URL = os.environ.get("REPO_URL", "https://github.com/<owner>/bigData-AIS-project.git")
REPO_DIR = Path(os.environ.get("REPO_DIR", "/content/bigData-AIS-project"))
BRANCH = os.environ.get("BRANCH", "main")
PRIVATE_REPO = os.environ.get("PRIVATE_REPO", "0") == "1"
DRIVE_ROOT = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/bigData-AIS")
RUN_DOWNLOAD = os.environ.get("RUN_DOWNLOAD", "0") == "1"
ZENODO_RECORD = "6323416"

print(f"colab={IS_COLAB}  python={sys.version.split()[0]}")


def run(cmd, **kwargs):
    """Run a command, echo it, return CompletedProcess (no check by default)."""
    print("$", " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, text=True, **kwargs)


def find_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise RuntimeError(f"pyproject.toml not found from {start}")


# %% [markdown]
# ## 1. Clone or update the repository

# %%
if IS_COLAB:
    if "CHANGE-ME" in REPO_URL or "<owner>" in REPO_URL:
        raise SystemExit("Set REPO_URL (env var or edit above) before running on Colab.")
    clone_url = REPO_URL
    if PRIVATE_REPO:
        token = userdata.get("GH_TOKEN")  # Colab Secrets; never print or persist
        clone_url = REPO_URL.replace("https://", f"https://{token}@")
    if REPO_DIR.exists():
        run(["git", "-C", str(REPO_DIR), "fetch", "--all", "--prune"], check=False)
        run(["git", "-C", str(REPO_DIR), "checkout", BRANCH], check=False)
        run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=False)
    else:
        run(["git", "clone", "--branch", BRANCH, clone_url, str(REPO_DIR)], check=True)
    os.chdir(REPO_DIR)
    print("repo at", Path.cwd())
else:
    root = find_root(Path.cwd())
    os.chdir(root)
    print("local run: repo at", Path.cwd())

ROOT = Path.cwd()

# %% [markdown]
# ## 2. Dependencies
#
# Locally the environment comes from `uv sync` / `uv.lock`. On Colab we install
# `uv`, synchronise when `uv.lock` is present, and fall back to `pip install`
# of the runtime packages (torch is already provided by Colab). Nothing is
# installed when `IS_COLAB` is false: this cell is a no-op locally.

# %%
if IS_COLAB:
    if shutil.which("uv") is None:
        %pip install -q uv
    if (ROOT / "uv.lock").exists():
        # Colab's system Python can be reused; avoid downloading a second torch.
        r = run(["uv", "sync", "--frozen"], check=False)
        if r.returncode != 0:
            print("uv sync failed; falling back to pip install")
    r = run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "pandas>=2.2,<3", "pyarrow", "duckdb", "matplotlib", "plotly",
            "scikit-learn", "lightgbm", "jupytext", "ipykernel",
        ],
        check=False,
    )
    r2 = run([sys.executable, "-m", "pip", "install", "-q", "pyspark"])
    print("pip install rc:", r.returncode, r2.returncode)
else:
    print("local: dependencies come from uv.lock; run `uv sync` if needed")

# %% [markdown]
# ## 3. Optional Google Drive mount and data root
#
# Expected Drive layout mirrors the repository:
# `MyDrive/bigData-AIS/{data,reports}`. When Drive is mounted `AIS_ROOT` points
# at that folder so modules can resolve artifacts there; locally the repo
# root is used and nothing is mounted.

# %%
if IS_COLAB:
    drive.mount("/content/drive", force_remount=False)
    os.environ["AIS_ROOT"] = DRIVE_ROOT
    print("AIS_ROOT =", DRIVE_ROOT, "exists =", Path(DRIVE_ROOT).exists())
else:
    os.environ.setdefault("AIS_ROOT", str(ROOT))
    print("AIS_ROOT =", os.environ["AIS_ROOT"])


def data_root() -> Path:
    """Repository data/ first, then AIS_ROOT/data (Drive copy)."""
    candidates = [ROOT / "data", Path(os.environ.get("AIS_ROOT", ROOT)) / "data"]
    for c in candidates:
        if c.exists():
            return c
    return ROOT / "data"


DATA = data_root()
RAW = DATA / "raw"
print("data root:", DATA, "raw exists:", RAW.exists())

# %% [markdown]
# ## 4. Download the Piraeus bundle if missing (optional, Colab only)
#
# Uses the Zenodo API for record 6323416, which lists each file with its size,
# checksum and download link. Files are written atomically and re-downloaded
# only when missing or checksum-mismatched. Not executed in this build (no
# network at authoring time); enable with `RUN_DOWNLOAD=1` and `RUN_DOWNLOAD=True`
# below on a Colab runtime.

# %%
def fetch_zenodo(record: str, dest: Path, only=None, do_verify=True) -> None:
    """Download files of a Zenodo record into dest, verifying MD5 when present."""
    import hashlib

    dest.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        f"https://zenodo.org/api/records/{record}",
        headers={"User-Agent": "bigdata-ais-project/0.1"},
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


# Download only when explicitly asked and raw data is absent.
if IS_COLAB and RUN_DOWNLOAD and not any(RAW.glob("*.zip")):
    fetch_zenodo(ZENODO_RECORD, RAW)
else:
    zips = sorted(p.name for p in RAW.glob("*.zip")) if RAW.exists() else []
    print(f"download skipped (RUN_DOWNLOAD={RUN_DOWNLOAD}); raw zips present: {len(zips)}")

# %% [markdown]
# ## 5. Verify environment: Java, Spark, GPU, project modules

# %%
import platform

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
    print("java   :", (r.stderr or r.stdout).splitlines()[0] if (r.stderr or r.stdout) else "found")
else:
    print("java   : NOT FOUND (Spark needs JDK 17; on Colab: `apt-get install -y openjdk-17-jdk-headless`)")

try:
    import pyspark

    print("pyspark:", pyspark.__version__)
except ImportError:
    print("pyspark: not installed locally")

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

for pkg in ["pandas", "pyarrow", "duckdb", "matplotlib", "lightgbm", "sklearn"]:
    try:
        mod = __import__(pkg)
        print(f"{pkg:<8}:", getattr(mod, "__version__", "ok"))
    except ImportError:
        print(f"{pkg:<8}: MISSING")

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
print("reports missing:", missing)

for rel in ["data/work/fused/fused.parquet", "data/guide/fused/fused.parquet", "docs/dashboard.html"]:
    print(f"{rel}: {'ok' if (ROOT / rel).exists() else 'missing'}")

print("\nNext steps:")
print("  pipeline : PYTHONPATH=src uv run python -m ais.pipeline --stage all")
print("  models   : PYTHONPATH=src uv run python -m ais.run_experiments --stage all")
print("  reports  : PYTHONPATH=src uv run python -m ais.report")
print("  notebooks: uv run jupyter lab")
