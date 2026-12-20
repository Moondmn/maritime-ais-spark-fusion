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
# # Full Run (v2) — Piraeus AIS `full_16m` on Google Colab (High-RAM + L4 GPU)
#
# Thin orchestration notebook for running the 16-month v2 pipeline, experiments,
# and report generation on Colab using fast local SSD scratch (`/content/work_v2`):
#
# 1. Runs `colab/setup.py` checks (Java 17, dependencies, Drive mount, SSD symlink).
# 2. Copies `data/work_v2/resampled/` from `DRIVE_ROOT` to `/content/work_v2/resampled/`
#    if missing on local SSD.
# 3. If `RUN_ETL=1`, runs `python -m ais.pipeline --profile full_16m --stage all --resume`.
# 4. Runs `python -m ais.run_experiments_v2 --profile full_16m --stage all`.
# 5. Runs `python -m ais.report`.
# 6. Syncs `reports/*.json`, `reports/model-summary.md`, and `docs/figures/*.png`
#    back to `DRIVE_ROOT`.

# %%
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    from google.colab import drive  # type: ignore

    IS_COLAB = True
except ImportError:
    drive = None
    IS_COLAB = False

REPO_DIR = Path(os.environ.get("REPO_DIR", "/content/bigData-AIS-project"))
DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/bigData-AIS"))
LOCAL_WORK_V2 = Path(os.environ.get("LOCAL_WORK_V2", "/content/work_v2"))
RUN_ETL = os.environ.get("RUN_ETL", "0") == "1"
PROFILE = os.environ.get("AIS_PROFILE", "full_16m")
RUN_LOCALLY = os.environ.get("RUN_LOCALLY", "0") == "1"


def find_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise RuntimeError(f"pyproject.toml not found from {start}")


def run_step(cmd: list[str], cwd: Path, env: dict[str, str], label: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    print("$", " ".join(str(c) for c in cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)
    print(f"=== {label} finished in {time.perf_counter() - t0:.1f}s ===", flush=True)


if IS_COLAB:
    if REPO_DIR.exists() and (REPO_DIR / "pyproject.toml").exists():
        ROOT = REPO_DIR
    else:
        ROOT = Path.cwd()
else:
    ROOT = find_root(Path.cwd())

print(f"IS_COLAB={IS_COLAB}  ROOT={ROOT}  PROFILE={PROFILE}  RUN_ETL={int(RUN_ETL)}")

# %% [markdown]
# ## 1. Run `colab/setup.py` checks & stage `/content/work_v2/resampled/`

# %%
setup_script = ROOT / "colab" / "setup.py"
if not setup_script.exists():
    # Fallback before first clone when run standalone in Colab
    setup_script = Path.cwd() / "colab" / "setup.py"

run_env = os.environ.copy()
run_env["AIS_ROOT"] = str(ROOT)
run_env["PYTHONPATH"] = str(ROOT / "src")
run_env["RUN_ETL"] = "1" if RUN_ETL else "0"
run_env["DRIVE_ROOT"] = str(DRIVE_ROOT)
run_env["LOCAL_WORK_V2"] = str(LOCAL_WORK_V2)

if setup_script.exists():
    run_step([sys.executable, str(setup_script)], cwd=ROOT, env=run_env, label="setup.py checks")
    # Re-resolve ROOT after setup.py may have cloned REPO_DIR on Colab
    if IS_COLAB and (REPO_DIR / "pyproject.toml").exists():
        ROOT = REPO_DIR
        run_env["AIS_ROOT"] = str(ROOT)
        run_env["PYTHONPATH"] = str(ROOT / "src")
else:
    print(f"warning: {setup_script} not found; skipping setup.py invocation")

if IS_COLAB:
    if drive is not None and not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive", force_remount=False)

    local_resampled = LOCAL_WORK_V2 / "resampled"
    local_resampled.mkdir(parents=True, exist_ok=True)
    drive_resampled = DRIVE_ROOT / "data" / "work_v2" / "resampled"

    if not any(local_resampled.rglob("*.parquet")):
        if drive_resampled.exists() and any(drive_resampled.rglob("*.parquet")):
            print(f"copying {drive_resampled} -> {local_resampled} ...")
            shutil.copytree(drive_resampled, local_resampled, dirs_exist_ok=True)
        elif not RUN_ETL:
            raise SystemExit(
                f"Missing resampled Parquet at {local_resampled} and {drive_resampled}. "
                "Set RUN_ETL=1 or upload data/work_v2/resampled/ to Drive."
            )

    repo_work_v2 = ROOT / "data" / "work_v2"
    repo_work_v2.parent.mkdir(parents=True, exist_ok=True)
    if not repo_work_v2.exists() and not repo_work_v2.is_symlink():
        repo_work_v2.symlink_to(LOCAL_WORK_V2)

# %% [markdown]
# ## 2. Optional Spark ETL (`RUN_ETL=1`)

# %%
SHOULD_RUN = IS_COLAB or RUN_LOCALLY

if SHOULD_RUN and RUN_ETL:
    run_step(
        [
            sys.executable,
            "-m",
            "ais.pipeline",
            "--profile",
            PROFILE,
            "--stage",
            "all",
            "--resume",
        ],
        cwd=ROOT,
        env=run_env,
        label=f"ais.pipeline ({PROFILE})",
    )
else:
    print(f"ETL skipped (SHOULD_RUN={SHOULD_RUN}, RUN_ETL={int(RUN_ETL)})")

# %% [markdown]
# ## 3. Run full experiments & generate report artifacts

# %%
if SHOULD_RUN:
    run_step(
        [
            sys.executable,
            "-m",
            "ais.run_experiments_v2",
            "--profile",
            PROFILE,
            "--stage",
            "all",
        ],
        cwd=ROOT,
        env=run_env,
        label=f"ais.run_experiments_v2 ({PROFILE})",
    )
    run_step(
        [sys.executable, "-m", "ais.report"],
        cwd=ROOT,
        env=run_env,
        label="ais.report",
    )
else:
    print("Local dry mode (IS_COLAB=False, RUN_LOCALLY=0): skipping full_16m training & report generation.")

# %% [markdown]
# ## 4. Sync `reports/` and `docs/figures/` back to `DRIVE_ROOT`

# %%
def sync_outputs_to_drive(root: Path, drive_root: Path) -> list[str]:
    """Copy frozen JSON reports, model-summary.md, and PNG figures to Drive."""
    synced: list[str] = []
    reports_src = root / "reports"
    reports_dst = drive_root / "reports"
    reports_dst.mkdir(parents=True, exist_ok=True)

    for src in sorted(reports_src.glob("*.json")):
        shutil.copy2(src, reports_dst / src.name)
        synced.append(f"reports/{src.name}")

    summary = reports_src / "model-summary.md"
    if summary.exists():
        shutil.copy2(summary, reports_dst / summary.name)
        synced.append("reports/model-summary.md")

    figs_src = root / "docs" / "figures"
    figs_dst = drive_root / "docs" / "figures"
    if figs_src.exists():
        figs_dst.mkdir(parents=True, exist_ok=True)
        for src in sorted(figs_src.glob("*.png")):
            shutil.copy2(src, figs_dst / src.name)
            synced.append(f"docs/figures/{src.name}")
    return synced


if IS_COLAB and DRIVE_ROOT.parent.exists():
    copied = sync_outputs_to_drive(ROOT, DRIVE_ROOT)
    print(f"Synced {len(copied)} artifacts to {DRIVE_ROOT}:")
    for item in copied:
        print(" -", item)
else:
    print(f"Drive sync skipped (IS_COLAB={IS_COLAB}, DRIVE_ROOT={DRIVE_ROOT}).")
