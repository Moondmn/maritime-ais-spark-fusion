"""Regenerate the embedded module cells of the standalone Colab notebook from src/ais."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src" / "ais"
NOTEBOOK = ROOT / "colab" / "piraeus_ais_standalone.ipynb"

MODULE_ORDER = [
    "__init__.py",
    "config.py",
    "logging_utils.py",
    "spark_utils.py",
    "audit.py",
    "drive_sync.py",
    "geo_features.py",
    "weather.py",
    "resample.py",
    "data_pipeline.py",
    "metrics.py",
    "models_tabular.py",
    "models_sequence.py",
    "events.py",
    "scaling.py",
    "stages.py",
    "run_experiments.py",
    "pipeline.py",
    "report.py",
]

_MODULE_HEADER = re.compile(r"^%%writefile src/ais/([A-Za-z0-9_]+\.py)\s*$")


def ordered_modules() -> list[str]:
    found = sorted(path.name for path in SRC_DIR.glob("*.py"))
    missing = [name for name in MODULE_ORDER if name not in found]
    if missing:
        raise FileNotFoundError(
            f"modules listed in MODULE_ORDER but missing from {SRC_DIR}: {missing}"
        )
    extras = [name for name in found if name not in MODULE_ORDER]
    if extras:
        print(f"[standalone] appending unlisted modules: {extras}", file=sys.stderr)
    return [name for name in MODULE_ORDER if name in found] + extras


def _module_name(cell: dict) -> str | None:
    if cell.get("cell_type") != "code":
        return None
    source = "".join(cell.get("source", []))
    first_line = source.splitlines()[0] if source else ""
    match = _MODULE_HEADER.match(first_line)
    return match.group(1) if match else None


def _make_module_cell(name: str, cell_id: str) -> dict:
    content = (SRC_DIR / name).read_text(encoding="utf-8")
    if not content.endswith("\n"):
        content += "\n"
    header = (
        f"%%writefile src/ais/{name}\n"
        f"# @title Module: src/ais/{name} (click to expand)\n"
    )
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {"cellView": "form"},
        "outputs": [],
        "source": (header + content).splitlines(keepends=True),
    }


def build_notebook(notebook_path: Path = NOTEBOOK) -> dict:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    module_indices = [idx for idx, cell in enumerate(cells) if _module_name(cell)]
    if not module_indices:
        raise RuntimeError(f"no %%writefile src/ais/*.py cells found in {notebook_path}")
    start, end = module_indices[0], module_indices[-1]
    if module_indices != list(range(start, end + 1)):
        raise RuntimeError("embedded module cells are not contiguous in the notebook")

    existing_ids = {
        name: cell["id"]
        for cell in cells[start : end + 1]
        if (name := _module_name(cell)) and cell.get("id")
    }
    used_ids = {cell.get("id") for cell in cells if cell.get("id")}
    module_cells = []
    for name in ordered_modules():
        cell_id = existing_ids.get(name)
        if cell_id is None:
            cell_id = hashlib.sha1(f"module:{name}".encode()).hexdigest()[:12]
            while cell_id in used_ids:
                cell_id = hashlib.sha1(f"module:{name}:{cell_id}".encode()).hexdigest()[:12]
            used_ids.add(cell_id)
        module_cells.append(_make_module_cell(name, cell_id))

    notebook["cells"] = [*cells[:start], *module_cells, *cells[end + 1 :]]
    return notebook


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if the notebook is out of sync instead of rewriting it",
    )
    args = parser.parse_args(argv)

    original = NOTEBOOK.read_text(encoding="utf-8")
    notebook = build_notebook()
    rendered = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        if rendered != original:
            print(f"{NOTEBOOK} is out of sync with src/ais/", file=sys.stderr)
            return 1
        print(f"{NOTEBOOK} is in sync with src/ais/")
        return 0
    NOTEBOOK.write_text(rendered, encoding="utf-8")
    print(f"updated {NOTEBOOK} with {len(ordered_modules())} modules from src/ais/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
