"""CLI entrypoint for v2 report, figure, and dashboard generation.

Delegates directly to ``ais.report_v2.generate_v2_report``. Run either as::

    PYTHONPATH=src uv run python -m ais.report
    uv run python src/ais/report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ais.report_v2 import generate_v2_report  # noqa: E402


def main() -> int:
    generate_v2_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
