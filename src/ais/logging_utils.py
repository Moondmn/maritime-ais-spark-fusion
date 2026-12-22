"""Shared stdout logging configuration for AIS stages."""

from __future__ import annotations

import logging
import os
import sys


def configure_logging() -> None:
    """Configure the ``ais`` logger once for stdout stage output."""
    root = logging.getLogger("ais")
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    root.addHandler(handler)
    level_name = os.environ.get("AIS_LOG_LEVEL", "INFO").upper()
    root.setLevel(getattr(logging, level_name, logging.INFO))
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a module logger under the configured ``ais`` logger."""
    configure_logging()
    if name == "__main__" or not name:
        logger_name = "ais"
    elif name == "ais" or name.startswith("ais."):
        logger_name = name
    else:
        logger_name = f"ais.{name}"
    return logging.getLogger(logger_name)
