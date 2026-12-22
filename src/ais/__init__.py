"""AIS project package.

Core data pipeline lives in :mod:`ais.data_pipeline` and is orchestrated by
:mod:`ais.pipeline`.  Downstream modelling modules import shared constants
and feature-set definitions from :mod:`ais.config`.
"""

from ais.logging_utils import configure_logging

configure_logging()

__all__ = ["config", "data_pipeline", "pipeline"]
