"""File logging. Callers must not log patient names, IDs, dates of birth or accession numbers."""

from __future__ import annotations

import logging
import logging.handlers
import platform
import sys

from cardiac_cta.paths import log_dir
from cardiac_cta.version import __version__

_CONFIGURED = False


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger("cardiac_cta")
    if _CONFIGURED:
        return logger
    logger.setLevel(level)
    target = str(log_dir() / "workbench.log")
    for h in list(logger.handlers):  # never attach the same file twice (duplicate log lines)
        if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", "") == target:
            logger.removeHandler(h)
            h.close()
    handler = logging.handlers.RotatingFileHandler(
        log_dir() / "workbench.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    if sys.stderr is not None:
        console = logging.StreamHandler()
        console.setLevel(logging.WARNING)
        logger.addHandler(console)
    logger.propagate = False
    logger.info(
        "Cardiac CTA Workbench %s starting (Python %s, %s)",
        __version__,
        platform.python_version(),
        platform.platform(),
    )
    _CONFIGURED = True
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"cardiac_cta.{name}")
