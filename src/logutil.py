"""Logging helpers: console output plus a rotating file in ``logs/``."""
from __future__ import annotations

import logging
from pathlib import Path

from src.config import LOGS_DIR


def get_logger(name: str = "pipeline") -> logging.Logger:
    """Return a logger that writes to stdout and ``logs/pipeline.log``."""
    logger = logging.getLogger(name)
    if logger.handlers:                      # already configured
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                            datefmt="%H:%M:%S")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)

    log_file = Path(LOGS_DIR) / "pipeline.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger
