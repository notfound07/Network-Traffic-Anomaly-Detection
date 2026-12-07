"""Centralized logging configuration for the framework."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from src.config import LOGS_DIR


def get_logger(
    name: str,
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create or retrieve a configured logger with console and file handlers.

    Args:
        name: Hierarchical logger name (typically ``__name__``).
        log_file: Optional file path for persistent logs. Defaults to
            ``logs/part1_preprocessing.log``.
        level: Minimum logging threshold.

    Returns:
        Configured ``logging.Logger`` instance without duplicate handlers.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    target_log = log_file or (LOGS_DIR / "part1_preprocessing.log")
    target_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(target_log, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger
