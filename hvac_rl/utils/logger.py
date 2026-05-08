"""
utils/logger.py
---------------
Structured logging setup for the HVAC-RL project.
Provides a factory function that returns a consistently configured logger
with both console and optional rotating file handlers.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    max_bytes: int = 10 * 1024 * 1024,  # 10 MB
    backup_count: int = 3,
) -> logging.Logger:
    """
    Return a named logger configured with a stream handler (stdout) and,
    optionally, a rotating file handler.

    Parameters
    ----------
    name : str
        Logger name; typically ``__name__`` of the calling module.
    level : int
        Logging level (e.g., ``logging.DEBUG``, ``logging.INFO``).
    log_file : str, optional
        If provided, attach a ``RotatingFileHandler`` writing to this path.
        Parent directories are created automatically.
    max_bytes : int
        Maximum size in bytes before the log file is rotated.
    backup_count : int
        Number of rotated backup files to retain.

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Guard against duplicate handlers when the function is called multiple times.
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # --- Console handler ---
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # --- Optional rotating file handler ---
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # Prevent propagation to the root logger to avoid duplicate output.
    logger.propagate = False

    return logger


def set_log_level(logger: logging.Logger, level: int) -> None:
    """
    Dynamically change the log level for a logger and all its handlers.

    Parameters
    ----------
    logger : logging.Logger
        Target logger instance.
    level : int
        New logging level.
    """
    logger.setLevel(level)
    for handler in logger.handlers:
        handler.setLevel(level)
