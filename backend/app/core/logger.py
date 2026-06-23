# ============================================================
# logger.py — Centralized logging setup
#
# Instead of setting up logging separately in every file,
# all files call get_logger(__name__) from here.
#
# Two outputs:
#   1. Console — shows INFO and above (what you see in the terminal)
#   2. File    — saves everything including DEBUG to logs/agent.log
#                rotates automatically at 1 MB, keeps 3 backups
# ============================================================

import logging
import os
from logging.handlers import RotatingFileHandler

# Log files are stored in backend/logs/
LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "logs")
LOG_FILE = os.path.join(LOG_DIR, "agent.log")


def get_logger(name: str) -> logging.Logger:
    """
    Returns a configured logger for the given module name.

    Usage in any file:
        from app.core.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Something happened")

    Args:
        name: Typically __name__ so log lines show which file they came from.
    """
    # Create the logs/ directory if it doesn't exist
    os.makedirs(LOG_DIR, exist_ok=True)

    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if get_logger is called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # Log format: timestamp [LEVEL] module_name — message
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler — only INFO and above to keep terminal clean
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # File handler — captures everything (DEBUG+) for detailed debugging
    # Rotates at 1 MB and keeps the last 3 backup files
    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
