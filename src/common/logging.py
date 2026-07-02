"""
ADNP BioML Platform — Structured Logging
==========================================
Production-grade logging with structured output.

WHY NOT JUST print()?
1. print() goes to stdout — you can't separate normal output from errors
2. print() has no levels — you can't filter debug messages in production
3. print() has no timestamps — you can't trace when things happened
4. print() has no source — you can't tell which module logged a message

DESIGN DECISION:
We use Python's built-in logging module (not loguru, not structlog) because:
- Zero dependencies
- Industry standard — every Python developer knows it
- Integrates with MLflow, pytest, and every framework
- Rich formatting via the rich library for beautiful terminal output

USAGE:
    from src.common.logging import get_logger

    logger = get_logger(__name__)
    logger.info("Starting training", extra={"model": "xgboost", "folds": 5})
    logger.warning("Class imbalance detected: ratio %.2f", ratio)
    logger.error("Failed to fetch from NCBI", exc_info=True)
"""

import logging
import sys
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler


# Module-level console for rich output
_console = Console(stderr=True)

# Track if logging has been configured
_logging_configured = False


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    rich_output: bool = True,
) -> None:
    """
    Configure the root logger for the entire application.

    Call this ONCE at application startup (in scripts/train.py, etc.).
    Individual modules should use get_logger(__name__).

    Args:
        level: Logging level ("DEBUG", "INFO", "WARNING", "ERROR").
        log_file: Optional path to write logs to a file.
        rich_output: If True, use rich formatting for terminal output.
    """
    global _logging_configured
    if _logging_configured:
        return

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))

    # Remove any existing handlers (prevents duplicate logs)
    root_logger.handlers.clear()

    # Terminal handler
    if rich_output:
        handler = RichHandler(
            console=_console,
            show_time=True,
            show_path=True,
            markup=True,
            rich_tracebacks=True,
            tracebacks_show_locals=True,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
    else:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )

    root_logger.addHandler(handler)

    # File handler (if specified)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        root_logger.addHandler(file_handler)

    # Suppress noisy third-party loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)

    _logging_configured = True


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger for a specific module.

    Args:
        name: Module name, typically __name__.

    Returns:
        Configured logger instance.

    Example:
        logger = get_logger(__name__)
        logger.info("Processing %d sequences", len(sequences))
    """
    if not _logging_configured:
        setup_logging()
    return logging.getLogger(name)
