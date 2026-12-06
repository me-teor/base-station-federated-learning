"""Configure logging for CLI commands and future experiment runs."""

import logging
from pathlib import Path


def configure_logging(
    level: str = "INFO", *, log_file: Path | None = None
) -> logging.Logger:
    """Route project logs to stderr and optionally to a caller-supplied file."""
    logger = logging.getLogger("base_station_fl")
    logger.setLevel(level.upper())
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
