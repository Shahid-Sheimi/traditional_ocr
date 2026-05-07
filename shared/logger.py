"""Logging setup."""
import sys
from loguru import logger
from shared.config import Config

def setup_logging(log_level: str = "INFO") -> logger:
    logger.remove()
    logger.add(sys.stderr, level=log_level)
    return logger