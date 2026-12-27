"""Logging without private data."""

import logging
import traceback

logger = logging.getLogger(__name__)


def log_failure(what: str, error: BaseException) -> None:
    """Messages can contain an address or a prompt, so only the type and place are logged."""
    place = traceback.extract_tb(error.__traceback__)[-1]
    logger.error("%s failed: %s in %s:%s", what, type(error).__name__, place.filename, place.lineno)
