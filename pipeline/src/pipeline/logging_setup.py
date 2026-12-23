"""Единая настройка логирования конвейера."""

from __future__ import annotations

import logging
import os

DEFAULT_LEVEL = "INFO"
LEVEL_ENV_VAR = "PIPELINE_LOG_LEVEL"

_configured = False


def setup_logging(level: str | None = None) -> logging.Logger:
    """Настроить корневой логгер и вернуть логгер пакета.

    Уровень берётся из аргумента, иначе из PIPELINE_LOG_LEVEL, иначе INFO.
    """
    global _configured
    logger = logging.getLogger("pipeline")

    if _configured:
        return logger

    resolved = (level or os.environ.get(LEVEL_ENV_VAR, DEFAULT_LEVEL)).upper()
    numeric = getattr(logging, resolved, None)
    if not isinstance(numeric, int):
        numeric = logging.INFO

    handler: logging.Handler
    try:
        from rich.logging import RichHandler

        handler = RichHandler(rich_tracebacks=True, show_path=False, markup=False)
        fmt = "%(message)s"
    except Exception:  # rich не установлен — обычный форматтер
        handler = logging.StreamHandler()
        fmt = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

    handler.setFormatter(logging.Formatter(fmt))
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(numeric)
    logger.propagate = False
    _configured = True
    logger.debug("логирование настроено на уровне %s", resolved)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Логгер вида `pipeline.<module>`."""
    if name:
        return logging.getLogger(f"pipeline.{name}")
    return logging.getLogger("pipeline")