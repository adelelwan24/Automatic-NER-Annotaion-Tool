"""Logging setup shared by the API, the pipeline and scripts.

All loggers live under the ``ner`` namespace::

    ner.api        requests, status codes, durations
    ner.pipeline   chunking and the per-text summary
    ner.llm        prompts, LLM calls, raw replies, JSON retries
    ner.resolve    candidate alignment, dropped candidates, overlap decisions
    ner.tokenize   BIO tagging checks
    ner.profile    profile loading

Levels (set with NER_LOG_LEVEL):
    DEBUG     everything needed to debug misbehaviour: prompt size, raw LLM replies, every candidate kept or
              dropped (with the reason), every overlap decision, per-chunk detail
    INFO      one line per request / text / LLM call with counts and timings (default)
    WARNING   things that probably need attention: invalid JSON from the LLM, truncated replies, all candidates
              dropped, empty results, entities that could not be tagged
    ERROR     failed requests
Text content (the input, raw replies) only appears at DEBUG, and NER_LOG_TEXT=false replaces it with length+hash.
"""
from __future__ import annotations

import hashlib
import json
import logging
import logging.handlers
import re
from contextvars import ContextVar

from .config import get_settings

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

ROOT = "ner"
logging.getLogger(ROOT).addHandler(logging.NullHandler())  # library use: silent unless configured

_TEXT_FMT = "%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s"


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str | None = None) -> logging.Logger:
    """Configure the ``ner`` logger from settings (idempotent). Returns the root ``ner`` logger."""
    s = get_settings()
    lvl = (level or s.log_level).upper()
    if lvl not in logging.getLevelNamesMapping():
        lvl = "INFO"
    logger = logging.getLogger(ROOT)
    for h in list(logger.handlers):
        if getattr(h, "_ner_handler", False):
            logger.removeHandler(h)

    formatter: logging.Formatter = _JsonFormatter() if s.log_format == "json" else logging.Formatter(_TEXT_FMT)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if s.log_file:
        handlers.append(logging.handlers.RotatingFileHandler(s.log_file, maxBytes=10_000_000, backupCount=5, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(formatter)
        h.addFilter(_RequestIdFilter())
        h._ner_handler = True  # type: ignore[attr-defined]
        logger.addHandler(h)
    logger.setLevel(lvl)
    logger.propagate = False
    return logger


def fmt_text(value: str, limit: int = 200) -> str:
    """Safe-to-log representation of user text or an LLM reply (DEBUG only; hidden when NER_LOG_TEXT=false)."""
    if not get_settings().log_text:
        return f"<{len(value)} chars sha1={hashlib.sha1(value.encode('utf-8')).hexdigest()[:8]}>"
    one_line = re.sub(r"\s+", " ", value)
    if len(one_line) > limit:
        one_line = one_line[:limit] + f"...(+{len(one_line) - limit} chars)"
    return repr(one_line)
