"""Rotating JSON structured logging with strict credential redaction."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from backend.shared.config import Settings

_RESERVED_LOG_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{8,12}:[A-Za-z0-9_-]{25,}\b"),  # Telegram bot token
    re.compile(
        r"(?i)(api_key|client_id|pin|totp_secret|bot_token|password|jwtToken|feedToken)"
        r"\s*[=:]\s*['\"]?([^\s,'\";]+)['\"]?"
    ),
)


def redact_secrets(text: str, secret_values: tuple[str, ...] = ()) -> str:
    """Mask known credential values and common token/PIN patterns."""
    masked = text
    for secret in secret_values:
        if secret and len(secret) >= 3:
            masked = masked.replace(secret, "***REDACTED***")

    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            masked = pattern.sub(r"\1=***REDACTED***", masked)
        else:
            masked = pattern.sub("***REDACTED***", masked)
    return masked


def _sanitize_value(val: Any, secret_values: tuple[str, ...]) -> Any:
    if isinstance(val, str):
        return redact_secrets(val, secret_values)
    if isinstance(val, dict):
        return {str(k): _sanitize_value(v, secret_values) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(v, secret_values) for v in val]
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    return redact_secrets(str(val), secret_values)


class SecretRedactingJsonFormatter(logging.Formatter):
    """Formats Python log records as single-line JSON with credentials masked."""

    def __init__(self, secret_values: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.secret_values = tuple(s for s in secret_values if s)

    def format(self, record: logging.LogRecord) -> str:
        msg = redact_secrets(record.getMessage(), self.secret_values)
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": msg,
        }
        for key, val in record.__dict__.items():
            if key not in _RESERVED_LOG_ATTRS and not key.startswith("_"):
                payload[key] = _sanitize_value(val, self.secret_values)
        if record.exc_info:
            payload["exception"] = redact_secrets(
                self.formatException(record.exc_info), self.secret_values
            )
        return json.dumps(payload, default=str)


def configure_structured_logging(
    settings: Settings,
    *,
    log_dir: str | Path = "logs",
) -> logging.Logger:
    """Configure console + rotating JSONL file logging with secret redaction."""
    secrets = tuple(
        val
        for val in (
            settings.angelone_api_key,
            settings.angelone_client_id,
            settings.angelone_pin,
            settings.angelone_totp_secret,
            settings.telegram_bot_token,
        )
        if val
    )
    formatter = SecretRedactingJsonFormatter(secret_values=secrets)

    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    # Avoid duplicating handlers across TestClient lifespan restarts
    for handler in list(root.handlers):
        if getattr(handler, "_trading_analyst_handler", False):
            root.removeHandler(handler)
            handler.close()

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler._trading_analyst_handler = True  # type: ignore[attr-defined]
    root.addHandler(stream_handler)

    try:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_path / "trading_analyst.jsonl",
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler._trading_analyst_handler = True  # type: ignore[attr-defined]
        root.addHandler(file_handler)
    except OSError:
        # Read-only container environments still retain structured stdout logging.
        pass

    return root
