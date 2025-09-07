import logging
import sys
import json
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    """Simple JSON formatter for structured logs."""

    _builtin = {
        "name","msg","args","levelname","levelno","pathname","filename","module",
        "exc_info","exc_text","stack_info","lineno","funcName","created","msecs",
        "relativeCreated","thread","threadName","processName","process","message"
    }
    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", record.getMessage()),
        }
        # Attach request/session IDs if provided
        if hasattr(record, "request_id"):
            log_entry["request_id"] = record.request_id
        if hasattr(record, "session_id"):
            log_entry["session_id"] = record.session_id

        for k, v in record.__dict__.items():
            if k not in self._builtin and k not in ("event","request_id","session_id") and not k.startswith("_"):
                log_entry[k] = v

        if record.exc_info:
            log_entry["err"] = self.formatException(record.exc_info)
        return json.dumps(log_entry)


def init_logging(level: str = "INFO") -> None:
    """
    Initialize root logger with stdout handler.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.setLevel(log_level)
    root.handlers.clear()
    root.addHandler(handler)

    # Redirect uvicorn/fastapi logs into the same handler
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True
        logging.getLogger("uvicorn.error").disabled = True


def get_logger(name: str) -> logging.Logger:
    """Get a logger with a given name (use per-module)."""
    return logging.getLogger(name)
