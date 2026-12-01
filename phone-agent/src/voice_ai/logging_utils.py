"""JSON structured logging, tagged with call_id, ready for a CloudWatch
Logs -> Metric Filter pipeline (see infra/infra/compute_stack.py's
`PipelineLatencyMetricFilter`, which reads the `pipeline_latency_ms` field
this module lets callers attach).
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
from typing import Any

_call_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("call_id", default=None)


class CallIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.call_id = _call_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        call_id = getattr(record, "call_id", None)
        if call_id:
            payload["call_id"] = call_id
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(CallIdFilter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


def bind_call_id(call_id: str | None) -> contextvars.Token[str | None]:
    """Sets call_id for all logging on the current asyncio task; pair with
    `_call_id_var.reset(token)` (or just let the task end) to unbind."""
    return _call_id_var.set(call_id)


def unbind_call_id(token: contextvars.Token[str | None]) -> None:
    _call_id_var.reset(token)


def log_with_fields(logger: logging.Logger, level: int, message: str, **fields: Any) -> None:
    logger.log(level, message, extra={"extra_fields": fields})
