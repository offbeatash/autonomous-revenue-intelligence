"""Structured JSON logging, correlation IDs, sensitive-field redaction, and operational event persistence."""

from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import re
from typing import Any
import uuid

from sqlalchemy import text

from src.agents.sql_tools import tenant_connection

correlation_id_var: ContextVar[str | None] = ContextVar("correlation_id", default=None)
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

SENSITIVE_KEY_RE = re.compile(
    r"(password|secret|token|authorization|api_key|jwt|conn_str|credential)",
    re.IGNORECASE,
)


def new_correlation_id() -> str:
    return uuid.uuid4().hex[:16]


def redact_sensitive(data: Any) -> Any:
    if isinstance(data, dict):
        return {
            k: ("[REDACTED]" if SENSITIVE_KEY_RE.search(str(k)) else redact_sensitive(v))
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [redact_sensitive(item) for item in data]
    if isinstance(data, str) and len(data) > 500:
        return data[:500] + "..."
    return data


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": correlation_id_var.get(),
            "request_id": request_id_var.get(),
        }
        for attr in ("org_id", "component", "event_type", "duration_ms", "status"):
            val = getattr(record, attr, None)
            if val is not None:
                payload[attr] = val
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_structured_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if not any(isinstance(h.formatter, JsonLogFormatter) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        root.handlers = [handler]
    root.setLevel(level)


def record_application_event(
    event_type: str,
    component: str,
    status: str = "ok",
    severity: str = "info",
    org_id: int | None = None,
    user_id: int | None = None,
    duration_ms: float | None = None,
    model_version: str | None = None,
    error_code: str | None = None,
    metadata: dict[str, Any] | None = None,
    engine=None,
) -> bool:
    """Persist operational telemetry to dbo.application_events (non-fatal fallback on DB outage)."""
    corr_id = correlation_id_var.get() or new_correlation_id()
    req_id = request_id_var.get()
    safe_meta = json.dumps(redact_sensitive(metadata or {}), default=str)
    params = {
        "org_id": org_id,
        "user_id": user_id,
        "request_id": req_id,
        "correlation_id": corr_id,
        "event_type": event_type[:100],
        "component": component[:80],
        "severity": severity if severity in {"debug", "info", "warning", "error", "critical"} else "info",
        "duration_ms": round(float(duration_ms), 2) if duration_ms is not None else None,
        "status": status[:30],
        "model_version": model_version[:50] if model_version else None,
        "error_code": error_code[:100] if error_code else None,
        "metadata_json": safe_meta,
    }
    sql = text(
        """
        INSERT INTO dbo.application_events (
            org_id, user_id, request_id, correlation_id, event_type, component,
            severity, duration_ms, status, model_version, error_code, metadata_json
        ) VALUES (
            :org_id, :user_id, :request_id, :correlation_id, :event_type, :component,
            :severity, :duration_ms, :status, :model_version, :error_code, :metadata_json
        )
        """
    )
    try:
        if engine is not None:
            with engine.begin() as conn:
                if org_id is not None:
                    conn.execute(
                        text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
                        {"oid": int(org_id)},
                    )
                conn.execute(sql, params)
        else:
            with tenant_connection(role="alert_writer", org_id=org_id, commit=True) as conn:
                conn.execute(sql, params)
        return True
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Operational telemetry persistence failed (%s): %s",
            event_type,
            type(exc).__name__,
        )
        return False
