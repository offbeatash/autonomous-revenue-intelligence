"""Database-backed, tenant-scoped Idempotency-Key handling for write endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from typing import Any

from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.agents.sql_tools import tenant_connection


@dataclass(frozen=True)
class IdempotencyOutcome:
    action: str  # "proceed" | "replay"
    status_code: int | None = None
    body: Any = None


def hash_idempotency_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()


def compute_request_fingerprint(
    method: str,
    route: str,
    payload: dict[str, Any] | None = None,
    query_params: dict[str, Any] | None = None,
) -> str:
    canonical = json.dumps(
        {
            "method": method.upper(),
            "route": route,
            "payload": payload or {},
            "query": query_params or {},
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _ttl_seconds() -> int:
    return max(60, int(os.getenv("IDEMPOTENCY_TTL_SECONDS", "86400")))


def _conn_ctx(org_id: int, engine=None, commit: bool = True):
    if engine is not None:
        return engine.begin() if commit else engine.connect()
    return tenant_connection(role="alert_writer", org_id=org_id, commit=commit)


def _set_org_context_if_mssql(conn, org_id: int) -> None:
    if conn.dialect.name != "sqlite":
        conn.execute(
            text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
            {"oid": int(org_id)},
        )


def begin_idempotent_operation(
    org_id: int,
    user_id: int,
    operation_key: str,
    raw_idempotency_key: str,
    request_fingerprint: str,
    engine=None,
) -> IdempotencyOutcome:
    """Acquire idempotency lock via unique constraint; replay or conflict if key already exists."""
    key_hash = hash_idempotency_key(raw_idempotency_key)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    expires_at = now_utc + timedelta(seconds=_ttl_seconds())

    with _conn_ctx(org_id=org_id, engine=engine, commit=True) as conn:
        _set_org_context_if_mssql(conn, org_id)
        try:
            conn.execute(
                text(
                    """
                    INSERT INTO dbo.api_idempotency_records (
                        org_id, user_id, operation_key, idempotency_key_hash,
                        request_fingerprint, status, created_at, updated_at, expires_at
                    ) VALUES (
                        :oid, :uid, :op, :khash,
                        :fp, 'processing', :now_ts, :now_ts, :exp_ts
                    )
                    """
                ),
                {
                    "oid": int(org_id),
                    "uid": int(user_id),
                    "op": operation_key[:120],
                    "khash": key_hash,
                    "fp": request_fingerprint,
                    "now_ts": now_utc,
                    "exp_ts": expires_at,
                },
            )
            return IdempotencyOutcome(action="proceed")
        except IntegrityError:
            pass

    # Record exists in scope; inspect state and enforce payload/status rules
    with _conn_ctx(org_id=org_id, engine=engine, commit=True) as conn:
        _set_org_context_if_mssql(conn, org_id)
        row = conn.execute(
            text(
                """
                SELECT idempotency_id, request_fingerprint, status, response_status, response_body, expires_at
                FROM dbo.api_idempotency_records
                WHERE org_id = :oid
                  AND user_id = :uid
                  AND operation_key = :op
                  AND idempotency_key_hash = :khash
                """
            ),
            {
                "oid": int(org_id),
                "uid": int(user_id),
                "op": operation_key[:120],
                "khash": key_hash,
            },
        ).mappings().first()

        if row is None:
            return begin_idempotent_operation(
                org_id, user_id, operation_key, raw_idempotency_key, request_fingerprint, engine=engine
            )

        exp = row["expires_at"]
        if isinstance(exp, str):
            exp = datetime.fromisoformat(exp)
        if exp is not None and exp.tzinfo is not None:
            exp = exp.astimezone(timezone.utc).replace(tzinfo=None)

        if exp is not None and exp <= now_utc and row["status"] != "processing":
            conn.execute(
                text(
                    """
                    UPDATE dbo.api_idempotency_records
                    SET request_fingerprint = :fp,
                        status = 'processing',
                        response_status = NULL,
                        response_body = NULL,
                        updated_at = :now_ts,
                        expires_at = :exp_ts
                    WHERE idempotency_id = :iid
                    """
                ),
                {"fp": request_fingerprint, "now_ts": now_utc, "exp_ts": expires_at, "iid": row["idempotency_id"]},
            )
            return IdempotencyOutcome(action="proceed")

        if row["request_fingerprint"] != request_fingerprint:
            raise HTTPException(
                status_code=409,
                detail={
                    "detail": "Idempotency-Key already used with a different request payload.",
                    "error_code": "idempotency_key_payload_mismatch",
                },
            )

        st = row["status"]
        if st == "processing":
            raise HTTPException(
                status_code=409,
                detail={
                    "detail": "An operation with this Idempotency-Key is currently in progress.",
                    "error_code": "idempotency_operation_in_progress",
                },
                headers={"Retry-After": "2"},
            )

        if st == "failed_retryable":
            conn.execute(
                text(
                    """
                    UPDATE dbo.api_idempotency_records
                    SET status = 'processing',
                        response_status = NULL,
                        response_body = NULL,
                        updated_at = :now_ts
                    WHERE idempotency_id = :iid
                    """
                ),
                {"now_ts": now_utc, "iid": row["idempotency_id"]},
            )
            return IdempotencyOutcome(action="proceed")

        parsed_body = json.loads(row["response_body"]) if row["response_body"] else {}
        return IdempotencyOutcome(
            action="replay",
            status_code=int(row["response_status"] or 200),
            body=parsed_body,
        )


def complete_idempotent_operation(
    org_id: int,
    user_id: int,
    operation_key: str,
    raw_idempotency_key: str,
    status_code: int,
    response_body: Any,
    engine=None,
) -> None:
    key_hash = hash_idempotency_key(raw_idempotency_key)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    serialized = json.dumps(response_body, default=str)
    with _conn_ctx(org_id=org_id, engine=engine, commit=True) as conn:
        _set_org_context_if_mssql(conn, org_id)
        conn.execute(
            text(
                """
                UPDATE dbo.api_idempotency_records
                SET status = 'completed',
                    response_status = :scode,
                    response_body = :rbody,
                    updated_at = :now_ts
                WHERE org_id = :oid
                  AND user_id = :uid
                  AND operation_key = :op
                  AND idempotency_key_hash = :khash
                """
            ),
            {
                "scode": int(status_code),
                "rbody": serialized,
                "now_ts": now_utc,
                "oid": int(org_id),
                "uid": int(user_id),
                "op": operation_key[:120],
                "khash": key_hash,
            },
        )


def fail_idempotent_operation(
    org_id: int,
    user_id: int,
    operation_key: str,
    raw_idempotency_key: str,
    retryable: bool,
    status_code: int | None = None,
    response_body: Any = None,
    engine=None,
) -> None:
    key_hash = hash_idempotency_key(raw_idempotency_key)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    status_val = "failed_retryable" if retryable else "failed_permanent"
    serialized = json.dumps(response_body, default=str) if response_body is not None else None
    with _conn_ctx(org_id=org_id, engine=engine, commit=True) as conn:
        _set_org_context_if_mssql(conn, org_id)
        conn.execute(
            text(
                """
                UPDATE dbo.api_idempotency_records
                SET status = :st,
                    response_status = :scode,
                    response_body = :rbody,
                    updated_at = :now_ts
                WHERE org_id = :oid
                  AND user_id = :uid
                  AND operation_key = :op
                  AND idempotency_key_hash = :khash
                """
            ),
            {
                "st": status_val,
                "scode": status_code,
                "rbody": serialized,
                "now_ts": now_utc,
                "oid": int(org_id),
                "uid": int(user_id),
                "op": operation_key[:120],
                "khash": key_hash,
            },
        )


def cleanup_expired_idempotency_records(org_id: int, engine=None) -> int:
    """Delete expired non-processing idempotency records."""
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    with _conn_ctx(org_id=org_id, engine=engine, commit=True) as conn:
        _set_org_context_if_mssql(conn, org_id)
        res = conn.execute(
            text(
                """
                DELETE FROM dbo.api_idempotency_records
                WHERE org_id = :oid
                  AND status <> 'processing'
                  AND expires_at <= :now_ts
                """
            ),
            {"oid": int(org_id), "now_ts": now_utc},
        )
        return int(res.rowcount or 0)
