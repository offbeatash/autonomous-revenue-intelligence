"""Lightweight, tenant-scoped asynchronous investigation narrative jobs."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid

from sqlalchemy import text

from src.agents.investigator import build_deterministic_report, record_investigation_audit
from src.agents.narrative_agent import run_bounded_tool_loop
from src.agents.sql_tools import tenant_connection
from src.observability.logger import correlation_id_var, new_correlation_id, record_application_event
from src.utils.retry import RetryPolicy, is_retryable_db_error, is_retryable_llm_error, run_with_retry

logger = logging.getLogger(__name__)


def _conn_ctx(org_id: int, engine=None, commit: bool = False):
    if engine is not None:
        return engine.begin() if commit else engine.connect()
    return tenant_connection(role="alert_writer", org_id=org_id, commit=commit)


def create_investigation_job(
    org_id: int,
    account_id: int,
    billing_month_start: str,
    leak_type: str,
    created_by: str,
    idempotency_key: str | None = None,
    correlation_id: str | None = None,
    engine=None,
) -> tuple[dict, bool]:
    """Create or return an existing idempotent investigation job (returns (job_dict, created_new))."""
    idem = (idempotency_key or f"{org_id}:{account_id}:{billing_month_start}:{leak_type}").strip()[:150]
    corr = correlation_id or correlation_id_var.get() or new_correlation_id()
    job_id = uuid.uuid4().hex

    with _conn_ctx(org_id=org_id, engine=engine, commit=True) as conn:
        if engine is not None:
            conn.execute(
                text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
                {"oid": int(org_id)},
            )
        existing = conn.execute(
            text(
                """
                SELECT job_id, org_id, account_id, billing_month_start, leak_type, status,
                       idempotency_key, correlation_id, created_at
                FROM dbo.investigation_jobs
                WHERE org_id = :oid AND idempotency_key = :idem
                """
            ),
            {"oid": int(org_id), "idem": idem},
        ).mappings().first()
        if existing:
            return dict(existing), False

        conn.execute(
            text(
                """
                INSERT INTO dbo.investigation_jobs (
                    job_id, org_id, account_id, billing_month_start, leak_type,
                    status, idempotency_key, correlation_id, created_by
                ) VALUES (
                    :jid, :oid, :aid, :bms, :lt,
                    'queued', :idem, :corr, :cby
                )
                """
            ),
            {
                "jid": job_id,
                "oid": int(org_id),
                "aid": int(account_id),
                "bms": billing_month_start,
                "lt": leak_type,
                "idem": idem,
                "corr": corr,
                "cby": created_by[:150],
            },
        )
    return {
        "job_id": job_id,
        "org_id": int(org_id),
        "account_id": int(account_id),
        "billing_month_start": billing_month_start,
        "leak_type": leak_type,
        "status": "queued",
        "idempotency_key": idem,
        "correlation_id": corr,
    }, True


def execute_investigation_job(
    job_id: str,
    org_id: int,
    account_id: int,
    billing_month_start: str,
    leak_type: str,
    created_by: str,
    correlation_id: str | None = None,
    engine=None,
) -> dict:
    """Execute deterministic investigation + optional bounded tool loop and persist result atomically."""
    tok = correlation_id_var.set(correlation_id or new_correlation_id())
    t0 = time.perf_counter()
    policy = RetryPolicy.from_env("JOB_RETRY")
    attempt_counter = {"n": 0}
    try:
        def _run_once() -> dict:
            attempt_counter["n"] += 1
            with _conn_ctx(org_id=org_id, engine=engine, commit=True) as conn:
                if engine is not None:
                    conn.execute(
                        text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
                        {"oid": int(org_id)},
                    )
                conn.execute(
                    text(
                        "UPDATE dbo.investigation_jobs SET status = 'running', started_at = SYSUTCDATETIME() WHERE job_id = :jid AND org_id = :oid"
                    ),
                    {"jid": job_id, "oid": int(org_id)},
                )

            report = build_deterministic_report(
                leak_type=leak_type,
                account_id=account_id,
                billing_month_start=billing_month_start,
                org_id=org_id,
            )
            tool_result = run_bounded_tool_loop(report, org_id=org_id)
            report["tool_loop_summary"] = {
                "used_tool_loop": tool_result["used_tool_loop"],
                "ambiguity_reasons": tool_result["ambiguity_reasons"],
                "claims": tool_result["claims"],
                "rejected_claims": tool_result["rejected_claims"],
                "reason": tool_result["reason"],
            }
            if not tool_result.get("fallback_used"):
                report["executive_summary"] = tool_result["narrative"]

            app_env = os.getenv("APP_ENV", "development").strip().lower()
            if app_env == "production" or os.getenv("PERSIST_INVESTIGATION_AUDIT", "1").strip() == "1":
                record_investigation_audit(report, investigated_by=created_by, org_id=org_id)

            result_json = json.dumps(report, default=str)
            with _conn_ctx(org_id=org_id, engine=engine, commit=True) as conn:
                if engine is not None:
                    conn.execute(
                        text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
                        {"oid": int(org_id)},
                    )
                conn.execute(
                    text(
                        """
                        UPDATE dbo.investigation_jobs
                        SET status = 'completed',
                            result_json = :rjson,
                            completed_at = SYSUTCDATETIME()
                        WHERE job_id = :jid AND org_id = :oid
                        """
                    ),
                    {"rjson": result_json, "jid": job_id, "oid": int(org_id)},
                )
            return report

        report = run_with_retry(
            "investigation_job",
            _run_once,
            is_retryable=lambda e: is_retryable_db_error(e) or is_retryable_llm_error(e),
            policy=policy,
        )

        record_application_event(
            event_type="investigation_job_completed",
            component="investigation_jobs",
            status="completed",
            org_id=org_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            metadata={"job_id": job_id, "account_id": account_id, "attempts": attempt_counter["n"]},
            engine=engine,
        )
        return {"job_id": job_id, "status": "completed", "attempts": attempt_counter["n"], "result": report}
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {str(exc)[:800]}"
        try:
            with _conn_ctx(org_id=org_id, engine=engine, commit=True) as conn:
                if engine is not None:
                    conn.execute(
                        text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
                        {"oid": int(org_id)},
                    )
                conn.execute(
                    text(
                        """
                        UPDATE dbo.investigation_jobs
                        SET status = 'failed',
                            error_message = :err,
                            completed_at = SYSUTCDATETIME()
                        WHERE job_id = :jid AND org_id = :oid
                        """
                    ),
                    {"err": err_msg, "jid": job_id, "oid": int(org_id)},
                )
        except Exception:
            logger.exception("Failed to mark investigation job %s as failed.", job_id)
        record_application_event(
            event_type="investigation_job_failed",
            component="investigation_jobs",
            status="failed",
            severity="error",
            org_id=org_id,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            error_code=type(exc).__name__,
            metadata={"job_id": job_id},
            engine=engine,
        )
        return {"job_id": job_id, "status": "failed", "error": err_msg}
    finally:
        correlation_id_var.reset(tok)


def get_investigation_job(job_id: str, org_id: int, engine=None) -> dict | None:
    with _conn_ctx(org_id=org_id, engine=engine, commit=False) as conn:
        if engine is not None:
            conn.execute(
                text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
                {"oid": int(org_id)},
            )
        row = conn.execute(
            text(
                """
                SELECT job_id, org_id, account_id, billing_month_start, leak_type, status,
                       idempotency_key, correlation_id, result_json, error_message,
                       created_at, started_at, completed_at
                FROM dbo.investigation_jobs
                WHERE job_id = :jid AND org_id = :oid
                """
            ),
            {"jid": job_id, "oid": int(org_id)},
        ).mappings().first()
    if not row:
        return None
    out = dict(row)
    if out.get("result_json"):
        out["result"] = json.loads(out["result_json"])
    return out
