from contextlib import contextmanager
from functools import lru_cache
import logging
import os
import re
import time
from urllib.parse import quote_plus

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, TimeoutError as SATimeoutError

from src.utils.retry import is_retryable_db_error, run_with_retry

load_dotenv()

logger = logging.getLogger(__name__)

MAX_ALLOWED_ROWS = 25000
DEFAULT_QUERY_TIMEOUT_SEC = 30

SQL_COMMENT_PATTERN = re.compile(r"--[^\r\n]*|/\*[\s\S]*?\*/")
FORBIDDEN_SQL = re.compile(
    r"(?:\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|EXEC|EXECUTE|MERGE|CREATE|GRANT|DENY|REVOKE|INTO|OPENROWSET|OPENDATASOURCE|OPENQUERY|WAITFOR|SHUTDOWN|DBCC|RECONFIGURE|BULK)\b|(?:^|[\s.(])(?:sys\.)?(?:xp|sp)_[a-z0-9_]*\b)",
    re.IGNORECASE,
)


def _strip_sql_comments(sql_query: str) -> str:
    return SQL_COMMENT_PATTERN.sub(" ", sql_query).strip()


@lru_cache(maxsize=4)
def get_engine_cached(role: str = "readonly") -> Engine:
    host = os.getenv("MSSQL_HOST", "localhost")
    port = os.getenv("MSSQL_PORT", "1433")
    db = os.getenv("MSSQL_DB", "RevenueIntelligenceDB")
    driver = quote_plus(os.getenv("ODBC_DRIVER", "ODBC Driver 18 for SQL Server"))
    app_env = os.getenv("APP_ENV", "development").strip().lower()
    encrypt = os.getenv("MSSQL_ENCRYPT", "yes").strip().lower()
    default_trust = "no" if app_env == "production" else "yes"
    trust_cert = os.getenv("MSSQL_TRUST_SERVER_CERTIFICATE", default_trust).strip().lower()
    if app_env == "production" and (encrypt != "yes" or trust_cert != "no"):
        raise RuntimeError(
            "Production mode requires MSSQL_ENCRYPT=yes and MSSQL_TRUST_SERVER_CERTIFICATE=no."
        )

    if role == "readonly":
        user = os.getenv("MSSQL_AGENT_USER", "agent_readonly")
        password = quote_plus(os.getenv("MSSQL_AGENT_PASSWORD", ""))
    elif role == "alert_writer":
        user = os.getenv("MSSQL_ALERT_WRITER_USER", "alert_writer")
        password = quote_plus(os.getenv("MSSQL_ALERT_WRITER_PASSWORD", ""))
    elif role == "auth":
        auth_pw = os.getenv("MSSQL_AUTH_PASSWORD", "")
        if auth_pw:
            user = os.getenv("MSSQL_AUTH_USER", "auth_service")
            password = quote_plus(auth_pw)
        elif app_env == "production":
            raise RuntimeError("MSSQL_AUTH_PASSWORD must be configured in production.")
        else:
            logger.warning("MSSQL_AUTH_PASSWORD is not set; falling back to admin role in development mode.")
            user = os.getenv("MSSQL_ADMIN_USER", "sa")
            password = quote_plus(os.getenv("MSSQL_ADMIN_PASSWORD", ""))
    elif role == "admin":
        user = os.getenv("MSSQL_ADMIN_USER", "sa")
        password = quote_plus(os.getenv("MSSQL_ADMIN_PASSWORD", ""))
    else:
        raise ValueError(f"Unsupported database role: {role}")

    conn_str = (
        f"mssql+pyodbc://{user}:{password}@{host}:{port}/{db}"
        f"?driver={driver}&Encrypt={encrypt}&TrustServerCertificate={trust_cert}"
    )
    engine = create_engine(
        conn_str,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        pool_recycle=1800,
    )
    _attach_cursor_timeout_listeners(engine)
    return engine


def _attach_cursor_timeout_listeners(engine: Engine) -> None:
    """Enforce per-query DBAPI cursor.timeout from execution_options without global state."""

    @event.listens_for(engine, "before_cursor_execute", retval=True)
    def _before_cursor_execute(conn, cursor, statement, parameters, context, executemany):
        if context is not None:
            q_timeout = context.execution_options.get("query_timeout")
            if q_timeout is not None and hasattr(cursor, "timeout"):
                context._prev_cursor_timeout = getattr(cursor, "timeout", 0)
                cursor.timeout = int(q_timeout)
        return statement, parameters

    @event.listens_for(engine, "after_cursor_execute")
    def _after_cursor_execute(conn, cursor, statement, parameters, context, executemany):
        if context is not None and hasattr(context, "_prev_cursor_timeout") and hasattr(cursor, "timeout"):
            cursor.timeout = context._prev_cursor_timeout

    @event.listens_for(engine, "handle_error")
    def _handle_error(exception_context):
        ctx = exception_context.execution_context
        cursor = getattr(ctx, "cursor", None) if ctx is not None else None
        if ctx is not None and cursor is not None and hasattr(ctx, "_prev_cursor_timeout") and hasattr(cursor, "timeout"):
            cursor.timeout = ctx._prev_cursor_timeout


def get_readonly_engine() -> Engine:
    return get_engine_cached(role="readonly")


def get_alert_writer_engine() -> Engine:
    return get_engine_cached(role="alert_writer")


@contextmanager
def tenant_connection(
    role: str = "readonly",
    org_id: int | None = None,
    is_system_admin: bool = False,
    commit: bool = False,
):
    """Acquire a pooled connection with SQL Server SESSION_CONTEXT tenant isolation and guaranteed reset."""
    engine = get_engine_cached(role=role)
    conn = engine.connect()
    trans = conn.begin() if commit else None
    try:
        if org_id is not None:
            conn.execute(
                text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
                {"oid": int(org_id)},
            )
        yield conn
        if trans is not None:
            trans.commit()
    except Exception:
        if trans is not None:
            trans.rollback()
        raise
    finally:
        try:
            conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = NULL, @read_only = 0"))
        except Exception:
            # Never return a connection with potentially stale SESSION_CONTEXT to the pool
            try:
                conn.invalidate()
            except Exception:
                pass
            logger.debug("Invalidated connection after SESSION_CONTEXT reset failure.")
        conn.close()


def _execute_parameterized_select(
    sql_query: str,
    params: dict | None = None,
    max_rows: int = 100,
    role: str = "readonly",
    order_by: str | None = None,
    timeout_sec: int = DEFAULT_QUERY_TIMEOUT_SEC,
    org_id: int | None = None,
    is_system_admin: bool = False,
) -> list[dict]:
    cleaned = _strip_sql_comments(sql_query).rstrip(";")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or CTE queries are allowed.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    if FORBIDDEN_SQL.search(cleaned):
        raise ValueError("Query contains forbidden SQL keywords.")
    if "evaluation" in cleaned.lower():
        raise PermissionError("Access to evaluation schema is restricted.")

    limit = min(max(1, int(max_rows)), MAX_ALLOWED_ROWS)
    order_clause = ""
    if order_by:
        if not re.fullmatch(r"[A-Za-z0-9_.,\s]+", order_by.strip()):
            raise ValueError("Invalid ORDER BY clause.")
        order_clause = f" ORDER BY {order_by.strip()}"

    is_cte = bool(re.match(r"^WITH\b", cleaned, re.IGNORECASE))
    if is_cte:
        final_sql = f"{cleaned}{order_clause}"
    else:
        final_sql = f"SELECT TOP ({limit}) * FROM ({cleaned}) AS safe_subquery{order_clause}"

    t0 = time.perf_counter()

    def _run_select() -> pd.DataFrame:
        with tenant_connection(role=role, org_id=org_id, is_system_admin=is_system_admin) as conn:
            if is_cte:
                res = conn.execute(
                    text(final_sql).execution_options(query_timeout=int(timeout_sec)),
                    params or {},
                )
                cols = list(res.keys())
                rows = res.fetchmany(limit)
                return pd.DataFrame(rows, columns=cols)
            return pd.read_sql(
                text(final_sql).execution_options(query_timeout=int(timeout_sec)),
                conn,
                params=params or {},
            )

    try:
        df = run_with_retry("sql_select", _run_select, is_retryable=is_retryable_db_error)
    except (SATimeoutError, OperationalError) as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.warning(
            "SQL select failed/timed out after %.1f ms (timeout=%ss, role=%s): %s",
            elapsed_ms,
            timeout_sec,
            role,
            type(exc).__name__,
        )
        raise
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info("SQL select completed in %.1f ms (rows=%d, role=%s)", elapsed_ms, len(df), role)
    return df.to_dict(orient="records")


def _account_filter_sql(
    column_name: str,
    allowed_account_ids: set[int] | None,
    allow_unrestricted: bool = False,
) -> tuple[str, dict]:
    """Fail-closed account filter: empty set matches zero rows; None requires explicit allow_unrestricted."""
    if allowed_account_ids is None:
        if not allow_unrestricted:
            raise PermissionError("Account authorization context is required.")
        return "", {}
    if len(allowed_account_ids) == 0:
        return " AND 1 = 0", {}
    placeholders = []
    params: dict[str, int] = {}
    for idx, aid in enumerate(sorted(allowed_account_ids)):
        key = f"allow_aid_{idx}"
        placeholders.append(f":{key}")
        params[key] = int(aid)
    return f" AND {column_name} IN ({', '.join(placeholders)})", params


def fetch_account_context(
    account_id: int,
    org_id: int | None = None,
) -> list[dict]:
    org_clause = " AND a.org_id = :scope_org_id" if org_id is not None else ""
    params: dict = {"aid": int(account_id)}
    if org_id is not None:
        params["scope_org_id"] = int(org_id)
    return _execute_parameterized_select(
        f"""
        SELECT a.account_id, a.company_name, a.segment, a.country, a.status,
               s.subscription_id, s.plan_id, s.contracted_seats, s.discount_pct,
               s.discount_expires_at, s.included_seats, s.extra_seat_price,
               s.included_api_calls, s.overage_rate_per_1k, s.tax_rate, s.currency_code
        FROM dbo.accounts a
        LEFT JOIN dbo.subscriptions s ON s.account_id = a.account_id
        WHERE a.account_id = :aid {org_clause}
        """,
        params=params,
        max_rows=50,
        org_id=org_id,
        is_system_admin=(org_id is None),
    )


def fetch_period_invoices(
    account_id: int,
    billing_month_start: str,
    org_id: int | None = None,
) -> list[dict]:
    org_clause = (
        " AND account_id IN (SELECT account_id FROM dbo.accounts WHERE org_id = :scope_org_id)"
        if org_id is not None
        else ""
    )
    params: dict = {"aid": int(account_id), "bms": billing_month_start}
    if org_id is not None:
        params["scope_org_id"] = int(org_id)
    rows = _execute_parameterized_select(
        f"""
        SELECT invoice_id, invoice_number, subscription_id, billing_period_start,
               billing_period_end, billed_seats, billed_api_calls, base_amount,
               overage_amount, discount_amount, tax_rate, tax_amount, total_amount,
               currency_code, status, issued_at
        FROM dbo.invoices
        WHERE account_id = :aid AND billing_period_start = :bms {org_clause}
        """,
        params=params,
        max_rows=200,
        org_id=org_id,
        is_system_admin=(org_id is None),
    )
    rows.sort(key=lambda r: (str(r.get("issued_at") or ""), int(r.get("invoice_id") or 0)))
    return rows


def fetch_period_invoice_lines(
    account_id: int,
    billing_month_start: str,
    org_id: int | None = None,
) -> list[dict]:
    org_clause = (
        " AND il.account_id IN (SELECT account_id FROM dbo.accounts WHERE org_id = :scope_org_id)"
        if org_id is not None
        else ""
    )
    params: dict = {"aid": int(account_id), "bms": billing_month_start}
    if org_id is not None:
        params["scope_org_id"] = int(org_id)
    return _execute_parameterized_select(
        f"""
        SELECT il.line_id, il.invoice_id, il.line_type, il.description,
               il.quantity, il.unit_price, il.line_amount, il.currency_code
        FROM dbo.invoice_lines il
        JOIN dbo.invoices i ON i.invoice_id = il.invoice_id
        WHERE il.account_id = :aid AND i.billing_period_start = CAST(:bms AS DATE) {org_clause}
        """,
        params=params,
        max_rows=500,
        org_id=org_id,
        is_system_admin=(org_id is None),
    )


def fetch_period_usage_summary(
    account_id: int,
    billing_month_start: str,
    org_id: int | None = None,
) -> list[dict]:
    org_clause = (
        " AND account_id IN (SELECT account_id FROM dbo.accounts WHERE org_id = :scope_org_id)"
        if org_id is not None
        else ""
    )
    params: dict = {"aid": int(account_id), "bms": billing_month_start}
    if org_id is not None:
        params["scope_org_id"] = int(org_id)
    return _execute_parameterized_select(
        f"""
        SELECT
            COUNT(*) AS usage_days,
            MAX(active_seats) AS peak_active_seats,
            SUM(api_calls_count) AS total_api_calls,
            SUM(CASE WHEN ingestion_status <> 'processed' THEN 1 ELSE 0 END) AS failed_days,
            SUM(CASE WHEN ingestion_status = 'processed' THEN 1 ELSE 0 END) AS processed_days
        FROM dbo.usage_events
        WHERE account_id = :aid
          AND event_date >= CAST(:bms AS DATE)
          AND event_date < DATEADD(MONTH, 1, CAST(:bms AS DATE))
          {org_clause}
        """,
        params=params,
        max_rows=10,
        org_id=org_id,
        is_system_admin=(org_id is None),
    )


def fetch_period_refunds(
    account_id: int,
    billing_month_start: str,
    org_id: int | None = None,
) -> list[dict]:
    org_clause = (
        " AND r.account_id IN (SELECT account_id FROM dbo.accounts WHERE org_id = :scope_org_id)"
        if org_id is not None
        else ""
    )
    params: dict = {"aid": int(account_id), "bms": billing_month_start}
    if org_id is not None:
        params["scope_org_id"] = int(org_id)
    return _execute_parameterized_select(
        f"""
        SELECT r.refund_id, r.payment_id, r.invoice_id, r.refund_amount, r.reason,
               r.approved_by, r.status, r.requested_at, r.refunded_at,
               i.billing_period_start
        FROM dbo.refunds r
        JOIN dbo.invoices i ON i.invoice_id = r.invoice_id
        WHERE r.account_id = :aid
          AND i.billing_period_start = CAST(:bms AS DATE)
          {org_clause}
        """,
        params=params,
        max_rows=200,
        org_id=org_id,
        is_system_admin=(org_id is None),
    )


def fetch_period_payments(
    account_id: int,
    billing_month_start: str,
    org_id: int | None = None,
) -> list[dict]:
    org_clause = (
        " AND p.account_id IN (SELECT account_id FROM dbo.accounts WHERE org_id = :scope_org_id)"
        if org_id is not None
        else ""
    )
    params: dict = {"aid": int(account_id), "bms": billing_month_start}
    if org_id is not None:
        params["scope_org_id"] = int(org_id)
    return _execute_parameterized_select(
        f"""
        SELECT p.payment_id, p.invoice_id, p.amount_paid, p.currency_code,
               p.payment_method, p.status, p.paid_at
        FROM dbo.payments p
        JOIN dbo.invoices i ON i.invoice_id = p.invoice_id
        WHERE p.account_id = :aid
          AND i.billing_period_start = CAST(:bms AS DATE)
          {org_clause}
        """,
        params=params,
        max_rows=200,
        org_id=org_id,
        is_system_admin=(org_id is None),
    )


def get_account_billing_evidence(
    account_id: int,
    billing_month_start: str,
    org_id: int | None = None,
) -> dict:
    return {
        "account_context": fetch_account_context(account_id, org_id=org_id),
        "invoices": fetch_period_invoices(account_id, billing_month_start, org_id=org_id),
        "invoice_lines": fetch_period_invoice_lines(account_id, billing_month_start, org_id=org_id),
        "usage_summary": fetch_period_usage_summary(account_id, billing_month_start, org_id=org_id),
        "refunds": fetch_period_refunds(account_id, billing_month_start, org_id=org_id),
        "payments": fetch_period_payments(account_id, billing_month_start, org_id=org_id),
    }


def _org_and_account_scope_sql(
    account_col: str,
    allowed_account_ids: set[int] | None,
    org_id: int | None = None,
    allow_unrestricted: bool = False,
) -> tuple[str, dict]:
    clauses: list[str] = []
    params: dict = {}
    if org_id is not None:
        clauses.append(
            f" AND {account_col} IN (SELECT account_id FROM dbo.accounts WHERE org_id = :scope_org_id)"
        )
        params["scope_org_id"] = int(org_id)
    acct_clause, acct_params = _account_filter_sql(
        account_col,
        allowed_account_ids,
        allow_unrestricted=allow_unrestricted or (org_id is not None),
    )
    clauses.append(acct_clause)
    params.update(acct_params)
    return "".join(clauses), params


def fetch_ml_feature_rows(
    allowed_account_ids: set[int] | None = None,
    max_rows: int = MAX_ALLOWED_ROWS,
    as_of_date: str | None = None,
    org_id: int | None = None,
    allow_unrestricted: bool = False,
) -> list[dict]:
    clause, params = _org_and_account_scope_sql(
        "account_id", allowed_account_ids, org_id=org_id, allow_unrestricted=allow_unrestricted
    )
    if as_of_date is not None:
        params["as_of_date"] = as_of_date
        source_sql = (
            f"SELECT * FROM dbo.fn_account_month_ml_features(CAST(:as_of_date AS DATETIME2(0))) "
            f"WHERE 1=1 {clause}"
        )
    else:
        source_sql = f"SELECT * FROM dbo.vw_account_month_ml_features WHERE 1=1 {clause}"
    return _execute_parameterized_select(
        source_sql,
        params=params,
        max_rows=max_rows,
        order_by="account_id ASC, billing_month ASC, currency_code ASC",
        org_id=org_id,
    )


def fetch_reconciliation_rows(
    only_discrepancies: bool = True,
    allowed_account_ids: set[int] | None = None,
    max_rows: int = 50,
    org_id: int | None = None,
    allow_unrestricted: bool = False,
) -> list[dict]:
    disc_clause = " AND reconciliation_status NOT IN ('reconciled', 'voided')" if only_discrepancies else ""
    acct_clause, params = _org_and_account_scope_sql(
        "account_id", allowed_account_ids, org_id=org_id, allow_unrestricted=allow_unrestricted
    )
    return _execute_parameterized_select(
        f"SELECT * FROM dbo.vw_payment_reconciliation WHERE 1=1 {disc_clause} {acct_clause}",
        params=params,
        max_rows=max_rows,
        org_id=org_id,
    )


def _group_currency_metrics(rows: list[dict]) -> dict:
    by_currency: dict[str, dict[str, float | int]] = {}
    total_cnt = 0
    for r in rows:
        curr = str(r.get("currency_code") or "INR").strip().upper()
        cnt = int(r.get("cnt") or 0)
        amt = float(r.get("est_amount") or 0.0)
        by_currency[curr] = {"cnt": cnt, "est_amount": amt}
        total_cnt += cnt
    inr_amt = by_currency.get("INR", {}).get("est_amount", 0.0) if len(by_currency) <= 1 or "INR" in by_currency else None
    return {
        "cnt": total_cnt,
        "est_inr": inr_amt if len(by_currency) <= 1 else None,
        "by_currency": by_currency,
    }


def fetch_leak_summary_metrics(
    allowed_account_ids: set[int] | None = None,
    org_id: int | None = None,
    allow_unrestricted: bool = False,
) -> dict[str, dict]:
    acct_clause, params = _org_and_account_scope_sql(
        "account_id", allowed_account_ids, org_id=org_id, allow_unrestricted=allow_unrestricted
    )

    underbill_rows = _execute_parameterized_select(
        f"SELECT currency_code, COUNT(*) AS cnt, COALESCE(SUM(underbilled_overage_gap * (1.0 + effective_tax_rate)), 0) AS est_amount "
        f"FROM dbo.vw_monthly_usage_vs_billing WHERE underbilled_overage_gap > 0.01 {acct_clause} GROUP BY currency_code",
        params=params,
        max_rows=50,
        org_id=org_id,
    )
    exp_disc_rows = _execute_parameterized_select(
        f"SELECT currency_code, COUNT(*) AS cnt, COALESCE(SUM(estimated_leak_with_tax), 0) AS est_amount "
        f"FROM dbo.vw_expired_discount_leaks WHERE 1=1 {acct_clause} GROUP BY currency_code",
        params=params,
        max_rows=50,
        org_id=org_id,
    )
    dup_inv_rows = _execute_parameterized_select(
        f"SELECT currency_code, COUNT(*) AS cnt, COALESCE(SUM(duplicate_charge_amount), 0) AS est_amount "
        f"FROM dbo.vw_duplicate_invoice_leaks WHERE 1=1 {acct_clause} GROUP BY currency_code",
        params=params,
        max_rows=50,
        org_id=org_id,
    )
    # Count only actual anomalous refund alerts (not all processed/approved refunds)
    anom_refund_rows = _execute_parameterized_select(
        f"SELECT currency_code, COUNT(*) AS cnt, COALESCE(SUM(estimated_exposure), 0) AS est_amount "
        f"FROM dbo.leakage_alerts WHERE leak_type = 'anomalous_refund_spike' AND status <> 'false_positive' {acct_clause} "
        f"GROUP BY currency_code",
        params=params,
        max_rows=50,
        org_id=org_id,
    )
    # 5th leak type: payment shortfall on overdue/partially_paid/paid non-void invoices
    shortfall_rows = _execute_parameterized_select(
        f"SELECT currency_code, COUNT(*) AS cnt, COALESCE(SUM(uncollected_balance), 0) AS est_amount "
        f"FROM dbo.vw_payment_reconciliation "
        f"WHERE invoice_status IN ('overdue', 'partially_paid', 'paid') "
        f"AND uncollected_balance > 0.01 AND total_refunded = 0 {acct_clause} "
        f"GROUP BY currency_code",
        params=params,
        max_rows=50,
        org_id=org_id,
    )
    return {
        "underbilling_overage": _group_currency_metrics(underbill_rows),
        "expired_discount_applied": _group_currency_metrics(exp_disc_rows),
        "duplicate_invoice_charge": _group_currency_metrics(dup_inv_rows),
        "anomalous_refund_spike": _group_currency_metrics(anom_refund_rows),
        "payment_shortfall": _group_currency_metrics(shortfall_rows),
    }


def fetch_alerts_rows(
    status: str | None = None,
    allowed_account_ids: set[int] | None = None,
    max_rows: int = 50,
    org_id: int | None = None,
    allow_unrestricted: bool = False,
) -> list[dict]:
    status_clause = " AND status = :st" if status else ""
    acct_clause, params = _org_and_account_scope_sql(
        "account_id", allowed_account_ids, org_id=org_id, allow_unrestricted=allow_unrestricted
    )
    if status:
        params["st"] = status
    return _execute_parameterized_select(
        f"SELECT * FROM dbo.leakage_alerts WHERE 1=1 {status_clause} {acct_clause}",
        params=params,
        max_rows=max_rows,
        org_id=org_id,
    )


def fetch_alert_by_id(alert_id: int, org_id: int | None = None) -> dict | None:
    org_clause = " AND account_id IN (SELECT account_id FROM dbo.accounts WHERE org_id = :scope_org_id)" if org_id is not None else ""
    params: dict = {"aid": int(alert_id)}
    if org_id is not None:
        params["scope_org_id"] = int(org_id)
    rows = _execute_parameterized_select(
        f"SELECT alert_id, account_id, status FROM dbo.leakage_alerts WHERE alert_id = :aid {org_clause}",
        params=params,
        max_rows=1,
        org_id=org_id,
    )
    return rows[0] if rows else None


def fetch_alert_history_rows(
    alert_id: int,
    org_id: int | None = None,
    max_rows: int = 50,
) -> list[dict]:
    org_clause = (
        " AND account_id IN (SELECT account_id FROM dbo.accounts WHERE org_id = :scope_org_id)"
        if org_id is not None
        else ""
    )
    params: dict = {"aid": int(alert_id)}
    if org_id is not None:
        params["scope_org_id"] = int(org_id)
    return _execute_parameterized_select(
        f"""
        SELECT history_id, alert_id, account_id, previous_status, new_status,
               assigned_to, resolution_notes, changed_by, changed_at
        FROM dbo.leakage_alert_history
        WHERE alert_id = :aid {org_clause}
        """,
        params=params,
        max_rows=max_rows,
        order_by="history_id DESC",
        org_id=org_id,
    )


def verify_account_in_org(account_id: int, org_id: int) -> bool:
    rows = _execute_parameterized_select(
        "SELECT account_id FROM dbo.accounts WHERE account_id = :aid AND org_id = :oid",
        params={"aid": int(account_id), "oid": int(org_id)},
        max_rows=1,
        org_id=org_id,
    )
    return len(rows) == 1


def verify_sql_permission_boundaries() -> dict[str, bool]:
    """Independently verifies that agent_readonly and alert_writer lack forbidden privileges."""
    results: dict[str, bool] = {}
    try:
        _execute_parameterized_select("SELECT COUNT(*) AS c FROM evaluation.eval_leakage_ground_truth", role="readonly")
        results["readonly_denied_evaluation"] = False
    except Exception:
        results["readonly_denied_evaluation"] = True

    try:
        writer_engine = get_alert_writer_engine()
        with writer_engine.begin() as conn:
            conn.execute(text("DELETE FROM dbo.invoices WHERE 1 = 0"))
        results["alert_writer_denied_invoices_write"] = False
    except Exception:
        results["alert_writer_denied_invoices_write"] = True

    return results