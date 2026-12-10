from functools import lru_cache
import os
import re
from urllib.parse import quote_plus

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

load_dotenv()

MAX_ALLOWED_ROWS = 5000

FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|EXEC|EXECUTE|MERGE|CREATE|GRANT|DENY|REVOKE|XP_|SP_)\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=2)
def get_engine_cached(readonly: bool = True) -> Engine:
    if readonly:
        user = os.getenv("MSSQL_AGENT_USER", "agent_readonly")
        password = quote_plus(os.getenv("MSSQL_AGENT_PASSWORD", ""))
    else:
        user = os.getenv("MSSQL_ADMIN_USER", "sa")
        password = quote_plus(os.getenv("MSSQL_ADMIN_PASSWORD", ""))
    host = os.getenv("MSSQL_HOST", "localhost")
    port = os.getenv("MSSQL_PORT", "1433")
    db = os.getenv("MSSQL_DB", "RevenueIntelligenceDB")
    driver = quote_plus(os.getenv("ODBC_DRIVER", "ODBC Driver 17 for SQL Server"))
    conn_str = (
        f"mssql+pyodbc://{user}:{password}@{host}:{port}/{db}"
        f"?driver={driver}&TrustServerCertificate=yes"
    )
    return create_engine(
        conn_str,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        pool_recycle=1800,
    )


def get_readonly_engine() -> Engine:
    return get_engine_cached(readonly=True)


def run_safe_select(sql_query: str, params: dict | None = None, max_rows: int = 100) -> list[dict]:
    cleaned = sql_query.strip().rstrip(";")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or CTE queries are allowed.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    if FORBIDDEN_SQL.search(cleaned):
        raise ValueError("Query contains forbidden SQL keywords.")
    if "evaluation" in cleaned.lower():
        raise PermissionError("Access to evaluation schema is restricted.")

    limit = min(max(1, int(max_rows)), MAX_ALLOWED_ROWS)
    final_sql = f"SELECT TOP ({limit}) * FROM ({cleaned}) AS safe_subquery"

    engine = get_readonly_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(final_sql), conn, params=params or {})
    return df.to_dict(orient="records")


def get_account_billing_evidence(account_id: int, billing_month_start: str) -> dict:
    account_rows = run_safe_select(
        """
        SELECT a.account_id, a.company_name, a.segment, a.country, a.status,
               s.subscription_id, s.plan_id, s.contracted_seats, s.discount_pct,
               s.discount_expires_at, s.included_seats, s.extra_seat_price,
               s.included_api_calls, s.overage_rate_per_1k, s.currency_code
        FROM dbo.accounts a
        LEFT JOIN dbo.subscriptions s ON s.account_id = a.account_id
        WHERE a.account_id = :aid
        """,
        params={"aid": int(account_id)},
    )

    invoices = run_safe_select(
        """
        SELECT invoice_id, invoice_number, subscription_id, billing_period_start,
               billing_period_end, billed_seats, billed_api_calls, base_amount,
               overage_amount, discount_amount, tax_amount, total_amount,
               currency_code, status, issued_at
        FROM dbo.invoices
        WHERE account_id = :aid AND billing_period_start = :bms
        """,
        params={"aid": int(account_id), "bms": billing_month_start},
    )
    invoices.sort(key=lambda r: (str(r.get("issued_at") or ""), int(r.get("invoice_id") or 0)))

    usage_summary = run_safe_select(
        """
        SELECT
            COUNT(*) AS usage_days,
            MAX(active_seats) AS peak_active_seats,
            SUM(api_calls_count) AS total_api_calls,
            SUM(CASE WHEN ingestion_status <> 'processed' THEN 1 ELSE 0 END) AS failed_days
        FROM dbo.usage_events
        WHERE account_id = :aid
          AND event_date >= CAST(:bms AS DATE)
          AND event_date < DATEADD(MONTH, 1, CAST(:bms AS DATE))
        """,
        params={"aid": int(account_id), "bms": billing_month_start},
    )

    refunds = run_safe_select(
        """
        SELECT r.refund_id, r.payment_id, r.invoice_id, r.refund_amount, r.reason,
               r.approved_by, r.status, r.requested_at, r.refunded_at,
               i.billing_period_start
        FROM dbo.refunds r
        JOIN dbo.invoices i ON i.invoice_id = r.invoice_id
        WHERE r.account_id = :aid
          AND i.billing_period_start = CAST(:bms AS DATE)
        """,
        params={"aid": int(account_id), "bms": billing_month_start},
    )

    payments = run_safe_select(
        """
        SELECT p.payment_id, p.invoice_id, p.amount_paid, p.currency_code,
               p.payment_method, p.status, p.paid_at
        FROM dbo.payments p
        JOIN dbo.invoices i ON i.invoice_id = p.invoice_id
        WHERE p.account_id = :aid
          AND i.billing_period_start = CAST(:bms AS DATE)
        """,
        params={"aid": int(account_id), "bms": billing_month_start},
    )

    return {
        "account_context": account_rows,
        "invoices": invoices,
        "usage_summary": usage_summary,
        "refunds": refunds,
        "payments": payments,
    }