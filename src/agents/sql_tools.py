import os
import re
from urllib.parse import quote_plus

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|EXEC|EXECUTE|MERGE|CREATE|GRANT|DENY|REVOKE|XP_|SP_)\b",
    re.IGNORECASE,
)


def get_readonly_engine():
    user = os.getenv("MSSQL_AGENT_USER", "agent_readonly")
    password = quote_plus(os.getenv("MSSQL_AGENT_PASSWORD", ""))
    host = os.getenv("MSSQL_HOST")
    port = os.getenv("MSSQL_PORT")
    db = os.getenv("MSSQL_DB")
    driver = quote_plus(os.getenv("ODBC_DRIVER"))
    conn_str = (
        f"mssql+pyodbc://{user}:{password}@{host}:{port}/{db}"
        f"?driver={driver}&TrustServerCertificate=yes"
    )
    return create_engine(conn_str)


def run_safe_select(sql_query: str, params: dict | None = None, max_rows: int = 100) -> list[dict]:
    cleaned = sql_query.strip().rstrip(";")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or CTE queries are allowed.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    if FORBIDDEN_SQL.search(cleaned):
        raise ValueError("Query contains forbidden SQL keywords.")
    if "evaluation" in cleaned.lower() and "eval_leakage_ground_truth" in cleaned.lower():
        raise PermissionError("Access to evaluation schema is restricted.")

    limit = int(max_rows)
    if re.match(r"^SELECT\b", cleaned, re.IGNORECASE):
        if re.match(r"^SELECT\s+(DISTINCT|TOP\b)", cleaned, re.IGNORECASE):
            inner_sql = cleaned
        else:
            inner_sql = re.sub(r"^SELECT\b", f"SELECT TOP ({limit})", cleaned, count=1, flags=re.IGNORECASE)
        final_sql = f"SELECT * FROM ({inner_sql}) AS safe_subquery"
    else:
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
               s.included_api_calls, s.overage_rate_per_1k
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
               overage_amount, discount_amount, tax_amount, total_amount, status, issued_at
        FROM dbo.invoices
        WHERE account_id = :aid AND billing_period_start = :bms
        ORDER BY issued_at ASC, invoice_id ASC
        """,
        params={"aid": int(account_id), "bms": billing_month_start},
    )

    usage_summary = run_safe_select(
        """
        SELECT
            COUNT(*) AS usage_days,
            MAX(active_seats) AS peak_active_seats,
            SUM(api_calls_count) AS total_api_calls,
            SUM(CASE WHEN ingestion_status <> 'processed' THEN 1 ELSE 0 END) AS failed_days
        FROM dbo.usage_events
        WHERE account_id = :aid
          AND YEAR(event_date) = YEAR(CAST(:bms AS DATE))
          AND MONTH(event_date) = MONTH(CAST(:bms AS DATE))
        """,
        params={"aid": int(account_id), "bms": billing_month_start},
    )

    refunds = run_safe_select(
        """
        SELECT refund_id, payment_id, invoice_id, refund_amount, reason,
               approved_by, status, requested_at, refunded_at
        FROM dbo.refunds
        WHERE account_id = :aid
          AND YEAR(COALESCE(refunded_at, requested_at)) = YEAR(CAST(:bms AS DATE))
          AND MONTH(COALESCE(refunded_at, requested_at)) = MONTH(CAST(:bms AS DATE))
        """,
        params={"aid": int(account_id), "bms": billing_month_start},
    )

    return {
        "account_context": account_rows,
        "invoices": invoices,
        "usage_summary": usage_summary,
        "refunds": refunds,
    }