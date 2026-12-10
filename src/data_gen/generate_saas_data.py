import os
import random
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def quantize_money(val: float | Decimal) -> Decimal:
    dec_val = val if isinstance(val, Decimal) else Decimal(str(val))
    return dec_val.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def get_engine():
    user = os.getenv("MSSQL_ADMIN_USER", "sa")
    password = quote_plus(os.getenv("MSSQL_ADMIN_PASSWORD", ""))
    host = os.getenv("MSSQL_HOST", "localhost")
    port = os.getenv("MSSQL_PORT", "1433")
    db = os.getenv("MSSQL_DB", "RevenueIntelligenceDB")
    driver = quote_plus(os.getenv("ODBC_DRIVER", "ODBC Driver 18 for SQL Server"))
    conn_str = (
        f"mssql+pyodbc://{user}:{password}@{host}:{port}/{db}"
        f"?driver={driver}&TrustServerCertificate=yes"
    )
    return create_engine(conn_str, fast_executemany=True)


def _assert_safe_reset_target() -> None:
    host = os.getenv("MSSQL_HOST", "localhost").strip().lower()
    db_name = os.getenv("MSSQL_DB", "").strip().lower()
    allow_reset = (
        os.getenv("ALLOW_NON_LOCAL_RESET", "").strip() == "1"
        or os.getenv("ALLOW_DATA_RESET", "").strip() == "1"
    )

    if host not in {"localhost", "127.0.0.1", "::1"} and not allow_reset:
        raise RuntimeError(
            f"Refusing to delete rows on non-local host '{host}'. "
            "Set ALLOW_NON_LOCAL_RESET=1 if you really mean to run this there."
        )
    if "prod" in db_name and not allow_reset:
        raise RuntimeError(
            f"Refusing to delete rows on database '{db_name}'. "
            "Set ALLOW_NON_LOCAL_RESET=1 if you really mean to run this there."
        )


def reset_tables(conn):
    _assert_safe_reset_target()
    # Child-to-parent order respects foreign keys across operational, audit, and evaluation tables.
    tables = [
        "evaluation.eval_leakage_ground_truth",
        "dbo.ml_anomaly_scores",
        "dbo.investigation_audit_log",
        "dbo.leakage_alert_history",
        "dbo.leakage_alerts",
        "dbo.refunds",
        "dbo.payments",
        "dbo.invoice_lines",
        "dbo.invoices",
        "dbo.usage_events",
        "dbo.subscriptions",
        "dbo.accounts",
        "dbo.plans",
    ]
    for tbl in tables:
        exists = conn.execute(
            text("SELECT OBJECT_ID(:t)"),
            {"t": tbl},
        ).scalar()
        if exists is not None:
            conn.execute(text(f"DELETE FROM {tbl};"))
    for tbl in reversed(tables):
        exists = conn.execute(
            text("SELECT OBJECT_ID(:t)"),
            {"t": tbl},
        ).scalar()
        if exists is not None:
            conn.execute(text(f"DBCC CHECKIDENT ('{tbl}', RESEED, 0);"))


def seed_plans(conn):
    plans = [
        ("Starter", Decimal("15000.0000"), 5, Decimal("1200.0000"), 100000, Decimal("50.0000")),
        ("Growth", Decimal("45000.0000"), 20, Decimal("1000.0000"), 500000, Decimal("40.0000")),
        ("Scale", Decimal("120000.0000"), 60, Decimal("800.0000"), 2000000, Decimal("30.0000")),
    ]
    for p in plans:
        conn.execute(
            text("""
                INSERT INTO dbo.plans (
                    plan_name, base_monthly_price, included_seats,
                    extra_seat_price, included_api_calls, overage_rate_per_1k
                ) VALUES (:n, :b, :s, :es, :api, :ov)
            """),
            {"n": p[0], "b": p[1], "s": p[2], "es": p[3], "api": p[4], "ov": p[5]},
        )
    rows = conn.execute(text("SELECT * FROM dbo.plans")).mappings().all()
    return {r["plan_name"]: dict(r) for r in rows}


def seed_accounts_and_subscriptions(conn, plans_map, num_accounts=120):
    prefixes = ["Apex", "Nova", "Vanguard", "Pulse", "Zenith", "Strata", "Kinetix", "Nimbus", "Vertex", "Helix"]
    suffixes = ["Labs", "Systems", "Cloud", "Technologies", "Solutions", "Dynamics", "Analytics", "Digital"]
    countries = ["India", "United States", "United Kingdom", "Singapore", "Germany", "UAE"]
    segments = ["SMB", "Mid-Market", "Enterprise"]
    seg_plan = {"SMB": "Starter", "Mid-Market": "Growth", "Enterprise": "Scale"}

    start_anchor = date(2025, 11, 1)

    for i in range(1, num_accounts + 1):
        company = f"{random.choice(prefixes)} {random.choice(suffixes)} {i:03d}"
        segment = random.choices(segments, weights=[0.5, 0.35, 0.15])[0]
        country = random.choice(countries)
        created = datetime(2025, 10, 15) + timedelta(days=random.randint(0, 15))

        conn.execute(
            text("""
                INSERT INTO dbo.accounts (company_name, segment, country, status, created_at, updated_at)
                VALUES (:c, :s, :co, 'active', :cr, :cr)
            """),
            {"c": company, "s": segment, "co": country, "cr": created},
        )
        acc_id = conn.execute(text("SELECT IDENT_CURRENT('dbo.accounts')")).scalar()

        plan = plans_map[seg_plan[segment]]
        extra_seats = random.choice([0, 0, 2, 5, 10])
        contracted_seats = plan["included_seats"] + extra_seats

        has_discount = random.random() < 0.25
        discount_pct = Decimal(str(random.choice([10.0, 15.0, 20.0]))) if has_discount else Decimal("0.00")
        discount_exp = datetime(2026, 4, 30, 23, 59, 59) if has_discount else None

        conn.execute(
            text("""
                INSERT INTO dbo.subscriptions (
                    account_id, plan_id, contracted_seats, discount_pct, discount_expires_at,
                    billing_cycle, status, start_date, base_monthly_price, included_seats,
                    extra_seat_price, included_api_calls, overage_rate_per_1k
                ) VALUES (
                    :aid, :pid, :cs, :dp, :de, 'monthly', 'active', :sd,
                    :bmp, :incs, :esp, :iapi, :ov
                )
            """),
            {
                "aid": int(acc_id),
                "pid": plan["plan_id"],
                "cs": contracted_seats,
                "dp": discount_pct,
                "de": discount_exp,
                "sd": start_anchor,
                "bmp": plan["base_monthly_price"],
                "incs": plan["included_seats"],
                "esp": plan["extra_seat_price"],
                "iapi": plan["included_api_calls"],
                "ov": plan["overage_rate_per_1k"],
            },
        )


def _insert_invoice_lines(conn, inv_id: int, aid: int, base_price: Decimal, billed_overage: Decimal, discount_amt: Decimal):
    has_lines = conn.execute(text("SELECT OBJECT_ID('dbo.invoice_lines')")).scalar()
    if has_lines is None:
        return
    conn.execute(
        text("""
            INSERT INTO dbo.invoice_lines (invoice_id, account_id, line_type, description, quantity, unit_price, line_amount)
            VALUES (:iid, :aid, 'base_subscription', 'Monthly base subscription', 1, :ba, :ba)
        """),
        {"iid": inv_id, "aid": aid, "ba": base_price},
    )
    if billed_overage > Decimal("0"):
        conn.execute(
            text("""
                INSERT INTO dbo.invoice_lines (invoice_id, account_id, line_type, description, quantity, unit_price, line_amount)
                VALUES (:iid, :aid, 'seat_overage', 'Billed usage overage', 1, :oa, :oa)
            """),
            {"iid": inv_id, "aid": aid, "oa": billed_overage},
        )
    if discount_amt > Decimal("0"):
        conn.execute(
            text("""
                INSERT INTO dbo.invoice_lines (invoice_id, account_id, line_type, description, quantity, unit_price, line_amount)
                VALUES (:iid, :aid, 'discount', 'Applied subscription discount', 1, :da, :da)
            """),
            {"iid": inv_id, "aid": aid, "da": discount_amt},
        )


def generate_usage_billing_and_leaks(conn):
    subs = conn.execute(text("SELECT * FROM dbo.subscriptions ORDER BY account_id")).mappings().all()
    months = [date(2025, 11, 1) + pd.DateOffset(months=m) for m in range(12)]
    months = [m.date() for m in months]

    underbill_accounts = {5, 14, 27, 42, 63, 88}
    expired_discount_accounts = {s["account_id"] for s in subs if s["discount_pct"] > 0}
    expired_discount_accounts = set(sorted(expired_discount_accounts)[:5])
    duplicate_invoice_accounts = {11, 33, 74}
    refund_spike_accounts = {19, 55, 96}

    usage_rows = []
    ground_truth_rows = []
    inv_counter = 1

    for sub in subs:
        aid = sub["account_id"]
        sid = sub["subscription_id"]
        inc_seats = sub["included_seats"]
        inc_api = sub["included_api_calls"]
        base_price = Decimal(str(sub["base_monthly_price"]))
        seat_rate = Decimal(str(sub["extra_seat_price"]))
        api_rate = Decimal(str(sub["overage_rate_per_1k"]))
        disc_pct = Decimal(str(sub["discount_pct"]))
        disc_exp = sub["discount_expires_at"]
        tax_rate = Decimal(str(sub.get("tax_rate") or "0.18"))

        for m_start in months:
            m_end = (pd.Timestamp(m_start) + pd.offsets.MonthEnd(1)).date()
            days_in_month = (m_end - m_start).days + 1

            is_underbill_month = (aid in underbill_accounts) and (m_start >= date(2026, 7, 1))
            peak_seats = sub["contracted_seats"] + (random.randint(5, 12) if is_underbill_month else random.choice([0, 0, 1]))
            daily_api_base = int(
                (inc_api * (random.uniform(1.25, 1.75) if is_underbill_month else random.uniform(0.55, 0.92)))
                / days_in_month
            )

            monthly_api_total = 0
            for d_offset in range(days_in_month):
                cur_d = m_start + timedelta(days=d_offset)
                daily_calls = max(100, int(daily_api_base * random.uniform(0.85, 1.15)))
                monthly_api_total += daily_calls
                usage_rows.append(
                    (
                        aid,
                        cur_d,
                        peak_seats,
                        daily_calls,
                        "processed",
                        f"evt_{aid}_{cur_d.isoformat()}",
                    )
                )

            extra_seats = max(0, peak_seats - inc_seats)
            extra_api_blocks = max(0, (monthly_api_total - inc_api) // 1000)
            expected_overage = quantize_money(
                Decimal(extra_seats) * seat_rate + Decimal(extra_api_blocks) * api_rate
            )

            billed_overage = Decimal("0.0000") if is_underbill_month else expected_overage
            billed_seats = inc_seats if is_underbill_month else peak_seats
            billed_api = inc_api if is_underbill_month else monthly_api_total

            issued_dt = datetime.combine(m_end, datetime.min.time()) + timedelta(hours=random.randint(2, 18))

            discount_valid = disc_pct > 0 and (disc_exp is None or issued_dt <= disc_exp)
            buggy_expired_discount = (
                (aid in expired_discount_accounts)
                and (disc_pct > 0)
                and (disc_exp is not None)
                and (issued_dt > disc_exp)
            )

            gross = base_price + billed_overage
            if discount_valid or buggy_expired_discount:
                discount_amt = quantize_money(gross * (disc_pct / Decimal("100")))
            else:
                discount_amt = Decimal("0.0000")

            taxable = gross - discount_amt
            tax_amt = quantize_money(taxable * tax_rate)

            inv_num = f"INV-{m_start.strftime('%Y%m')}-{inv_counter:05d}"
            inv_counter += 1

            conn.execute(
                text("""
                    INSERT INTO dbo.invoices (
                        invoice_number, account_id, subscription_id,
                        billing_period_start, billing_period_end,
                        billed_seats, billed_api_calls,
                        base_amount, overage_amount, discount_amount, tax_rate, tax_amount,
                        status, issued_at, due_date
                    ) VALUES (
                        :inum, :aid, :sid, :bps, :bpe,
                        :bs, :bapi, :ba, :oa, :da, :tr, :ta,
                        'paid', :iss, :due
                    )
                """),
                {
                    "inum": inv_num,
                    "aid": aid,
                    "sid": sid,
                    "bps": m_start,
                    "bpe": m_end,
                    "bs": billed_seats,
                    "bapi": billed_api,
                    "ba": base_price,
                    "oa": billed_overage,
                    "da": discount_amt,
                    "tr": tax_rate,
                    "ta": tax_amt,
                    "iss": issued_dt,
                    "due": m_end + timedelta(days=15),
                },
            )
            inv_row = conn.execute(
                text("SELECT invoice_id, total_amount FROM dbo.invoices WHERE invoice_number = :inum"),
                {"inum": inv_num},
            ).mappings().first()
            inv_id = int(inv_row["invoice_id"])
            total_amt = Decimal(str(inv_row["total_amount"]))
            _insert_invoice_lines(conn, inv_id, aid, base_price, billed_overage, discount_amt)

            conn.execute(
                text("""
                    INSERT INTO dbo.payments (
                        invoice_id, account_id, amount_paid, payment_method,
                        status, idempotency_key, provider_transaction_id, paid_at
                    ) VALUES (
                        :iid, :aid, :amt, :pm, 'succeeded', :idem, :tx, :paid
                    )
                """),
                {
                    "iid": inv_id,
                    "aid": aid,
                    "amt": total_amt,
                    "pm": random.choice(["card", "upi", "bank_transfer"]),
                    "idem": f"pay_{inv_num}_1",
                    "tx": f"pg_{inv_num}_1",
                    "paid": issued_dt + timedelta(days=2),
                },
            )
            pay_id = int(conn.execute(text("SELECT IDENT_CURRENT('dbo.payments')")).scalar())

            split = "train" if m_start < date(2026, 7, 1) else ("validation" if m_start < date(2026, 9, 1) else "test")

            if is_underbill_month and expected_overage > 0:
                loss = quantize_money(expected_overage * (Decimal("1") + tax_rate))
                ground_truth_rows.append(
                    {
                        "scenario_key": f"UNDERBILL_{aid}_{m_start.strftime('%Y%m')}",
                        "leak_type": "underbilling_overage",
                        "account_id": aid,
                        "invoice_id": inv_id,
                        "expected_loss_amount": loss,
                        "root_cause_description": (
                            f"Account {aid} used {peak_seats} seats and {monthly_api_total} API calls "
                            f"in {m_start.strftime('%Y-%m')}, but invoice {inv_num} billed 0 overage."
                        ),
                        "severity": "high",
                        "evaluation_split": split,
                    }
                )

            if buggy_expired_discount and discount_amt > 0:
                loss = quantize_money(discount_amt * (Decimal("1") + tax_rate))
                ground_truth_rows.append(
                    {
                        "scenario_key": f"EXPDISC_{aid}_{m_start.strftime('%Y%m')}",
                        "leak_type": "expired_discount_applied",
                        "account_id": aid,
                        "invoice_id": inv_id,
                        "expected_loss_amount": loss,
                        "root_cause_description": (
                            f"Discount of {disc_pct}% expired on {disc_exp.date()} but remained active on invoice {inv_num}."
                        ),
                        "severity": "medium",
                        "evaluation_split": split,
                    }
                )

            if (aid in duplicate_invoice_accounts) and (m_start in {date(2026, 8, 1), date(2026, 9, 1)}):
                dup_num = f"INV-{m_start.strftime('%Y%m')}-{inv_counter:05d}"
                inv_counter += 1
                conn.execute(
                    text("""
                        INSERT INTO dbo.invoices (
                            invoice_number, account_id, subscription_id,
                            billing_period_start, billing_period_end,
                            billed_seats, billed_api_calls,
                            base_amount, overage_amount, discount_amount, tax_rate, tax_amount,
                            status, issued_at, due_date
                        ) VALUES (
                            :inum, :aid, :sid, :bps, :bpe,
                            :bs, :bapi, :ba, :oa, :da, :tr, :ta,
                            'paid', :iss, :due
                        )
                    """),
                    {
                        "inum": dup_num,
                        "aid": aid,
                        "sid": sid,
                        "bps": m_start,
                        "bpe": m_end,
                        "bs": billed_seats,
                        "bapi": billed_api,
                        "ba": base_price,
                        "oa": billed_overage,
                        "da": discount_amt,
                        "tr": tax_rate,
                        "ta": tax_amt,
                        "iss": issued_dt + timedelta(hours=random.randint(1, 12)),
                        "due": m_end + timedelta(days=15),
                    },
                )
                dup_inv = conn.execute(
                    text("SELECT invoice_id, total_amount FROM dbo.invoices WHERE invoice_number = :inum"),
                    {"inum": dup_num},
                ).mappings().first()
                dup_id = int(dup_inv["invoice_id"])
                dup_total = Decimal(str(dup_inv["total_amount"]))
                _insert_invoice_lines(conn, dup_id, aid, base_price, billed_overage, discount_amt)

                conn.execute(
                    text("""
                        INSERT INTO dbo.payments (
                            invoice_id, account_id, amount_paid, payment_method,
                            status, idempotency_key, provider_transaction_id, paid_at
                        ) VALUES (
                            :iid, :aid, :amt, 'card', 'succeeded', :idem, :tx, :paid
                        )
                    """),
                    {
                        "iid": dup_id,
                        "aid": aid,
                        "amt": dup_total,
                        "idem": f"pay_{dup_num}_1",
                        "tx": f"pg_{dup_num}_1",
                        "paid": issued_dt + timedelta(days=2, hours=4),
                    },
                )
                ground_truth_rows.append(
                    {
                        "scenario_key": f"DUPINV_{aid}_{m_start.strftime('%Y%m')}",
                        "leak_type": "duplicate_invoice_charge",
                        "account_id": aid,
                        "invoice_id": dup_id,
                        "expected_loss_amount": dup_total,
                        "root_cause_description": (
                            f"Duplicate invoice {dup_num} generated and charged for billing period {m_start} alongside {inv_num}."
                        ),
                        "severity": "critical",
                        "evaluation_split": split,
                    }
                )

            if (aid in refund_spike_accounts) and (m_start >= date(2026, 8, 1)):
                refund_ratio = Decimal(str(round(random.uniform(0.72, 0.95), 2)))
                refund_amt = quantize_money(total_amt * refund_ratio)
                conn.execute(
                    text("""
                        INSERT INTO dbo.refunds (
                            payment_id, invoice_id, account_id, refund_amount,
                            reason, approved_by, status, idempotency_key, requested_at, refunded_at
                        ) VALUES (
                            :pid, :iid, :aid, :ramt,
                            'Manual courtesy adjustment - unverified SLA claim',
                            'ops_override_bot', 'processed', :idem, :req, :ref
                        )
                    """),
                    {
                        "pid": pay_id,
                        "iid": inv_id,
                        "aid": aid,
                        "ramt": refund_amt,
                        "idem": f"ref_{inv_num}_1",
                        "req": issued_dt + timedelta(days=5),
                        "ref": issued_dt + timedelta(days=6),
                    },
                )
                ground_truth_rows.append(
                    {
                        "scenario_key": f"ANOMREF_{aid}_{m_start.strftime('%Y%m')}",
                        "leak_type": "anomalous_refund_spike",
                        "account_id": aid,
                        "invoice_id": inv_id,
                        "expected_loss_amount": refund_amt,
                        "root_cause_description": (
                            f"Unapproved refund ({refund_amt}) issued against {inv_num} without ticket verification."
                        ),
                        "severity": "high",
                        "evaluation_split": split,
                    }
                )
            elif random.random() < 0.04:
                normal_ratio = Decimal(str(round(random.uniform(0.05, 0.18), 2)))
                normal_refund_amt = quantize_money(total_amt * normal_ratio)
                conn.execute(
                    text("""
                        INSERT INTO dbo.refunds (
                            payment_id, invoice_id, account_id, refund_amount,
                            reason, approved_by, status, idempotency_key, requested_at, refunded_at
                        ) VALUES (
                            :pid, :iid, :aid, :ramt,
                            'Prorated seat downgrade credit - verified ticket',
                            'billing_support_lead', 'processed', :idem, :req, :ref
                        )
                    """),
                    {
                        "pid": pay_id,
                        "iid": inv_id,
                        "aid": aid,
                        "ramt": normal_refund_amt,
                        "idem": f"ref_norm_{inv_num}_1",
                        "req": issued_dt + timedelta(days=4),
                        "ref": issued_dt + timedelta(days=5),
                    },
                )

    raw_conn = conn.connection
    cursor = raw_conn.cursor()
    cursor.fast_executemany = True
    cursor.executemany(
        """
        INSERT INTO dbo.usage_events (
            account_id, event_date, active_seats, api_calls_count,
            ingestion_status, source_event_key
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        usage_rows,
    )

    for gt in ground_truth_rows:
        conn.execute(
            text("""
                INSERT INTO evaluation.eval_leakage_ground_truth (
                    scenario_key, leak_type, account_id, invoice_id,
                    expected_loss_amount, root_cause_description,
                    severity, evaluation_split
                ) VALUES (
                    :scenario_key, :leak_type, :account_id, :invoice_id,
                    :expected_loss_amount, :root_cause_description,
                    :severity, :evaluation_split
                )
            """),
            gt,
        )


def print_summary(conn):
    print("\n=== TABLE ROW COUNTS ===")
    for tbl in [
        "dbo.accounts",
        "dbo.plans",
        "dbo.subscriptions",
        "dbo.usage_events",
        "dbo.invoices",
        "dbo.invoice_lines",
        "dbo.payments",
        "dbo.refunds",
        "dbo.ml_anomaly_scores",
        "dbo.leakage_alerts",
        "dbo.leakage_alert_history",
        "dbo.investigation_audit_log",
        "evaluation.eval_leakage_ground_truth",
    ]:
        exists = conn.execute(text("SELECT OBJECT_ID(:t)"), {"t": tbl}).scalar()
        if exists is not None:
            cnt = conn.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar()
            print(f"{tbl:<40} {cnt:>8,}")

    print("\n=== PLANTED LEAKAGE GROUND TRUTH ===")
    summary = conn.execute(
        text("""
            SELECT leak_type, evaluation_split, COUNT(*) AS cases,
                   CAST(SUM(expected_loss_amount) AS DECIMAL(19,2)) AS total_inr_loss
            FROM evaluation.eval_leakage_ground_truth
            GROUP BY leak_type, evaluation_split
            ORDER BY leak_type, evaluation_split
        """)
    ).fetchall()
    for row in summary:
        print(f"{row[0]:<28} | {row[1]:<10} | cases={row[2]:<3} | INR {row[3]:>12,}")


if __name__ == "__main__":
    engine = get_engine()
    with engine.begin() as conn:
        reset_tables(conn)
        plans_map = seed_plans(conn)
        seed_accounts_and_subscriptions(conn, plans_map, num_accounts=120)
        generate_usage_billing_and_leaks(conn)
        print_summary(conn)