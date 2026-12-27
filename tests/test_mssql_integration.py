import os
from pathlib import Path
import re
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from src.agents.sql_tools import get_engine_cached
from src.api.main import _ML_CACHE, app
from src.data_gen.generate_saas_data_v2 import generate_synthetic_dataset_v2
from src.detection.anomaly_detector import (
    evaluate_ml_predictions,
    is_flagged_refund_anomaly,
    load_ml_features,
    persist_ml_scores_to_db,
    score_ml_features,
    train_and_save_model_artifact,
)

TEST_DB_NAME = "RevenueIntelligenceDB_Test"

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MSSQL_INTEGRATION_TESTS", "").strip() != "1",
    reason="Set RUN_MSSQL_INTEGRATION_TESTS=1 to run disposable SQL Server integration tests.",
)


def _split_go_batches(sql_text: str) -> list[str]:
    return [b.strip() for b in re.split(r"(?im)^\s*GO\s*$", sql_text) if b.strip()]


def _exec_sql_script(conn, script_path: Path, db_name: str) -> None:
    raw = script_path.read_text(encoding="utf-8")
    rewritten = raw.replace("RevenueIntelligenceDB", db_name)
    for batch in _split_go_batches(rewritten):
        conn.execute(text(batch))


def _make_test_engine(db_name: str = "master"):
    base_url = get_engine_cached(role="admin").url
    test_url = base_url.set(database=db_name)
    return create_engine(test_url, isolation_level="AUTOCOMMIT", future=True)


@pytest.fixture(scope="module")
def isolated_mssql_db():
    master_eng = _make_test_engine("master")
    with master_eng.connect() as conn:
        conn.execute(
            text(
                f"""
                IF DB_ID('{TEST_DB_NAME}') IS NOT NULL
                BEGIN
                    ALTER DATABASE [{TEST_DB_NAME}] SET SINGLE_USER WITH ROLLBACK IMMEDIATE;
                    DROP DATABASE [{TEST_DB_NAME}];
                END;
                CREATE DATABASE [{TEST_DB_NAME}];
                """
            )
        )

    test_eng = _make_test_engine(TEST_DB_NAME)
    try:
        with test_eng.connect() as conn:
            _exec_sql_script(conn, Path("database/01_schema.sql"), TEST_DB_NAME)
            _exec_sql_script(conn, Path("database/03_audit_views.sql"), TEST_DB_NAME)
            _exec_sql_script(conn, Path("database/04_p3_ml_and_audit_history.sql"), TEST_DB_NAME)
        yield test_eng
    finally:
        test_eng.dispose()
        with master_eng.connect() as conn:
            conn.execute(
                text(
                    f"""
                    IF DB_ID('{TEST_DB_NAME}') IS NOT NULL
                    BEGIN
                        ALTER DATABASE [{TEST_DB_NAME}] SET SINGLE_USER WITH ROLLBACK IMMEDIATE;
                        DROP DATABASE [{TEST_DB_NAME}];
                    END;
                    """
                )
            )
        master_eng.dispose()


def _seed_tvf_scenarios(conn) -> None:
    conn.execute(
        text(
            """
            DELETE FROM dbo.ml_anomaly_scores;
            DELETE FROM dbo.refunds;
            DELETE FROM dbo.payments;
            DELETE FROM dbo.invoice_lines;
            DELETE FROM dbo.invoices;
            DELETE FROM dbo.usage_events;
            DELETE FROM dbo.subscriptions;
            DELETE FROM dbo.accounts;
            DELETE FROM dbo.plans;
            """
        )
    )
    conn.execute(
        text(
            """
            SET IDENTITY_INSERT dbo.plans ON;
            INSERT INTO dbo.plans (plan_id, plan_name, base_monthly_price, included_seats, extra_seat_price, included_api_calls, overage_rate_per_1k, currency_code)
            VALUES
              (1, 'Starter_INR', 10000, 10, 500, 100000, 20, 'INR'),
              (2, 'Ent_USD', 1000, 20, 20, 500000, 2, 'USD');
            SET IDENTITY_INSERT dbo.plans OFF;

            SET IDENTITY_INSERT dbo.accounts ON;
            INSERT INTO dbo.accounts (account_id, company_name, segment, country, status)
            VALUES
              (1, 'Calendar & MultiCurr Co', 'Enterprise', 'IN', 'active'),
              (2, 'MidMonth Co', 'SMB', 'IN', 'active');
            SET IDENTITY_INSERT dbo.accounts OFF;

            SET IDENTITY_INSERT dbo.subscriptions ON;
            INSERT INTO dbo.subscriptions (
                subscription_id, account_id, plan_id, contracted_seats, billing_cycle, status,
                start_date, end_date, base_monthly_price, included_seats, extra_seat_price,
                included_api_calls, overage_rate_per_1k, currency_code, created_at
            )
            VALUES
              (1, 1, 1, 10, 'monthly', 'active', '2026-01-01', NULL, 10000, 10, 500, 100000, 20, 'INR', '2026-01-01T00:00:00'),
              (2, 1, 2, 20, 'monthly', 'active', '2026-01-01', NULL, 1000, 20, 20, 500000, 2, 'USD', '2026-01-01T00:00:00'),
              (3, 2, 1, 10, 'monthly', 'active', '2026-01-01', NULL, 10000, 10, 500, 100000, 20, 'INR', '2026-01-01T00:00:00');
            SET IDENTITY_INSERT dbo.subscriptions OFF;

            SET IDENTITY_INSERT dbo.invoices ON;
            INSERT INTO dbo.invoices (
                invoice_id, invoice_number, account_id, subscription_id,
                billing_period_start, billing_period_end, billed_seats, billed_api_calls,
                base_amount, overage_amount, discount_amount, tax_rate, tax_amount,
                currency_code, status, issued_at
            )
            VALUES
              -- Account 1 Oct 2026 INR + USD in same month
              (101, 'INV-1-OCT-INR', 1, 1, '2026-10-01', '2026-10-31', 10, 50000, 10000, 0, 0, 0.18, 1800, 'INR', 'paid', '2026-10-31T06:00:00'),
              (102, 'INV-1-OCT-USD', 1, 2, '2026-10-01', '2026-10-31', 20, 100000, 1000, 0, 0, 0.10, 100, 'USD', 'paid', '2026-10-31T06:00:00'),
              -- Invoice issued AFTER Nov 15 cutoff (must be excluded at Nov 15)
              (103, 'INV-1-OCT-LATE', 1, 1, '2026-10-01', '2026-10-31', 10, 0, 5000, 0, 0, 0.18, 900, 'INR', 'paid', '2026-11-18T06:00:00'),
              -- Account 2 mid-month billing spanning July 15 - Aug 14 (31 days)
              (201, 'INV-2-MID', 2, 3, '2026-07-15', '2026-08-14', 10, 50000, 10000, 0, 0, 0.18, 1800, 'INR', 'paid', '2026-08-14T06:00:00');
            SET IDENTITY_INSERT dbo.invoices OFF;

            SET IDENTITY_INSERT dbo.payments ON;
            INSERT INTO dbo.payments (payment_id, invoice_id, account_id, amount_paid, currency_code, payment_method, status, idempotency_key, paid_at)
            VALUES
              (101, 101, 1, 11800, 'INR', 'card', 'succeeded', 'p101', '2026-11-01T06:00:00'),
              (102, 102, 1, 1100, 'USD', 'card', 'succeeded', 'p102', '2026-11-01T06:00:00');
            SET IDENTITY_INSERT dbo.payments OFF;

            INSERT INTO dbo.refunds (payment_id, invoice_id, account_id, refund_amount, reason, approved_by, status, idempotency_key, requested_at, refunded_at)
            VALUES
              -- Nov 6 processed (included at Nov 15)
              (101, 101, 1, 5000, 'Nov 6 refund', 'ops_override_bot', 'processed', 'r1', '2026-11-05T10:00:00', '2026-11-06T10:00:00'),
              -- Nov 20 processed (excluded at Nov 15)
              (101, 101, 1, 4000, 'Nov 20 refund', 'ops_override_bot', 'processed', 'r2', '2026-11-18T10:00:00', '2026-11-20T10:00:00'),
              -- Approved but unprocessed (excluded from total_refund_amount)
              (102, 102, 1, 300, 'Approved pending', 'billing_support_lead', 'approved', 'r3', '2026-11-04T10:00:00', NULL);
            """
        )
    )
    # Usage for Account 1 Oct 2026: 29 processed, 1 pending, 1 failed (incomplete)
    for d in range(1, 32):
        st = "pending" if d == 30 else ("failed" if d == 31 else "processed")
        proc = f"2026-10-{d:02d}T12:00:00" if st == "processed" else None
        conn.execute(
            text(
                """
                INSERT INTO dbo.usage_events (account_id, event_date, active_seats, api_calls_count, ingestion_status, source_event_key, processed_at)
                VALUES (1, :ev, 12, 1000, :st, :key, :proc)
                """
            ),
            {"ev": f"2026-10-{d:02d}", "st": st, "key": f"a1_{d}", "proc": proc},
        )
    # Usage for Account 2 spanning 2026-07-15..2026-08-14 (all 31 days processed)
    for offset in range(31):
        ev = (pd.Timestamp("2026-07-15") + pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
        conn.execute(
            text(
                """
                INSERT INTO dbo.usage_events (account_id, event_date, active_seats, api_calls_count, ingestion_status, source_event_key, processed_at)
                VALUES (2, :ev, 8, 2000, 'processed', :key, :proc)
                """
            ),
            {"ev": ev, "key": f"a2_{offset}", "proc": f"{ev}T12:00:00"},
        )


def test_mssql_migration_v1_2_and_rollback(isolated_mssql_db):
    with isolated_mssql_db.connect() as conn:
        _seed_tvf_scenarios(conn)
        # Simulate pre-migration v1.1 ml_anomaly_scores without currency_code
        conn.execute(
            text(
                """
                DROP TABLE dbo.ml_anomaly_scores;
                CREATE TABLE dbo.ml_anomaly_scores
                (
                    score_id BIGINT IDENTITY(1,1) PRIMARY KEY,
                    account_id INT NOT NULL,
                    billing_month DATE NOT NULL,
                    model_version VARCHAR(50) NOT NULL,
                    anomaly_score FLOAT NOT NULL,
                    score_threshold FLOAT NOT NULL,
                    is_ml_anomaly BIT NOT NULL,
                    refund_to_billing_ratio FLOAT NOT NULL DEFAULT 0,
                    scored_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
                    CONSTRAINT UQ_ml_scores_account_month_model UNIQUE (account_id, billing_month, model_version)
                );
                INSERT INTO dbo.ml_anomaly_scores (account_id, billing_month, model_version, anomaly_score, score_threshold, is_ml_anomaly, refund_to_billing_ratio)
                VALUES (2, '2026-07-15', 'iforest-v2', 0.1, 0.2, 0, 0.0);
                """
            )
        )

        # 1st migration execution
        _exec_sql_script(conn, Path("database/05_schema_v1_2_point_in_time_and_history.sql"), TEST_DB_NAME)

        versions = conn.execute(text("SELECT version FROM dbo.schema_migrations ORDER BY version")).scalars().all()
        assert versions == ["1.1", "1.2"]

        backfilled_curr = conn.execute(
            text("SELECT currency_code FROM dbo.ml_anomaly_scores WHERE account_id = 2")
        ).scalar()
        assert backfilled_curr == "INR"

        # 2nd migration execution (idempotency)
        _exec_sql_script(conn, Path("database/05_schema_v1_2_point_in_time_and_history.sql"), TEST_DB_NAME)
        v12_cnt = conn.execute(
            text("SELECT COUNT(*) FROM dbo.schema_migrations WHERE version = '1.2'")
        ).scalar()
        assert v12_cnt == 1

        # Simulated failure rollback test
        with pytest.raises(Exception):
            conn.execute(
                text(
                    """
                    SET XACT_ABORT ON;
                    BEGIN TRY
                        BEGIN TRANSACTION;
                        INSERT INTO dbo.schema_migrations (version, description) VALUES ('1.3_fail', 'should rollback');
                        THROW 50099, 'Simulated migration failure', 1;
                        COMMIT TRANSACTION;
                    END TRY
                    BEGIN CATCH
                        IF @@TRANCOUNT > 0 ROLLBACK TRANSACTION;
                        THROW;
                    END CATCH;
                    """
                )
            )
        fail_cnt = conn.execute(
            text("SELECT COUNT(*) FROM dbo.schema_migrations WHERE version = '1.3_fail'")
        ).scalar()
        assert fail_cnt == 0


def test_mssql_tvf_point_in_time_and_multicurrency(isolated_mssql_db):
    with isolated_mssql_db.connect() as conn:
        _seed_tvf_scenarios(conn)

        df_nov15 = pd.read_sql(
            text(
                """
                SELECT * FROM dbo.fn_account_month_ml_features(CAST('2026-11-15T23:59:59' AS DATETIME2(0)))
                ORDER BY account_id, billing_month, currency_code
                """
            ),
            conn,
        )
        # Account 1 INR: inv 101 only (103 excluded), refund Nov 6 only (5000), usage incomplete (29/31)
        a1_inr = df_nov15[(df_nov15["account_id"] == 1) & (df_nov15["currency_code"] == "INR")].iloc[0]
        assert float(a1_inr["gross_billed_amount"]) == 11800.0
        assert float(a1_inr["total_refund_amount"]) == 5000.0
        assert int(a1_inr["refund_count"]) == 1
        assert int(a1_inr["processed_usage_days"]) == 29
        assert int(a1_inr["pending_usage_days"]) == 1
        assert int(a1_inr["failed_usage_days"]) == 1
        assert bool(a1_inr["usage_complete"]) is False

        # Account 1 USD: inv 102, approved refund excluded from total_refund_amount
        a1_usd = df_nov15[(df_nov15["account_id"] == 1) & (df_nov15["currency_code"] == "USD")].iloc[0]
        assert float(a1_usd["gross_billed_amount"]) == 1100.0
        assert float(a1_usd["total_refund_amount"]) == 0.0
        assert float(a1_usd["approved_refund_amount"]) == 300.0

        # Account 2 mid-month spanning July 15 - Aug 14: all 31 days matched
        a2 = df_nov15[df_nov15["account_id"] == 2].iloc[0]
        assert int(a2["expected_usage_days"]) == 31
        assert int(a2["processed_usage_days"]) == 31
        assert bool(a2["usage_complete"]) is True

        # Wrapper view matches fn_account_month_ml_features(NULL)
        vw_df = pd.read_sql(text("SELECT * FROM dbo.vw_account_month_ml_features ORDER BY account_id, billing_month, currency_code"), conn)
        fn_null_df = pd.read_sql(text("SELECT * FROM dbo.fn_account_month_ml_features(NULL) ORDER BY account_id, billing_month, currency_code"), conn)
        assert len(vw_df) == len(fn_null_df)
        assert float(vw_df[(vw_df["account_id"] == 1) & (vw_df["currency_code"] == "INR")].iloc[0]["total_refund_amount"]) == 9000.0


def test_mssql_e2e_pipeline_and_api_parity(isolated_mssql_db, tmp_path: Path, monkeypatch):
    ds = generate_synthetic_dataset_v2(num_accounts=16, seed=2026)
    with isolated_mssql_db.connect() as conn:
        conn.execute(
            text(
                """
                DELETE FROM dbo.ml_anomaly_scores;
                DELETE FROM dbo.refunds;
                DELETE FROM dbo.payments;
                DELETE FROM dbo.invoice_lines;
                DELETE FROM dbo.invoices;
                DELETE FROM dbo.usage_events;
                DELETE FROM dbo.subscriptions;
                DELETE FROM dbo.accounts;
                DELETE FROM dbo.plans;
                """
            )
        )
        for _, r in ds.plans.iterrows():
            conn.execute(
                text(
                    """
                    SET IDENTITY_INSERT dbo.plans ON;
                    INSERT INTO dbo.plans (plan_id, plan_name, base_monthly_price, included_seats, extra_seat_price, included_api_calls, overage_rate_per_1k, currency_code)
                    VALUES (:plan_id, :plan_name, :base_monthly_price, :included_seats, :extra_seat_price, :included_api_calls, :overage_rate_per_1k, :currency_code);
                    SET IDENTITY_INSERT dbo.plans OFF;
                    """
                ),
                r.to_dict(),
            )
        for _, r in ds.accounts.iterrows():
            conn.execute(
                text(
                    """
                    SET IDENTITY_INSERT dbo.accounts ON;
                    INSERT INTO dbo.accounts (account_id, company_name, segment, country, status)
                    VALUES (:account_id, :company_name, :segment, :country, :status);
                    SET IDENTITY_INSERT dbo.accounts OFF;
                    """
                ),
                r.to_dict(),
            )
        for _, r in ds.subscriptions.iterrows():
            d = r.to_dict()
            d["billing_cycle"] = "monthly"
            d["base_monthly_price"] = 1000.0
            conn.execute(
                text(
                    """
                    SET IDENTITY_INSERT dbo.subscriptions ON;
                    INSERT INTO dbo.subscriptions (
                        subscription_id, account_id, plan_id, contracted_seats, discount_pct, discount_expires_at,
                        billing_cycle, status, start_date, end_date, base_monthly_price, included_seats,
                        extra_seat_price, included_api_calls, overage_rate_per_1k, currency_code, created_at
                    ) VALUES (
                        :subscription_id, :account_id, :plan_id, :contracted_seats, :discount_pct, :discount_expires_at,
                        :billing_cycle, :status, :start_date, :end_date, :base_monthly_price, :included_seats,
                        :extra_seat_price, :included_api_calls, :overage_rate_per_1k, :currency_code, :created_at
                    );
                    SET IDENTITY_INSERT dbo.subscriptions OFF;
                    """
                ),
                d,
            )
        for _, r in ds.usage_events.iterrows():
            d = r.to_dict()
            d["source_event_key"] = f"v2_{d['event_id']}"
            d["processed_at"] = None if pd.isna(d["processed_at"]) else d["processed_at"].to_pydatetime()
            d["created_at"] = d["created_at"].to_pydatetime()
            conn.execute(
                text(
                    """
                    INSERT INTO dbo.usage_events (account_id, event_date, active_seats, api_calls_count, ingestion_status, source_event_key, created_at, processed_at)
                    VALUES (:account_id, :event_date, :active_seats, :api_calls_count, :ingestion_status, :source_event_key, :created_at, :processed_at)
                    """
                ),
                d,
            )
        for _, r in ds.invoices.iterrows():
            d = r.to_dict()
            d["issued_at"] = d["issued_at"].to_pydatetime()
            conn.execute(
                text(
                    """
                    SET IDENTITY_INSERT dbo.invoices ON;
                    INSERT INTO dbo.invoices (
                        invoice_id, invoice_number, account_id, subscription_id, billing_period_start, billing_period_end,
                        base_amount, overage_amount, discount_amount, tax_rate, tax_amount, currency_code, status, issued_at
                    ) VALUES (
                        :invoice_id, :invoice_number, :account_id, :subscription_id, :billing_period_start, :billing_period_end,
                        :base_amount, :overage_amount, :discount_amount, :tax_rate, :tax_amount, :currency_code, :status, :issued_at
                    );
                    SET IDENTITY_INSERT dbo.invoices OFF;
                    """
                ),
                d,
            )
        for _, r in ds.payments.iterrows():
            d = r.to_dict()
            d["idempotency_key"] = f"v2p_{d['payment_id']}"
            d["paid_at"] = d["paid_at"].to_pydatetime()
            conn.execute(
                text(
                    """
                    SET IDENTITY_INSERT dbo.payments ON;
                    INSERT INTO dbo.payments (payment_id, invoice_id, account_id, amount_paid, currency_code, payment_method, status, idempotency_key, paid_at)
                    VALUES (:payment_id, :invoice_id, :account_id, :amount_paid, :currency_code, :payment_method, :status, :idempotency_key, :paid_at);
                    SET IDENTITY_INSERT dbo.payments OFF;
                    """
                ),
                d,
            )
        for _, r in ds.refunds.iterrows():
            d = r.to_dict()
            d["idempotency_key"] = f"v2r_{d['refund_id']}"
            d["requested_at"] = d["requested_at"].to_pydatetime()
            d["refunded_at"] = None if pd.isna(d["refunded_at"]) else d["refunded_at"].to_pydatetime()
            conn.execute(
                text(
                    """
                    INSERT INTO dbo.refunds (payment_id, invoice_id, account_id, refund_amount, reason, approved_by, status, idempotency_key, requested_at, refunded_at)
                    VALUES (:payment_id, :invoice_id, :account_id, :refund_amount, :reason, :approved_by, :status, :idempotency_key, :requested_at, :refunded_at);
                    """
                ),
                d,
            )

    train_df = load_ml_features(engine=isolated_mssql_db, as_of_date="2026-07-15T23:59:59")
    eval_df = load_ml_features(engine=isolated_mssql_db, as_of_date="2026-11-15T23:59:59")
    test_art = tmp_path / "e2e_iforest.joblib"
    train_and_save_model_artifact(train_df, artifact_path=test_art, as_of_date="2026-07-15T23:59:59")

    scored = score_ml_features(eval_df, artifact_path=test_art)
    metrics = evaluate_ml_predictions(scored, ds.ground_truth)
    assert "test" in metrics

    saved = persist_ml_scores_to_db(scored, engine=isolated_mssql_db, as_of_date="2026-11-15T23:59:59")
    assert saved == len(scored)

    batch_flagged = scored[is_flagged_refund_anomaly(scored)]
    batch_keys = {
        (int(r["account_id"]), pd.Timestamp(r["billing_month"]).strftime("%Y-%m-%d"), str(r["currency_code"]))
        for _, r in batch_flagged.iterrows()
    }

    monkeypatch.setenv("API_KEY", "e2e-secret")
    monkeypatch.setenv("ALLOW_ALL_ACCOUNTS", "1")
    _ML_CACHE.update({"ts": 0.0, "df": None, "key": None})
    client = TestClient(app)

    with (
        patch("src.api.main.DEFAULT_ARTIFACT_PATH", test_art),
        patch("src.api.main.fetch_ml_feature_rows", return_value=eval_df.to_dict(orient="records")),
    ):
        resp = client.get("/ml/anomalies?limit=200&as_of_date=2026-11-15", headers={"X-API-Key": "e2e-secret"})
    assert resp.status_code == 200
    api_items = resp.json()["anomalies"]
    api_keys = {(x["account_id"], x["billing_month"], x["currency_code"]) for x in api_items}
    assert api_keys == batch_keys
