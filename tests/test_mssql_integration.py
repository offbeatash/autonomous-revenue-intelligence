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

        _exec_sql_script(conn, Path("database/05_schema_v1_2_point_in_time_and_history.sql"), TEST_DB_NAME)

        versions = conn.execute(text("SELECT version FROM dbo.schema_migrations ORDER BY version")).scalars().all()
        assert versions == ["1.1", "1.2"]

        backfilled_curr = conn.execute(
            text("SELECT currency_code FROM dbo.ml_anomaly_scores WHERE account_id = 2")
        ).scalar()
        assert backfilled_curr == "INR"

        _exec_sql_script(conn, Path("database/05_schema_v1_2_point_in_time_and_history.sql"), TEST_DB_NAME)
        v12_cnt = conn.execute(
            text("SELECT COUNT(*) FROM dbo.schema_migrations WHERE version = '1.2'")
        ).scalar()
        assert v12_cnt == 1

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

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("ALLOW_DEV_API_KEY", "1")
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


def test_mssql_auth_rls_and_cross_tenant_isolation(isolated_mssql_db, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "integration-test-jwt-secret-key-at-least-32-bytes")
    with isolated_mssql_db.connect() as conn:
        _exec_sql_script(conn, Path("database/06_schema_v1_3_auth_and_tenancy.sql"), TEST_DB_NAME)
        _exec_sql_script(conn, Path("database/06_schema_v1_3_auth_and_tenancy.sql"), TEST_DB_NAME)

        v13 = conn.execute(text("SELECT COUNT(*) FROM dbo.schema_migrations WHERE version = '1.3'")).scalar()
        assert v13 == 1

    with (
        patch("src.auth.security.get_engine_cached", return_value=isolated_mssql_db),
        patch("src.agents.sql_tools.get_engine_cached", return_value=isolated_mssql_db),
    ):
        client = TestClient(app)

        reg_a = client.post(
            "/auth/register",
            json={"email": "admin_a@orga.com", "password": "PasswordA!2026", "org_name": "Org Alpha"},
        )
        assert reg_a.status_code == 201
        tok_a = reg_a.json()["access_token"]
        ref_a = reg_a.json()["refresh_token"]
        org_a = reg_a.json()["org_id"]

        dup_a = client.post(
            "/auth/register",
            json={"email": "admin_a@orga.com", "password": "PasswordA!2026", "org_name": "Org Alpha 2"},
        )
        assert dup_a.status_code == 409

        reg_b = client.post(
            "/auth/register",
            json={"email": "admin_b@orgb.com", "password": "PasswordB!2026", "org_name": "Org Beta"},
        )
        assert reg_b.status_code == 201
        tok_b = reg_b.json()["access_token"]
        org_b = reg_b.json()["org_id"]

        ref_resp = client.post("/auth/refresh", json={"refresh_token": ref_a})
        assert ref_resp.status_code == 200
        new_ref_a = ref_resp.json()["refresh_token"]
        assert new_ref_a != ref_a

        replay_resp = client.post("/auth/refresh", json={"refresh_token": ref_a})
        assert replay_resp.status_code == 401
        revoked_new = client.post("/auth/refresh", json={"refresh_token": new_ref_a})
        assert revoked_new.status_code == 401

        with isolated_mssql_db.connect() as conn:
            conn.execute(text("EXEC sys.sp_set_session_context @key = N'is_system_admin', @value = 1"))
            acct_a = conn.execute(
                text("INSERT INTO dbo.accounts (org_id, company_name, segment, country, status) OUTPUT INSERTED.account_id VALUES (:oid, 'Alpha Co', 'SMB', 'INR', 'active')"),
                {"oid": org_a},
            ).scalar_one()
            acct_b = conn.execute(
                text("INSERT INTO dbo.accounts (org_id, company_name, segment, country, status) OUTPUT INSERTED.account_id VALUES (:oid, 'Beta Co', 'SMB', 'INR', 'active')"),
                {"oid": org_b},
            ).scalar_one()
            alert_b = conn.execute(
                text(
                    """
                    INSERT INTO dbo.leakage_alerts (org_id, scenario_key, leak_type, account_id, billing_month_start, detection_source, estimated_exposure, currency_code, status)
                    OUTPUT INSERTED.alert_id
                    VALUES (:oid, 'ISO_B_1', 'underbilling_overage', :aid, '2026-09-01', 'deterministic_sql', 500.0, 'INR', 'open')
                    """
                ),
                {"oid": org_b, "aid": acct_b},
            ).scalar_one()
            conn.execute(text("EXEC sys.sp_set_session_context @key = N'is_system_admin', @value = NULL"))

        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        hdr_b = {"Authorization": f"Bearer {tok_b}"}

        assert client.post(
            "/investigate",
            headers=hdr_a,
            json={"leak_type": "all", "account_id": acct_b, "billing_month_start": "2026-09-01"},
        ).status_code == 403
        assert client.patch(
            f"/alerts/{alert_b}",
            headers=hdr_a,
            json={"status": "acknowledged"},
        ).status_code == 404
        assert client.get(f"/alerts/{alert_b}/history", headers=hdr_a).status_code == 404

        patch_b = client.patch(f"/alerts/{alert_b}", headers=hdr_b, json={"status": "acknowledged"})
        assert patch_b.status_code == 200
        hist_b = client.get(f"/alerts/{alert_b}/history", headers=hdr_b)
        assert hist_b.status_code == 200
        assert hist_b.json()["count"] == 1

        inv_a = client.post(
            "/investigate",
            headers=hdr_a,
            json={"leak_type": "all", "account_id": acct_a, "billing_month_start": "2026-09-01"},
        )
        assert inv_a.status_code == 200
        assert inv_a.json()["account_id"] == acct_a

        # Verify SQL Server RLS on non-privileged principals (sa/db_owner bypasses RLS for ETL/migrations)
        with isolated_mssql_db.connect() as conn:
            conn.execute(
                text(
                    """
                    IF USER_ID('test_agent_ro') IS NULL CREATE USER test_agent_ro WITHOUT LOGIN;
                    IF USER_ID('test_alert_wr') IS NULL CREATE USER test_alert_wr WITHOUT LOGIN;
                    IF USER_ID('test_auth_svc') IS NULL CREATE USER test_auth_svc WITHOUT LOGIN;

                    GRANT SELECT ON SCHEMA::dbo TO test_agent_ro;
                    DENY SELECT ON SCHEMA::evaluation TO test_agent_ro;
                    DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.users TO test_agent_ro;
                    DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.refresh_tokens TO test_agent_ro;
                    DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organization_memberships TO test_agent_ro;
                    DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organizations TO test_agent_ro;
                    DENY EXECUTE ON OBJECT::dbo.usp_auth_login_lookup TO test_agent_ro;
                    DENY EXECUTE ON OBJECT::dbo.usp_auth_rotate_refresh_token TO test_agent_ro;
                    DENY EXECUTE ON OBJECT::dbo.usp_auth_revoke_refresh_token TO test_agent_ro;

                    GRANT SELECT, INSERT, UPDATE ON OBJECT::dbo.leakage_alerts TO test_alert_wr;
                    GRANT SELECT, INSERT ON OBJECT::dbo.leakage_alert_history TO test_alert_wr;
                    DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.users TO test_alert_wr;
                    DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.refresh_tokens TO test_alert_wr;
                    DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organization_memberships TO test_alert_wr;
                    DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organizations TO test_alert_wr;
                    DENY EXECUTE ON OBJECT::dbo.usp_auth_login_lookup TO test_alert_wr;

                    ALTER ROLE db_auth_service ADD MEMBER test_auth_svc;

                    -- Seed an invoice in Org B so we can test financial table RLS
                    INSERT INTO dbo.subscriptions (
                        org_id, account_id, plan_id, contracted_seats, billing_cycle, status,
                        start_date, end_date, base_monthly_price, included_seats, extra_seat_price,
                        included_api_calls, overage_rate_per_1k, currency_code, created_at
                    ) VALUES (
                        :ob, :ab, 1, 10, 'monthly', 'active', '2026-01-01', NULL, 1000, 10, 50, 10000, 5, 'INR', '2026-01-01'
                    );
                    DECLARE @sub_b INT = SCOPE_IDENTITY();
                    INSERT INTO dbo.invoices (
                        org_id, invoice_number, account_id, subscription_id, billing_period_start, billing_period_end,
                        base_amount, overage_amount, discount_amount, tax_rate, tax_amount, currency_code, status, issued_at
                    ) VALUES (
                        :ob, 'INV-RLSB-1', :ab, @sub_b, '2026-09-01', '2026-09-30', 1000, 0, 0, 0.18, 180, 'INR', 'paid', '2026-09-30'
                    );
                    """
                ),
                {"ob": org_b, "ab": acct_b},
            )

            conn.execute(text("EXECUTE AS USER = 'test_agent_ro';"))
            try:
                conn.execute(text("EXEC sys.sp_set_session_context @key = N'is_system_admin', @value = 1"))
                conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oa"), {"oa": org_a})

                seen_accts = conn.execute(text("SELECT account_id FROM dbo.accounts")).scalars().all()
                assert acct_b not in seen_accts
                assert seen_accts == [acct_a]

                seen_invs = conn.execute(text("SELECT invoice_number FROM dbo.invoices")).scalars().all()
                assert "INV-RLSB-1" not in seen_invs

                assert conn.execute(text("SELECT COUNT(*) FROM dbo.investigation_audit_log WHERE account_id = :a"), {"a": acct_a}).scalar() >= 1

                conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :ob"), {"ob": org_b})
                assert conn.execute(text("SELECT COUNT(*) FROM dbo.investigation_audit_log WHERE account_id = :a"), {"a": acct_a}).scalar() == 0

                for restricted_tbl in ("dbo.users", "dbo.organization_memberships", "dbo.refresh_tokens"):
                    with pytest.raises(Exception):
                        conn.execute(text(f"SELECT COUNT(*) FROM {restricted_tbl}")).scalar()
            finally:
                conn.execute(text("REVERT;"))

            conn.execute(text("EXECUTE AS USER = 'test_alert_wr';"))
            try:
                conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oa"), {"oa": org_a})

                assert conn.execute(text("SELECT COUNT(*) FROM dbo.leakage_alerts WHERE alert_id = :ab"), {"ab": alert_b}).scalar() == 0

                with pytest.raises(Exception):
                    conn.execute(
                        text(
                            """
                            INSERT INTO dbo.leakage_alerts (org_id, scenario_key, leak_type, account_id, billing_month_start, detection_source, estimated_exposure, currency_code, status)
                            VALUES (:ob, 'CROSS_INS', 'underbilling_overage', :ab, '2026-09-01', 'deterministic_sql', 100, 'INR', 'open')
                            """
                        ),
                        {"ob": org_b, "ab": acct_b},
                    )

                conn.execute(
                    text(
                        """
                        INSERT INTO dbo.leakage_alerts (org_id, scenario_key, leak_type, account_id, billing_month_start, detection_source, estimated_exposure, currency_code, status)
                        VALUES (:oa, 'OWN_A_1', 'underbilling_overage', :aa, '2026-09-01', 'deterministic_sql', 100, 'INR', 'open')
                        """
                    ),
                    {"oa": org_a, "aa": acct_a},
                )
                with pytest.raises(Exception):
                    conn.execute(
                        text("UPDATE dbo.leakage_alerts SET org_id = :ob WHERE scenario_key = 'OWN_A_1'"),
                        {"ob": org_b},
                    )

                with pytest.raises(Exception):
                    conn.execute(text("UPDATE dbo.users SET is_active = 0 WHERE 1 = 0"))
                with pytest.raises(Exception):
                    conn.execute(text("DELETE FROM dbo.refresh_tokens WHERE 1 = 0"))
            finally:
                conn.execute(text("REVERT;"))

            conn.execute(text("EXECUTE AS USER = 'test_auth_svc';"))
            try:
                conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oa"), {"oa": org_a})
                mems = conn.execute(text("SELECT org_id FROM dbo.organization_memberships")).scalars().all()
                assert all(m == org_a for m in mems)
                toks = conn.execute(text("SELECT org_id FROM dbo.refresh_tokens")).scalars().all()
                assert all(t == org_a for t in toks)
            finally:
                conn.execute(text("REVERT;"))

            conn.execute(text("EXECUTE AS USER = 'test_agent_ro';"))
            try:
                conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = NULL"))
                seen_by_none = conn.execute(text("SELECT account_id FROM dbo.accounts WHERE account_id = :a"), {"a": acct_a}).scalars().all()
                assert seen_by_none == []
            finally:
                conn.execute(text("REVERT;"))

        base_url = isolated_mssql_db.url
        login_defs = [
            ("ari_test_ro", "TestRoPass!2026"),
            ("ari_test_aw", "TestAwPass!2026"),
            ("ari_test_auth", "TestAuthPass!2026"),
        ]
        master_eng = _make_test_engine("master")
        ro_eng = create_engine(base_url.set(username="ari_test_ro", password="TestRoPass!2026"), pool_size=1, max_overflow=0)
        aw_eng = create_engine(base_url.set(username="ari_test_aw", password="TestAwPass!2026"), pool_size=1, max_overflow=0)
        auth_eng = create_engine(base_url.set(username="ari_test_auth", password="TestAuthPass!2026"), pool_size=1, max_overflow=0)
        try:
            with master_eng.connect() as mc:
                for lname, lpw in login_defs:
                    mc.execute(
                        text(
                            f"""
                            IF SUSER_ID('{lname}') IS NULL
                                CREATE LOGIN [{lname}] WITH PASSWORD = '{lpw}', CHECK_POLICY = OFF;
                            """
                        )
                    )
            with isolated_mssql_db.connect() as dc:
                dc.execute(
                    text(
                        """
                        IF USER_ID('ari_test_ro') IS NULL CREATE USER ari_test_ro FOR LOGIN ari_test_ro;
                        IF USER_ID('ari_test_aw') IS NULL CREATE USER ari_test_aw FOR LOGIN ari_test_aw;
                        IF USER_ID('ari_test_auth') IS NULL CREATE USER ari_test_auth FOR LOGIN ari_test_auth;

                        GRANT SELECT ON SCHEMA::dbo TO ari_test_ro;
                        DENY SELECT ON SCHEMA::evaluation TO ari_test_ro;
                        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.users TO ari_test_ro;
                        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.refresh_tokens TO ari_test_ro;
                        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organization_memberships TO ari_test_ro;
                        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organizations TO ari_test_ro;

                        GRANT SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.leakage_alerts TO ari_test_aw;
                        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.users TO ari_test_aw;
                        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.refresh_tokens TO ari_test_aw;
                        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organization_memberships TO ari_test_aw;

                        ALTER ROLE db_auth_service ADD MEMBER ari_test_auth;
                        """
                    )
                )

            with ro_eng.connect() as c1:
                c1.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oa"), {"oa": org_a})
                assert c1.execute(text("SELECT account_id FROM dbo.accounts")).scalars().all() == [acct_a]
                c1.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = NULL"))
            with ro_eng.connect() as c2:
                assert c2.execute(text("SELECT account_id FROM dbo.accounts")).scalars().all() == []

            with aw_eng.begin() as caw:
                caw.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oa"), {"oa": org_a})
                del_res = caw.execute(text("DELETE FROM dbo.leakage_alerts WHERE alert_id = :ab"), {"ab": alert_b})
                assert del_res.rowcount == 0

            with auth_eng.connect() as cauth:
                login_row = cauth.execute(text("EXEC dbo.usp_auth_login_lookup @email = 'admin_a@orga.com'")).mappings().first()
                assert login_row is not None and login_row["org_id"] == org_a
                with pytest.raises(Exception):
                    cauth.execute(text("SELECT COUNT(*) FROM dbo.accounts")).scalar()

            with isolated_mssql_db.connect() as rconn:
                with pytest.raises(Exception):
                    rconn.execute(
                        text(
                            """
                            SET XACT_ABORT ON;
                            BEGIN TRY
                                BEGIN TRANSACTION;
                                INSERT INTO dbo.schema_migrations (version, description) VALUES ('1.3_fail', 'rollback test');
                                THROW 50099, 'Simulated 06 failure', 1;
                                COMMIT TRANSACTION;
                            END TRY
                            BEGIN CATCH
                                IF @@TRANCOUNT > 0 ROLLBACK TRANSACTION;
                                THROW;
                            END CATCH;
                            """
                        )
                    )
                assert rconn.execute(text("SELECT COUNT(*) FROM dbo.schema_migrations WHERE version = '1.3_fail'")).scalar() == 0
        finally:
            ro_eng.dispose()
            aw_eng.dispose()
            auth_eng.dispose()
            with master_eng.connect() as mc:
                for lname, _ in login_defs:
                    mc.execute(
                        text(
                            f"""
                            DECLARE @k NVARCHAR(MAX) = N'';
                            SELECT @k = @k + N'KILL ' + CAST(session_id AS NVARCHAR(10)) + N';'
                            FROM sys.dm_exec_sessions
                            WHERE login_name = '{lname}' AND session_id <> @@SPID;
                            IF LEN(@k) > 0 EXEC sp_executesql @k;
                            IF SUSER_ID('{lname}') IS NOT NULL DROP LOGIN [{lname}];
                            """
                        )
                    )
            master_eng.dispose()


def test_mssql_migration_06_rejects_mismatched_child_org_id_and_rolls_back(isolated_mssql_db):
    # Create an intentionally mismatched org_id between dbo.invoices (org_a) and dbo.subscriptions (org_b),
    # then rerun 06 and verify it throws and rolls back cleanly without altering original data.
    with isolated_mssql_db.connect() as conn:
        org_a = conn.execute(text("SELECT TOP (1) org_id FROM dbo.organizations WHERE slug <> 'default-dev-org' ORDER BY org_id ASC")).scalar_one()
        org_b = conn.execute(text("SELECT TOP (1) org_id FROM dbo.organizations WHERE slug <> 'default-dev-org' ORDER BY org_id DESC")).scalar_one()
        assert org_a != org_b

        inv_id = conn.execute(text("SELECT TOP (1) invoice_id FROM dbo.invoices WHERE org_id = :ob"), {"ob": org_b}).scalar_one()
        conn.execute(text("ALTER SECURITY POLICY security.TenantIsolationPolicy WITH (STATE = OFF);"))
        conn.execute(text("UPDATE dbo.invoices SET org_id = :oa WHERE invoice_id = :iid"), {"oa": org_a, "iid": inv_id})
        conn.execute(text("ALTER SECURITY POLICY security.TenantIsolationPolicy WITH (STATE = ON);"))

        try:
            with pytest.raises(Exception, match="Mismatched non-NULL org_id"):
                _exec_sql_script(conn, Path("database/06_schema_v1_3_auth_and_tenancy.sql"), TEST_DB_NAME)

            still_org_a = conn.execute(text("SELECT org_id FROM dbo.invoices WHERE invoice_id = :iid"), {"iid": inv_id}).scalar_one()
            assert still_org_a == org_a
            rls_enabled = conn.execute(text("SELECT is_enabled FROM sys.security_policies WHERE name = 'TenantIsolationPolicy'")).scalar_one()
            assert bool(rls_enabled) is True
        finally:
            conn.execute(text("ALTER SECURITY POLICY security.TenantIsolationPolicy WITH (STATE = OFF);"))
            conn.execute(text("UPDATE dbo.invoices SET org_id = :ob WHERE invoice_id = :iid"), {"ob": org_b, "iid": inv_id})
            conn.execute(text("ALTER SECURITY POLICY security.TenantIsolationPolicy WITH (STATE = ON);"))

        _exec_sql_script(conn, Path("database/06_schema_v1_3_auth_and_tenancy.sql"), TEST_DB_NAME)


def test_mssql_migration_07_observability_jobs_and_rls(isolated_mssql_db):
    with isolated_mssql_db.connect() as conn:
        _exec_sql_script(conn, Path("database/07_schema_p1_observability_and_jobs.sql"), TEST_DB_NAME)
        _exec_sql_script(conn, Path("database/07_schema_p1_observability_and_jobs.sql"), TEST_DB_NAME)

        assert conn.execute(text("SELECT COUNT(*) FROM dbo.schema_migrations WHERE version = '1.4'")).scalar() == 1

        org_a = conn.execute(text("SELECT TOP (1) org_id FROM dbo.organizations WHERE slug <> 'default-dev-org' ORDER BY org_id ASC")).scalar_one()
        org_b = conn.execute(text("SELECT TOP (1) org_id FROM dbo.organizations WHERE slug <> 'default-dev-org' ORDER BY org_id DESC")).scalar_one()
        acct_a = conn.execute(text("SELECT TOP (1) account_id FROM dbo.accounts WHERE org_id = :oa"), {"oa": org_a}).scalar_one()

        from src.jobs.investigation_jobs import create_investigation_job, get_investigation_job
        from src.observability.logger import record_application_event

        job, created = create_investigation_job(
            org_id=org_a, account_id=acct_a, billing_month_start="2026-09-01",
            leak_type="all", created_by="user:1:admin_a@orga.com", idempotency_key="mssql_p1_job_1",
            engine=isolated_mssql_db,
        )
        assert created is True
        assert get_investigation_job(job["job_id"], org_id=org_a, engine=isolated_mssql_db) is not None
        assert get_investigation_job(job["job_id"], org_id=org_b, engine=isolated_mssql_db) is None

        assert record_application_event("p1_test", "mssql_integration", org_id=org_a, engine=isolated_mssql_db) is True

        conn.execute(text("EXECUTE AS USER = 'test_agent_ro';"))
        try:
            conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :ob"), {"ob": org_b})
            assert conn.execute(text("SELECT COUNT(*) FROM dbo.investigation_jobs WHERE job_id = :jid"), {"jid": job["job_id"]}).scalar() == 0
            assert conn.execute(text("SELECT COUNT(*) FROM dbo.application_events WHERE org_id = :oa"), {"oa": org_a}).scalar() == 0
        finally:
            conn.execute(text("REVERT;"))


def test_mssql_migration_08_p2_idempotency_and_rls(isolated_mssql_db):
    with isolated_mssql_db.connect() as conn:
        _exec_sql_script(conn, Path("database/08_schema_p2_api_hardening.sql"), TEST_DB_NAME)
        _exec_sql_script(conn, Path("database/08_schema_p2_api_hardening.sql"), TEST_DB_NAME)
        assert conn.execute(text("SELECT COUNT(*) FROM dbo.schema_migrations WHERE version = '1.5'")).scalar() == 1
        assert conn.execute(text("SELECT COL_LENGTH('dbo.investigation_jobs', 'attempt_count')")).scalar() is not None

        org_a = conn.execute(text("SELECT TOP (1) org_id FROM dbo.organizations WHERE slug <> 'default-dev-org' ORDER BY org_id ASC")).scalar_one()
        org_b = conn.execute(text("SELECT TOP (1) org_id FROM dbo.organizations WHERE slug <> 'default-dev-org' ORDER BY org_id DESC")).scalar_one()
        user_a = conn.execute(text("SELECT TOP (1) user_id FROM dbo.organization_memberships WHERE org_id = :oa"), {"oa": org_a}).scalar_one()

        from src.api.idempotency import (
            begin_idempotent_operation,
            complete_idempotent_operation,
            compute_request_fingerprint,
        )

        fp = compute_request_fingerprint("POST", "/v1/investigate", {"account_id": 1})
        out = begin_idempotent_operation(org_a, user_a, "POST:/v1/investigate", "mssql-idem-1", fp, engine=isolated_mssql_db)
        assert out.action == "proceed"
        complete_idempotent_operation(org_a, user_a, "POST:/v1/investigate", "mssql-idem-1", 200, {"status": "ok"}, engine=isolated_mssql_db)

        replay = begin_idempotent_operation(org_a, user_a, "POST:/v1/investigate", "mssql-idem-1", fp, engine=isolated_mssql_db)
        assert replay.action == "replay"
        assert replay.body == {"status": "ok"}

        conn.execute(text("EXECUTE AS USER = 'test_agent_ro';"))
        try:
            conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :ob"), {"ob": org_b})
            assert conn.execute(text("SELECT COUNT(*) FROM dbo.api_idempotency_records WHERE org_id = :oa"), {"oa": org_a}).scalar() == 0
        finally:
            conn.execute(text("REVERT;"))
