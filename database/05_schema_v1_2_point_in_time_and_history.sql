/*
============================================================
MIGRATION: v1.2 — Point-in-Time ML Features, Multi-Currency Scores & History Tables
IDEMPOTENT & TRANSACTIONAL:
  - Uses SET XACT_ABORT ON + single BEGIN TRY / BEGIN TRANSACTION / COMMIT
  - Executes view/TVF DDL via sp_executesql inside the transaction so
    any failure rolls back all schema and version changes cleanly.
NOTE: Review before executing against live database.
============================================================
*/

USE RevenueIntelligenceDB;
GO

SET NOCOUNT ON;
SET XACT_ABORT ON;

BEGIN TRY
    BEGIN TRANSACTION;

    -- 1. SCHEMA VERSION TRACKING
    IF OBJECT_ID('dbo.schema_migrations', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.schema_migrations
        (
            migration_id INT IDENTITY(1,1) PRIMARY KEY,
            version VARCHAR(50) NOT NULL UNIQUE,
            description VARCHAR(500) NOT NULL,
            applied_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME()
        );
    END;

    IF NOT EXISTS (SELECT 1 FROM dbo.schema_migrations WHERE version = '1.1')
    BEGIN
        INSERT INTO dbo.schema_migrations (version, description)
        VALUES ('1.1', 'Baseline schema, indexes, security roles, audit views, and P3 audit history tables');
    END;

    -- 2. HISTORICAL STATE TABLES FOR FUTURE DATASETS
    IF OBJECT_ID('dbo.subscription_status_history', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.subscription_status_history
        (
            history_id BIGINT IDENTITY(1,1) PRIMARY KEY,
            subscription_id INT NOT NULL,
            account_id INT NOT NULL,
            previous_status VARCHAR(20) NULL,
            new_status VARCHAR(20) NOT NULL,
            effective_at DATETIME2(0) NOT NULL,
            recorded_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
            change_reason VARCHAR(250) NULL,
            CONSTRAINT FK_sub_hist_subscription
                FOREIGN KEY (subscription_id, account_id)
                REFERENCES dbo.subscriptions(subscription_id, account_id),
            CONSTRAINT CK_sub_hist_new_status
                CHECK (new_status IN ('active', 'cancelled', 'expired', 'paused'))
        );
        CREATE INDEX IX_sub_hist_sub_effective
            ON dbo.subscription_status_history(subscription_id, effective_at DESC);
    END;

    IF OBJECT_ID('dbo.usage_ingestion_history', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.usage_ingestion_history
        (
            history_id BIGINT IDENTITY(1,1) PRIMARY KEY,
            event_id BIGINT NOT NULL,
            account_id INT NOT NULL,
            event_date DATE NOT NULL,
            previous_status VARCHAR(20) NULL,
            new_status VARCHAR(20) NOT NULL,
            transitioned_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
            CONSTRAINT FK_usage_hist_event
                FOREIGN KEY (event_id) REFERENCES dbo.usage_events(event_id),
            CONSTRAINT CK_usage_hist_status
                CHECK (new_status IN ('pending', 'processed', 'failed'))
        );
        CREATE INDEX IX_usage_hist_event_time
            ON dbo.usage_ingestion_history(event_id, transitioned_at DESC);
    END;

    -- 3. EXTEND ML ANOMALY SCORES WITH CURRENCY_CODE, FEATURE SCHEMA VERSION & AS_OF_DATE
    IF OBJECT_ID('dbo.ml_anomaly_scores', 'U') IS NOT NULL
    BEGIN
        IF COL_LENGTH('dbo.ml_anomaly_scores', 'currency_code') IS NULL
        BEGIN
            ALTER TABLE dbo.ml_anomaly_scores
            ADD currency_code CHAR(3) NULL;

            -- Execute backfill and NOT NULL alter via sp_executesql so SQL Server
            -- compiles the new column reference after ALTER TABLE ADD in the same transaction.
            EXEC sys.sp_executesql N'
            IF EXISTS (
                SELECT 1
                FROM dbo.ml_anomaly_scores s
                WHERE s.currency_code IS NULL
                  AND (
                      SELECT COUNT(DISTINCT i.currency_code)
                      FROM dbo.invoices i
                      WHERE i.account_id = s.account_id
                        AND i.billing_period_start = s.billing_month
                        AND i.status <> ''void''
                  ) > 1
            )
            BEGIN
                THROW 50001, ''Cannot backfill ml_anomaly_scores.currency_code: ambiguous multi-currency invoices exist.'', 1;
            END;

            UPDATE s
            SET s.currency_code = COALESCE(
                (
                    SELECT MAX(i.currency_code)
                    FROM dbo.invoices i
                    WHERE i.account_id = s.account_id
                      AND i.billing_period_start = s.billing_month
                      AND i.status <> ''void''
                ),
                ''INR''
            )
            FROM dbo.ml_anomaly_scores s
            WHERE s.currency_code IS NULL;

            ALTER TABLE dbo.ml_anomaly_scores
            ALTER COLUMN currency_code CHAR(3) NOT NULL;

            ALTER TABLE dbo.ml_anomaly_scores
            ADD CONSTRAINT DF_ml_scores_currency_code DEFAULT ''INR'' FOR currency_code;
            ';
        END;

        IF COL_LENGTH('dbo.ml_anomaly_scores', 'feature_schema_version') IS NULL
        BEGIN
            ALTER TABLE dbo.ml_anomaly_scores
            ADD feature_schema_version VARCHAR(50) NOT NULL
                CONSTRAINT DF_ml_scores_feature_schema DEFAULT 'ml-features-v2';
        END;

        IF COL_LENGTH('dbo.ml_anomaly_scores', 'as_of_date') IS NULL
        BEGIN
            ALTER TABLE dbo.ml_anomaly_scores
            ADD as_of_date DATETIME2(0) NULL;
        END;

        -- Rebuild unique constraint to include currency_code
        IF EXISTS (
            SELECT 1
            FROM sys.key_constraints kc
            JOIN sys.index_columns ic ON kc.parent_object_id = ic.object_id AND kc.unique_index_id = ic.index_id
            JOIN sys.columns c ON ic.object_id = c.object_id AND ic.column_id = c.column_id
            WHERE kc.name = 'UQ_ml_scores_account_month_model'
              AND kc.parent_object_id = OBJECT_ID('dbo.ml_anomaly_scores')
            GROUP BY kc.name
            HAVING SUM(CASE WHEN c.name = 'currency_code' THEN 1 ELSE 0 END) = 0
        )
        BEGIN
            ALTER TABLE dbo.ml_anomaly_scores
            DROP CONSTRAINT UQ_ml_scores_account_month_model;
        END;

        IF NOT EXISTS (
            SELECT 1 FROM sys.key_constraints
            WHERE name = 'UQ_ml_scores_account_month_model'
              AND parent_object_id = OBJECT_ID('dbo.ml_anomaly_scores')
        )
        BEGIN
            EXEC sys.sp_executesql N'
            ALTER TABLE dbo.ml_anomaly_scores
            ADD CONSTRAINT UQ_ml_scores_account_month_model
                UNIQUE (account_id, billing_month, currency_code, model_version);
            ';
        END;
    END;

    -- 4. SUPPORTING INDEXES FOR POINT-IN-TIME QUERIES
    IF NOT EXISTS (
        SELECT 1 FROM sys.indexes
        WHERE name = 'IX_refunds_status_refunded_at'
          AND object_id = OBJECT_ID('dbo.refunds')
    )
    BEGIN
        CREATE INDEX IX_refunds_status_refunded_at
        ON dbo.refunds(status, refunded_at)
        INCLUDE (invoice_id, account_id, refund_amount, requested_at);
    END;

    IF NOT EXISTS (
        SELECT 1 FROM sys.indexes
        WHERE name = 'IX_invoices_acct_period_curr_status'
          AND object_id = OBJECT_ID('dbo.invoices')
    )
    BEGIN
        CREATE INDEX IX_invoices_acct_period_curr_status
        ON dbo.invoices(account_id, billing_period_start, currency_code, status)
        INCLUDE (billing_period_end, subscription_id, issued_at, total_amount, discount_amount, overage_amount, billed_api_calls);
    END;

    -- 5. REFUND BY BILLING PERIOD VIEW (VERSION-CONTROLLED)
    EXEC sys.sp_executesql N'
    CREATE OR ALTER VIEW dbo.vw_refund_by_billing_period AS
    SELECT
        r.refund_id,
        r.invoice_id,
        r.account_id,
        i.subscription_id,
        i.billing_period_start,
        i.billing_period_end,
        r.refund_amount,
        i.currency_code,
        r.status,
        r.requested_at,
        r.refunded_at,
        CASE
            WHEN r.status = ''processed''
                 AND r.refunded_at IS NOT NULL
            THEN 1
            ELSE 0
        END AS is_observed_processed_refund
    FROM dbo.refunds AS r
    INNER JOIN dbo.invoices AS i
        ON i.invoice_id = r.invoice_id
    WHERE i.status <> ''void'';
    ';

    -- 6. CANONICAL POINT-IN-TIME ML FEATURE FUNCTION (INLINE TVF)
    -- Usage aggregation uses correlated OUTER APPLY over exact [billing_period_start, billing_period_end]
    -- so mid-month and multi-month billing periods match accurately.
    -- Note: Usage metrics are account-level operational activity (not currency-specific).
    EXEC sys.sp_executesql N'
    CREATE OR ALTER FUNCTION dbo.fn_account_month_ml_features
    (
        @as_of_date DATETIME2(0)
    )
    RETURNS TABLE
    AS
    RETURN
    (
        WITH refund_aggregation AS (
            SELECT
                r.account_id,
                inv.billing_period_start AS billing_month,
                inv.currency_code,
                COUNT(
                    CASE
                        WHEN r.status = ''processed''
                         AND r.refunded_at IS NOT NULL
                         AND (@as_of_date IS NULL OR r.refunded_at <= @as_of_date)
                        THEN 1
                    END
                ) AS refund_count,
                CAST(
                    COALESCE(
                        SUM(
                            CASE
                                WHEN r.status = ''processed''
                                 AND r.refunded_at IS NOT NULL
                                 AND (@as_of_date IS NULL OR r.refunded_at <= @as_of_date)
                                THEN r.refund_amount
                                ELSE 0
                            END
                        ),
                        0
                    ) AS DECIMAL(19,4)
                ) AS total_refund_amount,
                COUNT(
                    CASE
                        WHEN r.status = ''approved''
                         AND (@as_of_date IS NULL OR r.requested_at <= @as_of_date)
                        THEN 1
                    END
                ) AS approved_refund_count,
                CAST(
                    COALESCE(
                        SUM(
                            CASE
                                WHEN r.status = ''approved''
                                 AND (@as_of_date IS NULL OR r.requested_at <= @as_of_date)
                                THEN r.refund_amount
                                ELSE 0
                            END
                        ),
                        0
                    ) AS DECIMAL(19,4)
                ) AS approved_refund_amount
            FROM dbo.refunds r
            INNER JOIN dbo.invoices inv
                ON inv.invoice_id = r.invoice_id
            WHERE inv.status <> ''void''
              AND (@as_of_date IS NULL OR inv.issued_at <= @as_of_date)
            GROUP BY
                r.account_id,
                inv.billing_period_start,
                inv.currency_code
        ),
        invoice_aggregation AS (
            SELECT
                i.account_id,
                i.billing_period_start AS billing_month,
                MIN(i.billing_period_start) AS billing_period_start,
                MAX(i.billing_period_end) AS billing_period_end,
                i.currency_code,
                COUNT(*) AS invoice_count,
                CAST(SUM(i.total_amount) AS DECIMAL(19,4)) AS gross_billed_amount,
                CAST(SUM(i.discount_amount) AS DECIMAL(19,4)) AS total_discount_amount,
                CAST(SUM(i.overage_amount) AS DECIMAL(19,4)) AS total_overage_amount,
                AVG(CAST(i.billed_api_calls AS FLOAT)) AS avg_billed_api_calls
            FROM dbo.invoices i
            WHERE i.status <> ''void''
              AND (@as_of_date IS NULL OR i.issued_at <= @as_of_date)
            GROUP BY
                i.account_id,
                i.billing_period_start,
                i.currency_code
        )
        SELECT
            ia.account_id,
            a.segment,
            ia.billing_month,
            ia.billing_period_start,
            ia.billing_period_end,
            ia.currency_code,
            ia.invoice_count,
            ia.gross_billed_amount,
            ia.total_discount_amount,
            ia.total_overage_amount,
            ia.avg_billed_api_calls,
            COALESCE(ra.refund_count, 0) AS refund_count,
            CAST(COALESCE(ra.total_refund_amount, 0) AS DECIMAL(19,4)) AS total_refund_amount,
            COALESCE(ra.approved_refund_count, 0) AS approved_refund_count,
            CAST(COALESCE(ra.approved_refund_amount, 0) AS DECIMAL(19,4)) AS approved_refund_amount,
            CAST(
                CASE
                    WHEN ia.gross_billed_amount > 0
                    THEN COALESCE(ra.total_refund_amount, 0) / ia.gross_billed_amount
                    ELSE 0
                END AS DECIMAL(19,6)
            ) AS refund_to_billing_ratio,
            COALESCE(ua.usage_days, 0) AS usage_days,
            COALESCE(ua.processed_usage_days, 0) AS processed_usage_days,
            COALESCE(ua.failed_usage_days, 0) AS failed_usage_days,
            COALESCE(ua.pending_usage_days, 0) AS pending_usage_days,
            DATEDIFF(DAY, ia.billing_period_start, ia.billing_period_end) + 1 AS expected_usage_days,
            CASE
                WHEN COALESCE(ua.processed_usage_days, 0)
                     = DATEDIFF(DAY, ia.billing_period_start, ia.billing_period_end) + 1
                THEN CAST(1 AS BIT)
                ELSE CAST(0 AS BIT)
            END AS usage_complete,
            CAST(
                CASE
                    WHEN sub_snap.included_api_calls > 0
                    THEN CAST(COALESCE(ua.total_api_calls, 0) AS DECIMAL(19,6))
                         / sub_snap.included_api_calls
                    ELSE NULL
                END AS DECIMAL(19,6)
            ) AS api_to_quota_ratio,
            CAST(
                CASE
                    WHEN sub_snap.included_seats > 0
                    THEN CAST(COALESCE(ua.peak_active_seats, 0) AS DECIMAL(19,6))
                         / sub_snap.included_seats
                    ELSE NULL
                END AS DECIMAL(19,6)
            ) AS seat_to_quota_ratio,
            @as_of_date AS as_of_date
        FROM invoice_aggregation ia
        INNER JOIN dbo.accounts a
            ON a.account_id = ia.account_id
        OUTER APPLY (
            SELECT
                COUNT(*) AS usage_days,
                SUM(CASE WHEN u.ingestion_status = ''processed'' THEN 1 ELSE 0 END) AS processed_usage_days,
                SUM(CASE WHEN u.ingestion_status = ''failed'' THEN 1 ELSE 0 END) AS failed_usage_days,
                SUM(CASE WHEN u.ingestion_status = ''pending'' THEN 1 ELSE 0 END) AS pending_usage_days,
                MAX(CASE WHEN u.ingestion_status = ''processed'' THEN u.active_seats END) AS peak_active_seats,
                SUM(CASE WHEN u.ingestion_status = ''processed'' THEN u.api_calls_count ELSE 0 END) AS total_api_calls
            FROM dbo.usage_events u
            WHERE u.account_id = ia.account_id
              AND u.event_date >= ia.billing_period_start
              AND u.event_date <= ia.billing_period_end
              AND (@as_of_date IS NULL OR u.event_date <= CAST(@as_of_date AS DATE))
              AND (@as_of_date IS NULL OR u.processed_at IS NULL OR u.processed_at <= @as_of_date)
        ) ua
        OUTER APPLY (
            SELECT TOP (1)
                s.included_seats,
                s.included_api_calls
            FROM dbo.subscriptions s
            WHERE s.account_id = ia.account_id
              AND s.currency_code = ia.currency_code
              AND s.start_date <= ia.billing_period_end
              AND (s.end_date IS NULL OR s.end_date >= ia.billing_period_start)
              AND (@as_of_date IS NULL OR s.created_at <= @as_of_date)
            ORDER BY
                s.start_date DESC,
                s.subscription_id DESC
        ) sub_snap
        LEFT JOIN refund_aggregation ra
            ON ra.account_id = ia.account_id
           AND ra.billing_month = ia.billing_month
           AND ra.currency_code = ia.currency_code
    );
    ';

    -- 7. BACKWARD-COMPATIBLE WRAPPER VIEW
    EXEC sys.sp_executesql N'
    CREATE OR ALTER VIEW dbo.vw_account_month_ml_features AS
    SELECT *
    FROM dbo.fn_account_month_ml_features(NULL);
    ';

    -- 8. LEAST-PRIVILEGE GRANTS
    IF EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'agent_readonly')
    BEGIN
        GRANT SELECT ON OBJECT::dbo.fn_account_month_ml_features TO agent_readonly;
        GRANT SELECT ON OBJECT::dbo.vw_account_month_ml_features TO agent_readonly;
        GRANT SELECT ON OBJECT::dbo.vw_refund_by_billing_period TO agent_readonly;
        GRANT SELECT ON OBJECT::dbo.subscription_status_history TO agent_readonly;
        GRANT SELECT ON OBJECT::dbo.usage_ingestion_history TO agent_readonly;
    END;

    IF NOT EXISTS (SELECT 1 FROM dbo.schema_migrations WHERE version = '1.2')
    BEGIN
        INSERT INTO dbo.schema_migrations (version, description)
        VALUES (
            '1.2',
            'Atomic point-in-time fn_account_month_ml_features(@as_of_date), multi-currency ml_anomaly_scores key, correlated usage OUTER APPLY, and history tables'
        );
    END;

    COMMIT TRANSACTION;
END TRY
BEGIN CATCH
    IF @@TRANCOUNT > 0
        ROLLBACK TRANSACTION;
    THROW;
END CATCH;
GO
