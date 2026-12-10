USE RevenueIntelligenceDB;
GO

-- 1. PERSISTED ML SCORING RESULTS
IF OBJECT_ID('dbo.ml_anomaly_scores', 'U') IS NULL
BEGIN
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
        CONSTRAINT UQ_ml_scores_account_month_model
            UNIQUE (account_id, billing_month, model_version),
        CONSTRAINT FK_ml_scores_accounts
            FOREIGN KEY (account_id) REFERENCES dbo.accounts(account_id)
    );
    CREATE INDEX IX_ml_scores_flagged
        ON dbo.ml_anomaly_scores(is_ml_anomaly, billing_month)
        INCLUDE (account_id, anomaly_score);
END;
GO

-- 2. IMMUTABLE INVESTIGATION AUDIT LOG
IF OBJECT_ID('dbo.investigation_audit_log', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.investigation_audit_log
    (
        audit_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        account_id INT NOT NULL,
        billing_month_start DATE NOT NULL,
        leak_type VARCHAR(100) NOT NULL,
        estimated_exposure DECIMAL(19,4) NOT NULL,
        currency_code CHAR(3) NOT NULL DEFAULT 'INR',
        usage_complete BIT NOT NULL DEFAULT 1,
        evidence_count INT NOT NULL DEFAULT 0,
        narrative_grounded BIT NOT NULL DEFAULT 1,
        narrative_fallback_used BIT NOT NULL DEFAULT 0,
        report_payload_json NVARCHAR(MAX) NOT NULL,
        investigated_by VARCHAR(150) NOT NULL DEFAULT 'system',
        investigated_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
        CONSTRAINT FK_inv_audit_accounts
            FOREIGN KEY (account_id) REFERENCES dbo.accounts(account_id)
    );
    CREATE INDEX IX_inv_audit_account_month
        ON dbo.investigation_audit_log(account_id, billing_month_start, investigated_at DESC);
END;
GO

-- 3. IMMUTABLE ALERT STATUS HISTORY
IF OBJECT_ID('dbo.leakage_alert_history', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.leakage_alert_history
    (
        history_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        alert_id BIGINT NOT NULL,
        account_id INT NOT NULL,
        previous_status VARCHAR(30) NULL,
        new_status VARCHAR(30) NOT NULL,
        assigned_to VARCHAR(150) NULL,
        resolution_notes VARCHAR(1000) NULL,
        changed_by VARCHAR(150) NOT NULL DEFAULT 'api_user',
        changed_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
        CONSTRAINT FK_alert_history_alert
            FOREIGN KEY (alert_id) REFERENCES dbo.leakage_alerts(alert_id)
    );
    CREATE INDEX IX_alert_history_alert_id
        ON dbo.leakage_alert_history(alert_id, changed_at DESC);
END;
GO

-- 4. LEAST-PRIVILEGE GRANTS FOR APPEND-ONLY HISTORY & ML SCORES
IF EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'agent_readonly')
BEGIN
    GRANT SELECT ON OBJECT::dbo.ml_anomaly_scores TO agent_readonly;
    GRANT SELECT, INSERT ON OBJECT::dbo.investigation_audit_log TO agent_readonly;
    GRANT SELECT ON OBJECT::dbo.leakage_alert_history TO agent_readonly;
    DENY UPDATE, DELETE ON OBJECT::dbo.investigation_audit_log TO agent_readonly;
    DENY UPDATE, DELETE ON OBJECT::dbo.leakage_alert_history TO agent_readonly;
END;
GO

IF EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'alert_writer')
BEGIN
    GRANT SELECT, INSERT, UPDATE ON OBJECT::dbo.ml_anomaly_scores TO alert_writer;
    GRANT SELECT, INSERT ON OBJECT::dbo.leakage_alert_history TO alert_writer;
    DENY UPDATE, DELETE ON OBJECT::dbo.leakage_alert_history TO alert_writer;
    DENY UPDATE, DELETE ON OBJECT::dbo.investigation_audit_log TO alert_writer;
END;
GO

-- 5. FIXED ACCOUNT/SUBSCRIPTION FEATURE ATTRIBUTION 
CREATE OR ALTER VIEW dbo.vw_account_month_ml_features AS
WITH refund_agg AS (
    SELECT
        r.account_id,
        inv.billing_period_start AS billing_month,
        COUNT(*) AS refund_count,
        COALESCE(SUM(r.refund_amount), 0) AS total_refund_amount
    FROM dbo.refunds r
    JOIN dbo.invoices inv
        ON r.invoice_id = inv.invoice_id
    WHERE r.status IN ('approved', 'processed')
      AND inv.status NOT IN ('void')
    GROUP BY r.account_id, inv.billing_period_start
),
inv_agg AS (
    SELECT
        i.account_id,
        i.billing_period_start AS billing_month,
        COUNT(*) AS invoice_count,
        SUM(i.total_amount) AS gross_billed_amount,
        SUM(i.discount_amount) AS total_discount_amount,
        SUM(i.overage_amount) AS total_overage_amount,
        AVG(CAST(i.billed_api_calls AS FLOAT)) AS avg_billed_api_calls,
        MAX(i.currency_code) AS currency_code
    FROM dbo.invoices i
    WHERE i.status NOT IN ('void')
    GROUP BY i.account_id, i.billing_period_start
),
usage_agg AS (
    SELECT
        u.account_id,
        DATEFROMPARTS(YEAR(u.event_date), MONTH(u.event_date), 1) AS billing_month,
        MAX(u.active_seats) AS peak_active_seats,
        SUM(u.api_calls_count) AS total_api_calls,
        SUM(CASE WHEN u.ingestion_status <> 'processed' THEN 1 ELSE 0 END) AS failed_days,
        COUNT(*) AS usage_days
    FROM dbo.usage_events u
    GROUP BY u.account_id, DATEFROMPARTS(YEAR(u.event_date), MONTH(u.event_date), 1)
)
SELECT
    ia.account_id,
    a.segment,
    ia.currency_code,
    ia.billing_month,
    ia.invoice_count,
    CAST(ia.gross_billed_amount AS FLOAT) AS gross_billed_amount,
    CAST(ia.total_discount_amount AS FLOAT) AS total_discount_amount,
    CAST(ia.total_overage_amount AS FLOAT) AS total_overage_amount,
    CAST(COALESCE(ra.refund_count, 0) AS FLOAT) AS refund_count,
    CAST(COALESCE(ra.total_refund_amount, 0) AS FLOAT) AS total_refund_amount,
    CAST(
        CASE WHEN ia.gross_billed_amount > 0
             THEN COALESCE(ra.total_refund_amount, 0) / ia.gross_billed_amount
             ELSE 0 END AS FLOAT
    ) AS refund_to_billing_ratio,
    CAST(
        CASE WHEN sub_snap.included_api_calls > 0
             THEN CAST(COALESCE(ua.total_api_calls, 0) AS FLOAT) / sub_snap.included_api_calls
             ELSE 0 END AS FLOAT
    ) AS api_to_quota_ratio,
    CAST(
        CASE WHEN sub_snap.included_seats > 0
             THEN CAST(COALESCE(ua.peak_active_seats, 0) AS FLOAT) / sub_snap.included_seats
             ELSE 0 END AS FLOAT
    ) AS seat_to_quota_ratio,
    CAST(
        CASE WHEN COALESCE(ua.failed_days, 0) = 0
                  AND COALESCE(ua.usage_days, 0) >= DAY(EOMONTH(ia.billing_month))
             THEN 1 ELSE 0 END AS BIT
    ) AS usage_complete
FROM inv_agg ia
JOIN dbo.accounts a ON a.account_id = ia.account_id
OUTER APPLY (
    SELECT TOP (1)
        s.included_seats,
        s.included_api_calls
    FROM dbo.subscriptions s
    WHERE s.account_id = ia.account_id
      AND s.start_date <= EOMONTH(ia.billing_month)
      AND (s.end_date IS NULL OR s.end_date >= ia.billing_month)
    ORDER BY
        CASE WHEN s.status = 'active' THEN 0 ELSE 1 END ASC,
        s.start_date DESC,
        s.subscription_id DESC
) sub_snap
LEFT JOIN refund_agg ra
    ON ra.account_id = ia.account_id
   AND ra.billing_month = ia.billing_month
LEFT JOIN usage_agg ua
    ON ua.account_id = ia.account_id
   AND ua.billing_month = ia.billing_month;
GO