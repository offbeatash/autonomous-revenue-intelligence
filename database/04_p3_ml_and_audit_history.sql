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
        currency_code CHAR(3) NOT NULL DEFAULT 'INR',
        model_version VARCHAR(50) NOT NULL,
        anomaly_score FLOAT NOT NULL,
        score_threshold FLOAT NOT NULL,
        is_ml_anomaly BIT NOT NULL,
        refund_to_billing_ratio FLOAT NOT NULL DEFAULT 0,
        scored_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
        CONSTRAINT UQ_ml_scores_account_month_model
            UNIQUE (account_id, billing_month, currency_code, model_version),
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

-- 5. CANONICAL ML FEATURE DEFINITION MOVED
-- Note: dbo.vw_account_month_ml_features is now canonically defined as a
-- wrapper over dbo.fn_account_month_ml_features(@as_of_date) in:
--   database/05_schema_v1_2_point_in_time_and_history.sql
-- Duplicate view definitions were removed to prevent business-logic drift.