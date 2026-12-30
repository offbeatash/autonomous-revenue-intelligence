USE RevenueIntelligenceDB;
GO

SET NOCOUNT ON;
SET XACT_ABORT ON;

BEGIN TRY
    BEGIN TRANSACTION;

    IF OBJECT_ID('dbo.application_events', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.application_events
        (
            event_id BIGINT IDENTITY(1,1) PRIMARY KEY,
            occurred_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
            org_id INT NULL,
            user_id INT NULL,
            request_id VARCHAR(64) NULL,
            correlation_id VARCHAR(64) NOT NULL,
            event_type VARCHAR(100) NOT NULL,
            component VARCHAR(80) NOT NULL,
            severity VARCHAR(20) NOT NULL DEFAULT 'info',
            duration_ms DECIMAL(12,2) NULL,
            status VARCHAR(30) NOT NULL DEFAULT 'ok',
            model_version VARCHAR(50) NULL,
            error_code VARCHAR(100) NULL,
            metadata_json NVARCHAR(MAX) NULL,
            CONSTRAINT CK_app_events_severity CHECK (severity IN ('debug', 'info', 'warning', 'error', 'critical'))
        );
        CREATE INDEX IX_app_events_org_time ON dbo.application_events(org_id, occurred_at DESC);
        CREATE INDEX IX_app_events_corr ON dbo.application_events(correlation_id);
    END;

    IF OBJECT_ID('dbo.investigation_jobs', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.investigation_jobs
        (
            job_id VARCHAR(64) PRIMARY KEY,
            org_id INT NOT NULL,
            account_id INT NOT NULL,
            billing_month_start DATE NOT NULL,
            leak_type VARCHAR(100) NOT NULL,
            status VARCHAR(20) NOT NULL DEFAULT 'queued',
            idempotency_key VARCHAR(150) NOT NULL,
            correlation_id VARCHAR(64) NULL,
            created_by VARCHAR(150) NOT NULL,
            result_json NVARCHAR(MAX) NULL,
            error_message VARCHAR(1000) NULL,
            created_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
            started_at DATETIME2(0) NULL,
            completed_at DATETIME2(0) NULL,
            CONSTRAINT FK_inv_jobs_org FOREIGN KEY (org_id) REFERENCES dbo.organizations(org_id),
            CONSTRAINT FK_inv_jobs_account FOREIGN KEY (account_id) REFERENCES dbo.accounts(account_id),
            CONSTRAINT UQ_inv_jobs_org_idem UNIQUE (org_id, idempotency_key),
            CONSTRAINT CK_inv_jobs_status CHECK (status IN ('queued', 'running', 'completed', 'failed'))
        );
        CREATE INDEX IX_inv_jobs_org_created ON dbo.investigation_jobs(org_id, created_at DESC);
    END;

    IF OBJECT_ID('dbo.ml_drift_reports', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.ml_drift_reports
        (
            drift_id BIGINT IDENTITY(1,1) PRIMARY KEY,
            monitored_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
            model_version VARCHAR(50) NOT NULL,
            feature_schema_version VARCHAR(50) NOT NULL,
            currency_code CHAR(3) NOT NULL DEFAULT 'INR',
            feature_name VARCHAR(100) NOT NULL,
            psi_score FLOAT NULL,
            ks_statistic FLOAT NULL,
            ks_pvalue FLOAT NULL,
            warning_threshold FLOAT NOT NULL,
            critical_threshold FLOAT NOT NULL,
            severity VARCHAR(20) NOT NULL,
            sample_size INT NOT NULL,
            reference_summary_json NVARCHAR(MAX) NULL,
            current_summary_json NVARCHAR(MAX) NULL,
            CONSTRAINT CK_drift_severity CHECK (severity IN ('ok', 'info', 'warning', 'critical'))
        );
        CREATE INDEX IX_drift_model_time ON dbo.ml_drift_reports(model_version, monitored_at DESC);
    END;

    IF EXISTS (SELECT 1 FROM sys.security_policies WHERE name = 'TenantIsolationPolicy' AND schema_id = SCHEMA_ID('security'))
    BEGIN
        IF NOT EXISTS (
            SELECT 1 FROM sys.security_predicates
            WHERE object_id = OBJECT_ID('security.TenantIsolationPolicy')
              AND target_object_id = OBJECT_ID('dbo.investigation_jobs')
        )
        BEGIN
            EXEC sys.sp_executesql N'
            ALTER SECURITY POLICY security.TenantIsolationPolicy
                ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.investigation_jobs,
                ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.investigation_jobs;
            ';
        END;

        IF NOT EXISTS (
            SELECT 1 FROM sys.security_predicates
            WHERE object_id = OBJECT_ID('security.TenantIsolationPolicy')
              AND target_object_id = OBJECT_ID('dbo.application_events')
        )
        BEGIN
            EXEC sys.sp_executesql N'
            ALTER SECURITY POLICY security.TenantIsolationPolicy
                ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.application_events,
                ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.application_events;
            ';
        END;
    END;

    EXEC sys.sp_executesql N'
    CREATE OR ALTER VIEW dbo.vw_pbi_leakage_overview AS
    SELECT
        la.alert_id,
        la.org_id,
        la.account_id,
        a.company_name,
        a.segment,
        la.billing_month_start,
        la.leak_type,
        la.detection_source,
        la.model_version,
        la.anomaly_score,
        la.estimated_exposure,
        la.currency_code,
        la.status,
        la.detected_at,
        la.updated_at,
        DATEDIFF(DAY, la.detected_at, SYSUTCDATETIME()) AS age_days
    FROM dbo.leakage_alerts la
    INNER JOIN dbo.accounts a ON a.account_id = la.account_id;
    ';

    EXEC sys.sp_executesql N'
    CREATE OR ALTER VIEW dbo.vw_pbi_reconciliation_status AS
    SELECT
        a.org_id,
        r.invoice_id,
        r.invoice_number,
        r.account_id,
        r.company_name,
        r.currency_code,
        r.billing_period_start,
        r.invoice_status,
        r.invoiced_total,
        r.total_paid,
        r.total_refunded,
        r.net_collected,
        r.uncollected_balance,
        r.reconciliation_status
    FROM dbo.vw_payment_reconciliation r
    INNER JOIN dbo.accounts a ON a.account_id = r.account_id;
    ';

    EXEC sys.sp_executesql N'
    CREATE OR ALTER VIEW dbo.vw_pbi_model_monitoring AS
    SELECT
        m.score_id,
        m.org_id,
        m.account_id,
        m.billing_month,
        m.currency_code,
        m.model_version,
        m.feature_schema_version,
        m.anomaly_score,
        m.score_threshold,
        m.is_ml_anomaly,
        m.refund_to_billing_ratio,
        m.scored_at
    FROM dbo.ml_anomaly_scores m;
    ';

    IF EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'agent_readonly')
    BEGIN
        GRANT SELECT ON OBJECT::dbo.application_events TO agent_readonly;
        GRANT SELECT ON OBJECT::dbo.investigation_jobs TO agent_readonly;
        GRANT SELECT ON OBJECT::dbo.ml_drift_reports TO agent_readonly;
        GRANT SELECT ON OBJECT::dbo.vw_pbi_leakage_overview TO agent_readonly;
        GRANT SELECT ON OBJECT::dbo.vw_pbi_reconciliation_status TO agent_readonly;
        GRANT SELECT ON OBJECT::dbo.vw_pbi_model_monitoring TO agent_readonly;
    END;

    IF EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'alert_writer')
    BEGIN
        GRANT SELECT, INSERT ON OBJECT::dbo.application_events TO alert_writer;
        GRANT SELECT, INSERT, UPDATE ON OBJECT::dbo.investigation_jobs TO alert_writer;
        GRANT SELECT, INSERT ON OBJECT::dbo.ml_drift_reports TO alert_writer;
    END;

    IF OBJECT_ID('dbo.schema_migrations', 'U') IS NOT NULL
       AND NOT EXISTS (SELECT 1 FROM dbo.schema_migrations WHERE version = '1.4')
    BEGIN
        INSERT INTO dbo.schema_migrations (version, description)
        VALUES (
            '1.4',
            'P1 observability (application_events), async investigation_jobs, ml_drift_reports, RLS extensions, and Power BI reporting views'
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
