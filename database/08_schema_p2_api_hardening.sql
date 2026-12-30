USE RevenueIntelligenceDB;
GO

SET NOCOUNT ON;
SET XACT_ABORT ON;

BEGIN TRY
    BEGIN TRANSACTION;

    IF OBJECT_ID('dbo.api_idempotency_records', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.api_idempotency_records
        (
            idempotency_id BIGINT IDENTITY(1,1) PRIMARY KEY,
            org_id INT NOT NULL,
            user_id INT NOT NULL,
            operation_key VARCHAR(120) NOT NULL,
            idempotency_key_hash CHAR(64) NOT NULL,
            request_fingerprint CHAR(64) NOT NULL,
            status VARCHAR(30) NOT NULL,
            response_status INT NULL,
            response_body NVARCHAR(MAX) NULL,
            created_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
            updated_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
            expires_at DATETIME2(0) NOT NULL,
            CONSTRAINT UQ_api_idem_scope UNIQUE (org_id, user_id, operation_key, idempotency_key_hash),
            CONSTRAINT FK_api_idem_org FOREIGN KEY (org_id) REFERENCES dbo.organizations(org_id),
            CONSTRAINT FK_api_idem_user FOREIGN KEY (user_id) REFERENCES dbo.users(user_id),
            CONSTRAINT CK_api_idem_status CHECK (status IN ('processing', 'completed', 'failed_retryable', 'failed_permanent'))
        );
        CREATE INDEX IX_api_idem_expires ON dbo.api_idempotency_records(expires_at);
    END;

    IF OBJECT_ID('dbo.investigation_jobs', 'U') IS NOT NULL
    BEGIN
        IF COL_LENGTH('dbo.investigation_jobs', 'attempt_count') IS NULL
            ALTER TABLE dbo.investigation_jobs ADD attempt_count INT NOT NULL CONSTRAINT DF_inv_jobs_attempts DEFAULT 0;
        IF COL_LENGTH('dbo.investigation_jobs', 'max_attempts') IS NULL
            ALTER TABLE dbo.investigation_jobs ADD max_attempts INT NOT NULL CONSTRAINT DF_inv_jobs_max_attempts DEFAULT 3;
        IF COL_LENGTH('dbo.investigation_jobs', 'last_error_code') IS NULL
            ALTER TABLE dbo.investigation_jobs ADD last_error_code VARCHAR(100) NULL;
    END;

    IF EXISTS (SELECT 1 FROM sys.security_policies WHERE name = 'TenantIsolationPolicy' AND schema_id = SCHEMA_ID('security'))
    BEGIN
        IF NOT EXISTS (
            SELECT 1 FROM sys.security_predicates
            WHERE object_id = OBJECT_ID('security.TenantIsolationPolicy')
              AND target_object_id = OBJECT_ID('dbo.api_idempotency_records')
        )
        BEGIN
            EXEC sys.sp_executesql N'
            ALTER SECURITY POLICY security.TenantIsolationPolicy
                ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.api_idempotency_records,
                ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.api_idempotency_records;
            ';
        END;
    END;

    IF EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'agent_readonly')
        GRANT SELECT ON OBJECT::dbo.api_idempotency_records TO agent_readonly;

    IF EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'alert_writer')
        GRANT SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.api_idempotency_records TO alert_writer;

    IF OBJECT_ID('dbo.schema_migrations', 'U') IS NOT NULL
       AND NOT EXISTS (SELECT 1 FROM dbo.schema_migrations WHERE version = '1.5')
    BEGIN
        INSERT INTO dbo.schema_migrations (version, description)
        VALUES (
            '1.5',
            'P2 API hardening: dbo.api_idempotency_records with RLS and async job retry metadata'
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
