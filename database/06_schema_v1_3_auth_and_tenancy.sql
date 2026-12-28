USE RevenueIntelligenceDB;
GO

SET NOCOUNT ON;
SET XACT_ABORT ON;

BEGIN TRY
    BEGIN TRANSACTION;

    -- 1. ORGANIZATIONS & AUTH TABLES
    IF OBJECT_ID('dbo.organizations', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.organizations
        (
            org_id INT IDENTITY(1,1) PRIMARY KEY,
            name VARCHAR(200) NOT NULL,
            slug VARCHAR(120) NOT NULL UNIQUE,
            status VARCHAR(20) NOT NULL DEFAULT 'active',
            created_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
            CONSTRAINT CK_organizations_status CHECK (status IN ('active', 'suspended'))
        );
    END;

    IF OBJECT_ID('dbo.users', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.users
        (
            user_id INT IDENTITY(1,1) PRIMARY KEY,
            email VARCHAR(255) NOT NULL UNIQUE,
            password_hash VARCHAR(255) NOT NULL,
            full_name VARCHAR(200) NULL,
            is_active BIT NOT NULL DEFAULT 1,
            created_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME()
        );
    END;

    IF OBJECT_ID('dbo.organization_memberships', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.organization_memberships
        (
            membership_id INT IDENTITY(1,1) PRIMARY KEY,
            org_id INT NOT NULL,
            user_id INT NOT NULL,
            role VARCHAR(20) NOT NULL,
            created_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
            CONSTRAINT FK_org_members_org FOREIGN KEY (org_id) REFERENCES dbo.organizations(org_id),
            CONSTRAINT FK_org_members_user FOREIGN KEY (user_id) REFERENCES dbo.users(user_id),
            CONSTRAINT UQ_org_members_org_user UNIQUE (org_id, user_id),
            CONSTRAINT CK_org_members_role CHECK (role IN ('admin', 'analyst', 'viewer'))
        );
        CREATE INDEX IX_org_members_user ON dbo.organization_memberships(user_id, org_id);
    END;

    IF OBJECT_ID('dbo.refresh_tokens', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.refresh_tokens
        (
            token_id BIGINT IDENTITY(1,1) PRIMARY KEY,
            user_id INT NOT NULL,
            org_id INT NOT NULL,
            token_hash CHAR(64) NOT NULL UNIQUE,
            expires_at DATETIME2(0) NOT NULL,
            revoked_at DATETIME2(0) NULL,
            replaced_by_hash CHAR(64) NULL,
            created_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
            CONSTRAINT FK_refresh_tokens_user FOREIGN KEY (user_id) REFERENCES dbo.users(user_id),
            CONSTRAINT FK_refresh_tokens_org FOREIGN KEY (org_id) REFERENCES dbo.organizations(org_id)
        );
        CREATE INDEX IX_refresh_tokens_user_org ON dbo.refresh_tokens(user_id, org_id, revoked_at);
    END;

    -- 2. DEFAULT DEVELOPMENT ORGANIZATION (NO EMBEDDED USER CREDENTIALS)
    IF NOT EXISTS (SELECT 1 FROM dbo.organizations WHERE slug = 'default-dev-org')
    BEGIN
        INSERT INTO dbo.organizations (name, slug, status)
        VALUES ('Default Development Organization', 'default-dev-org', 'active');
    END;

    DECLARE @default_org_id INT = (
        SELECT TOP (1) org_id FROM dbo.organizations WHERE slug = 'default-dev-org'
    );
    IF @default_org_id IS NULL
    BEGIN
        THROW 50002, 'Failed to resolve default-dev-org org_id.', 1;
    END;

    -- 3. DROP EXISTING RLS POLICY BEFORE ALTERING TENANT TABLES (IDEMPOTENT)
    IF EXISTS (SELECT 1 FROM sys.security_policies WHERE name = 'TenantIsolationPolicy' AND schema_id = SCHEMA_ID('security'))
    BEGIN
        EXEC sys.sp_executesql N'DROP SECURITY POLICY security.TenantIsolationPolicy;';
    END;

    -- 4. ADD/VALIDATE org_id, FK, AND INDEX ON ALL TENANT-OWNED BUSINESS TABLES
    -- 4a. dbo.accounts
    IF OBJECT_ID('dbo.accounts', 'U') IS NOT NULL
    BEGIN
        IF COL_LENGTH('dbo.accounts', 'org_id') IS NULL
            ALTER TABLE dbo.accounts ADD org_id INT NULL;

        EXEC sys.sp_executesql N'
            UPDATE dbo.accounts SET org_id = @oid WHERE org_id IS NULL;
            IF COLUMNPROPERTY(OBJECT_ID(''dbo.accounts''), ''org_id'', ''AllowsNull'') = 1
                ALTER TABLE dbo.accounts ALTER COLUMN org_id INT NOT NULL;
        ', N'@oid INT', @oid = @default_org_id;

        IF NOT EXISTS (SELECT 1 FROM sys.foreign_keys WHERE name = 'FK_accounts_org' AND parent_object_id = OBJECT_ID('dbo.accounts'))
            ALTER TABLE dbo.accounts ADD CONSTRAINT FK_accounts_org FOREIGN KEY (org_id) REFERENCES dbo.organizations(org_id);
        ELSE IF NOT EXISTS (
            SELECT 1
            FROM sys.foreign_keys fk
            JOIN sys.foreign_key_columns fkc ON fk.object_id = fkc.constraint_object_id
            WHERE fk.name = 'FK_accounts_org'
              AND fk.parent_object_id = OBJECT_ID('dbo.accounts')
              AND fk.referenced_object_id = OBJECT_ID('dbo.organizations')
              AND COL_NAME(fkc.parent_object_id, fkc.parent_column_id) = 'org_id'
        )
            THROW 50006, 'Incompatible FK_accounts_org definition on dbo.accounts.', 1;

        IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_accounts_org_id' AND object_id = OBJECT_ID('dbo.accounts'))
            CREATE INDEX IX_accounts_org_id ON dbo.accounts(org_id, account_id);
        ELSE IF NOT EXISTS (
            SELECT 1
            FROM sys.indexes ix
            JOIN sys.index_columns ic1 ON ix.object_id = ic1.object_id AND ix.index_id = ic1.index_id AND ic1.key_ordinal = 1
            JOIN sys.index_columns ic2 ON ix.object_id = ic2.object_id AND ix.index_id = ic2.index_id AND ic2.key_ordinal = 2
            WHERE ix.name = 'IX_accounts_org_id'
              AND ix.object_id = OBJECT_ID('dbo.accounts')
              AND COL_NAME(ic1.object_id, ic1.column_id) = 'org_id'
              AND COL_NAME(ic2.object_id, ic2.column_id) = 'account_id'
        )
            THROW 50007, 'Incompatible IX_accounts_org_id definition on dbo.accounts.', 1;
    END;

    -- 4b. Parent-chain backfill for all account/invoice/payment/alert-owned child tables
    --     (no silent fallback to @default_org_id; orphaned rows fail with THROW 50003)
    DECLARE @child_tables TABLE (
        seq INT IDENTITY(1,1),
        tbl SYSNAME,
        fk_name SYSNAME,
        ix_name SYSNAME,
        key_col SYSNAME,
        parent_tbl SYSNAME,
        join_col SYSNAME
    );
    INSERT INTO @child_tables (tbl, fk_name, ix_name, key_col, parent_tbl, join_col) VALUES
        ('subscriptions', 'FK_subscriptions_org', 'IX_subscriptions_org_id', 'account_id', 'accounts', 'account_id'),
        ('usage_events', 'FK_usage_events_org', 'IX_usage_events_org_id', 'account_id', 'accounts', 'account_id'),
        ('invoices', 'FK_invoices_org', 'IX_invoices_org_id', 'account_id', 'subscriptions', 'subscription_id'),
        ('invoice_lines', 'FK_invoice_lines_org', 'IX_invoice_lines_org_id', 'account_id', 'invoices', 'invoice_id'),
        ('payments', 'FK_payments_org', 'IX_payments_org_id', 'account_id', 'invoices', 'invoice_id'),
        ('refunds', 'FK_refunds_org', 'IX_refunds_org_id', 'account_id', 'payments', 'payment_id'),
        ('ml_anomaly_scores', 'FK_ml_scores_org', 'IX_ml_scores_org_id', 'account_id', 'accounts', 'account_id'),
        ('leakage_alerts', 'FK_leakage_alerts_org', 'IX_leakage_alerts_org_id', 'account_id', 'accounts', 'account_id'),
        ('investigation_audit_log', 'FK_inv_audit_org', 'IX_inv_audit_org_id', 'account_id', 'accounts', 'account_id'),
        ('leakage_alert_history', 'FK_alert_hist_org', 'IX_alert_hist_org_id', 'alert_id', 'leakage_alerts', 'alert_id');

    DECLARE @t SYSNAME, @fk SYSNAME, @ix SYSNAME, @kc SYSNAME, @pt SYSNAME, @jc SYSNAME, @sql NVARCHAR(MAX);
    DECLARE cur CURSOR LOCAL FAST_FORWARD FOR
        SELECT tbl, fk_name, ix_name, key_col, parent_tbl, join_col FROM @child_tables ORDER BY seq;
    OPEN cur;
    FETCH NEXT FROM cur INTO @t, @fk, @ix, @kc, @pt, @jc;
    WHILE @@FETCH_STATUS = 0
    BEGIN
        IF OBJECT_ID('dbo.' + @t, 'U') IS NOT NULL
        BEGIN
            IF COL_LENGTH('dbo.' + @t, 'org_id') IS NULL
            BEGIN
                SET @sql = N'ALTER TABLE dbo.' + QUOTENAME(@t) + N' ADD org_id INT NULL;';
                EXEC sys.sp_executesql @sql;
            END;

            IF COL_LENGTH('dbo.' + @t, @kc) IS NULL
                THROW 50008, 'Expected index key column missing on child table.', 1;

            SET @sql = N'
                IF EXISTS (
                    SELECT 1
                    FROM dbo.' + QUOTENAME(@t) + N' c
                    LEFT JOIN dbo.' + QUOTENAME(@pt) + N' p ON p.' + QUOTENAME(@jc) + N' = c.' + QUOTENAME(@jc) + N'
                    WHERE p.' + QUOTENAME(@jc) + N' IS NULL
                )
                    THROW 50004, ''Orphaned child record without valid parent in ' + @t + N'.'', 1;

                IF EXISTS (
                    SELECT 1
                    FROM dbo.' + QUOTENAME(@t) + N' c
                    INNER JOIN dbo.' + QUOTENAME(@pt) + N' p ON p.' + QUOTENAME(@jc) + N' = c.' + QUOTENAME(@jc) + N'
                    WHERE c.org_id IS NOT NULL AND c.org_id <> p.org_id
                )
                    THROW 50005, ''Mismatched non-NULL org_id between child ' + @t + N' and parent ' + @pt + N'.'', 1;

                UPDATE c
                SET c.org_id = p.org_id
                FROM dbo.' + QUOTENAME(@t) + N' c
                INNER JOIN dbo.' + QUOTENAME(@pt) + N' p ON p.' + QUOTENAME(@jc) + N' = c.' + QUOTENAME(@jc) + N'
                WHERE c.org_id IS NULL;

                IF EXISTS (SELECT 1 FROM dbo.' + QUOTENAME(@t) + N' WHERE org_id IS NULL)
                    THROW 50003, ''Orphaned row or null org_id remains after parent-chain backfill in ' + @t + N'.'', 1;

                IF COLUMNPROPERTY(OBJECT_ID(''dbo.' + @t + N'''), ''org_id'', ''AllowsNull'') = 1
                    ALTER TABLE dbo.' + QUOTENAME(@t) + N' ALTER COLUMN org_id INT NOT NULL;
            ';
            EXEC sys.sp_executesql @sql;

            IF NOT EXISTS (SELECT 1 FROM sys.foreign_keys WHERE name = @fk AND parent_object_id = OBJECT_ID('dbo.' + @t))
            BEGIN
                SET @sql = N'ALTER TABLE dbo.' + QUOTENAME(@t) + N' ADD CONSTRAINT ' + QUOTENAME(@fk) + N' FOREIGN KEY (org_id) REFERENCES dbo.organizations(org_id);';
                EXEC sys.sp_executesql @sql;
            END
            ELSE IF NOT EXISTS (
                SELECT 1
                FROM sys.foreign_keys fk
                JOIN sys.foreign_key_columns fkc ON fk.object_id = fkc.constraint_object_id
                WHERE fk.name = @fk
                  AND fk.parent_object_id = OBJECT_ID('dbo.' + @t)
                  AND fk.referenced_object_id = OBJECT_ID('dbo.organizations')
                  AND COL_NAME(fkc.parent_object_id, fkc.parent_column_id) = 'org_id'
            )
            BEGIN
                THROW 50006, 'Incompatible existing org_id foreign key definition.', 1;
            END;

            IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = @ix AND object_id = OBJECT_ID('dbo.' + @t))
            BEGIN
                SET @sql = N'CREATE INDEX ' + QUOTENAME(@ix) + N' ON dbo.' + QUOTENAME(@t) + N'(org_id, ' + QUOTENAME(@kc) + N');';
                EXEC sys.sp_executesql @sql;
            END
            ELSE IF NOT EXISTS (
                SELECT 1
                FROM sys.indexes ix
                JOIN sys.index_columns ic1 ON ix.object_id = ic1.object_id AND ix.index_id = ic1.index_id AND ic1.key_ordinal = 1
                JOIN sys.index_columns ic2 ON ix.object_id = ic2.object_id AND ix.index_id = ic2.index_id AND ic2.key_ordinal = 2
                WHERE ix.name = @ix
                  AND ix.object_id = OBJECT_ID('dbo.' + @t)
                  AND COL_NAME(ic1.object_id, ic1.column_id) = 'org_id'
                  AND COL_NAME(ic2.object_id, ic2.column_id) = @kc
            )
            BEGIN
                THROW 50007, 'Incompatible existing org_id index definition.', 1;
            END;
        END;
        FETCH NEXT FROM cur INTO @t, @fk, @ix, @kc, @pt, @jc;
    END;
    CLOSE cur;
    DEALLOCATE cur;

    -- 5. ROW-LEVEL SECURITY (RLS) WITHOUT SESSION_CONTEXT ADMIN BYPASS
    IF SCHEMA_ID('security') IS NULL
    BEGIN
        EXEC sys.sp_executesql N'CREATE SCHEMA security;';
    END;

    -- Only db_owner / sysadmin bypass RLS; ordinary principals cannot bypass via sp_set_session_context
    EXEC sys.sp_executesql N'
    CREATE OR ALTER FUNCTION security.fn_tenant_access_predicate(@org_id INT)
    RETURNS TABLE
    WITH SCHEMABINDING
    AS
    RETURN SELECT 1 AS fn_access_result
    WHERE IS_ROLEMEMBER(''db_owner'') = 1
       OR IS_SRVROLEMEMBER(''sysadmin'') = 1
       OR @org_id = TRY_CAST(SESSION_CONTEXT(N''org_id'') AS INT);
    ';

    EXEC sys.sp_executesql N'
    CREATE SECURITY POLICY security.TenantIsolationPolicy
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.accounts,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.accounts,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.subscriptions,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.subscriptions,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.usage_events,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.usage_events,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.invoices,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.invoices,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.invoice_lines,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.invoice_lines,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.payments,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.payments,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.refunds,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.refunds,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.ml_anomaly_scores,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.ml_anomaly_scores,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.leakage_alerts,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.leakage_alerts,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.investigation_audit_log,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.investigation_audit_log,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.leakage_alert_history,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.leakage_alert_history,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.organization_memberships,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.organization_memberships,
        ADD FILTER PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.refresh_tokens,
        ADD BLOCK PREDICATE security.fn_tenant_access_predicate(org_id) ON dbo.refresh_tokens
    WITH (STATE = ON);
    ';

    -- 6. DEDICATED AUTH STORED PROCEDURES (EXECUTE AS OWNER) FOR PRE-ORG AUTH LOOKUPS
    EXEC sys.sp_executesql N'
    CREATE OR ALTER PROCEDURE dbo.usp_auth_login_lookup
        @email VARCHAR(255),
        @org_id INT = NULL
    WITH EXECUTE AS OWNER
    AS
    BEGIN
        SET NOCOUNT ON;
        SELECT TOP (1)
            u.user_id,
            u.email,
            u.password_hash,
            u.is_active,
            m.org_id,
            m.role
        FROM dbo.users u
        LEFT JOIN dbo.organization_memberships m
            ON m.user_id = u.user_id
           AND (@org_id IS NULL OR m.org_id = @org_id)
        WHERE u.email = @email
        ORDER BY m.membership_id ASC;
    END;
    ';

    EXEC sys.sp_executesql N'
    CREATE OR ALTER PROCEDURE dbo.usp_auth_rotate_refresh_token
        @token_hash CHAR(64),
        @new_hash CHAR(64),
        @new_expires_at DATETIME2(0)
    WITH EXECUTE AS OWNER
    AS
    BEGIN
        SET NOCOUNT ON;
        SET XACT_ABORT ON;

        IF @token_hash IS NULL OR LEN(@token_hash) <> 64 OR @new_hash IS NULL OR LEN(@new_hash) <> 64
        BEGIN
            SELECT ''not_found'' AS outcome;
            RETURN;
        END;

        BEGIN TRANSACTION;

        DECLARE @token_id BIGINT, @user_id INT, @org_id INT, @expires_at DATETIME2(0),
                @revoked_at DATETIME2(0), @email VARCHAR(255), @is_active BIT, @role VARCHAR(20);

        SELECT
            @token_id = rt.token_id,
            @user_id = rt.user_id,
            @org_id = rt.org_id,
            @expires_at = rt.expires_at,
            @revoked_at = rt.revoked_at,
            @email = u.email,
            @is_active = u.is_active,
            @role = m.role
        FROM dbo.refresh_tokens rt WITH (UPDLOCK, HOLDLOCK)
        JOIN dbo.users u ON u.user_id = rt.user_id
        JOIN dbo.organization_memberships m ON m.user_id = rt.user_id AND m.org_id = rt.org_id
        WHERE rt.token_hash = @token_hash;

        IF @token_id IS NULL
        BEGIN
            COMMIT TRANSACTION;
            SELECT ''not_found'' AS outcome;
            RETURN;
        END;

        IF @revoked_at IS NOT NULL
        BEGIN
            UPDATE dbo.refresh_tokens
            SET revoked_at = SYSUTCDATETIME()
            WHERE user_id = @user_id AND org_id = @org_id AND revoked_at IS NULL;
            COMMIT TRANSACTION;
            SELECT ''replay_detected'' AS outcome;
            RETURN;
        END;

        IF @is_active = 0 OR @expires_at <= SYSUTCDATETIME()
        BEGIN
            COMMIT TRANSACTION;
            SELECT ''expired_or_inactive'' AS outcome;
            RETURN;
        END;

        UPDATE dbo.refresh_tokens
        SET revoked_at = SYSUTCDATETIME(),
            replaced_by_hash = @new_hash
        WHERE token_id = @token_id;

        INSERT INTO dbo.refresh_tokens (user_id, org_id, token_hash, expires_at)
        VALUES (@user_id, @org_id, @new_hash, @new_expires_at);

        COMMIT TRANSACTION;
        SELECT ''ok'' AS outcome, @user_id AS user_id, @org_id AS org_id, @email AS email, @role AS role;
    END;
    ';

    EXEC sys.sp_executesql N'
    CREATE OR ALTER PROCEDURE dbo.usp_auth_revoke_refresh_token
        @token_hash CHAR(64)
    WITH EXECUTE AS OWNER
    AS
    BEGIN
        SET NOCOUNT ON;
        IF @token_hash IS NULL OR LEN(@token_hash) <> 64
            RETURN;
        UPDATE dbo.refresh_tokens
        SET revoked_at = SYSUTCDATETIME()
        WHERE token_hash = @token_hash AND revoked_at IS NULL;
    END;
    ';

    -- 7. LEAST-PRIVILEGE GRANTS & EXPLICIT DENIES
    IF DATABASE_PRINCIPAL_ID('db_auth_service') IS NULL
        CREATE ROLE db_auth_service;

    GRANT SELECT, INSERT, UPDATE ON OBJECT::dbo.organizations TO db_auth_service;
    GRANT SELECT, INSERT, UPDATE ON OBJECT::dbo.users TO db_auth_service;
    GRANT SELECT, INSERT, UPDATE ON OBJECT::dbo.organization_memberships TO db_auth_service;
    GRANT SELECT, INSERT, UPDATE ON OBJECT::dbo.refresh_tokens TO db_auth_service;
    GRANT EXECUTE ON OBJECT::dbo.usp_auth_login_lookup TO db_auth_service;
    GRANT EXECUTE ON OBJECT::dbo.usp_auth_rotate_refresh_token TO db_auth_service;
    GRANT EXECUTE ON OBJECT::dbo.usp_auth_revoke_refresh_token TO db_auth_service;

    IF EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'agent_readonly')
    BEGIN
        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.users TO agent_readonly;
        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.refresh_tokens TO agent_readonly;
        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organization_memberships TO agent_readonly;
        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organizations TO agent_readonly;
        DENY EXECUTE ON OBJECT::dbo.usp_auth_login_lookup TO agent_readonly;
        DENY EXECUTE ON OBJECT::dbo.usp_auth_rotate_refresh_token TO agent_readonly;
        DENY EXECUTE ON OBJECT::dbo.usp_auth_revoke_refresh_token TO agent_readonly;
    END;

    IF EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'alert_writer')
    BEGIN
        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.users TO alert_writer;
        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.refresh_tokens TO alert_writer;
        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organization_memberships TO alert_writer;
        DENY SELECT, INSERT, UPDATE, DELETE ON OBJECT::dbo.organizations TO alert_writer;
        DENY EXECUTE ON OBJECT::dbo.usp_auth_login_lookup TO alert_writer;
        DENY EXECUTE ON OBJECT::dbo.usp_auth_rotate_refresh_token TO alert_writer;
        DENY EXECUTE ON OBJECT::dbo.usp_auth_revoke_refresh_token TO alert_writer;
    END;

    IF OBJECT_ID('dbo.schema_migrations', 'U') IS NOT NULL
       AND NOT EXISTS (SELECT 1 FROM dbo.schema_migrations WHERE version = '1.3')
    BEGIN
        INSERT INTO dbo.schema_migrations (version, description)
        VALUES (
            '1.3',
            'Auth tables, org_id on all 11 business tables, full 13-table RLS without SESSION_CONTEXT admin bypass, and db_auth_service least privilege'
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
