USE RevenueIntelligenceDB;
GO

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_payments_account_paid_at' AND object_id = OBJECT_ID('dbo.payments'))
BEGIN
    CREATE INDEX IX_payments_account_paid_at
    ON dbo.payments(account_id, paid_at)
    INCLUDE (amount_paid, status);
END;
GO

IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = 'IX_refunds_account_requested_at' AND object_id = OBJECT_ID('dbo.refunds'))
BEGIN
    CREATE INDEX IX_refunds_account_requested_at
    ON dbo.refunds(account_id, requested_at)
    INCLUDE (refund_amount, status);
END;
GO

-- Read-only agent principal (SELECT on dbo only; denied on evaluation)
IF NOT EXISTS (SELECT 1 FROM sys.server_principals WHERE name = 'agent_readonly')
BEGIN
    CREATE LOGIN agent_readonly WITH PASSWORD = '$(AGENT_PASSWORD)';
END;
GO

IF NOT EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'agent_readonly')
BEGIN
    CREATE USER agent_readonly FOR LOGIN agent_readonly;
END;
GO

GRANT SELECT ON SCHEMA::dbo TO agent_readonly;
DENY SELECT ON SCHEMA::evaluation TO agent_readonly;
GO

-- Dedicated alert writer principal (only SELECT/INSERT/UPDATE on dbo.leakage_alerts)
IF NOT EXISTS (SELECT 1 FROM sys.server_principals WHERE name = 'alert_writer')
BEGIN
    CREATE LOGIN alert_writer WITH PASSWORD = '$(ALERT_WRITER_PASSWORD)';
END;
GO

IF NOT EXISTS (SELECT 1 FROM sys.database_principals WHERE name = 'alert_writer')
BEGIN
    CREATE USER alert_writer FOR LOGIN alert_writer;
END;
GO

IF OBJECT_ID('dbo.leakage_alerts', 'U') IS NOT NULL
BEGIN
    GRANT SELECT, INSERT, UPDATE ON OBJECT::dbo.leakage_alerts TO alert_writer;
END;
GO

DENY SELECT ON SCHEMA::evaluation TO alert_writer;
DENY INSERT, UPDATE, DELETE ON OBJECT::dbo.invoices TO alert_writer;
DENY INSERT, UPDATE, DELETE ON OBJECT::dbo.payments TO alert_writer;
DENY INSERT, UPDATE, DELETE ON OBJECT::dbo.refunds TO alert_writer;
GO