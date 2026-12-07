USE RevenueIntelligenceDB;
GO

CREATE INDEX IX_payments_account_paid_at
ON dbo.payments(account_id, paid_at)
INCLUDE (amount_paid, status);
GO

CREATE INDEX IX_refunds_account_requested_at
ON dbo.refunds(account_id, requested_at)
INCLUDE (refund_amount, status);
GO

IF NOT EXISTS (SELECT 1 FROM sys.server_principals WHERE name = 'agent_readonly')
BEGIN
    CREATE LOGIN agent_readonly WITH PASSWORD = 'StrongReadOnlyPass!2026';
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