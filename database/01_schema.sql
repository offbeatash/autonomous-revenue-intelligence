/*
============================================================
DATABASE: MSSQL
VERSION: 1.1

OPERATIONAL TABLES:
1. accounts
2. plans
3. subscriptions
4. usage_events
5. invoices
6. invoice_lines
7. payments
8. refunds
9. leakage_alerts

EVALUATION TABLE:
10. evaluation.eval_leakage_ground_truth
============================================================
*/


-- 1. CREATE DATABASE

IF DB_ID('RevenueIntelligenceDB') IS NULL
BEGIN
    CREATE DATABASE RevenueIntelligenceDB;
END;
GO

USE RevenueIntelligenceDB;
GO


-- 2. CREATE EVALUATION SCHEMA

IF SCHEMA_ID('evaluation') IS NULL
BEGIN
    EXEC('CREATE SCHEMA evaluation');
END;
GO


-- 3. ACCOUNTS
-- Customer / company master data

CREATE TABLE dbo.accounts
(
    account_id INT IDENTITY(1,1) PRIMARY KEY,

    company_name VARCHAR(200) NOT NULL,

    segment VARCHAR(30) NOT NULL,

    country VARCHAR(100) NOT NULL,

    status VARCHAR(20) NOT NULL
        CONSTRAINT DF_accounts_status DEFAULT 'active',

    created_at DATETIME2(0) NOT NULL
        CONSTRAINT DF_accounts_created_at
        DEFAULT SYSUTCDATETIME(),

    updated_at DATETIME2(0) NOT NULL
        CONSTRAINT DF_accounts_updated_at
        DEFAULT SYSUTCDATETIME(),

    CONSTRAINT CK_accounts_segment
        CHECK (segment IN
        ('SMB', 'Mid-Market', 'Enterprise')),

    CONSTRAINT CK_accounts_status
        CHECK (status IN
        ('active', 'inactive', 'suspended'))
);
GO


-- 4. PLANS
-- SaaS pricing catalogue

CREATE TABLE dbo.plans
(
    plan_id INT IDENTITY(1,1) PRIMARY KEY,

    plan_name VARCHAR(50) NOT NULL UNIQUE,

    base_monthly_price DECIMAL(19,4) NOT NULL,

    included_seats INT NOT NULL,

    extra_seat_price DECIMAL(19,4) NOT NULL,

    included_api_calls BIGINT NOT NULL,

    overage_rate_per_1k DECIMAL(19,4) NOT NULL,

    currency_code CHAR(3) NOT NULL
        CONSTRAINT DF_plans_currency DEFAULT 'INR',

    is_active BIT NOT NULL
        CONSTRAINT DF_plans_active DEFAULT 1,

    created_at DATETIME2(0) NOT NULL
        CONSTRAINT DF_plans_created_at
        DEFAULT SYSUTCDATETIME(),

    CONSTRAINT CK_plans_base_price
        CHECK (base_monthly_price >= 0),

    CONSTRAINT CK_plans_seats
        CHECK (included_seats >= 0),

    CONSTRAINT CK_plans_extra_seat_price
        CHECK (extra_seat_price >= 0),

    CONSTRAINT CK_plans_api_calls
        CHECK (included_api_calls >= 0),

    CONSTRAINT CK_plans_overage_rate
        CHECK (overage_rate_per_1k >= 0)
);
GO


-- 5. SUBSCRIPTIONS
-- Customer subscription and historical pricing snapshot

CREATE TABLE dbo.subscriptions
(
    subscription_id INT IDENTITY(1,1) PRIMARY KEY,

    account_id INT NOT NULL,

    plan_id INT NOT NULL,

    contracted_seats INT NOT NULL,

    discount_pct DECIMAL(5,2) NOT NULL DEFAULT 0,

    discount_expires_at DATETIME2(0) NULL,

    billing_cycle VARCHAR(20) NOT NULL,

    status VARCHAR(20) NOT NULL,

    start_date DATE NOT NULL,

    end_date DATE NULL,

    -- Pricing snapshot:
    -- Preserves agreed pricing even if the plan changes later.

    base_monthly_price DECIMAL(19,4) NOT NULL,

    included_seats INT NOT NULL,

    extra_seat_price DECIMAL(19,4) NOT NULL,

    included_api_calls BIGINT NOT NULL,

    overage_rate_per_1k DECIMAL(19,4) NOT NULL,

    tax_rate DECIMAL(6,4) NOT NULL
        CONSTRAINT DF_subscriptions_tax_rate DEFAULT 0.1800,

    currency_code CHAR(3) NOT NULL DEFAULT 'INR',

    created_at DATETIME2(0) NOT NULL
        DEFAULT SYSUTCDATETIME(),

    CONSTRAINT FK_subscriptions_accounts
        FOREIGN KEY (account_id)
        REFERENCES dbo.accounts(account_id),

    CONSTRAINT FK_subscriptions_plans
        FOREIGN KEY (plan_id)
        REFERENCES dbo.plans(plan_id),

    CONSTRAINT UQ_subscriptions_id_account
        UNIQUE (subscription_id, account_id),

    CONSTRAINT CK_subscriptions_seats
        CHECK (contracted_seats >= 0),

    CONSTRAINT CK_subscriptions_discount
        CHECK (discount_pct BETWEEN 0 AND 100),

    CONSTRAINT CK_subscriptions_cycle
        CHECK (billing_cycle IN ('monthly', 'yearly')),

    CONSTRAINT CK_subscriptions_status
        CHECK (status IN
        ('active', 'cancelled', 'expired', 'paused')),

    CONSTRAINT CK_subscriptions_dates
        CHECK (end_date IS NULL OR end_date >= start_date),

    CONSTRAINT CK_subscriptions_pricing
        CHECK (
            base_monthly_price >= 0
            AND included_seats >= 0
            AND extra_seat_price >= 0
            AND included_api_calls >= 0
            AND overage_rate_per_1k >= 0
        ),

    CONSTRAINT CK_subscriptions_tax_rate
        CHECK (tax_rate >= 0 AND tax_rate <= 1)
);
GO


-- 6. USAGE EVENTS
-- Daily customer usage records
-- GRAIN:
-- One record per account per calendar day.
-- active_seats = peak active seats during that day.
-- api_calls_count = total API calls during that day.

CREATE TABLE dbo.usage_events
(
    event_id BIGINT IDENTITY(1,1) PRIMARY KEY,

    account_id INT NOT NULL,

    event_date DATE NOT NULL,

    active_seats INT NOT NULL DEFAULT 0,

    api_calls_count BIGINT NOT NULL DEFAULT 0,

    ingestion_status VARCHAR(20) NOT NULL
        DEFAULT 'pending',

    source_event_key VARCHAR(150) NOT NULL UNIQUE,

    created_at DATETIME2(0) NOT NULL
        DEFAULT SYSUTCDATETIME(),

    processed_at DATETIME2(0) NULL,

    CONSTRAINT FK_usage_events_accounts
        FOREIGN KEY (account_id)
        REFERENCES dbo.accounts(account_id),

    CONSTRAINT UQ_usage_account_date
        UNIQUE (account_id, event_date),

    CONSTRAINT CK_usage_active_seats
        CHECK (active_seats >= 0),

    CONSTRAINT CK_usage_api_calls
        CHECK (api_calls_count >= 0),

    CONSTRAINT CK_usage_ingestion_status
        CHECK (ingestion_status IN
        ('pending', 'processed', 'failed'))
);
GO


-- 7. INVOICES
-- Actual billing records generated by the billing system

CREATE TABLE dbo.invoices
(
    invoice_id BIGINT IDENTITY(1,1) PRIMARY KEY,

    invoice_number VARCHAR(50) NOT NULL UNIQUE,

    account_id INT NOT NULL,

    subscription_id INT NOT NULL,

    billing_period_start DATE NOT NULL,

    billing_period_end DATE NOT NULL,

    billed_seats INT NOT NULL DEFAULT 0,

    billed_api_calls BIGINT NOT NULL DEFAULT 0,

    base_amount DECIMAL(19,4) NOT NULL,

    overage_amount DECIMAL(19,4) NOT NULL DEFAULT 0,

    discount_amount DECIMAL(19,4) NOT NULL DEFAULT 0,

    tax_rate DECIMAL(6,4) NOT NULL
        CONSTRAINT DF_invoices_tax_rate DEFAULT 0.1800,

    tax_amount DECIMAL(19,4) NOT NULL DEFAULT 0,

    -- Calculated invoice total

    total_amount AS
    (
        base_amount
        + overage_amount
        + tax_amount
        - discount_amount
    ) PERSISTED,

    currency_code CHAR(3) NOT NULL DEFAULT 'INR',

    status VARCHAR(20) NOT NULL DEFAULT 'open',

    issued_at DATETIME2(0) NOT NULL
        DEFAULT SYSUTCDATETIME(),

    due_date DATE NULL,

    CONSTRAINT FK_invoices_accounts
        FOREIGN KEY (account_id)
        REFERENCES dbo.accounts(account_id),

    CONSTRAINT FK_invoices_subscriptions
        FOREIGN KEY (subscription_id, account_id)
        REFERENCES dbo.subscriptions(subscription_id, account_id),

    CONSTRAINT UQ_invoices_id_account
        UNIQUE (invoice_id, account_id),

    CONSTRAINT CK_invoice_period
        CHECK (billing_period_end >= billing_period_start),

    CONSTRAINT CK_invoice_quantities
        CHECK (billed_seats >= 0 AND billed_api_calls >= 0),

    CONSTRAINT CK_invoice_amounts
        CHECK (
            base_amount >= 0
            AND overage_amount >= 0
            AND discount_amount >= 0
            AND tax_amount >= 0
            AND (base_amount + overage_amount + tax_amount >= discount_amount)
        ),

    CONSTRAINT CK_invoice_tax_rate
        CHECK (tax_rate >= 0 AND tax_rate <= 1),

    CONSTRAINT CK_invoice_status
        CHECK (status IN
        ('draft', 'open', 'partially_paid', 'paid',
         'void', 'failed', 'overdue'))
);
GO


-- 8. INVOICE LINES
-- Line-item billing breakdown for historical pricing audit

CREATE TABLE dbo.invoice_lines
(
    line_id BIGINT IDENTITY(1,1) PRIMARY KEY,

    invoice_id BIGINT NOT NULL,

    account_id INT NOT NULL,

    line_type VARCHAR(30) NOT NULL,

    description VARCHAR(250) NOT NULL,

    quantity DECIMAL(19,4) NOT NULL DEFAULT 1,

    unit_price DECIMAL(19,4) NOT NULL,

    line_amount DECIMAL(19,4) NOT NULL,

    currency_code CHAR(3) NOT NULL DEFAULT 'INR',

    created_at DATETIME2(0) NOT NULL
        DEFAULT SYSUTCDATETIME(),

    CONSTRAINT FK_invoice_lines_invoices
        FOREIGN KEY (invoice_id, account_id)
        REFERENCES dbo.invoices(invoice_id, account_id),

    CONSTRAINT CK_invoice_lines_type
        CHECK (line_type IN
        ('base_subscription', 'seat_overage', 'api_overage', 'discount'))
);
GO


-- 9. PAYMENTS
-- Actual money received against invoices
-- Supports partial payments and payment retries.

CREATE TABLE dbo.payments
(
    payment_id BIGINT IDENTITY(1,1) PRIMARY KEY,

    invoice_id BIGINT NOT NULL,

    account_id INT NOT NULL,

    amount_paid DECIMAL(19,4) NOT NULL,

    currency_code CHAR(3) NOT NULL DEFAULT 'INR',

    payment_method VARCHAR(30) NOT NULL,

    status VARCHAR(20) NOT NULL,

    idempotency_key VARCHAR(150) NOT NULL UNIQUE,

    provider_transaction_id VARCHAR(150) NULL,

    paid_at DATETIME2(0) NULL,

    created_at DATETIME2(0) NOT NULL
        DEFAULT SYSUTCDATETIME(),

    CONSTRAINT FK_payments_invoices
        FOREIGN KEY (invoice_id, account_id)
        REFERENCES dbo.invoices(invoice_id, account_id),

    CONSTRAINT UQ_payments_invoice_account
        UNIQUE (payment_id, invoice_id, account_id),

    CONSTRAINT CK_payments_amount
        CHECK (amount_paid > 0),

    CONSTRAINT CK_payments_status
        CHECK (status IN ('succeeded', 'failed')),

    CONSTRAINT CK_payments_method
        CHECK (payment_method IN
        ('card', 'upi', 'bank_transfer', 'wallet', 'other'))
);
GO


-- 10. REFUNDS
-- Customer refunds against original payments

CREATE TABLE dbo.refunds
(
    refund_id BIGINT IDENTITY(1,1) PRIMARY KEY,

    payment_id BIGINT NOT NULL,

    invoice_id BIGINT NOT NULL,

    account_id INT NOT NULL,

    refund_amount DECIMAL(19,4) NOT NULL,

    reason VARCHAR(500) NOT NULL,

    approved_by VARCHAR(150) NULL,

    status VARCHAR(20) NOT NULL DEFAULT 'requested',

    idempotency_key VARCHAR(150) NOT NULL UNIQUE,

    requested_at DATETIME2(0) NOT NULL
        DEFAULT SYSUTCDATETIME(),

    refunded_at DATETIME2(0) NULL,

    CONSTRAINT FK_refunds_payments
        FOREIGN KEY (payment_id, invoice_id, account_id)
        REFERENCES dbo.payments(payment_id, invoice_id, account_id),

    CONSTRAINT CK_refunds_amount
        CHECK (refund_amount > 0),

    CONSTRAINT CK_refunds_status
        CHECK (status IN
        ('requested', 'approved', 'processed', 'failed'))
);
GO


-- 11. LEAKAGE ALERTS
-- Operational alert queue, status lifecycle, and audit provenance

CREATE TABLE dbo.leakage_alerts
(
    alert_id BIGINT IDENTITY(1,1) PRIMARY KEY,

    scenario_key VARCHAR(150) NOT NULL UNIQUE,

    leak_type VARCHAR(100) NOT NULL,

    account_id INT NOT NULL,

    billing_month_start DATE NOT NULL,

    detection_source VARCHAR(50) NOT NULL,

    model_version VARCHAR(50) NULL,

    anomaly_score FLOAT NULL,

    estimated_exposure DECIMAL(19,4) NOT NULL DEFAULT 0,

    currency_code CHAR(3) NOT NULL DEFAULT 'INR',

    status VARCHAR(30) NOT NULL DEFAULT 'open',

    assigned_to VARCHAR(150) NULL,

    resolution_notes VARCHAR(1000) NULL,

    detected_at DATETIME2(0) NOT NULL
        DEFAULT SYSUTCDATETIME(),

    updated_at DATETIME2(0) NOT NULL
        DEFAULT SYSUTCDATETIME(),

    CONSTRAINT FK_leakage_alerts_accounts
        FOREIGN KEY (account_id)
        REFERENCES dbo.accounts(account_id),

    CONSTRAINT CK_leakage_alerts_status
        CHECK (status IN
        ('open', 'acknowledged', 'resolved', 'false_positive'))
);
GO


-- 12. EVALUATION GROUND TRUTH
-- FOR BENCHMARKING ONLY.

CREATE TABLE evaluation.eval_leakage_ground_truth
(
    leak_id BIGINT IDENTITY(1,1) PRIMARY KEY,

    scenario_key VARCHAR(150) NOT NULL UNIQUE,

    leak_type VARCHAR(100) NOT NULL,

    account_id INT NOT NULL,

    invoice_id BIGINT NULL,

    expected_loss_amount DECIMAL(19,4) NOT NULL,

    currency_code CHAR(3) NOT NULL DEFAULT 'INR',

    root_cause_description VARCHAR(1000) NOT NULL,

    severity VARCHAR(20) NOT NULL DEFAULT 'medium',

    evaluation_split VARCHAR(20) NOT NULL DEFAULT 'test',

    injected_at DATETIME2(0) NOT NULL
        DEFAULT SYSUTCDATETIME(),

    CONSTRAINT FK_ground_truth_accounts
        FOREIGN KEY (account_id)
        REFERENCES dbo.accounts(account_id),

    CONSTRAINT FK_ground_truth_invoices
        FOREIGN KEY (invoice_id, account_id)
        REFERENCES dbo.invoices(invoice_id, account_id),

    CONSTRAINT CK_ground_truth_loss
        CHECK (expected_loss_amount >= 0),

    CONSTRAINT CK_ground_truth_severity
        CHECK (severity IN ('low', 'medium', 'high', 'critical')),

    CONSTRAINT CK_ground_truth_split
        CHECK (evaluation_split IN
        ('train', 'validation', 'test'))
);
GO


-- 13. INDEXES
-- Improve frequently used lookup and join operations.

-- Account lookups
CREATE INDEX IX_accounts_segment_status
ON dbo.accounts(segment, status);
GO

-- Subscription lookups
CREATE INDEX IX_subscriptions_account_status
ON dbo.subscriptions(account_id, status);
GO

-- Usage analysis
CREATE INDEX IX_usage_account_date
ON dbo.usage_events(account_id, event_date)
INCLUDE (active_seats, api_calls_count, ingestion_status);
GO

-- Invoice analysis
CREATE INDEX IX_invoices_account_period
ON dbo.invoices(account_id, billing_period_start, billing_period_end);
GO

CREATE INDEX IX_invoices_status_due_date
ON dbo.invoices(status, due_date);
GO

-- Invoice lines lookup
CREATE INDEX IX_invoice_lines_invoice
ON dbo.invoice_lines(invoice_id);
GO

-- Payment analysis
CREATE INDEX IX_payments_invoice_status
ON dbo.payments(invoice_id, status)
INCLUDE (amount_paid, paid_at);
GO

-- Refund analysis
CREATE INDEX IX_refunds_payment_status
ON dbo.refunds(payment_id, status)
INCLUDE (refund_amount, refunded_at);
GO

-- Leakage alerts triage
CREATE INDEX IX_leakage_alerts_status_month
ON dbo.leakage_alerts(status, billing_month_start);
GO

-- Ground truth evaluation
CREATE INDEX IX_ground_truth_account
ON evaluation.eval_leakage_ground_truth(account_id);
GO

CREATE INDEX IX_ground_truth_split_type
ON evaluation.eval_leakage_ground_truth(evaluation_split, leak_type);
GO


-- 14. BASIC SCHEMA VERIFICATION

SELECT
    TABLE_SCHEMA,
    TABLE_NAME
FROM INFORMATION_SCHEMA.TABLES
WHERE TABLE_TYPE = 'BASE TABLE'
ORDER BY TABLE_SCHEMA, TABLE_NAME;
GO

PRINT 'Revenue Intelligence database schema created.';
GO