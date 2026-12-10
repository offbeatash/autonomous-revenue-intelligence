USE RevenueIntelligenceDB;
GO

CREATE OR ALTER VIEW dbo.vw_monthly_usage_vs_billing AS
WITH monthly_usage AS (
    SELECT
        u.account_id,
        DATEFROMPARTS(YEAR(u.event_date), MONTH(u.event_date), 1) AS billing_month,
        MAX(u.active_seats) AS peak_active_seats,
        SUM(u.api_calls_count) AS total_api_calls,
        SUM(CASE WHEN u.ingestion_status <> 'processed' THEN 1 ELSE 0 END) AS failed_usage_days
    FROM dbo.usage_events u
    GROUP BY u.account_id, DATEFROMPARTS(YEAR(u.event_date), MONTH(u.event_date), 1)
),
ranked_inv AS (
    SELECT
        i.account_id,
        i.subscription_id,
        i.invoice_id,
        i.invoice_number,
        i.billing_period_start,
        i.billing_period_end,
        i.billed_seats,
        i.billed_api_calls,
        i.base_amount,
        i.overage_amount,
        i.discount_amount,
        i.tax_amount,
        i.total_amount,
        i.currency_code,
        i.status AS invoice_status,
        i.issued_at,
        ROW_NUMBER() OVER (
            PARTITION BY i.subscription_id, i.billing_period_start
            ORDER BY i.issued_at ASC, i.invoice_id ASC
        ) AS rn
    FROM dbo.invoices i
    WHERE i.status NOT IN ('void')
),
monthly_inv AS (
    SELECT * FROM ranked_inv WHERE rn = 1
)
SELECT
    inv.account_id,
    acc.company_name,
    acc.segment,
    inv.subscription_id,
    inv.invoice_id,
    inv.invoice_number,
    inv.currency_code,
    inv.billing_period_start,
    inv.billing_period_end,
    sub.included_seats,
    sub.extra_seat_price,
    sub.included_api_calls,
    sub.overage_rate_per_1k,
    COALESCE(
        CASE WHEN (inv.base_amount + inv.overage_amount - inv.discount_amount) > 0
             THEN CAST(inv.tax_amount / (inv.base_amount + inv.overage_amount - inv.discount_amount) AS DECIMAL(6,4))
             ELSE NULL END,
        0.1800
    ) AS effective_tax_rate,
    COALESCE(mu.peak_active_seats, 0) AS peak_active_seats,
    inv.billed_seats,
    COALESCE(mu.total_api_calls, 0) AS total_api_calls,
    inv.billed_api_calls,
    COALESCE(mu.failed_usage_days, 0) AS failed_usage_days,
    CAST(
        (
            CASE WHEN COALESCE(mu.peak_active_seats, 0) > sub.included_seats
                 THEN COALESCE(mu.peak_active_seats, 0) - sub.included_seats ELSE 0 END
        ) * sub.extra_seat_price
        +
        (
            CASE WHEN COALESCE(mu.total_api_calls, 0) > sub.included_api_calls
                 THEN (COALESCE(mu.total_api_calls, 0) - sub.included_api_calls) / 1000 ELSE 0 END
        ) * sub.overage_rate_per_1k
        AS DECIMAL(19,4)
    ) AS expected_overage_pre_tax,
    inv.overage_amount AS billed_overage_pre_tax,
    CAST(
        (
            CASE WHEN COALESCE(mu.peak_active_seats, 0) > sub.included_seats
                 THEN COALESCE(mu.peak_active_seats, 0) - sub.included_seats ELSE 0 END
        ) * sub.extra_seat_price
        +
        (
            CASE WHEN COALESCE(mu.total_api_calls, 0) > sub.included_api_calls
                 THEN (COALESCE(mu.total_api_calls, 0) - sub.included_api_calls) / 1000 ELSE 0 END
        ) * sub.overage_rate_per_1k
        - inv.overage_amount AS DECIMAL(19,4)
    ) AS underbilled_overage_gap
FROM monthly_inv inv
JOIN dbo.accounts acc ON acc.account_id = inv.account_id
JOIN dbo.subscriptions sub ON sub.subscription_id = inv.subscription_id
LEFT JOIN monthly_usage mu
    ON mu.account_id = inv.account_id
   AND mu.billing_month = inv.billing_period_start;
GO

CREATE OR ALTER VIEW dbo.vw_expired_discount_leaks AS
SELECT
    i.account_id,
    a.company_name,
    a.segment,
    i.invoice_id,
    i.invoice_number,
    i.currency_code,
    i.subscription_id,
    i.billing_period_start,
    i.issued_at,
    s.discount_pct,
    s.discount_expires_at,
    i.discount_amount,
    CAST(
        i.discount_amount * (
            1.0 + COALESCE(
                CASE WHEN (i.base_amount + i.overage_amount - i.discount_amount) > 0
                     THEN i.tax_amount / (i.base_amount + i.overage_amount - i.discount_amount)
                     ELSE NULL END,
                0.18
            )
        ) AS DECIMAL(19,4)
    ) AS estimated_leak_with_tax
FROM dbo.invoices i
JOIN dbo.subscriptions s ON s.subscription_id = i.subscription_id
JOIN dbo.accounts a ON a.account_id = i.account_id
WHERE i.discount_amount > 0
  AND s.discount_expires_at IS NOT NULL
  AND i.issued_at > s.discount_expires_at;
GO

CREATE OR ALTER VIEW dbo.vw_duplicate_invoice_leaks AS
WITH ranked_inv AS (
    SELECT
        i.invoice_id,
        i.invoice_number,
        i.account_id,
        i.subscription_id,
        i.currency_code,
        i.billing_period_start,
        i.billing_period_end,
        i.total_amount,
        i.issued_at,
        ROW_NUMBER() OVER (
            PARTITION BY i.subscription_id, i.billing_period_start
            ORDER BY i.issued_at ASC, i.invoice_id ASC
        ) AS rn,
        COUNT(*) OVER (
            PARTITION BY i.subscription_id, i.billing_period_start
        ) AS period_invoice_count
    FROM dbo.invoices i
    WHERE i.status NOT IN ('void')
)
SELECT
    r.account_id,
    a.company_name,
    a.segment,
    r.subscription_id,
    r.invoice_id,
    r.invoice_number,
    r.currency_code,
    r.billing_period_start,
    r.issued_at,
    r.total_amount AS duplicate_charge_amount
FROM ranked_inv r
JOIN dbo.accounts a ON a.account_id = r.account_id
WHERE r.period_invoice_count > 1
  AND r.rn > 1;
GO

CREATE OR ALTER VIEW dbo.vw_payment_reconciliation AS
WITH pay_agg AS (
    SELECT
        invoice_id,
        SUM(CASE WHEN status = 'succeeded' THEN amount_paid ELSE 0 END) AS total_succeeded_paid,
        SUM(CASE WHEN status = 'failed' THEN amount_paid ELSE 0 END) AS total_failed_attempted,
        COUNT(CASE WHEN status = 'succeeded' THEN 1 END) AS succeeded_payment_count
    FROM dbo.payments
    GROUP BY invoice_id
),
ref_agg AS (
    SELECT
        invoice_id,
        SUM(CASE WHEN status IN ('approved', 'processed') THEN refund_amount ELSE 0 END) AS total_refunded,
        COUNT(CASE WHEN status IN ('approved', 'processed') THEN 1 END) AS refund_count
    FROM dbo.refunds
    GROUP BY invoice_id
)
SELECT
    i.invoice_id,
    i.invoice_number,
    i.account_id,
    a.company_name,
    i.currency_code,
    i.billing_period_start,
    i.status AS invoice_status,
    i.total_amount AS invoiced_total,
    COALESCE(p.total_succeeded_paid, 0) AS total_paid,
    COALESCE(r.total_refunded, 0) AS total_refunded,
    CAST(COALESCE(p.total_succeeded_paid, 0) - COALESCE(r.total_refunded, 0) AS DECIMAL(19,4)) AS net_collected,
    CAST(i.total_amount - COALESCE(p.total_succeeded_paid, 0) AS DECIMAL(19,4)) AS uncollected_balance,
    CASE
        WHEN i.status = 'void' THEN 'voided'
        WHEN COALESCE(p.total_succeeded_paid, 0) = 0 AND i.total_amount > 0 THEN 'unpaid'
        WHEN COALESCE(p.total_succeeded_paid, 0) + 0.01 < i.total_amount THEN 'underpaid'
        WHEN COALESCE(p.total_succeeded_paid, 0) - 0.01 > i.total_amount THEN 'overpaid'
        WHEN COALESCE(r.total_refunded, 0) > COALESCE(p.total_succeeded_paid, 0) THEN 'over_refunded'
        WHEN COALESCE(r.total_refunded, 0) > 0 THEN 'reconciled_with_refund'
        ELSE 'reconciled'
    END AS reconciliation_status
FROM dbo.invoices i
JOIN dbo.accounts a ON a.account_id = i.account_id
LEFT JOIN pay_agg p ON p.invoice_id = i.invoice_id
LEFT JOIN ref_agg r ON r.invoice_id = i.invoice_id;
GO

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
        AVG(CAST(i.billed_api_calls AS FLOAT)) AS avg_billed_api_calls
    FROM dbo.invoices i
    WHERE i.status NOT IN ('void')
    GROUP BY i.account_id, i.billing_period_start
),
usage_agg AS (
    SELECT
        u.account_id,
        DATEFROMPARTS(YEAR(u.event_date), MONTH(u.event_date), 1) AS billing_month,
        MAX(u.active_seats) AS peak_active_seats,
        SUM(u.api_calls_count) AS total_api_calls
    FROM dbo.usage_events u
    GROUP BY u.account_id, DATEFROMPARTS(YEAR(u.event_date), MONTH(u.event_date), 1)
)
SELECT
    ia.account_id,
    a.segment,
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
        CASE WHEN s.included_api_calls > 0
             THEN CAST(COALESCE(ua.total_api_calls, 0) AS FLOAT) / s.included_api_calls
             ELSE 0 END AS FLOAT
    ) AS api_to_quota_ratio,
    CAST(
        CASE WHEN s.included_seats > 0
             THEN CAST(COALESCE(ua.peak_active_seats, 0) AS FLOAT) / s.included_seats
             ELSE 0 END AS FLOAT
    ) AS seat_to_quota_ratio
FROM inv_agg ia
JOIN dbo.accounts a ON a.account_id = ia.account_id
LEFT JOIN dbo.subscriptions s ON s.account_id = ia.account_id AND s.status = 'active'
LEFT JOIN refund_agg ra
    ON ra.account_id = ia.account_id
   AND ra.billing_month = ia.billing_month
LEFT JOIN usage_agg ua
    ON ua.account_id = ia.account_id
   AND ua.billing_month = ia.billing_month;
GO