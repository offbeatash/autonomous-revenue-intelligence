USE RevenueIntelligenceDB;
GO

CREATE OR ALTER VIEW dbo.vw_monthly_usage_vs_billing AS
WITH active_subscription_counts AS (
    SELECT
        account_id,
        COUNT(*) AS active_subscription_count
    FROM dbo.subscriptions
    WHERE status = 'active'
    GROUP BY account_id
)
SELECT
    i.account_id,
    a.company_name,
    a.segment,
    i.subscription_id,
    i.invoice_id,
    i.invoice_number,
    i.currency_code,
    i.billing_period_start,
    i.billing_period_end,
    s.included_seats,
    s.extra_seat_price,
    s.included_api_calls,
    s.overage_rate_per_1k,
    i.tax_rate AS effective_tax_rate,
    COALESCE(usage_data.usage_days, 0) AS usage_days,
    COALESCE(usage_data.processed_usage_days, 0) AS processed_usage_days,
    COALESCE(usage_data.failed_usage_days, 0) AS failed_usage_days,
    COALESCE(usage_data.pending_usage_days, 0) AS pending_usage_days,
    DATEDIFF(DAY, i.billing_period_start, i.billing_period_end) + 1
        AS expected_usage_days,
    CASE
        WHEN COALESCE(usage_data.processed_usage_days, 0)
             = DATEDIFF(DAY, i.billing_period_start, i.billing_period_end) + 1
        THEN CAST(1 AS BIT)
        ELSE CAST(0 AS BIT)
    END AS usage_complete,
    COALESCE(usage_data.peak_active_seats, 0) AS peak_active_seats,
    i.billed_seats,
    COALESCE(usage_data.total_api_calls, 0) AS total_api_calls,
    i.billed_api_calls,
    COALESCE(subscription_counts.active_subscription_count, 0)
        AS active_subscription_count,
    CASE
        WHEN COALESCE(subscription_counts.active_subscription_count, 0) = 1
        THEN CAST(
            CASE
                WHEN COALESCE(usage_data.peak_active_seats, 0) > s.included_seats
                THEN COALESCE(usage_data.peak_active_seats, 0) - s.included_seats
                ELSE 0
            END * s.extra_seat_price
            +
            CASE
                WHEN COALESCE(usage_data.total_api_calls, 0) > s.included_api_calls
                THEN (
                    COALESCE(usage_data.total_api_calls, 0)
                    - s.included_api_calls
                ) / 1000
                ELSE 0
            END * s.overage_rate_per_1k
            AS DECIMAL(19,4)
        )
        ELSE NULL
    END AS expected_overage_pre_tax,
    i.overage_amount AS billed_overage_pre_tax,
    CASE
        WHEN COALESCE(usage_data.processed_usage_days, 0)
             = DATEDIFF(DAY, i.billing_period_start, i.billing_period_end) + 1
         AND COALESCE(subscription_counts.active_subscription_count, 0) = 1
        THEN CAST(
            (
                CASE
                    WHEN COALESCE(usage_data.peak_active_seats, 0) > s.included_seats
                    THEN COALESCE(usage_data.peak_active_seats, 0) - s.included_seats
                    ELSE 0
                END * s.extra_seat_price
                +
                CASE
                    WHEN COALESCE(usage_data.total_api_calls, 0) > s.included_api_calls
                    THEN (
                        COALESCE(usage_data.total_api_calls, 0)
                        - s.included_api_calls
                    ) / 1000
                    ELSE 0
                END * s.overage_rate_per_1k
                - i.overage_amount
            ) AS DECIMAL(19,4)
        )
        ELSE NULL
    END AS underbilled_overage_gap
FROM dbo.invoices i
JOIN dbo.accounts a
    ON a.account_id = i.account_id
JOIN dbo.subscriptions s
    ON s.subscription_id = i.subscription_id
OUTER APPLY (
    SELECT
        COUNT(*) AS usage_days,
        SUM(
            CASE WHEN u.ingestion_status = 'processed'
                 THEN 1 ELSE 0 END
        ) AS processed_usage_days,
        SUM(
            CASE WHEN u.ingestion_status = 'failed'
                 THEN 1 ELSE 0 END
        ) AS failed_usage_days,
        SUM(
            CASE WHEN u.ingestion_status = 'pending'
                 THEN 1 ELSE 0 END
        ) AS pending_usage_days,
        MAX(
            CASE WHEN u.ingestion_status = 'processed'
                 THEN u.active_seats END
        ) AS peak_active_seats,
        SUM(
            CASE WHEN u.ingestion_status = 'processed'
                 THEN u.api_calls_count ELSE 0 END
        ) AS total_api_calls
    FROM dbo.usage_events u
    WHERE u.account_id = i.account_id
      AND u.event_date >= i.billing_period_start
      AND u.event_date <= i.billing_period_end
) usage_data
LEFT JOIN active_subscription_counts subscription_counts
    ON subscription_counts.account_id = i.account_id
WHERE i.status <> 'void';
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
        i.discount_amount * (1 + i.tax_rate)
        AS DECIMAL(19,4)
    ) AS estimated_leak_with_tax
FROM dbo.invoices i
JOIN dbo.subscriptions s
    ON s.subscription_id = i.subscription_id
JOIN dbo.accounts a
    ON a.account_id = i.account_id
WHERE i.status <> 'void'
  AND i.discount_amount > 0
  AND s.discount_expires_at IS NOT NULL
  AND i.issued_at > s.discount_expires_at;
GO


CREATE OR ALTER VIEW dbo.vw_duplicate_invoice_leaks AS
WITH successful_payments AS (
    SELECT
        invoice_id,
        SUM(amount_paid) AS total_succeeded_paid,
        COUNT(*) AS succeeded_payment_count
    FROM dbo.payments
    WHERE status = 'succeeded'
    GROUP BY invoice_id
),
ranked_invoices AS (
    SELECT
        i.invoice_id,
        i.invoice_number,
        i.account_id,
        i.subscription_id,
        i.currency_code,
        i.billing_period_start,
        i.billing_period_end,
        i.billed_seats,
        i.billed_api_calls,
        i.base_amount,
        i.overage_amount,
        i.discount_amount,
        i.tax_amount,
        i.total_amount,
        i.issued_at,
        ROW_NUMBER() OVER (
            PARTITION BY
                i.subscription_id,
                i.billing_period_start,
                i.billing_period_end,
                i.currency_code,
                i.billed_seats,
                i.billed_api_calls,
                i.base_amount,
                i.overage_amount,
                i.discount_amount,
                i.tax_amount,
                i.total_amount
            ORDER BY i.issued_at, i.invoice_id
        ) AS duplicate_rank,
        FIRST_VALUE(i.invoice_id) OVER (
            PARTITION BY
                i.subscription_id,
                i.billing_period_start,
                i.billing_period_end,
                i.currency_code,
                i.billed_seats,
                i.billed_api_calls,
                i.base_amount,
                i.overage_amount,
                i.discount_amount,
                i.tax_amount,
                i.total_amount
            ORDER BY i.issued_at, i.invoice_id
        ) AS original_invoice_id
    FROM dbo.invoices i
    WHERE i.status IN ('open', 'partially_paid', 'paid', 'overdue')
)
SELECT
    duplicate.account_id,
    a.company_name,
    a.segment,
    duplicate.subscription_id,
    duplicate.invoice_id,
    duplicate.invoice_number,
    duplicate.currency_code,
    duplicate.billing_period_start,
    duplicate.billing_period_end,
    duplicate.issued_at,
    duplicate.total_amount AS invoice_amount,
    COALESCE(duplicate_payment.total_succeeded_paid, 0)
        AS total_succeeded_paid,
    COALESCE(duplicate_payment.succeeded_payment_count, 0)
        AS succeeded_payment_count,
    original.invoice_id AS original_invoice_id,
    COALESCE(original_payment.total_succeeded_paid, 0)
        AS original_total_succeeded_paid,
    CAST(
        CASE
            WHEN COALESCE(duplicate_payment.total_succeeded_paid, 0)
                 < duplicate.total_amount
            THEN COALESCE(duplicate_payment.total_succeeded_paid, 0)
            ELSE duplicate.total_amount
        END AS DECIMAL(19,4)
    ) AS duplicate_charge_amount
FROM ranked_invoices duplicate
JOIN ranked_invoices original
    ON original.invoice_id = duplicate.original_invoice_id
JOIN dbo.accounts a
    ON a.account_id = duplicate.account_id
JOIN successful_payments duplicate_payment
    ON duplicate_payment.invoice_id = duplicate.invoice_id
JOIN successful_payments original_payment
    ON original_payment.invoice_id = original.invoice_id
WHERE duplicate.duplicate_rank > 1
  AND duplicate_payment.total_succeeded_paid > 0
  AND original_payment.total_succeeded_paid > 0;
GO


CREATE OR ALTER VIEW dbo.vw_payment_reconciliation AS
WITH payment_aggregation AS (
    SELECT
        invoice_id,
        SUM(
            CASE WHEN status = 'succeeded'
                 THEN amount_paid ELSE 0 END
        ) AS total_succeeded_paid,
        SUM(
            CASE WHEN status = 'failed'
                 THEN amount_paid ELSE 0 END
        ) AS total_failed_attempted,
        COUNT(
            CASE WHEN status = 'succeeded' THEN 1 END
        ) AS succeeded_payment_count
    FROM dbo.payments
    GROUP BY invoice_id
),
refund_aggregation AS (
    SELECT
        invoice_id,
        SUM(
            CASE WHEN status = 'processed'
                 THEN refund_amount ELSE 0 END
        ) AS total_refunded,
        COUNT(
            CASE WHEN status = 'processed' THEN 1 END
        ) AS processed_refund_count,
        SUM(
            CASE WHEN status = 'approved'
                 THEN refund_amount ELSE 0 END
        ) AS approved_not_processed_amount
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
    COALESCE(p.total_failed_attempted, 0) AS failed_payment_attempts,
    COALESCE(r.total_refunded, 0) AS total_refunded,
    COALESCE(r.approved_not_processed_amount, 0)
        AS approved_not_processed_refunds,
    COALESCE(r.processed_refund_count, 0) AS processed_refund_count,
    CAST(
        COALESCE(p.total_succeeded_paid, 0)
        - COALESCE(r.total_refunded, 0)
        AS DECIMAL(19,4)
    ) AS net_collected,
    CAST(
        i.total_amount - COALESCE(p.total_succeeded_paid, 0)
        AS DECIMAL(19,4)
    ) AS uncollected_balance,
    CASE
        WHEN i.status = 'void' THEN 'voided'
        WHEN COALESCE(p.total_succeeded_paid, 0) = 0
             AND i.total_amount > 0 THEN 'unpaid'
        WHEN COALESCE(p.total_succeeded_paid, 0) + 0.01 < i.total_amount
            THEN 'underpaid'
        WHEN COALESCE(p.total_succeeded_paid, 0) - 0.01 > i.total_amount
            THEN 'overpaid'
        WHEN COALESCE(r.total_refunded, 0)
             > COALESCE(p.total_succeeded_paid, 0)
            THEN 'over_refunded'
        WHEN COALESCE(r.total_refunded, 0) > 0
            THEN 'reconciled_with_refund'
        ELSE 'reconciled'
    END AS reconciliation_status
FROM dbo.invoices i
JOIN dbo.accounts a
    ON a.account_id = i.account_id
LEFT JOIN payment_aggregation p
    ON p.invoice_id = i.invoice_id
LEFT JOIN refund_aggregation r
    ON r.invoice_id = i.invoice_id;
GO


CREATE OR ALTER VIEW dbo.vw_account_month_ml_features AS
WITH refund_aggregation AS (
    SELECT
        r.account_id,
        i.billing_period_start AS billing_month,
        i.currency_code,
        COUNT(*) AS refund_count,
        SUM(r.refund_amount) AS total_refund_amount
    FROM dbo.refunds r
    JOIN dbo.invoices i
        ON i.invoice_id = r.invoice_id
    WHERE r.status = 'processed'
      AND i.status <> 'void'
    GROUP BY
        r.account_id,
        i.billing_period_start,
        i.currency_code
),
invoice_aggregation AS (
    SELECT
        i.account_id,
        i.billing_period_start AS billing_month,
        i.currency_code,
        COUNT(*) AS invoice_count,
        SUM(i.total_amount) AS gross_billed_amount,
        SUM(i.discount_amount) AS total_discount_amount,
        SUM(i.overage_amount) AS total_overage_amount,
        AVG(CAST(i.billed_api_calls AS FLOAT)) AS avg_billed_api_calls
    FROM dbo.invoices i
    WHERE i.status <> 'void'
    GROUP BY
        i.account_id,
        i.billing_period_start,
        i.currency_code
),
usage_aggregation AS (
    SELECT
        u.account_id,
        DATEFROMPARTS(
            YEAR(u.event_date),
            MONTH(u.event_date),
            1
        ) AS billing_month,
        COUNT(*) AS usage_days,
        SUM(
            CASE WHEN u.ingestion_status = 'processed'
                 THEN 1 ELSE 0 END
        ) AS processed_usage_days,
        SUM(
            CASE WHEN u.ingestion_status = 'failed'
                 THEN 1 ELSE 0 END
        ) AS failed_usage_days,
        SUM(
            CASE WHEN u.ingestion_status = 'pending'
                 THEN 1 ELSE 0 END
        ) AS pending_usage_days,
        MAX(
            CASE WHEN u.ingestion_status = 'processed'
                 THEN u.active_seats END
        ) AS peak_active_seats,
        SUM(
            CASE WHEN u.ingestion_status = 'processed'
                 THEN u.api_calls_count ELSE 0 END
        ) AS total_api_calls
    FROM dbo.usage_events u
    GROUP BY
        u.account_id,
        DATEFROMPARTS(
            YEAR(u.event_date),
            MONTH(u.event_date),
            1
        )
),
active_subscription_aggregation AS (
    SELECT
        account_id,
        currency_code,
        COUNT(*) AS active_subscription_count,
        MAX(included_api_calls) AS included_api_calls,
        MAX(included_seats) AS included_seats
    FROM dbo.subscriptions
    WHERE status = 'active'
    GROUP BY
        account_id,
        currency_code
)
SELECT
    ia.account_id,
    a.segment,
    ia.billing_month,
    ia.currency_code,
    ia.invoice_count,
    CAST(ia.gross_billed_amount AS FLOAT) AS gross_billed_amount,
    CAST(ia.total_discount_amount AS FLOAT) AS total_discount_amount,
    CAST(ia.total_overage_amount AS FLOAT) AS total_overage_amount,
    CAST(COALESCE(ra.refund_count, 0) AS FLOAT) AS refund_count,
    CAST(COALESCE(ra.total_refund_amount, 0) AS FLOAT)
        AS total_refund_amount,
    CAST(
        CASE
            WHEN ia.gross_billed_amount > 0
            THEN COALESCE(ra.total_refund_amount, 0)
                 / ia.gross_billed_amount
            ELSE 0
        END AS FLOAT
    ) AS refund_to_billing_ratio,
    COALESCE(ua.usage_days, 0) AS usage_days,
    COALESCE(ua.processed_usage_days, 0) AS processed_usage_days,
    COALESCE(ua.failed_usage_days, 0) AS failed_usage_days,
    COALESCE(ua.pending_usage_days, 0) AS pending_usage_days,
    CASE
        WHEN COALESCE(ua.processed_usage_days, 0)
             = DAY(EOMONTH(ia.billing_month))
        THEN CAST(1 AS BIT)
        ELSE CAST(0 AS BIT)
    END AS usage_complete,
    COALESCE(asa.active_subscription_count, 0)
        AS active_subscription_count,
    CAST(
        CASE
            WHEN asa.active_subscription_count = 1
                 AND asa.included_api_calls > 0
            THEN CAST(COALESCE(ua.total_api_calls, 0) AS FLOAT)
                 / asa.included_api_calls
            ELSE NULL
        END AS FLOAT
    ) AS api_to_quota_ratio,
    CAST(
        CASE
            WHEN asa.active_subscription_count = 1
                 AND asa.included_seats > 0
            THEN CAST(COALESCE(ua.peak_active_seats, 0) AS FLOAT)
                 / asa.included_seats
            ELSE NULL
        END AS FLOAT
    ) AS seat_to_quota_ratio
FROM invoice_aggregation ia
JOIN dbo.accounts a
    ON a.account_id = ia.account_id
LEFT JOIN refund_aggregation ra
    ON ra.account_id = ia.account_id
   AND ra.billing_month = ia.billing_month
   AND ra.currency_code = ia.currency_code
LEFT JOIN usage_aggregation ua
    ON ua.account_id = ia.account_id
   AND ua.billing_month = ia.billing_month
LEFT JOIN active_subscription_aggregation asa
    ON asa.account_id = ia.account_id
   AND asa.currency_code = ia.currency_code;
GO