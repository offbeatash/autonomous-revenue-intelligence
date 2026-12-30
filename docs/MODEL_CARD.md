# Model Card — `iforest-v2` (Refund Anomaly Detection)

## 1. Model Overview
- **Model Version:** `iforest-v2` (`artifacts/iforest_v2.joblib`)
- **Feature Schema Version:** `ml-features-v2` (`dbo.fn_account_month_ml_features`)
- **Model Type:** Per-currency `StandardScaler` + `IsolationForest(n_estimators=200, contamination=0.03, random_state=42)`
- **Purpose:** Unsupervised ranking/scoring of monthly account-level refund patterns to prioritize potential anomalous refund spikes.

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Prioritizing RevOps investigations alongside deterministic billing rules (`underbilling_overage`, `expired_discount_applied`, `duplicate_invoice_charge`, `payment_shortfall`) and post-model gating (`is_flagged_refund_anomaly()`).
- **Out-of-Scope Use:** Automated customer billing, automatic refund reversals, or cross-currency scoring with a single model.

## 3. Training Data & Features
- **Training Window:** `billing_month < 2026-07-01` (strictly out-of-sample for validation `2026-07`–`2026-08` and test `2026-09`–`2026-10`).
- **Features (`FEATURE_COLS`):**
  1. `refund_count`
  2. `total_refund_amount`
  3. `refund_to_billing_ratio`
  4. `mom_billing_change_pct` (grouped by `["account_id", "currency_code"]`)
  5. `invoice_count`
- **Threshold Selection:** `np.quantile(train_scores, 0.97)` per currency, paired with `usage_complete == True` and `refund_to_billing_ratio >= 0.20` (or `>= 0.35` rule gate).

## 4. Evaluation & Known Limitations
- **Synthetic Benchmark Warning:** Current `1.000` precision/recall metrics on the v1.1 synthetic dataset reflect planted anomalies and **do not** prove real-world production accuracy.
- **v1.1 Data Limitations:** `dbo.usage_events.processed_at` is `NULL` on v1.1 rows (`event_date` is used as availability bound), and `dbo.subscriptions` lacks `updated_at` history.

## 5. Drift Monitoring & Retraining Policy
- Monitored via `src/monitoring/drift.py` (PSI + KS statistics on `FEATURE_COLS` and `anomaly_score`, persisted to `dbo.ml_drift_reports`).
- **Thresholds:** Info `PSI >= 0.10`, Warning `PSI >= 0.20` / `KS >= 0.15`, Critical `PSI >= 0.30` / `KS >= 0.25`.
- Drift alerts trigger human investigation only; automatic retraining is disabled.
