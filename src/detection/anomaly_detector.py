import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text

from src.agents.sql_tools import get_engine_cached

load_dotenv()

FEATURE_COLS = [
    "refund_count",
    "total_refund_amount",
    "refund_to_billing_ratio",
    "mom_billing_change_pct",
    "invoice_count",
]


def _compute_split_metrics(split_name: str, split_gt: pd.DataFrame, detected_keys: set[str]) -> dict:
    gt_keys = set(split_gt["scenario_key"].tolist())
    tp = len(detected_keys & gt_keys)
    fn = len(gt_keys - detected_keys)
    fp = len(detected_keys - gt_keys)
    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    return {
        "split": split_name,
        "gt_cases": len(gt_keys),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
    }


def score_ml_features(ml_df: pd.DataFrame, train_cutoff: str = "2026-07-01") -> pd.DataFrame:
    df = ml_df.copy()
    df["billing_month"] = pd.to_datetime(df["billing_month"])
    df = df.sort_values(["account_id", "billing_month"]).reset_index(drop=True)

    for col in FEATURE_COLS[:-1] + ["gross_billed_amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["prev_billing_amt"] = df.groupby("account_id")["gross_billed_amount"].shift(1)
    df["mom_billing_change_pct"] = np.where(
        df["prev_billing_amt"] > 0,
        (df["gross_billed_amount"] - df["prev_billing_amt"]) / df["prev_billing_amt"],
        0.0,
    )

    train_mask = df["billing_month"] < pd.Timestamp(train_cutoff)
    fit_mask = train_mask if train_mask.any() else pd.Series([True] * len(df))

    X_train = df.loc[fit_mask, FEATURE_COLS].fillna(0.0).values
    X_all = df[FEATURE_COLS].fillna(0.0).values

    scaler = StandardScaler()
    scaler.fit(X_train)

    iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=42)
    iso.fit(scaler.transform(X_train))

    train_scores = -iso.decision_function(scaler.transform(X_train))
    score_threshold = float(np.quantile(train_scores, 0.97))

    all_scores = -iso.decision_function(scaler.transform(X_all))
    df["anomaly_score"] = all_scores
    df["score_threshold"] = score_threshold
    df["is_ml_anomaly"] = all_scores >= score_threshold
    return df


def sync_alerts_to_db(engine, alerts: list[dict]) -> int:
    if not alerts:
        return 0
    upserted = 0
    with engine.begin() as conn:
        for a in alerts:
            conn.execute(
                text("""
                    MERGE dbo.leakage_alerts AS target
                    USING (SELECT :scenario_key AS scenario_key) AS src
                    ON target.scenario_key = src.scenario_key
                    WHEN MATCHED THEN
                        UPDATE SET
                            estimated_exposure = :estimated_exposure,
                            anomaly_score = :anomaly_score,
                            updated_at = SYSUTCDATETIME()
                    WHEN NOT MATCHED THEN
                        INSERT (
                            scenario_key, leak_type, account_id, billing_month_start,
                            detection_source, model_version, anomaly_score,
                            estimated_exposure, currency_code, status
                        )
                        VALUES (
                            :scenario_key, :leak_type, :account_id, :billing_month_start,
                            :detection_source, :model_version, :anomaly_score,
                            :estimated_exposure, :currency_code, 'open'
                        );
                """),
                a,
            )
            upserted += 1
    return upserted


def run_deterministic_and_ml_detection(persist_alerts: bool = False):
    engine = get_engine_cached(readonly=False)

    with engine.connect() as conn:
        underbill_df = pd.read_sql(
            text("SELECT * FROM dbo.vw_monthly_usage_vs_billing WHERE underbilled_overage_gap > 0.01"),
            conn,
        )
        exp_disc_df = pd.read_sql(
            text("SELECT * FROM dbo.vw_expired_discount_leaks"),
            conn,
        )
        dup_inv_df = pd.read_sql(
            text("SELECT * FROM dbo.vw_duplicate_invoice_leaks"),
            conn,
        )
        ml_raw_df = pd.read_sql(
            text("SELECT * FROM dbo.vw_account_month_ml_features"),
            conn,
        )
        gt_df = pd.read_sql(
            text("SELECT * FROM evaluation.eval_leakage_ground_truth"),
            conn,
        )

    ml_df = score_ml_features(ml_raw_df)
    refund_anomalies = ml_df[
        (ml_df["total_refund_amount"] > 0)
        & ((ml_df["is_ml_anomaly"]) | (ml_df["refund_to_billing_ratio"] >= 0.5))
    ].copy()

    print("=== DETERMINISTIC + OUT-OF-SAMPLE ML DETECTION COUNTS ===")
    print(f"Underbilling candidates:      {len(underbill_df)}")
    print(f"Expired discount candidates:  {len(exp_disc_df)}")
    print(f"Duplicate invoice candidates: {len(dup_inv_df)}")
    print(f"Refund anomaly rows:          {len(refund_anomalies)}")

    detected_keys = set()
    alert_records: list[dict] = []

    for _, r in underbill_df.iterrows():
        m_ts = pd.Timestamp(r["billing_period_start"])
        key = f"UNDERBILL_{int(r['account_id'])}_{m_ts.strftime('%Y%m')}"
        detected_keys.add(key)
        tax_rate = float(r.get("effective_tax_rate") or 0.18)
        alert_records.append(
            {
                "scenario_key": key,
                "leak_type": "underbilling_overage",
                "account_id": int(r["account_id"]),
                "billing_month_start": m_ts.strftime("%Y-%m-%d"),
                "detection_source": "deterministic_sql",
                "model_version": "sql-v1",
                "anomaly_score": None,
                "estimated_exposure": round(float(r["underbilled_overage_gap"]) * (1.0 + tax_rate), 2),
                "currency_code": r.get("currency_code") or "INR",
            }
        )

    for _, r in exp_disc_df.iterrows():
        m_ts = pd.Timestamp(r["billing_period_start"])
        key = f"EXPDISC_{int(r['account_id'])}_{m_ts.strftime('%Y%m')}"
        detected_keys.add(key)
        alert_records.append(
            {
                "scenario_key": key,
                "leak_type": "expired_discount_applied",
                "account_id": int(r["account_id"]),
                "billing_month_start": m_ts.strftime("%Y-%m-%d"),
                "detection_source": "deterministic_sql",
                "model_version": "sql-v1",
                "anomaly_score": None,
                "estimated_exposure": round(float(r["estimated_leak_with_tax"]), 2),
                "currency_code": r.get("currency_code") or "INR",
            }
        )

    for _, r in dup_inv_df.iterrows():
        m_ts = pd.Timestamp(r["billing_period_start"])
        key = f"DUPINV_{int(r['account_id'])}_{m_ts.strftime('%Y%m')}"
        detected_keys.add(key)
        alert_records.append(
            {
                "scenario_key": key,
                "leak_type": "duplicate_invoice_charge",
                "account_id": int(r["account_id"]),
                "billing_month_start": m_ts.strftime("%Y-%m-%d"),
                "detection_source": "deterministic_sql",
                "model_version": "sql-v1",
                "anomaly_score": None,
                "estimated_exposure": round(float(r["duplicate_charge_amount"]), 2),
                "currency_code": r.get("currency_code") or "INR",
            }
        )

    for _, r in refund_anomalies.iterrows():
        m_ts = pd.Timestamp(r["billing_month"])
        key = f"ANOMREF_{int(r['account_id'])}_{m_ts.strftime('%Y%m')}"
        detected_keys.add(key)
        alert_records.append(
            {
                "scenario_key": key,
                "leak_type": "anomalous_refund_spike",
                "account_id": int(r["account_id"]),
                "billing_month_start": m_ts.strftime("%Y-%m-%d"),
                "detection_source": "hybrid_ml",
                "model_version": "iforest-v1",
                "anomaly_score": round(float(r["anomaly_score"]), 4),
                "estimated_exposure": round(float(r["total_refund_amount"]), 2),
                "currency_code": "INR",
            }
        )

    if persist_alerts:
        saved = sync_alerts_to_db(engine, alert_records)
        print(f"Synced {saved} alerts to dbo.leakage_alerts.")

    print("\n=== BENCHMARK VS GROUND TRUTH BY SPLIT ===")
    for split_name in ("train", "validation", "test"):
        split_gt = gt_df[gt_df["evaluation_split"] == split_name]
        m = _compute_split_metrics(split_name, split_gt, detected_keys)
        print(
            f"{m['split']:<10} | cases={m['gt_cases']:<2} | TP={m['tp']:<2} | "
            f"FN={m['fn']:<2} | FP={m['fp']:<2} | Precision={m['precision']:.3f} | Recall={m['recall']:.3f}"
        )


if __name__ == "__main__":
    run_deterministic_and_ml_detection(persist_alerts=False)