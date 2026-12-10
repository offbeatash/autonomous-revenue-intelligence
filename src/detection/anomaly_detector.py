import os
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, text

load_dotenv()

FEATURE_COLS = [
    "refund_count",
    "total_refund_amount",
    "refund_to_billing_ratio",
    "mom_billing_change_pct",
    "invoice_count",
]


def get_engine(readonly: bool = False):
    if readonly:
        user = os.getenv("MSSQL_AGENT_USER", "agent_readonly")
        password = quote_plus(os.getenv("MSSQL_AGENT_PASSWORD", ""))
    else:
        user = os.getenv("MSSQL_ADMIN_USER", "sa")
        password = quote_plus(os.getenv("MSSQL_ADMIN_PASSWORD", ""))
    host = os.getenv("MSSQL_HOST", "localhost")
    port = os.getenv("MSSQL_PORT", "1433")
    db = os.getenv("MSSQL_DB", "RevenueIntelligenceDB")
    driver = quote_plus(os.getenv("ODBC_DRIVER", "ODBC Driver 18 for SQL Server"))
    conn_str = (
        f"mssql+pyodbc://{user}:{password}@{host}:{port}/{db}"
        f"?driver={driver}&TrustServerCertificate=yes"
    )
    return create_engine(conn_str)


def _compute_split_metrics(
    split_name: str,
    split_gt: pd.DataFrame,
    detected_keys: set[str],
) -> dict:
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


def run_deterministic_and_ml_detection():
    engine = get_engine(readonly=False)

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
        ml_df = pd.read_sql(
            text("SELECT * FROM dbo.vw_account_month_ml_features ORDER BY account_id, billing_month"),
            conn,
        )
        gt_df = pd.read_sql(
            text("SELECT * FROM evaluation.eval_leakage_ground_truth"),
            conn,
        )

    ml_df["billing_month"] = pd.to_datetime(ml_df["billing_month"])
    ml_df["prev_billing_amt"] = ml_df.groupby("account_id")["gross_billed_amount"].shift(1)
    ml_df["mom_billing_change_pct"] = np.where(
        ml_df["prev_billing_amt"] > 0,
        (ml_df["gross_billed_amount"] - ml_df["prev_billing_amt"]) / ml_df["prev_billing_amt"],
        0.0,
    )

    train_mask = ml_df["billing_month"] < pd.Timestamp("2026-07-01")
    if not train_mask.any():
        raise RuntimeError("No training rows found before 2026-07-01.")

    X_train = ml_df.loc[train_mask, FEATURE_COLS].fillna(0.0).values
    X_all = ml_df[FEATURE_COLS].fillna(0.0).values

    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_all_scaled = scaler.transform(X_all)

    iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=42)
    iso.fit(X_train_scaled)

    preds = iso.predict(X_all_scaled)
    scores = -iso.decision_function(X_all_scaled)

    ml_df["is_ml_anomaly"] = preds == -1
    ml_df["anomaly_score"] = scores

    refund_anomalies = ml_df[
        (ml_df["total_refund_amount"] > 0)
        & ((ml_df["is_ml_anomaly"]) | (ml_df["refund_to_billing_ratio"].fillna(0.0) >= 0.5))
    ].copy()

    print("=== DETERMINISTIC + OUT-OF-SAMPLE ML DETECTION COUNTS ===")
    print(f"Train rows fitted:            {int(train_mask.sum())}")
    print(f"Underbilling candidates:      {len(underbill_df)}")
    print(f"Expired discount candidates:  {len(exp_disc_df)}")
    print(f"Duplicate invoice candidates: {len(dup_inv_df)}")
    print(f"Refund anomaly rows:          {len(refund_anomalies)}")

    detected_keys = set()
    for _, r in underbill_df.iterrows():
        m_str = pd.Timestamp(r["billing_period_start"]).strftime("%Y%m")
        detected_keys.add(f"UNDERBILL_{int(r['account_id'])}_{m_str}")
    for _, r in exp_disc_df.iterrows():
        m_str = pd.Timestamp(r["billing_period_start"]).strftime("%Y%m")
        detected_keys.add(f"EXPDISC_{int(r['account_id'])}_{m_str}")
    for _, r in dup_inv_df.iterrows():
        m_str = pd.Timestamp(r["billing_period_start"]).strftime("%Y%m")
        detected_keys.add(f"DUPINV_{int(r['account_id'])}_{m_str}")
    for _, r in refund_anomalies.iterrows():
        m_str = pd.Timestamp(r["billing_month"]).strftime("%Y%m")
        detected_keys.add(f"ANOMREF_{int(r['account_id'])}_{m_str}")

    print("\n=== BENCHMARK VS GROUND TRUTH BY SPLIT ===")
    for split_name in ("train", "validation", "test"):
        split_gt = gt_df[gt_df["evaluation_split"] == split_name]
        m = _compute_split_metrics(split_name, split_gt, detected_keys)
        print(
            f"{m['split']:<10} | cases={m['gt_cases']:<2} | TP={m['tp']:<2} | "
            f"FN={m['fn']:<2} | FP={m['fp']:<2} | Precision={m['precision']:.3f} | Recall={m['recall']:.3f}"
        )


if __name__ == "__main__":
    run_deterministic_and_ml_detection()