import os
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, text

load_dotenv()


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

    feature_cols = [
        "refund_count",
        "total_refund_amount",
        "refund_to_billing_ratio",
        "mom_billing_change_pct",
        "invoice_count",
    ]
    X = ml_df[feature_cols].fillna(0.0).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=42)
    preds = iso.fit_predict(X_scaled)
    scores = -iso.decision_function(X_scaled)

    ml_df["is_ml_anomaly"] = preds == -1
    ml_df["anomaly_score"] = scores

    refund_anomalies = ml_df[(ml_df["is_ml_anomaly"]) & (ml_df["total_refund_amount"] > 0)].copy()

    print("=== DETERMINISTIC + ML DETECTION COUNTS ===")
    print(f"Underbilling candidates:      {len(underbill_df)}")
    print(f"Expired discount candidates:  {len(exp_disc_df)}")
    print(f"Duplicate invoice candidates: {len(dup_inv_df)}")
    print(f"ML refund anomaly rows:       {len(refund_anomalies)}")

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

    gt_keys = set(gt_df["scenario_key"].tolist())
    tp = len(detected_keys & gt_keys)
    fn = len(gt_keys - detected_keys)
    fp = len(detected_keys - gt_keys)
    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)

    print("\n=== BENCHMARK VS GROUND TRUTH (ALL 69 CASES) ===")
    print(f"True Positives: {tp} | False Negatives: {fn} | False Positives: {fp}")
    print(f"Precision: {precision:.3f} | Recall: {recall:.3f}")


if __name__ == "__main__":
    run_deterministic_and_ml_detection()