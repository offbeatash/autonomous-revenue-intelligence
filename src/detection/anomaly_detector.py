from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text

from src.agents.sql_tools import get_engine_cached

load_dotenv()

MODEL_VERSION = "iforest-v2"
DEFAULT_ARTIFACT_PATH = Path("artifacts/iforest_v2.joblib")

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


def _is_usage_complete(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _split_for_month(month: pd.Timestamp) -> str:
    if month < pd.Timestamp("2026-07-01"):
        return "train"
    if month < pd.Timestamp("2026-09-01"):
        return "validation"
    return "test"


def _prepare_ml_dataframe(ml_df: pd.DataFrame) -> pd.DataFrame:
    if ml_df.empty:
        raise ValueError("Cannot score an empty ML feature dataset.")

    df = ml_df.copy()
    base_required = [
        "account_id",
        "billing_month",
        "gross_billed_amount",
        "refund_count",
        "total_refund_amount",
        "refund_to_billing_ratio",
        "invoice_count",
    ]
    missing_base = [col for col in base_required if col not in df.columns]
    if missing_base:
        raise ValueError(f"Missing required ML input columns: {missing_base}")

    df["billing_month"] = pd.to_datetime(df["billing_month"])
    df = df.sort_values(["account_id", "billing_month"]).reset_index(drop=True)

    for col in [
        "gross_billed_amount",
        "refund_count",
        "total_refund_amount",
        "refund_to_billing_ratio",
        "invoice_count",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["prev_billing_amt"] = df.groupby("account_id")["gross_billed_amount"].shift(1)
    df["mom_billing_change_pct"] = np.where(
        df["prev_billing_amt"] > 0,
        (df["gross_billed_amount"] - df["prev_billing_amt"]) / df["prev_billing_amt"],
        0.0,
    )

    if "usage_complete" not in df.columns:
        df["usage_complete"] = True
    else:
        df["usage_complete"] = df["usage_complete"].apply(_is_usage_complete)

    return df


def train_and_save_model_artifact(
    ml_df: pd.DataFrame,
    train_cutoff: str = "2026-07-01",
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
) -> dict:
    df = _prepare_ml_dataframe(ml_df)
    train_mask = df["billing_month"] < pd.Timestamp(train_cutoff)
    fit_mask = train_mask if train_mask.any() else pd.Series([True] * len(df))

    X_train = df.loc[fit_mask, FEATURE_COLS].fillna(0.0).values
    scaler = StandardScaler()
    scaler.fit(X_train)

    iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=42)
    iso.fit(scaler.transform(X_train))

    train_scores = -iso.decision_function(scaler.transform(X_train))
    score_threshold = float(np.quantile(train_scores, 0.97))

    artifact = {
        "model_version": MODEL_VERSION,
        "feature_cols": FEATURE_COLS,
        "train_cutoff": train_cutoff,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(fit_mask.sum()),
        "scaler": scaler,
        "model": iso,
        "score_threshold": score_threshold,
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    return artifact


def score_ml_features(
    ml_df: pd.DataFrame,
    train_cutoff: str = "2026-07-01",
    artifact_path: Path | None = None,
) -> pd.DataFrame:
    df = _prepare_ml_dataframe(ml_df)

    if artifact_path is not None and artifact_path.exists():
        artifact = joblib.load(artifact_path)
        scaler = artifact["scaler"]
        iso = artifact["model"]
        score_threshold = float(artifact["score_threshold"])
    else:
        train_mask = df["billing_month"] < pd.Timestamp(train_cutoff)
        fit_mask = train_mask if train_mask.any() else pd.Series([True] * len(df))
        X_train = df.loc[fit_mask, FEATURE_COLS].fillna(0.0).values
        scaler = StandardScaler()
        scaler.fit(X_train)
        iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=42)
        iso.fit(scaler.transform(X_train))
        train_scores = -iso.decision_function(scaler.transform(X_train))
        score_threshold = float(np.quantile(train_scores, 0.97))

    X_all = df[FEATURE_COLS].fillna(0.0).values
    all_scores = -iso.decision_function(scaler.transform(X_all))
    df["anomaly_score"] = all_scores
    df["score_threshold"] = score_threshold
    df["is_ml_anomaly"] = all_scores >= score_threshold
    return df


def _is_flagged_refund_anomaly(df: pd.DataFrame) -> pd.Series:
    return (
        df["usage_complete"]
        & (df["total_refund_amount"] > 0)
        & (
            (df["refund_to_billing_ratio"] >= 0.35)
            | (df["is_ml_anomaly"] & (df["refund_to_billing_ratio"] >= 0.20))
        )
    )


def persist_ml_scores_to_db(scored_df: pd.DataFrame, engine=None) -> int:
    if scored_df.empty:
        return 0
    target_engine = engine or get_engine_cached(role="alert_writer")
    flagged_mask = _is_flagged_refund_anomaly(scored_df)
    saved = 0
    with target_engine.begin() as conn:
        for idx, row in scored_df.iterrows():
            flagged = bool(flagged_mask.loc[idx])
            conn.execute(
                text("""
                    MERGE dbo.ml_anomaly_scores AS target
                    USING (
                        SELECT
                            :account_id AS account_id,
                            :billing_month AS billing_month,
                            :model_version AS model_version
                    ) AS src
                    ON target.account_id = src.account_id
                       AND target.billing_month = src.billing_month
                       AND target.model_version = src.model_version
                    WHEN MATCHED THEN
                        UPDATE SET
                            anomaly_score = :anomaly_score,
                            score_threshold = :score_threshold,
                            is_ml_anomaly = :is_ml_anomaly,
                            refund_to_billing_ratio = :refund_to_billing_ratio,
                            scored_at = SYSUTCDATETIME()
                    WHEN NOT MATCHED THEN
                        INSERT (
                            account_id, billing_month, model_version,
                            anomaly_score, score_threshold, is_ml_anomaly,
                            refund_to_billing_ratio
                        )
                        VALUES (
                            :account_id, :billing_month, :model_version,
                            :anomaly_score, :score_threshold, :is_ml_anomaly,
                            :refund_to_billing_ratio
                        );
                """),
                {
                    "account_id": int(row["account_id"]),
                    "billing_month": pd.Timestamp(row["billing_month"]).strftime("%Y-%m-%d"),
                    "model_version": MODEL_VERSION,
                    "anomaly_score": round(float(row["anomaly_score"]), 6),
                    "score_threshold": round(float(row["score_threshold"]), 6),
                    "is_ml_anomaly": 1 if flagged else 0,
                    "refund_to_billing_ratio": round(float(row["refund_to_billing_ratio"]), 6),
                },
            )
            saved += 1
    return saved


def sync_alerts_to_db(alerts: list[dict], engine=None) -> int:
    if not alerts:
        return 0
    target_engine = engine or get_engine_cached(role="alert_writer")
    upserted = 0
    with target_engine.begin() as conn:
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


def run_deterministic_and_ml_detection(
    persist_alerts: bool = False,
    persist_artifacts: bool = False,
):
    engine = get_engine_cached(role="admin")

    with engine.connect() as conn:
        underbill_df = pd.read_sql(
            text(
                """
                SELECT *
                FROM dbo.vw_monthly_usage_vs_billing
                WHERE underbilled_overage_gap > 0.01
                """
            ),
            conn,
        )

        expired_discount_df = pd.read_sql(
            text("SELECT * FROM dbo.vw_expired_discount_leaks"),
            conn,
        )

        duplicate_invoice_df = pd.read_sql(
            text("SELECT * FROM dbo.vw_duplicate_invoice_leaks"),
            conn,
        )

        ml_raw_df = pd.read_sql(
            text("SELECT * FROM dbo.vw_account_month_ml_features"),
            conn,
        )

        ground_truth_df = pd.read_sql(
            text("SELECT * FROM evaluation.eval_leakage_ground_truth"),
            conn,
        )

    if ml_raw_df.empty:
        ml_df = pd.DataFrame()
        refund_anomalies = pd.DataFrame()
    else:
        if persist_artifacts:
            train_and_save_model_artifact(ml_raw_df, artifact_path=DEFAULT_ARTIFACT_PATH)
            ml_df = score_ml_features(ml_raw_df, artifact_path=DEFAULT_ARTIFACT_PATH)
            saved_scores = persist_ml_scores_to_db(ml_df)
            print(f"Saved artifact to {DEFAULT_ARTIFACT_PATH} and persisted {saved_scores} ML score rows.")
        else:
            ml_df = score_ml_features(ml_raw_df)

        refund_anomalies = ml_df[_is_flagged_refund_anomaly(ml_df)].copy()

    print("=== DETERMINISTIC + OUT-OF-SAMPLE ML DETECTION COUNTS ===")
    print(f"Underbilling candidates:      {len(underbill_df)}")
    print(f"Expired discount candidates:  {len(expired_discount_df)}")
    print(f"Duplicate invoice candidates: {len(duplicate_invoice_df)}")
    print(f"Refund anomaly rows:          {len(refund_anomalies)}")

    alert_records: list[dict] = []
    sql_detected_by_split = {"train": set(), "validation": set(), "test": set()}
    ml_detected_by_split = {"train": set(), "validation": set(), "test": set()}
    combined_detected_by_split = {"train": set(), "validation": set(), "test": set()}

    for _, row in underbill_df.iterrows():
        month = pd.Timestamp(row["billing_period_start"])
        split = _split_for_month(month)
        key = f"UNDERBILL_{int(row['account_id'])}_{month.strftime('%Y%m')}"
        sql_detected_by_split[split].add(key)
        combined_detected_by_split[split].add(key)

        tax_rate = row.get("effective_tax_rate")
        if pd.isna(tax_rate):
            tax_rate = 0.18

        alert_records.append(
            {
                "scenario_key": key,
                "leak_type": "underbilling_overage",
                "account_id": int(row["account_id"]),
                "billing_month_start": month.strftime("%Y-%m-%d"),
                "detection_source": "deterministic_sql",
                "model_version": "sql-v1",
                "anomaly_score": None,
                "estimated_exposure": round(
                    float(row["underbilled_overage_gap"]) * (1.0 + float(tax_rate)),
                    2,
                ),
                "currency_code": row.get("currency_code") or "INR",
            }
        )

    for _, row in expired_discount_df.iterrows():
        month = pd.Timestamp(row["billing_period_start"])
        split = _split_for_month(month)
        key = f"EXPDISC_{int(row['account_id'])}_{month.strftime('%Y%m')}"
        sql_detected_by_split[split].add(key)
        combined_detected_by_split[split].add(key)

        alert_records.append(
            {
                "scenario_key": key,
                "leak_type": "expired_discount_applied",
                "account_id": int(row["account_id"]),
                "billing_month_start": month.strftime("%Y-%m-%d"),
                "detection_source": "deterministic_sql",
                "model_version": "sql-v1",
                "anomaly_score": None,
                "estimated_exposure": round(float(row["estimated_leak_with_tax"]), 2),
                "currency_code": row.get("currency_code") or "INR",
            }
        )

    for _, row in duplicate_invoice_df.iterrows():
        month = pd.Timestamp(row["billing_period_start"])
        split = _split_for_month(month)
        key = f"DUPINV_{int(row['account_id'])}_{month.strftime('%Y%m')}"
        sql_detected_by_split[split].add(key)
        combined_detected_by_split[split].add(key)

        alert_records.append(
            {
                "scenario_key": key,
                "leak_type": "duplicate_invoice_charge",
                "account_id": int(row["account_id"]),
                "billing_month_start": month.strftime("%Y-%m-%d"),
                "detection_source": "deterministic_sql",
                "model_version": "sql-v1",
                "anomaly_score": None,
                "estimated_exposure": round(float(row["duplicate_charge_amount"]), 2),
                "currency_code": row.get("currency_code") or "INR",
            }
        )

    for _, row in refund_anomalies.iterrows():
        month = pd.Timestamp(row["billing_month"])
        split = _split_for_month(month)
        key = f"ANOMREF_{int(row['account_id'])}_{month.strftime('%Y%m')}"
        ml_detected_by_split[split].add(key)
        combined_detected_by_split[split].add(key)

        alert_records.append(
            {
                "scenario_key": key,
                "leak_type": "anomalous_refund_spike",
                "account_id": int(row["account_id"]),
                "billing_month_start": month.strftime("%Y-%m-%d"),
                "detection_source": "hybrid_ml",
                "model_version": MODEL_VERSION,
                "anomaly_score": round(float(row["anomaly_score"]), 4),
                "estimated_exposure": round(float(row["total_refund_amount"]), 2),
                "currency_code": row.get("currency_code") or "INR",
            }
        )

    if persist_alerts:
        saved = sync_alerts_to_db(alert_records)
        print(f"Synced {saved} alerts to dbo.leakage_alerts.")

    for section_title, bucket_map, type_filter in (
        ("DETERMINISTIC SQL RULES BY SPLIT", sql_detected_by_split, {"underbilling_overage", "expired_discount_applied", "duplicate_invoice_charge"}),
        ("OUT-OF-SAMPLE ML (REFUNDS) BY SPLIT", ml_detected_by_split, {"anomalous_refund_spike"}),
        ("COMBINED DETECTION BY SPLIT", combined_detected_by_split, None),
    ):
        print(f"\n=== {section_title} ===")
        for split_name in ("train", "validation", "test"):
            split_gt = ground_truth_df[ground_truth_df["evaluation_split"] == split_name]
            if type_filter is not None:
                split_gt = split_gt[split_gt["leak_type"].isin(type_filter)]
            metrics = _compute_split_metrics(split_name, split_gt, bucket_map[split_name])
            print(
                f"{metrics['split']:<10} | "
                f"cases={metrics['gt_cases']:<2} | "
                f"TP={metrics['tp']:<2} | "
                f"FN={metrics['fn']:<2} | "
                f"FP={metrics['fp']:<2} | "
                f"Precision={metrics['precision']:.3f} | "
                f"Recall={metrics['recall']:.3f}"
            )


if __name__ == "__main__":
    run_deterministic_and_ml_detection(
        persist_alerts=True,
        persist_artifacts=True,
    )