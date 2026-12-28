from datetime import datetime, timezone
import logging
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text

from src.agents.sql_tools import get_engine_cached

load_dotenv()

logger = logging.getLogger(__name__)

MODEL_VERSION = "iforest-v2"
FEATURE_SCHEMA_VERSION = "ml-features-v2"
DEFAULT_ARTIFACT_PATH = Path("artifacts/iforest_v2.joblib")
DEFAULT_CONTAMINATION = 0.03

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
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "split": split_name,
        "gt_cases": len(gt_keys),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def evaluate_ml_predictions(
    scored_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame,
    k_values: tuple[int, ...] = (10, 25),
) -> dict[str, dict]:
    """Compute per-split ML metrics: Precision, Recall, F1, PR-AUC, P@K, R@K, amount-weighted recall."""
    if scored_df.empty:
        return {}

    df = scored_df.copy()
    df["scenario_key"] = df.apply(
        lambda r: f"ANOMREF_{int(r['account_id'])}_{pd.Timestamp(r['billing_month']).strftime('%Y%m')}",
        axis=1,
    )
    df["split"] = df["billing_month"].apply(_split_for_month)
    df["is_flagged"] = is_flagged_refund_anomaly(df)

    ml_gt = ground_truth_df[ground_truth_df["leak_type"] == "anomalous_refund_spike"].copy()
    results: dict[str, dict] = {}

    for split_name in ("train", "validation", "test"):
        split_df = df[df["split"] == split_name].sort_values(
            ["anomaly_score", "account_id", "billing_month"],
            ascending=[False, True, True],
        )
        split_gt = ml_gt[ml_gt["evaluation_split"] == split_name]
        gt_keys = set(split_gt["scenario_key"].tolist())
        detected_keys = set(split_df.loc[split_df["is_flagged"], "scenario_key"].tolist())

        base = _compute_split_metrics(split_name, split_gt, detected_keys)
        y_true = split_df["scenario_key"].isin(gt_keys).astype(int).values
        y_score = split_df["anomaly_score"].astype(float).values

        if len(split_df) > 0 and y_true.sum() > 0 and y_true.sum() < len(y_true):
            pr_auc = round(float(average_precision_score(y_true, y_score)), 4)
        else:
            pr_auc = None

        gt_amount_map = dict(
            zip(split_gt["scenario_key"], pd.to_numeric(split_gt["expected_loss_amount"], errors="coerce").fillna(0.0))
        )
        total_gt_amt = sum(gt_amount_map.values())
        captured_gt_amt = sum(amt for k, amt in gt_amount_map.items() if k in detected_keys)
        amt_weighted_recall = round(captured_gt_amt / total_gt_amt, 4) if total_gt_amt > 0 else 0.0

        ranking_metrics: dict[str, float] = {}
        for k in k_values:
            top_k = split_df.head(k)
            top_k_hits = int(top_k["scenario_key"].isin(gt_keys).sum())
            ranking_metrics[f"precision_at_{k}"] = round(top_k_hits / max(1, min(k, len(split_df))), 4)
            ranking_metrics[f"recall_at_{k}"] = round(top_k_hits / max(1, len(gt_keys)), 4)

        results[split_name] = {
            **base,
            "pr_auc": pr_auc,
            "amount_weighted_recall": amt_weighted_recall,
            **ranking_metrics,
        }

    return results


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

    if "currency_code" not in df.columns:
        df["currency_code"] = "INR"
    else:
        df["currency_code"] = (
            df["currency_code"].fillna("INR").astype(str).str.strip().str.upper().replace("", "INR")
        )

    df["billing_month"] = pd.to_datetime(df["billing_month"])
    df = df.sort_values(["account_id", "currency_code", "billing_month"]).reset_index(drop=True)

    for col in [
        "gross_billed_amount",
        "refund_count",
        "total_refund_amount",
        "refund_to_billing_ratio",
        "invoice_count",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["prev_billing_amt"] = df.groupby(["account_id", "currency_code"])["gross_billed_amount"].shift(1)
    df["mom_billing_change_pct"] = np.where(
        df["prev_billing_amt"] > 0,
        (df["gross_billed_amount"] - df["prev_billing_amt"]) / df["prev_billing_amt"],
        0.0,
    )

    if "usage_complete" not in df.columns:
        df["usage_complete"] = True
    else:
        df["usage_complete"] = df["usage_complete"].apply(_is_usage_complete)

    incomplete_count = int((~df["usage_complete"]).sum())
    if incomplete_count > 0:
        logger.info("ML dataframe contains %d account-month(s) with incomplete usage.", incomplete_count)

    return df


def _fit_currency_model(
    X_train: np.ndarray,
    contamination: float = DEFAULT_CONTAMINATION,
) -> dict:
    if len(X_train) == 0:
        raise ValueError("Cannot fit IsolationForest on empty training matrix.")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    iso.fit(X_scaled)

    train_scores = -iso.decision_function(X_scaled)
    score_threshold = float(np.quantile(train_scores, 1.0 - contamination))
    return {
        "scaler": scaler,
        "model": iso,
        "score_threshold": score_threshold,
        "train_rows": int(len(X_train)),
    }


def _validate_artifact(artifact: dict) -> None:
    """Validate loaded ML artifact schema, feature order, and currency bundles."""
    required_keys = {"model_version", "feature_schema_version", "feature_cols", "train_cutoff"}
    missing = required_keys - set(artifact.keys())
    if missing:
        raise ValueError(f"Incompatible ML artifact: missing keys {sorted(missing)}")

    if artifact["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"Artifact feature_schema_version='{artifact['feature_schema_version']}' "
            f"does not match expected '{FEATURE_SCHEMA_VERSION}'."
        )

    if list(artifact["feature_cols"]) != FEATURE_COLS:
        raise ValueError(
            f"Artifact feature_cols={artifact['feature_cols']} do not match expected {FEATURE_COLS}."
        )

    models_by_currency = artifact.get("models_by_currency")
    if not isinstance(models_by_currency, dict) or not models_by_currency:
        raise ValueError("Incompatible ML artifact: 'models_by_currency' is missing or empty.")

    for curr, bundle in models_by_currency.items():
        for key in ("scaler", "model", "score_threshold"):
            if key not in bundle:
                raise ValueError(f"Incompatible ML artifact for currency '{curr}': missing '{key}'.")


def build_model_artifact(
    ml_df: pd.DataFrame,
    train_cutoff: str = "2026-07-01",
    as_of_date: str | None = None,
    contamination: float = DEFAULT_CONTAMINATION,
) -> dict:
    """Fit scaler and IsolationForest strictly on training rows (< train_cutoff)."""
    t0 = time.perf_counter()
    df = _prepare_ml_dataframe(ml_df)
    train_mask = df["billing_month"] < pd.Timestamp(train_cutoff)
    if not train_mask.any():
        raise ValueError(
            f"No training rows found before train_cutoff={train_cutoff}. "
            "Refusing to fall back to validation/test data."
        )

    train_df = df.loc[train_mask]
    models_by_currency: dict[str, dict] = {}
    for curr, curr_df in train_df.groupby("currency_code"):
        X_curr = curr_df[FEATURE_COLS].fillna(0.0).values
        models_by_currency[str(curr)] = _fit_currency_model(X_curr, contamination=contamination)

    artifact: dict = {
        "model_version": MODEL_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_cols": list(FEATURE_COLS),
        "train_cutoff": train_cutoff,
        "as_of_date": as_of_date,
        "contamination": contamination,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(train_df)),
        "models_by_currency": models_by_currency,
    }
    if len(models_by_currency) == 1:
        only_model = next(iter(models_by_currency.values()))
        artifact["scaler"] = only_model["scaler"]
        artifact["model"] = only_model["model"]
        artifact["score_threshold"] = only_model["score_threshold"]

    logger.info(
        "Trained ML artifact (%s, %s) on %d rows across currencies=%s in %.1f ms",
        MODEL_VERSION,
        FEATURE_SCHEMA_VERSION,
        len(train_df),
        sorted(models_by_currency.keys()),
        (time.perf_counter() - t0) * 1000.0,
    )
    return artifact


def train_and_save_model_artifact(
    ml_df: pd.DataFrame,
    train_cutoff: str = "2026-07-01",
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    as_of_date: str | None = None,
    contamination: float = DEFAULT_CONTAMINATION,
) -> dict:
    artifact = build_model_artifact(
        ml_df=ml_df,
        train_cutoff=train_cutoff,
        as_of_date=as_of_date,
        contamination=contamination,
    )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    return artifact


def score_ml_features(
    ml_df: pd.DataFrame,
    train_cutoff: str = "2026-07-01",
    artifact_path: Path | None = None,
    artifact_bundle: dict | None = None,
) -> pd.DataFrame:
    t0 = time.perf_counter()
    df = _prepare_ml_dataframe(ml_df)

    if artifact_bundle is not None:
        _validate_artifact(artifact_bundle)
        artifact = artifact_bundle
    elif artifact_path is not None:
        if not artifact_path.exists():
            raise FileNotFoundError(f"ML model artifact not found at {artifact_path}")
        artifact = joblib.load(artifact_path)
        _validate_artifact(artifact)
    else:
        artifact = build_model_artifact(ml_df=ml_df, train_cutoff=train_cutoff)

    models_by_currency = artifact["models_by_currency"]
    model_version = str(artifact["model_version"])
    feature_schema_version = str(artifact["feature_schema_version"])

    df["anomaly_score"] = 0.0
    df["score_threshold"] = 0.0
    df["is_ml_anomaly"] = False
    df["model_version"] = model_version
    df["feature_schema_version"] = feature_schema_version

    for curr, idxs in df.groupby("currency_code").groups.items():
        curr_str = str(curr)
        if curr_str not in models_by_currency:
            raise ValueError(
                f"No trained model available for currency_code='{curr_str}'. "
                f"Available currencies: {sorted(models_by_currency.keys())}"
            )
        bundle = models_by_currency[curr_str]
        scaler = bundle["scaler"]
        iso = bundle["model"]
        threshold = float(bundle["score_threshold"])

        X_curr = df.loc[idxs, FEATURE_COLS].fillna(0.0).values
        scores = -iso.decision_function(scaler.transform(X_curr))
        df.loc[idxs, "anomaly_score"] = scores
        df.loc[idxs, "score_threshold"] = threshold
        df.loc[idxs, "is_ml_anomaly"] = scores >= threshold

    logger.info(
        "Scored %d ML feature rows (%s) in %.1f ms",
        len(df),
        model_version,
        (time.perf_counter() - t0) * 1000.0,
    )
    return df


def is_flagged_refund_anomaly(df: pd.DataFrame) -> pd.Series:
    """Canonical refund anomaly gating shared by batch detection and API serving."""
    return (
        df["usage_complete"]
        & (df["total_refund_amount"] > 0)
        & (
            (df["refund_to_billing_ratio"] >= 0.35)
            | (df["is_ml_anomaly"] & (df["refund_to_billing_ratio"] >= 0.20))
        )
    )


_is_flagged_refund_anomaly = is_flagged_refund_anomaly


def load_ml_features(
    engine=None,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """Load point-in-time ML features deterministically ordered by account, month, currency."""
    target_engine = engine or get_engine_cached(role="readonly")
    t0 = time.perf_counter()
    with target_engine.connect() as conn:
        if as_of_date is not None:
            query = text(
                """
                SELECT *
                FROM dbo.fn_account_month_ml_features(CAST(:as_of_date AS DATETIME2(0)))
                ORDER BY account_id ASC, billing_month ASC, currency_code ASC
                """
            )
            df = pd.read_sql(query, conn, params={"as_of_date": as_of_date})
        else:
            query = text(
                """
                SELECT *
                FROM dbo.vw_account_month_ml_features
                ORDER BY account_id ASC, billing_month ASC, currency_code ASC
                """
            )
            df = pd.read_sql(query, conn)
    logger.info(
        "Loaded %d ML feature rows (as_of_date=%s) in %.1f ms",
        len(df),
        as_of_date,
        (time.perf_counter() - t0) * 1000.0,
    )
    return df


def persist_ml_scores_to_db(
    scored_df: pd.DataFrame,
    engine=None,
    as_of_date: str | None = None,
) -> int:
    if scored_df.empty:
        return 0
    target_engine = engine or get_engine_cached(role="alert_writer")
    flagged_mask = is_flagged_refund_anomaly(scored_df)
    seen_keys: set[tuple[int, str, str, str]] = set()
    saved = 0
    with target_engine.begin() as conn:
        has_currency_col = (
            conn.execute(text("SELECT COL_LENGTH('dbo.ml_anomaly_scores', 'currency_code')")).scalar()
            is not None
        )
        has_schema_col = (
            conn.execute(text("SELECT COL_LENGTH('dbo.ml_anomaly_scores', 'feature_schema_version')")).scalar()
            is not None
        )
        has_org_col = (
            conn.execute(text("SELECT COL_LENGTH('dbo.ml_anomaly_scores', 'org_id')")).scalar()
            is not None
        )
        for idx, row in scored_df.iterrows():
            aid = int(row["account_id"])
            bmonth = pd.Timestamp(row["billing_month"]).strftime("%Y-%m-%d")
            curr = str(row.get("currency_code") or "INR").strip().upper() or "INR"
            mver = str(row.get("model_version") or MODEL_VERSION)
            key = (aid, bmonth, curr, mver)
            if key in seen_keys:
                raise ValueError(f"Duplicate ML score key in batch: {key}")
            seen_keys.add(key)

            flagged = bool(flagged_mask.loc[idx])
            params = {
                "account_id": aid,
                "billing_month": bmonth,
                "currency_code": curr,
                "model_version": mver,
                "feature_schema_version": str(row.get("feature_schema_version") or FEATURE_SCHEMA_VERSION),
                "as_of_date": as_of_date,
                "anomaly_score": round(float(row["anomaly_score"]), 6),
                "score_threshold": round(float(row["score_threshold"]), 6),
                "is_ml_anomaly": 1 if flagged else 0,
                "refund_to_billing_ratio": round(float(row["refund_to_billing_ratio"]), 6),
            }
            if has_currency_col and has_schema_col and has_org_col:
                conn.execute(
                    text("""
                        MERGE dbo.ml_anomaly_scores AS target
                        USING (
                            SELECT
                                :account_id AS account_id,
                                :billing_month AS billing_month,
                                :currency_code AS currency_code,
                                :model_version AS model_version,
                                (SELECT org_id FROM dbo.accounts WHERE account_id = :account_id) AS org_id
                        ) AS src
                        ON target.account_id = src.account_id
                           AND target.billing_month = src.billing_month
                           AND target.currency_code = src.currency_code
                           AND target.model_version = src.model_version
                        WHEN MATCHED THEN
                            UPDATE SET
                                anomaly_score = :anomaly_score,
                                score_threshold = :score_threshold,
                                is_ml_anomaly = :is_ml_anomaly,
                                refund_to_billing_ratio = :refund_to_billing_ratio,
                                feature_schema_version = :feature_schema_version,
                                as_of_date = CAST(:as_of_date AS DATETIME2(0)),
                                scored_at = SYSUTCDATETIME()
                        WHEN NOT MATCHED THEN
                            INSERT (
                                org_id, account_id, billing_month, currency_code, model_version,
                                anomaly_score, score_threshold, is_ml_anomaly,
                                refund_to_billing_ratio, feature_schema_version, as_of_date
                            )
                            VALUES (
                                src.org_id, :account_id, :billing_month, :currency_code, :model_version,
                                :anomaly_score, :score_threshold, :is_ml_anomaly,
                                :refund_to_billing_ratio, :feature_schema_version, CAST(:as_of_date AS DATETIME2(0))
                            );
                    """),
                    params,
                )
            elif has_currency_col and has_schema_col:
                conn.execute(
                    text("""
                        MERGE dbo.ml_anomaly_scores AS target
                        USING (
                            SELECT
                                :account_id AS account_id,
                                :billing_month AS billing_month,
                                :currency_code AS currency_code,
                                :model_version AS model_version
                        ) AS src
                        ON target.account_id = src.account_id
                           AND target.billing_month = src.billing_month
                           AND target.currency_code = src.currency_code
                           AND target.model_version = src.model_version
                        WHEN MATCHED THEN
                            UPDATE SET
                                anomaly_score = :anomaly_score,
                                score_threshold = :score_threshold,
                                is_ml_anomaly = :is_ml_anomaly,
                                refund_to_billing_ratio = :refund_to_billing_ratio,
                                feature_schema_version = :feature_schema_version,
                                as_of_date = CAST(:as_of_date AS DATETIME2(0)),
                                scored_at = SYSUTCDATETIME()
                        WHEN NOT MATCHED THEN
                            INSERT (
                                account_id, billing_month, currency_code, model_version,
                                anomaly_score, score_threshold, is_ml_anomaly,
                                refund_to_billing_ratio, feature_schema_version, as_of_date
                            )
                            VALUES (
                                :account_id, :billing_month, :currency_code, :model_version,
                                :anomaly_score, :score_threshold, :is_ml_anomaly,
                                :refund_to_billing_ratio, :feature_schema_version, CAST(:as_of_date AS DATETIME2(0))
                            );
                    """),
                    params,
                )
            else:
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
                    params,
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
    train_as_of_date: str | None = None,
    eval_as_of_date: str | None = None,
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

        ground_truth_df = pd.read_sql(
            text("SELECT * FROM evaluation.eval_leakage_ground_truth"),
            conn,
        )

    ml_train_raw_df = load_ml_features(engine=engine, as_of_date=train_as_of_date)
    ml_eval_raw_df = (
        ml_train_raw_df
        if eval_as_of_date == train_as_of_date
        else load_ml_features(engine=engine, as_of_date=eval_as_of_date)
    )

    if ml_eval_raw_df.empty:
        ml_df = pd.DataFrame()
        refund_anomalies = pd.DataFrame()
    else:
        if persist_artifacts:
            artifact = train_and_save_model_artifact(
                ml_train_raw_df,
                artifact_path=DEFAULT_ARTIFACT_PATH,
                as_of_date=train_as_of_date,
            )
            ml_df = score_ml_features(ml_eval_raw_df, artifact_path=DEFAULT_ARTIFACT_PATH)
            saved_scores = persist_ml_scores_to_db(ml_df, engine=engine, as_of_date=eval_as_of_date)
            print(f"Saved artifact to {DEFAULT_ARTIFACT_PATH} and persisted {saved_scores} ML score rows.")
        else:
            # Fit strictly on ml_train_raw_df in memory; never fit on ml_eval_raw_df
            artifact = build_model_artifact(
                ml_train_raw_df,
                as_of_date=train_as_of_date,
            )
            ml_df = score_ml_features(ml_eval_raw_df, artifact_bundle=artifact)

        refund_anomalies = ml_df[is_flagged_refund_anomaly(ml_df)].copy()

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
                "model_version": str(row.get("model_version") or MODEL_VERSION),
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
                f"Recall={metrics['recall']:.3f} | "
                f"F1={metrics['f1']:.3f}"
            )

    if not ml_df.empty:
        detailed_ml = evaluate_ml_predictions(ml_df, ground_truth_df)
        print("\n=== DETAILED ML METRICS ===")
        for split_name, m in detailed_ml.items():
            print(f"{split_name}: {m}")


if __name__ == "__main__":
    run_deterministic_and_ml_detection(
        persist_alerts=True,
        persist_artifacts=True,
    )
