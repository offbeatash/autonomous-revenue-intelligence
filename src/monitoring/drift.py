"""Feature & score drift monitoring for per-currency Isolation Forest models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.agents.sql_tools import get_engine_cached
from src.detection.anomaly_detector import (
    FEATURE_COLS,
    FEATURE_SCHEMA_VERSION,
    MODEL_VERSION,
)


@dataclass(frozen=True)
class DriftThresholds:
    info_psi: float = 0.10
    warning_psi: float = 0.20
    critical_psi: float = 0.30
    ks_warning: float = 0.15
    ks_critical: float = 0.25


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using reference quantile bin edges."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(1, len(ref)), eps, None)
    cur_pct = np.clip(cur_counts / max(1, len(cur)), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (D) without external dependencies."""
    ref = np.sort(np.asarray(reference, dtype=float))
    cur = np.sort(np.asarray(current, dtype=float))
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    combined = np.sort(np.concatenate([ref, cur]))
    cdf_ref = np.searchsorted(ref, combined, side="right") / len(ref)
    cdf_cur = np.searchsorted(cur, combined, side="right") / len(cur)
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


def _summarize_distribution(arr: np.ndarray) -> dict:
    clean = arr[~np.isnan(arr)]
    if len(clean) == 0:
        return {"count": 0, "missing_rate": 1.0}
    return {
        "count": int(len(clean)),
        "missing_rate": round(float(np.isnan(arr).mean()), 4),
        "mean": round(float(np.mean(clean)), 4),
        "p50": round(float(np.quantile(clean, 0.50)), 4),
        "p95": round(float(np.quantile(clean, 0.95)), 4),
    }


def evaluate_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    currency_code: str = "INR",
    thresholds: DriftThresholds = DriftThresholds(),
    min_samples: int = 10,
) -> dict:
    """Evaluate feature, missing-rate, and score drift without triggering auto-retraining."""
    monitored_cols = list(FEATURE_COLS) + (
        ["anomaly_score"] if "anomaly_score" in reference_df.columns and "anomaly_score" in current_df.columns else []
    )

    features_report: list[dict] = []
    max_severity = "ok"
    sev_rank = {"ok": 0, "info": 1, "warning": 2, "critical": 3}

    for col in monitored_cols:
        ref_vals = pd.to_numeric(reference_df.get(col, pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float)
        cur_vals = pd.to_numeric(current_df.get(col, pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float)

        if len(ref_vals) < min_samples or len(cur_vals) < min_samples:
            psi = None
            ks = None
            severity = "info"
            status = "insufficient_sample"
        else:
            psi = round(compute_psi(ref_vals, cur_vals), 4)
            ks = round(compute_ks_statistic(ref_vals, cur_vals), 4)
            status = "ok"
            if psi >= thresholds.critical_psi or ks >= thresholds.ks_critical:
                severity = "critical"
            elif psi >= thresholds.warning_psi or ks >= thresholds.ks_warning:
                severity = "warning"
            elif psi >= thresholds.info_psi:
                severity = "info"
            else:
                severity = "ok"

        if sev_rank[severity] > sev_rank[max_severity]:
            max_severity = severity

        features_report.append(
            {
                "feature_name": col,
                "psi_score": psi,
                "ks_statistic": ks,
                "warning_threshold": thresholds.warning_psi,
                "critical_threshold": thresholds.critical_psi,
                "severity": severity,
                "status": status,
                "sample_size": int(len(cur_vals)),
                "reference_summary": _summarize_distribution(ref_vals),
                "current_summary": _summarize_distribution(cur_vals),
            }
        )

    return {
        "monitored_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "currency_code": currency_code,
        "overall_severity": max_severity,
        "auto_retrain_triggered": False,
        "features": features_report,
    }


def persist_drift_reports_to_db(drift_report: dict, engine=None) -> int:
    target_engine = engine or get_engine_cached(role="alert_writer")
    saved = 0
    with target_engine.begin() as conn:
        for feat in drift_report.get("features") or []:
            conn.execute(
                text(
                    """
                    INSERT INTO dbo.ml_drift_reports (
                        model_version, feature_schema_version, currency_code, feature_name,
                        psi_score, ks_statistic, ks_pvalue, warning_threshold, critical_threshold,
                        severity, sample_size, reference_summary_json, current_summary_json
                    ) VALUES (
                        :mver, :fver, :curr, :fname,
                        :psi, :ks, NULL, :wth, :cth,
                        :sev, :n, :rsum, :csum
                    )
                    """
                ),
                {
                    "mver": drift_report["model_version"],
                    "fver": drift_report["feature_schema_version"],
                    "curr": drift_report["currency_code"],
                    "fname": feat["feature_name"],
                    "psi": feat["psi_score"],
                    "ks": feat["ks_statistic"],
                    "wth": feat["warning_threshold"],
                    "cth": feat["critical_threshold"],
                    "sev": feat["severity"],
                    "n": feat["sample_size"],
                    "rsum": json.dumps(feat["reference_summary"]),
                    "csum": json.dumps(feat["current_summary"]),
                },
            )
            saved += 1
    return saved
