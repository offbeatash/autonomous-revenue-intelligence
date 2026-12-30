from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from src.monitoring.drift import (
    compute_ks_statistic,
    compute_psi,
    evaluate_feature_drift,
    persist_drift_reports_to_db,
)


def test_psi_and_ks_detect_distribution_shift():
    rng = np.random.default_rng(42)
    ref = rng.normal(100.0, 10.0, size=200)
    same = rng.normal(100.0, 10.0, size=200)
    shifted = rng.normal(160.0, 15.0, size=200)

    assert compute_psi(ref, same) < 0.15
    assert compute_psi(ref, shifted) > 0.30
    assert compute_ks_statistic(ref, shifted) > 0.50


def test_evaluate_feature_drift_thresholds_and_insufficient_sample():
    small = pd.DataFrame([{"refund_count": 0, "total_refund_amount": 0.0, "refund_to_billing_ratio": 0.0, "mom_billing_change_pct": 0.0, "invoice_count": 1}])
    res_small = evaluate_feature_drift(small, small)
    assert res_small["auto_retrain_triggered"] is False
    assert all(f["status"] == "insufficient_sample" for f in res_small["features"])

    rng = np.random.default_rng(7)
    ref_df = pd.DataFrame(
        {
            "refund_count": np.zeros(50),
            "total_refund_amount": rng.normal(100, 10, 50),
            "refund_to_billing_ratio": rng.uniform(0.0, 0.05, 50),
            "mom_billing_change_pct": rng.normal(0.0, 0.02, 50),
            "invoice_count": np.ones(50),
        }
    )
    cur_df = ref_df.copy()
    cur_df["refund_to_billing_ratio"] = rng.uniform(0.4, 0.8, 50)
    res = evaluate_feature_drift(ref_df, cur_df, currency_code="INR")
    assert res["overall_severity"] == "critical"

    mock_conn = MagicMock()
    mock_engine = MagicMock()
    mock_engine.begin.return_value.__enter__.return_value = mock_conn
    saved = persist_drift_reports_to_db(res, engine=mock_engine)
    assert saved == 5
