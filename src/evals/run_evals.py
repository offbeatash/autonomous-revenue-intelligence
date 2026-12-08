import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.agents.investigator import build_deterministic_report
from src.detection.anomaly_detector import get_engine


def run_evaluation_suite(split: str = "test", output_path: str = "eval_results.json") -> dict:
    engine = get_engine(readonly=False)
    query = text("""
        SELECT
            leak_id,
            scenario_key,
            leak_type,
            account_id,
            invoice_id,
            expected_loss_amount,
            severity,
            evaluation_split
        FROM evaluation.eval_leakage_ground_truth
        WHERE evaluation_split = :split
        ORDER BY leak_id ASC
    """)
    with engine.connect() as conn:
        gt_df = pd.read_sql(query, conn, params={"split": split})

    results = []
    latencies_ms = []
    type_hits = 0
    evidence_hits = 0
    abs_errors = []

    for _, row in gt_df.iterrows():
        scenario_key = str(row["scenario_key"])
        yyyymm = scenario_key.rsplit("_", 1)[-1]
        billing_month_start = f"{yyyymm[:4]}-{yyyymm[4:6]}-01"
        leak_type = str(row["leak_type"])
        account_id = int(row["account_id"])
        expected_loss = float(row["expected_loss_amount"])

        t0 = time.perf_counter()
        report = build_deterministic_report(
            leak_type=leak_type,
            account_id=account_id,
            billing_month_start=billing_month_start,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        has_evidence = len(report.get("evidence_findings", [])) > 0
        type_match = report.get("leak_type") == leak_type
        est_loss = float(report.get("estimated_exposure_inr", 0.0))
        abs_err = abs(est_loss - expected_loss)

        if type_match:
            type_hits += 1
        if has_evidence:
            evidence_hits += 1
        abs_errors.append(abs_err)

        results.append(
            {
                "scenario_key": scenario_key,
                "leak_type": leak_type,
                "account_id": account_id,
                "billing_month_start": billing_month_start,
                "expected_loss_inr": round(expected_loss, 2),
                "estimated_loss_inr": round(est_loss, 2),
                "abs_error_inr": round(abs_err, 2),
                "has_evidence": has_evidence,
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    total = max(1, len(results))
    lat_series = pd.Series(latencies_ms) if latencies_ms else pd.Series([0.0])
    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "total_cases": len(results),
        "evidence_coverage_rate": round(evidence_hits / total, 4),
        "leak_type_accuracy": round(type_hits / total, 4),
        "mae_inr": round(float(pd.Series(abs_errors).mean()) if abs_errors else 0.0, 2),
        "p50_latency_ms": round(float(lat_series.quantile(0.50)), 2),
        "p95_latency_ms": round(float(lat_series.quantile(0.95)), 2),
        "cases": results,
    }

    Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = run_evaluation_suite(split="test", output_path="eval_results.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))