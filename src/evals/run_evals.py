import json
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.agents.investigator import SINGLE_LEAK_TYPES, build_deterministic_report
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

    # Group ground-truth rows by investigation unit: (account_id, billing_month_start)
    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for _, row in gt_df.iterrows():
        scenario_key = str(row["scenario_key"])
        yyyymm = scenario_key.rsplit("_", 1)[-1]
        billing_month_start = f"{yyyymm[:4]}-{yyyymm[4:6]}-01"
        account_id = int(row["account_id"])
        grouped[(account_id, billing_month_start)].append(
            {
                "leak_id": int(row["leak_id"]),
                "scenario_key": scenario_key,
                "leak_type": str(row["leak_type"]),
                "expected_loss_amount": float(row["expected_loss_amount"]),
            }
        )

    cases = []
    latencies_ms = []
    evidence_hits = 0
    tp_types = 0
    fp_types = 0
    fn_types = 0
    exact_set_matches = 0
    single_leak_errors = []
    stacked_leak_errors = []
    component_errors = []

    for (account_id, billing_month_start), gt_items in sorted(grouped.items()):
        t0 = time.perf_counter()
        # F04 fix: run blind with leak_type="all" instead of passing ground-truth leak_type
        report = build_deterministic_report(
            leak_type="all",
            account_id=account_id,
            billing_month_start=billing_month_start,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        has_evidence = len(report.get("evidence_findings", [])) > 0
        if has_evidence:
            evidence_hits += 1

        breakdown = report.get("exposure_breakdown_inr") or {}
        predicted_types = {
            lt for lt in SINGLE_LEAK_TYPES if float(breakdown.get(lt, 0.0)) > 0.0
        }
        actual_types = {item["leak_type"] for item in gt_items}

        tp_types += len(predicted_types & actual_types)
        fp_types += len(predicted_types - actual_types)
        fn_types += len(actual_types - predicted_types)
        if predicted_types == actual_types:
            exact_set_matches += 1

        # F05 fix: compare account-month totals on the same unit, and keep single vs stacked separate
        expected_total = sum(item["expected_loss_amount"] for item in gt_items)
        est_total = float(report.get("estimated_exposure_inr", 0.0))
        unit_abs_err = abs(est_total - expected_total)

        is_stacked = len(gt_items) > 1
        if is_stacked:
            stacked_leak_errors.append(unit_abs_err)
        else:
            single_leak_errors.append(unit_abs_err)

        gt_by_type: dict[str, float] = defaultdict(float)
        for item in gt_items:
            gt_by_type[item["leak_type"]] += item["expected_loss_amount"]
        for lt, exp_lt in gt_by_type.items():
            pred_lt = float(breakdown.get(lt, 0.0))
            component_errors.append(abs(pred_lt - exp_lt))

        cases.append(
            {
                "account_id": account_id,
                "billing_month_start": billing_month_start,
                "scenario_keys": [item["scenario_key"] for item in gt_items],
                "is_stacked": is_stacked,
                "actual_leak_types": sorted(actual_types),
                "predicted_leak_types": sorted(predicted_types),
                "expected_loss_inr": round(expected_total, 2),
                "estimated_loss_inr": round(est_total, 2),
                "abs_error_inr": round(unit_abs_err, 2),
                "has_evidence": has_evidence,
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    total_units = max(1, len(cases))
    lat_series = pd.Series(latencies_ms) if latencies_ms else pd.Series([0.0])
    type_precision = tp_types / (tp_types + fp_types) if (tp_types + fp_types) else 0.0
    type_recall = tp_types / (tp_types + fn_types) if (tp_types + fn_types) else 0.0
    type_f1 = (
        2 * type_precision * type_recall / (type_precision + type_recall)
        if (type_precision + type_recall)
        else 0.0
    )
    all_unit_errors = single_leak_errors + stacked_leak_errors

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "raw_ground_truth_rows": len(gt_df),
        "total_cases": len(cases),
        "single_leak_cases": len(single_leak_errors),
        "stacked_leak_cases": len(stacked_leak_errors),
        "evidence_coverage_rate": round(evidence_hits / total_units, 4),
        "blind_type_classification": {
            "exact_set_match_rate": round(exact_set_matches / total_units, 4),
            "precision": round(type_precision, 4),
            "recall": round(type_recall, 4),
            "f1": round(type_f1, 4),
        },
        "mae_inr": {
            "single_leak_mae": round(statistics.mean(single_leak_errors), 2) if single_leak_errors else 0.0,
            "stacked_leak_mae": round(statistics.mean(stacked_leak_errors), 2) if stacked_leak_errors else 0.0,
            "overall_unit_mae": round(statistics.mean(all_unit_errors), 2) if all_unit_errors else 0.0,
            "per_leak_component_mae": round(statistics.mean(component_errors), 2) if component_errors else 0.0,
        },
        "p50_latency_ms": round(float(lat_series.quantile(0.50)), 2),
        "p95_latency_ms": round(float(lat_series.quantile(0.95)), 2),
        "cases": cases,
    }

    Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = run_evaluation_suite(split="test", output_path="eval_results.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    