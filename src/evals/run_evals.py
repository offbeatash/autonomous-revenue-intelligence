from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

import pandas as pd
from sqlalchemy import text

from src.agents.investigator import SINGLE_LEAK_TYPES, build_deterministic_report
from src.agents.sql_tools import get_engine_cached

SQL_LEAK_TYPES = (
    "underbilling_overage",
    "expired_discount_applied",
    "duplicate_invoice_charge",
    "payment_shortfall",
)
ML_LEAK_TYPES = ("anomalous_refund_spike",)


def _month_in_split(billing_month_start: str, split: str) -> bool:
    m = pd.Timestamp(billing_month_start)
    if split == "train":
        return m < pd.Timestamp("2026-07-01")
    if split == "validation":
        return pd.Timestamp("2026-07-01") <= m < pd.Timestamp("2026-09-01")
    if split == "test":
        return m >= pd.Timestamp("2026-09-01")
    raise ValueError(f"Unsupported split: {split}")


def _check_evidence_quality(leak_type: str, report: dict) -> tuple[bool, bool]:
    """
    Returns (is_relevant, is_complete):
    - is_relevant: findings match expected domain evidence for predicted/actual leak types.
    - is_complete: report includes required reconciliation & completeness structure and non-empty findings when leaks exist.
    """
    findings = report.get("evidence_findings") or []
    has_recon = isinstance(report.get("reconciliation"), dict)
    has_usage_flag = "usage_complete" in report
    is_complete = has_recon and has_usage_flag

    if not findings:
        return True, is_complete

    joined = " ".join(str(f) for f in findings).lower()
    expected_tokens = {
        "underbilling_overage": ("overage", "seats", "api"),
        "expired_discount_applied": ("discount", "expired"),
        "duplicate_invoice_charge": ("multiple invoices", "invoice"),
        "anomalous_refund_spike": ("refund",),
    }

    active_types = [lt for lt in SINGLE_LEAK_TYPES if lt in joined]
    if leak_type in expected_tokens:
        tokens = expected_tokens[leak_type]
        is_relevant = any(tok in joined for tok in tokens)
        is_complete = is_complete and len(findings) >= 1
        return is_relevant, is_complete

    if active_types:
        is_relevant = all(
            any(tok in joined for tok in expected_tokens[lt]) for lt in active_types
        )
        return is_relevant, is_complete

    return True, is_complete


def _run_evaluation_suite_impl(
    split: str = "test",
    output_path: str = "eval_results.json",
    include_negatives: bool = True,
) -> dict:
    engine = get_engine_cached(role="admin")

    gt_query = text("""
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

    periods_query = text("""
        SELECT DISTINCT
            account_id,
            CONVERT(VARCHAR(10), billing_period_start, 23) AS billing_month_start
        FROM dbo.invoices
        WHERE status NOT IN ('void')
    """)

    with engine.connect() as conn:
        gt_df = pd.read_sql(gt_query, conn, params={"split": split})
        periods_df = pd.read_sql(periods_query, conn) if include_negatives else pd.DataFrame()

    grouped_gt: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for _, row in gt_df.iterrows():
        scenario_key = str(row["scenario_key"])
        yyyymm = scenario_key.rsplit("_", 1)[-1]
        billing_month_start = f"{yyyymm[:4]}-{yyyymm[4:6]}-01"
        if not _month_in_split(billing_month_start, split):
            continue
        account_id = int(row["account_id"])
        grouped_gt[(account_id, billing_month_start)].append(
            {
                "leak_id": int(row["leak_id"]),
                "scenario_key": scenario_key,
                "leak_type": str(row["leak_type"]),
                "expected_loss_amount": float(row["expected_loss_amount"]),
            }
        )

    candidate_units: set[tuple[int, str]] = set(grouped_gt.keys())
    if include_negatives and not periods_df.empty:
        for _, prow in periods_df.iterrows():
            bms = str(prow["billing_month_start"])[:10]
            if _month_in_split(bms, split):
                candidate_units.add((int(prow["account_id"]), bms))

    cases = []
    latencies_ms = []
    relevant_hits = 0
    complete_hits = 0

    tp_types = 0
    fp_types = 0
    fn_types = 0
    tn_unit_types = 0
    exact_set_matches = 0

    sql_tp = 0
    sql_fp = 0
    sql_fn = 0
    ml_tp = 0
    ml_fp = 0
    ml_fn = 0

    single_leak_errors = []
    stacked_leak_errors = []
    component_errors = []
    false_positive_exposures = []

    sorted_units = sorted(candidate_units)
    for idx, (account_id, billing_month_start) in enumerate(sorted_units, start=1):
        if idx % 100 == 0 or idx == len(sorted_units):
            print(f"Evaluated {idx}/{len(sorted_units)} account-months...")

        gt_items = grouped_gt.get((account_id, billing_month_start), [])
        t0 = time.perf_counter()
        report = build_deterministic_report(
            leak_type="all",
            account_id=account_id,
            billing_month_start=billing_month_start,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        is_rel, is_comp = _check_evidence_quality("all", report)
        if is_rel:
            relevant_hits += 1
        if is_comp:
            complete_hits += 1

        breakdown = report.get("exposure_breakdown") or report.get("exposure_breakdown_inr") or {}
        predicted_types = {
            lt for lt in SINGLE_LEAK_TYPES if float(breakdown.get(lt, 0.0)) > 0.0
        }
        actual_types = {item["leak_type"] for item in gt_items}

        tp_set = predicted_types & actual_types
        fp_set = predicted_types - actual_types
        fn_set = actual_types - predicted_types
        tn_set = set(SINGLE_LEAK_TYPES) - (predicted_types | actual_types)

        tp_types += len(tp_set)
        fp_types += len(fp_set)
        fn_types += len(fn_set)
        tn_unit_types += len(tn_set)

        sql_tp += len(tp_set & set(SQL_LEAK_TYPES))
        sql_fp += len(fp_set & set(SQL_LEAK_TYPES))
        sql_fn += len(fn_set & set(SQL_LEAK_TYPES))

        ml_tp += len(tp_set & set(ML_LEAK_TYPES))
        ml_fp += len(fp_set & set(ML_LEAK_TYPES))
        ml_fn += len(fn_set & set(ML_LEAK_TYPES))

        for fp_lt in fp_set:
            false_positive_exposures.append(float(breakdown.get(fp_lt, 0.0)))

        if predicted_types == actual_types:
            exact_set_matches += 1

        expected_total = sum(item["expected_loss_amount"] for item in gt_items)
        est_total = float(report.get("estimated_exposure", report.get("estimated_exposure_inr", 0.0)))
        unit_abs_err = abs(est_total - expected_total)

        is_stacked = len(gt_items) > 1
        if gt_items:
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
                "is_positive_unit": len(gt_items) > 0,
                "scenario_keys": [item["scenario_key"] for item in gt_items],
                "is_stacked": is_stacked,
                "actual_leak_types": sorted(actual_types),
                "predicted_leak_types": sorted(predicted_types),
                "false_positive_leak_types": sorted(fp_set),
                "expected_loss": round(expected_total, 2),
                "estimated_loss": round(est_total, 2),
                "abs_error": round(unit_abs_err, 2),
                "evidence_relevant": is_rel,
                "evidence_complete": is_comp,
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
    false_positive_rate = fp_types / (fp_types + tn_unit_types) if (fp_types + tn_unit_types) else 0.0

    sql_precision = sql_tp / (sql_tp + sql_fp) if (sql_tp + sql_fp) else 0.0
    sql_recall = sql_tp / (sql_tp + sql_fn) if (sql_tp + sql_fn) else 0.0
    ml_precision = ml_tp / (ml_tp + ml_fp) if (ml_tp + ml_fp) else 0.0
    ml_recall = ml_tp / (ml_tp + ml_fn) if (ml_tp + ml_fn) else 0.0

    positive_unit_errors = single_leak_errors + stacked_leak_errors
    all_unit_abs_errors = [c["abs_error"] for c in cases]

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "include_negatives": include_negatives,
        "raw_ground_truth_rows": len(gt_df),
        "total_evaluated_units": len(cases),
        "positive_units": len(grouped_gt),
        "negative_units": max(0, len(cases) - len(grouped_gt)),
        "single_leak_cases": len(single_leak_errors),
        "stacked_leak_cases": len(stacked_leak_errors),
        "evidence_relevance_rate": round(relevant_hits / total_units, 4),
        "evidence_completeness_rate": round(complete_hits / total_units, 4),
        "blind_type_classification": {
            "exact_set_match_rate": round(exact_set_matches / total_units, 4),
            "precision": round(type_precision, 4),
            "recall": round(type_recall, 4),
            "f1": round(type_f1, 4),
            "false_positive_rate": round(false_positive_rate, 4),
            "tp": tp_types,
            "fp": fp_types,
            "fn": fn_types,
            "tn": tn_unit_types,
        },
        "separated_benchmarks": {
            "deterministic_sql": {
                "tp": sql_tp,
                "fp": sql_fp,
                "fn": sql_fn,
                "precision": round(sql_precision, 4),
                "recall": round(sql_recall, 4),
            },
            "out_of_sample_ml": {
                "tp": ml_tp,
                "fp": ml_fp,
                "fn": ml_fn,
                "precision": round(ml_precision, 4),
                "recall": round(ml_recall, 4),
            },
        },
        "mae": {
            "single_leak_mae": round(statistics.mean(single_leak_errors), 2) if single_leak_errors else 0.0,
            "stacked_leak_mae": round(statistics.mean(stacked_leak_errors), 2) if stacked_leak_errors else 0.0,
            "positive_unit_mae": round(statistics.mean(positive_unit_errors), 2) if positive_unit_errors else 0.0,
            "all_units_mae": round(statistics.mean(all_unit_abs_errors), 2) if all_unit_abs_errors else 0.0,
            "per_leak_component_mae": round(statistics.mean(component_errors), 2) if component_errors else 0.0,
            "mean_false_positive_exposure": round(statistics.mean(false_positive_exposures), 2) if false_positive_exposures else 0.0,
        },
        "p50_latency_ms": round(float(lat_series.quantile(0.50)), 2),
        "p95_latency_ms": round(float(lat_series.quantile(0.95)), 2),
        "cases": cases,
    }

    Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_evaluation_suite(
    split: str = "test",
    output_path: str = "eval_results.json",
    include_negatives: bool = True,
    use_llm: bool = False,
) -> dict:
    prev_disable_llm = os.environ.get("DISABLE_NARRATIVE_LLM")
    if not use_llm:
        os.environ["DISABLE_NARRATIVE_LLM"] = "1"
    try:
        return _run_evaluation_suite_impl(
            split=split,
            output_path=output_path,
            include_negatives=include_negatives,
        )
    finally:
        if prev_disable_llm is None:
            os.environ.pop("DISABLE_NARRATIVE_LLM", None)
        else:
            os.environ["DISABLE_NARRATIVE_LLM"] = prev_disable_llm


if __name__ == "__main__":
    summary = run_evaluation_suite(
        split="test",
        output_path="eval_results.json",
        include_negatives=True,
        use_llm=False,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))