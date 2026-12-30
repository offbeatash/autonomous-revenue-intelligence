"""
Reproducible Evaluation V2 Harness:
- Evaluates deterministic rules (5 leak categories) + hard-negative false positives
- Supports multiple fresh seeds and distribution-shift mode
- Computes account-grouped 95% bootstrap confidence intervals
- Separates detection quality, evidence quality, and optional LLM reasoning quality
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.agents.investigator import SINGLE_LEAK_TYPES, build_deterministic_report
from src.data_gen.generate_saas_data_v2 import GeneratedDatasetV2, generate_synthetic_dataset_v2


def _build_in_memory_evidence(ds: GeneratedDatasetV2, account_id: int, billing_month_start: str) -> dict:
    bms_date = pd.Timestamp(billing_month_start).date()
    acct = ds.accounts[ds.accounts["account_id"] == account_id].iloc[0].to_dict()
    sub = ds.subscriptions[ds.subscriptions["account_id"] == account_id].iloc[0].to_dict()
    acct_ctx = {**acct, **sub}

    invs = ds.invoices[
        (ds.invoices["account_id"] == account_id)
        & (ds.invoices["billing_period_start"].apply(lambda d: pd.Timestamp(d).date().replace(day=1)) == bms_date)
    ]
    inv_ids = set(invs["invoice_id"].tolist())
    lines = ds.invoice_lines[ds.invoice_lines["invoice_id"].isin(inv_ids)]
    pays = ds.payments[ds.payments["invoice_id"].isin(inv_ids)]
    refs = ds.refunds[ds.refunds["invoice_id"].isin(inv_ids)]

    m_end = (pd.Timestamp(bms_date) + pd.offsets.MonthEnd(0)).date()
    usage_rows = ds.usage_events[
        (ds.usage_events["account_id"] == account_id)
        & (ds.usage_events["event_date"] >= bms_date)
        & (ds.usage_events["event_date"] <= m_end)
    ]
    usage_summary = [
        {
            "usage_days": int(len(usage_rows)),
            "peak_active_seats": int(usage_rows["active_seats"].max()) if not usage_rows.empty else 0,
            "total_api_calls": int(usage_rows["api_calls_count"].sum()) if not usage_rows.empty else 0,
            "failed_days": int((usage_rows["ingestion_status"] != "processed").sum()) if not usage_rows.empty else 0,
        }
    ]
    return {
        "account_context": [acct_ctx],
        "invoices": invs.to_dict(orient="records"),
        "invoice_lines": lines.to_dict(orient="records"),
        "usage_summary": usage_summary,
        "refunds": refs.to_dict(orient="records"),
        "payments": pays.to_dict(orient="records"),
    }


def compute_grouped_bootstrap_ci(
    unit_records: list[dict],
    metric_fn,
    n_boot: int = 500,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, object]:
    """Account-grouped bootstrap CI preserving intra-account temporal correlation."""
    point = float(metric_fn(unit_records))
    by_acct: dict[int, list[dict]] = defaultdict(list)
    for r in unit_records:
        by_acct[int(r["account_id"])].append(r)

    acct_ids = sorted(by_acct.keys())
    if len(acct_ids) < 3 or len(unit_records) < 5:
        return {
            "point": round(point, 4),
            "ci_low": None,
            "ci_high": None,
            "confidence_level": confidence,
            "bootstrap_unit": "account_id",
            "status": "insufficient_sample",
        }

    rng = np.random.default_rng(seed)
    boot_vals = []
    for _ in range(n_boot):
        sampled_accts = rng.choice(acct_ids, size=len(acct_ids), replace=True)
        sample = [rec for aid in sampled_accts for rec in by_acct[int(aid)]]
        boot_vals.append(float(metric_fn(sample)))

    alpha = (1.0 - confidence) / 2.0
    low = float(np.quantile(boot_vals, alpha))
    high = float(np.quantile(boot_vals, 1.0 - alpha))
    return {
        "point": round(point, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "confidence_level": confidence,
        "bootstrap_unit": "account_id",
        "status": "ok",
    }


def _prf_from_units(units: list[dict]) -> tuple[float, float, float, float]:
    tp = sum(u["tp"] for u in units)
    fp = sum(u["fp"] for u in units)
    fn = sum(u["fn"] for u in units)
    tn = sum(u["tn"] for u in units)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return prec, rec, f1, fpr


def evaluate_seed_v2(
    seed: int = 1042,
    num_accounts: int = 20,
    split: str = "test",
    distribution_shift: bool = False,
    use_llm: bool = False,
) -> dict:
    ds = generate_synthetic_dataset_v2(
        num_accounts=num_accounts,
        seed=seed,
        distribution_shift=distribution_shift,
    )
    eval_gt = ds.ground_truth[ds.ground_truth["evaluation_split"] == split]

    gt_by_unit: dict[tuple[int, str], set[str]] = defaultdict(set)
    for _, row in eval_gt.iterrows():
        yyyymm = str(row["scenario_key"]).rsplit("_", 1)[-1]
        bms = f"{yyyymm[:4]}-{yyyymm[4:6]}-01"
        gt_by_unit[(int(row["account_id"]), bms)].add(str(row["leak_type"]))

    hn_units: dict[tuple[int, str], dict] = {}
    for _, row in ds.hard_negatives.iterrows():
        hn_units[(int(row["account_id"]), str(row["billing_month_start"])[:10])] = row.to_dict()

    # Evaluate all account-months in the target split
    split_months = sorted(
        {
            pd.Timestamp(d).date().replace(day=1).isoformat()
            for d in ds.invoices["billing_period_start"]
            if (
                (split == "test" and pd.Timestamp(d) >= pd.Timestamp("2026-09-01"))
                or (split == "validation" and pd.Timestamp("2026-07-01") <= pd.Timestamp(d) < pd.Timestamp("2026-09-01"))
                or (split == "train" and pd.Timestamp(d) < pd.Timestamp("2026-07-01"))
            )
        }
    )

    prev_disable = os.environ.get("DISABLE_NARRATIVE_LLM")
    if not use_llm:
        os.environ["DISABLE_NARRATIVE_LLM"] = "1"

    unit_records: list[dict] = []
    per_category_counts: dict[str, dict[str, int]] = {
        lt: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for lt in SINGLE_LEAK_TYPES
    }
    hn_false_positives: list[dict] = []
    llm_grounded_count = 0
    llm_executed_count = 0

    try:
        for aid in sorted(ds.accounts["account_id"].tolist()):
            for bms in split_months:
                ev = _build_in_memory_evidence(ds, int(aid), bms)
                with patch("src.agents.investigator.get_account_billing_evidence", return_value=ev):
                    report = build_deterministic_report("all", account_id=int(aid), billing_month_start=bms)

                if report.get("multi_currency") and report.get("currency_summaries"):
                    pred_types: set[str] = set()
                    for c_rep in report["currency_summaries"].values():
                        bd = c_rep.get("exposure_breakdown") or {}
                        pred_types |= {lt for lt in SINGLE_LEAK_TYPES if float(bd.get(lt, 0.0)) > 0.0}
                else:
                    bd = report.get("exposure_breakdown") or {}
                    pred_types = {lt for lt in SINGLE_LEAK_TYPES if float(bd.get(lt, 0.0)) > 0.0}

                actual_types = gt_by_unit.get((int(aid), bms), set())
                tp = len(pred_types & actual_types)
                fp = len(pred_types - actual_types)
                fn = len(actual_types - pred_types)
                tn = len(set(SINGLE_LEAK_TYPES) - (pred_types | actual_types))

                for lt in SINGLE_LEAK_TYPES:
                    in_pred = lt in pred_types
                    in_act = lt in actual_types
                    if in_pred and in_act:
                        per_category_counts[lt]["tp"] += 1
                    elif in_pred and not in_act:
                        per_category_counts[lt]["fp"] += 1
                    elif not in_pred and in_act:
                        per_category_counts[lt]["fn"] += 1
                    else:
                        per_category_counts[lt]["tn"] += 1

                if (int(aid), bms) in hn_units and fp > 0:
                    hn_false_positives.append(
                        {"scenario": hn_units[(int(aid), bms)], "predicted": sorted(pred_types)}
                    )

                prov = report.get("narrative_provenance") or {}
                if not prov.get("fallback_used", True):
                    llm_executed_count += 1
                    if prov.get("grounded", False):
                        llm_grounded_count += 1

                unit_records.append(
                    {"account_id": int(aid), "billing_month": bms, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
                )
    finally:
        if prev_disable is None:
            os.environ.pop("DISABLE_NARRATIVE_LLM", None)
        else:
            os.environ["DISABLE_NARRATIVE_LLM"] = prev_disable

    ci_precision = compute_grouped_bootstrap_ci(unit_records, lambda u: _prf_from_units(u)[0], seed=seed)
    ci_recall = compute_grouped_bootstrap_ci(unit_records, lambda u: _prf_from_units(u)[1], seed=seed)
    ci_f1 = compute_grouped_bootstrap_ci(unit_records, lambda u: _prf_from_units(u)[2], seed=seed)
    ci_fpr = compute_grouped_bootstrap_ci(unit_records, lambda u: _prf_from_units(u)[3], seed=seed)

    llm_status = (
        "not_executed"
        if (not use_llm or not os.getenv("GROQ_API_KEY", "").strip())
        else "executed"
    )

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_config": {
            "seed": seed,
            "num_accounts": num_accounts,
            "split": split,
            "distribution_shift": distribution_shift,
            "total_units": len(unit_records),
            "positive_cases": int(len(eval_gt)),
            "hard_negatives_in_dataset": int(len(ds.hard_negatives)),
        },
        "aggregate_metrics": {
            "precision": ci_precision,
            "recall": ci_recall,
            "f1": ci_f1,
            "false_positive_rate": ci_fpr,
        },
        "per_category_metrics": per_category_counts,
        "hard_negative_analysis": {
            "total_hard_negatives": int(len(hn_units)),
            "false_positives_on_hard_negatives": len(hn_false_positives),
            "details": hn_false_positives,
        },
        "llm_evaluation": {
            "status": llm_status,
            "executed_calls": llm_executed_count,
            "grounded_calls": llm_grounded_count,
        },
    }


def run_multi_seed_evaluation_v2(
    seeds: tuple[int, ...] = (101, 202, 303),
    num_accounts: int = 20,
    split: str = "test",
    output_dir: Path = Path("reports/evaluation/v2"),
    use_llm: bool = False,
) -> dict:
    per_seed = [
        evaluate_seed_v2(seed=s, num_accounts=num_accounts, split=split, use_llm=use_llm)
        for s in seeds
    ]
    precisions = [r["aggregate_metrics"]["precision"]["point"] for r in per_seed]
    recalls = [r["aggregate_metrics"]["recall"]["point"] for r in per_seed]
    f1s = [r["aggregate_metrics"]["f1"]["point"] for r in per_seed]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(seeds),
        "split": split,
        "num_accounts": num_accounts,
        "mean_precision": round(float(np.mean(precisions)), 4),
        "mean_recall": round(float(np.mean(recalls)), 4),
        "mean_f1": round(float(np.mean(f1s)), 4),
        "disclaimer": "Synthetic benchmark metrics reflect planted scenarios only and do not prove real-world production accuracy.",
        "per_seed": per_seed,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_v2_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_lines = [
        "# Evaluation V2 Summary (Synthetic Benchmark)",
        "",
        f"- **Generated:** {report['generated_at_utc']}",
        f"- **Seeds:** {list(seeds)} | **Split:** `{split}` | **Accounts/seed:** {num_accounts}",
        f"- **Mean Precision:** {report['mean_precision']} | **Mean Recall:** {report['mean_recall']} | **Mean F1:** {report['mean_f1']}",
        "",
        f"> {report['disclaimer']}",
    ]
    (output_dir / "eval_v2_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report
