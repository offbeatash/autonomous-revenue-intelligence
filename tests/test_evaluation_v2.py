from pathlib import Path
from unittest.mock import patch

from src.agents.investigator import build_deterministic_report
from src.data_gen.generate_saas_data_v2 import generate_synthetic_dataset_v2
from src.evaluation.eval_v2 import (
    compute_grouped_bootstrap_ci,
    evaluate_seed_v2,
    run_multi_seed_evaluation_v2,
)


def test_payment_shortfall_positive_and_hard_negative():
    # Positive: partially_paid invoice with unpaid balance and no refund
    pos_ev = {
        "account_context": [{"company_name": "Shortfall Co", "segment": "SMB", "currency_code": "INR", "subscription_id": 1}],
        "invoices": [
            {
                "invoice_id": 1,
                "invoice_number": "INV-PS-1",
                "account_id": 1,
                "billing_period_start": "2026-09-01",
                "base_amount": 1000.0,
                "overage_amount": 0.0,
                "discount_amount": 0.0,
                "tax_amount": 180.0,
                "total_amount": 1180.0,
                "currency_code": "INR",
                "status": "partially_paid",
                "issued_at": "2026-09-30 06:00:00",
            }
        ],
        "invoice_lines": [],
        "usage_summary": [{"usage_days": 30, "peak_active_seats": 5, "total_api_calls": 10000, "failed_days": 0}],
        "refunds": [],
        "payments": [{"payment_id": 1, "invoice_id": 1, "amount_paid": 700.0, "status": "succeeded"}],
    }
    with patch("src.agents.investigator.get_account_billing_evidence", return_value=pos_ev):
        rep = build_deterministic_report("payment_shortfall", account_id=1, billing_month_start="2026-09-01")
    assert rep["estimated_exposure"] == 480.0
    assert rep["verification"]["passed"] is True

    # Hard negative: open invoice within net-30 payment schedule
    neg_ev = {**pos_ev, "invoices": [{**pos_ev["invoices"][0], "status": "open"}]}
    with patch("src.agents.investigator.get_account_billing_evidence", return_value=neg_ev):
        neg_rep = build_deterministic_report("payment_shortfall", account_id=1, billing_month_start="2026-09-01")
    assert neg_rep["estimated_exposure"] == 0.0


def test_grouped_bootstrap_ci_handles_small_and_valid_samples():
    small = [{"account_id": 1, "tp": 1, "fp": 0, "fn": 0, "tn": 4}]
    res_small = compute_grouped_bootstrap_ci(small, lambda u: 1.0)
    assert res_small["status"] == "insufficient_sample"
    assert res_small["ci_low"] is None

    valid = [
        {"account_id": i, "tp": 1 if i % 2 == 0 else 0, "fp": 0, "fn": 1 if i % 2 else 0, "tn": 3}
        for i in range(1, 10)
    ]
    res_valid = compute_grouped_bootstrap_ci(valid, lambda u: sum(x["tp"] for x in u) / max(1, sum(x["tp"] + x["fn"] for x in u)), n_boot=50)
    assert res_valid["status"] == "ok"
    assert 0.0 <= res_valid["ci_low"] <= res_valid["point"] <= res_valid["ci_high"] <= 1.0


def test_multi_seed_evaluation_v2_reproducible_and_no_llm_fallback(tmp_path: Path):
    ds = generate_synthetic_dataset_v2(num_accounts=12, seed=77)
    assert not ds.hard_negatives.empty
    assert "payment_shortfall" in set(ds.ground_truth["leak_type"].unique())

    r1 = evaluate_seed_v2(seed=101, num_accounts=12, split="test", use_llm=False)
    r2 = evaluate_seed_v2(seed=101, num_accounts=12, split="test", use_llm=False)
    assert r1["aggregate_metrics"] == r2["aggregate_metrics"]
    assert r1["llm_evaluation"]["status"] == "not_executed"
    assert r1["hard_negative_analysis"]["false_positives_on_hard_negatives"] == 0

    multi = run_multi_seed_evaluation_v2(seeds=(101, 202), num_accounts=12, output_dir=tmp_path, use_llm=False)
    assert (tmp_path / "eval_v2_results.json").exists()
    assert (tmp_path / "eval_v2_report.md").exists()
    assert multi["mean_precision"] > 0.0
