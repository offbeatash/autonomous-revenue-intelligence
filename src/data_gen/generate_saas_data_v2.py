"""Reproducible multi-currency synthetic SaaS dataset generator (v2)."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
import random

import numpy as np
import pandas as pd

DEFAULT_SEED = 1042

PLANS_V2 = [
    {
        "plan_id": 1,
        "plan_name": "Starter",
        "base_monthly_price": Decimal("4999.0000"),
        "included_seats": 10,
        "extra_seat_price": Decimal("400.0000"),
        "included_api_calls": 100_000,
        "overage_rate_per_1k": Decimal("25.0000"),
        "currency_code": "INR",
    },
    {
        "plan_id": 2,
        "plan_name": "Growth",
        "base_monthly_price": Decimal("14999.0000"),
        "included_seats": 25,
        "extra_seat_price": Decimal("350.0000"),
        "included_api_calls": 500_000,
        "overage_rate_per_1k": Decimal("20.0000"),
        "currency_code": "INR",
    },
    {
        "plan_id": 3,
        "plan_name": "Enterprise_USD",
        "base_monthly_price": Decimal("999.0000"),
        "included_seats": 50,
        "extra_seat_price": Decimal("15.0000"),
        "included_api_calls": 2_000_000,
        "overage_rate_per_1k": Decimal("1.5000"),
        "currency_code": "USD",
    },
]


def _q4(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def _split_for_month(m_start: date) -> str:
    if m_start < date(2026, 7, 1):
        return "train"
    if m_start < date(2026, 9, 1):
        return "validation"
    return "test"


@dataclass
class GeneratedDatasetV2:
    plans: pd.DataFrame
    accounts: pd.DataFrame
    subscriptions: pd.DataFrame
    subscription_status_history: pd.DataFrame
    usage_events: pd.DataFrame
    usage_ingestion_history: pd.DataFrame
    invoices: pd.DataFrame
    invoice_lines: pd.DataFrame
    payments: pd.DataFrame
    refunds: pd.DataFrame
    ground_truth: pd.DataFrame
    hard_negatives: pd.DataFrame


def validate_no_ground_truth_leakage(
    feature_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame,
) -> None:
    """Ensure ground-truth or generator-only columns are never present in ML features."""
    forbidden_cols = {
        "scenario_key",
        "leak_id",
        "leak_type",
        "expected_loss_amount",
        "root_cause_description",
        "evaluation_split",
        "is_hard_negative",
        "planted_anomaly",
    }
    overlap = forbidden_cols & set(feature_df.columns)
    if overlap:
        raise ValueError(f"Ground-truth leakage detected in feature columns: {sorted(overlap)}")

    if not ground_truth_df.empty and "billing_month" in feature_df.columns:
        gt_splits = set(ground_truth_df["evaluation_split"].unique())
        if not gt_splits.issubset({"train", "validation", "test"}):
            raise ValueError(f"Unexpected evaluation_split values: {gt_splits}")


def generate_synthetic_dataset_v2(
    num_accounts: int = 30,
    seed: int = DEFAULT_SEED,
    distribution_shift: bool = False,
) -> GeneratedDatasetV2:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    months = [date(2025, 11, 1) + pd.DateOffset(months=i) for i in range(12)]
    month_dates = [m.date() for m in months]

    accounts_rows = []
    sub_rows = []
    sub_hist_rows = []
    usage_rows = []
    usage_hist_rows = []
    invoice_rows = []
    line_rows = []
    payment_rows = []
    refund_rows = []
    gt_rows = []
    hn_rows = []

    inv_seq = 1
    line_seq = 1
    pay_seq = 1
    ref_seq = 1
    ev_seq = 1

    def _add_invoice_and_payment(
        aid: int,
        sub_id: int,
        m_start: date,
        m_end: date,
        base_amt: Decimal,
        overage_amt: Decimal,
        disc_amt: Decimal,
        tax_rate: Decimal,
        currency: str,
        issued_at: datetime,
        paid_delay_hours: int = 12,
    ) -> tuple[int, int, Decimal]:
        nonlocal inv_seq, line_seq, pay_seq
        tax_amt = _q4((base_amt + overage_amt - disc_amt) * tax_rate)
        total_amt = _q4(base_amt + overage_amt + tax_amt - disc_amt)
        inv_id = inv_seq
        inv_seq += 1
        invoice_rows.append(
            {
                "invoice_id": inv_id,
                "invoice_number": f"INV-{m_start.strftime('%Y%m')}-{inv_id:05d}",
                "account_id": aid,
                "subscription_id": sub_id,
                "billing_period_start": m_start,
                "billing_period_end": m_end,
                "base_amount": base_amt,
                "overage_amount": overage_amt,
                "discount_amount": disc_amt,
                "tax_rate": tax_rate,
                "tax_amount": tax_amt,
                "total_amount": total_amt,
                "currency_code": currency,
                "status": "paid",
                "issued_at": issued_at,
            }
        )
        line_rows.append(
            {
                "line_id": line_seq,
                "invoice_id": inv_id,
                "account_id": aid,
                "line_type": "base_subscription",
                "description": "Monthly subscription base fee",
                "quantity": Decimal("1.0000"),
                "unit_price": base_amt,
                "line_amount": base_amt,
                "currency_code": currency,
            }
        )
        line_seq += 1
        pay_id = pay_seq
        pay_seq += 1
        payment_rows.append(
            {
                "payment_id": pay_id,
                "invoice_id": inv_id,
                "account_id": aid,
                "amount_paid": total_amt,
                "currency_code": currency,
                "payment_method": "card",
                "status": "succeeded",
                "paid_at": issued_at + timedelta(hours=paid_delay_hours),
            }
        )
        return inv_id, pay_id, total_amt

    for aid in range(1, num_accounts + 1):
        is_usd = (aid % 5 == 0)
        plan = PLANS_V2[2] if is_usd else PLANS_V2[aid % 2]
        segment = "Enterprise" if is_usd else ("Mid-Market" if aid % 2 == 0 else "SMB")
        currency = plan["currency_code"]

        accounts_rows.append(
            {
                "account_id": aid,
                "company_name": f"SaaS Account {aid:03d}",
                "segment": segment,
                "country": "US" if is_usd else "IN",
                "status": "active",
            }
        )

        sub_created = datetime(2025, 11, 1, 8, 0, 0)
        sub_rows.append(
            {
                "subscription_id": aid,
                "account_id": aid,
                "plan_id": plan["plan_id"],
                "contracted_seats": plan["included_seats"],
                "discount_pct": Decimal("10.00") if aid % 4 == 0 else Decimal("0.00"),
                "discount_expires_at": datetime(2026, 4, 1, 0, 0, 0) if aid % 4 == 0 else None,
                "status": "active",
                "start_date": date(2025, 11, 1),
                "end_date": None,
                "included_seats": plan["included_seats"],
                "extra_seat_price": plan["extra_seat_price"],
                "included_api_calls": plan["included_api_calls"],
                "overage_rate_per_1k": plan["overage_rate_per_1k"],
                "currency_code": currency,
                "created_at": sub_created,
            }
        )
        sub_hist_rows.append(
            {
                "subscription_id": aid,
                "account_id": aid,
                "previous_status": None,
                "new_status": "active",
                "effective_at": sub_created,
                "recorded_at": sub_created,
                "change_reason": "initial_activation",
            }
        )

        for m_start in month_dates:
            days_in_m = calendar.monthrange(m_start.year, m_start.month)[1]
            m_end = date(m_start.year, m_start.month, days_in_m)
            split = _split_for_month(m_start)

            delayed_ingestion = (aid % 7 == 0 and m_start >= date(2026, 8, 1))
            month_peak_seats = 0
            month_total_api = 0
            for d_offset in range(days_in_m):
                ev_date = m_start + timedelta(days=d_offset)
                ingest_delay_days = rng.randint(1, 5) if delayed_ingestion else rng.randint(0, 1)
                created_ts = datetime.combine(ev_date, datetime.min.time()) + timedelta(hours=rng.randint(1, 23))
                if aid % 11 == 0 and m_start == date(2026, 10, 1) and d_offset >= days_in_m - 2:
                    ing_status = "pending"
                    proc_ts = None
                else:
                    ing_status = "processed"
                    proc_ts = created_ts + timedelta(days=ingest_delay_days, hours=rng.randint(1, 6))

                seat_mult = 1.25 if distribution_shift and split == "test" else 1.0
                active_seats = int(plan["included_seats"] * seat_mult) + int(np_rng.integers(0, 4))
                if ing_status == "processed":
                    month_peak_seats = max(month_peak_seats, active_seats)
                api_calls = int(plan["included_api_calls"] / days_in_m) + int(np_rng.integers(0, 5000))
                if ing_status == "processed":
                    month_total_api += api_calls

                usage_rows.append(
                    {
                        "event_id": ev_seq,
                        "account_id": aid,
                        "event_date": ev_date,
                        "active_seats": active_seats,
                        "api_calls_count": api_calls,
                        "ingestion_status": ing_status,
                        "created_at": created_ts,
                        "processed_at": proc_ts,
                    }
                )
                usage_hist_rows.append(
                    {
                        "event_id": ev_seq,
                        "account_id": aid,
                        "event_date": ev_date,
                        "previous_status": "pending" if ing_status == "processed" else None,
                        "new_status": ing_status,
                        "transitioned_at": proc_ts or created_ts,
                    }
                )
                ev_seq += 1

            # Hard negative: mid-period proration for aid==4 in Jul 2026
            eff_start = date(2026, 7, 15) if (aid == 4 and m_start == date(2026, 7, 1)) else m_start
            eff_end = date(2026, 8, 14) if (aid == 4 and m_start == date(2026, 7, 1)) else m_end
            base_amt = _q4(plan["base_monthly_price"] * Decimal("0.5")) if eff_start != m_start else plan["base_monthly_price"]

            extra_seats_used = max(0, month_peak_seats - int(plan["included_seats"]))
            extra_api_blocks = max(0, (month_total_api - int(plan["included_api_calls"])) // 1000)
            overage_amt = _q4(
                Decimal(str(extra_seats_used)) * plan["extra_seat_price"]
                + Decimal(str(extra_api_blocks)) * plan["overage_rate_per_1k"]
            )
            disc_amt = _q4(base_amt * Decimal("0.10")) if (aid % 4 == 0 and m_start < date(2026, 4, 1)) else Decimal("0.0000")
            tax_rate = Decimal("0.1000") if is_usd else Decimal("0.1800")
            issued_at = datetime.combine(eff_end, datetime.min.time()) + timedelta(hours=6)

            inv_id, pay_id, total_amt = _add_invoice_and_payment(
                aid, aid, eff_start, eff_end, base_amt, overage_amt, disc_amt, tax_rate, currency, issued_at
            )

            # Hard negative: legitimate add-on invoice in the same period (not a duplicate)
            if aid == 8 and m_start == date(2026, 8, 1):
                _add_invoice_and_payment(
                    aid, aid, eff_start, eff_end, _q4(Decimal("2500.0000")), Decimal("0.0000"),
                    Decimal("0.0000"), tax_rate, currency, issued_at + timedelta(hours=2),
                )
                hn_rows.append(
                    {
                        "scenario_id": f"HN_ADDON_INVOICE_{aid}_{m_start.strftime('%Y%m')}",
                        "account_id": aid,
                        "billing_month_start": m_start.isoformat(),
                        "expected_classification": "legitimate",
                        "reason": "Separate legitimate add-on invoice in the same billing period.",
                        "relevant_evidence": "distinct_base_amount_invoice",
                        "expected_behavior": "not_flagged_as_duplicate_invoice",
                    }
                )

            if eff_start != m_start:
                hn_rows.append(
                    {
                        "scenario_id": f"HN_MID_PERIOD_PRORATION_{aid}_{m_start.strftime('%Y%m')}",
                        "account_id": aid,
                        "billing_month_start": m_start.isoformat(),
                        "expected_classification": "legitimate",
                        "reason": "Mid-period prorated billing (50% base fee) for partial month.",
                        "relevant_evidence": "prorated_billing_period",
                        "expected_behavior": "not_flagged_as_underbilling",
                    }
                )

            # Positive 5th category: payment_shortfall (partially_paid overdue invoice)
            if aid in {2, 7} and m_start >= date(2026, 9, 1):
                invoice_rows[-1]["status"] = "partially_paid"
                paid_partial = _q4(total_amt * Decimal("0.60"))
                payment_rows[-1]["amount_paid"] = paid_partial
                shortfall_amt = _q4(total_amt - paid_partial)
                gt_rows.append(
                    {
                        "scenario_key": f"SHORTFALL_{aid}_{m_start.strftime('%Y%m')}",
                        "leak_type": "payment_shortfall",
                        "account_id": aid,
                        "invoice_id": inv_id,
                        "expected_loss_amount": float(shortfall_amt),
                        "evaluation_split": split,
                    }
                )
            # Hard negative: non-overdue open invoice with approved credit adjustment
            elif aid == 9 and m_start == date(2026, 9, 1):
                invoice_rows[-1]["status"] = "open"
                payment_rows[-1]["amount_paid"] = _q4(total_amt * Decimal("0.85"))
                hn_rows.append(
                    {
                        "scenario_id": f"HN_OPEN_SCHEDULE_{aid}_{m_start.strftime('%Y%m')}",
                        "account_id": aid,
                        "billing_month_start": m_start.isoformat(),
                        "expected_classification": "legitimate",
                        "reason": "Open invoice within allowed net-30 payment schedule.",
                        "relevant_evidence": "invoice_status_open",
                        "expected_behavior": "not_flagged_as_payment_shortfall",
                    }
                )

            # Hard positive: subtle pricing drift (unknown anomaly not covered by deterministic rules)
            if aid == 3 and m_start >= date(2026, 9, 1):
                drift_loss = _q4(base_amt * Decimal("0.08"))
                gt_rows.append(
                    {
                        "scenario_key": f"PRICEDRIFT_{aid}_{m_start.strftime('%Y%m')}",
                        "leak_type": "subtle_pricing_drift",
                        "account_id": aid,
                        "invoice_id": inv_id,
                        "expected_loss_amount": float(drift_loss),
                        "evaluation_split": split,
                    }
                )

            # Hard positive: anomalous refund spike (some <=15d, some >15d after period end)
            if aid in {1, 5, 10} and m_start >= date(2026, 8, 1):
                ratio = Decimal("0.78") if not distribution_shift else Decimal("0.52")
                ref_amt = _q4(total_amt * ratio)
                req_delay = 5 if aid != 10 else 17
                req_at = issued_at + timedelta(days=req_delay)
                ref_at = req_at + timedelta(days=2)
                refund_rows.append(
                    {
                        "refund_id": ref_seq,
                        "payment_id": pay_id,
                        "invoice_id": inv_id,
                        "account_id": aid,
                        "refund_amount": ref_amt,
                        "reason": "Manual courtesy adjustment - unverified SLA claim",
                        "approved_by": "ops_override_bot",
                        "status": "processed",
                        "requested_at": req_at,
                        "refunded_at": ref_at,
                    }
                )
                ref_seq += 1
                gt_rows.append(
                    {
                        "scenario_key": f"ANOMREF_{aid}_{m_start.strftime('%Y%m')}",
                        "leak_type": "anomalous_refund_spike",
                        "account_id": aid,
                        "invoice_id": inv_id,
                        "expected_loss_amount": float(ref_amt),
                        "evaluation_split": split,
                    }
                )
            # Hard negative: legitimate churn/proration refund (verified approver, <=18% or approved-unprocessed)
            elif aid % 6 == 0 and m_start in {date(2026, 3, 1), date(2026, 9, 1)}:
                ref_amt = _q4(total_amt * Decimal("0.12"))
                req_at = issued_at + timedelta(days=3)
                is_unprocessed = (m_start == date(2026, 9, 1))
                refund_rows.append(
                    {
                        "refund_id": ref_seq,
                        "payment_id": pay_id,
                        "invoice_id": inv_id,
                        "account_id": aid,
                        "refund_amount": ref_amt,
                        "reason": "Prorated seat downgrade credit - verified ticket",
                        "approved_by": "billing_support_lead",
                        "status": "approved" if is_unprocessed else "processed",
                        "requested_at": req_at,
                        "refunded_at": None if is_unprocessed else (req_at + timedelta(days=1)),
                    }
                )
                ref_seq += 1
                hn_rows.append(
                    {
                        "scenario_id": f"HN_CHURN_REFUND_{aid}_{m_start.strftime('%Y%m')}",
                        "account_id": aid,
                        "billing_month_start": m_start.isoformat(),
                        "expected_classification": "legitimate",
                        "reason": "Verified seat downgrade credit approved by billing_support_lead.",
                        "relevant_evidence": "verified_approver_low_ratio",
                        "expected_behavior": "not_flagged_as_anomalous_refund",
                    }
                )

    return GeneratedDatasetV2(
        plans=pd.DataFrame(PLANS_V2),
        accounts=pd.DataFrame(accounts_rows),
        subscriptions=pd.DataFrame(sub_rows),
        subscription_status_history=pd.DataFrame(sub_hist_rows),
        usage_events=pd.DataFrame(usage_rows),
        usage_ingestion_history=pd.DataFrame(usage_hist_rows),
        invoices=pd.DataFrame(invoice_rows),
        invoice_lines=pd.DataFrame(line_rows),
        payments=pd.DataFrame(payment_rows),
        refunds=pd.DataFrame(refund_rows),
        ground_truth=pd.DataFrame(gt_rows),
        hard_negatives=pd.DataFrame(hn_rows),
    )
