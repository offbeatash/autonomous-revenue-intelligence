import json
import os
from src.agents.narrative_agent import synthesize_grounded_narrative_with_meta
from src.agents.sql_tools import get_account_billing_evidence

SINGLE_LEAK_TYPES = (
    "underbilling_overage",
    "expired_discount_applied",
    "duplicate_invoice_charge",
    "anomalous_refund_spike",
)
SUPPORTED_LEAK_TYPES = set(SINGLE_LEAK_TYPES) | {"all"}


def _infer_tax_multiplier(inv: dict) -> float:
    base = float(inv.get("base_amount") or 0.0)
    ov = float(inv.get("overage_amount") or 0.0)
    disc = float(inv.get("discount_amount") or 0.0)
    tax = float(inv.get("tax_amount") or 0.0)
    taxable = base + ov - disc
    if taxable > 0 and tax >= 0:
        return round(1.0 + (tax / taxable), 6)
    default_rate = float(os.getenv("DEFAULT_TAX_RATE", "0.18"))
    return 1.0 + default_rate


def _refund_matches_billing_month(ref: dict, invoices: list[dict], billing_month_start: str) -> bool:
    period_invoice_ids = {
        inv["invoice_id"]
        for inv in invoices
        if str(inv.get("billing_period_start") or "")[:10] == billing_month_start[:10]
    }
    if ref.get("invoice_id") is not None and period_invoice_ids:
        return ref.get("invoice_id") in period_invoice_ids
    if ref.get("billing_period_start"):
        return str(ref.get("billing_period_start"))[:10] == billing_month_start[:10]
    return True


def _evaluate_single_leak_type(
    leak_type: str,
    billing_month_start: str,
    acct: dict,
    usage: dict,
    invoices: list[dict],
    refunds: list[dict],
    currency: str,
) -> tuple[float, list[str]]:
    findings: list[str] = []
    exposure = 0.0

    inc_seats = int(acct.get("included_seats") or 0)
    seat_rate = float(acct.get("extra_seat_price") or 0.0)
    inc_api = int(acct.get("included_api_calls") or 0)
    api_rate = float(acct.get("overage_rate_per_1k") or 0.0)

    peak_seats = int(usage.get("peak_active_seats") or 0)
    total_api = int(usage.get("total_api_calls") or 0)
    expected_overage = (
        max(0, peak_seats - inc_seats) * seat_rate
        + max(0, (total_api - inc_api) // 1000) * api_rate
    )
    disc_exp = acct.get("discount_expires_at")

    sorted_invoices = sorted(
        invoices,
        key=lambda x: (str(x.get("issued_at") or ""), int(x.get("invoice_id") or 0)),
    )

    for idx, inv in enumerate(sorted_invoices):
        inv_num = inv["invoice_number"]
        billed_ov = float(inv["overage_amount"] or 0.0)
        disc_amt = float(inv["discount_amount"] or 0.0)
        total_amt = float(inv["total_amount"] or 0.0)
        tax_mult = _infer_tax_multiplier(inv)

        if leak_type == "duplicate_invoice_charge":
            if len(sorted_invoices) > 1:
                findings.append(
                    f"Multiple invoices detected for period {billing_month_start}: {inv_num} ({currency} {total_amt:.2f})."
                )
            if idx > 0:
                exposure += total_amt

        elif leak_type == "underbilling_overage":
            if idx == 0 and expected_overage > billed_ov + 0.01:
                gap = (expected_overage - billed_ov) * tax_mult
                findings.append(
                    f"Usage vs billing gap on {inv_num}: peak_seats={peak_seats} (included={inc_seats}), "
                    f"api_calls={total_api} (included={inc_api}), billed_overage={currency} {billed_ov:.2f}, "
                    f"expected_overage={currency} {expected_overage:.2f}."
                )
                exposure += gap

        elif leak_type == "expired_discount_applied":
            if disc_amt > 0 and disc_exp is not None and str(inv["issued_at"]) > str(disc_exp):
                leak_disc = disc_amt * tax_mult
                findings.append(
                    f"Expired discount active on {inv_num}: issued_at={inv['issued_at']} > discount_expires_at={disc_exp}, "
                    f"discount_amount={currency} {disc_amt:.2f}."
                )
                exposure += leak_disc

    if leak_type == "anomalous_refund_spike":
        for ref in refunds:
            if ref.get("status") in ("approved", "processed") and _refund_matches_billing_month(
                ref, sorted_invoices, billing_month_start
            ):
                ramt = float(ref.get("refund_amount") or 0.0)
                findings.append(
                    f"Refund {ref['refund_id']} for {currency} {ramt:.2f} "
                    f"(approved_by={ref.get('approved_by')}, reason={ref.get('reason')})."
                )
                exposure += ramt

    return exposure, findings


def _reconcile_period_payments(invoices: list[dict], payments: list[dict], refunds: list[dict]) -> dict:
    invoiced_total = sum(float(i.get("total_amount") or 0.0) for i in invoices if i.get("status") != "void")
    paid_total = sum(float(p.get("amount_paid") or 0.0) for p in payments if p.get("status") == "succeeded")
    refunded_total = sum(
        float(r.get("refund_amount") or 0.0) for r in refunds if r.get("status") in ("approved", "processed")
    )
    net_collected = paid_total - refunded_total
    uncollected = invoiced_total - paid_total
    return {
        "invoiced_total": round(invoiced_total, 2),
        "paid_total": round(paid_total, 2),
        "refunded_total": round(refunded_total, 2),
        "net_collected": round(net_collected, 2),
        "uncollected_balance": round(uncollected, 2),
        "is_fully_paid": abs(uncollected) <= 0.01,
    }


def build_deterministic_report(leak_type: str, account_id: int, billing_month_start: str) -> dict:
    if leak_type not in SUPPORTED_LEAK_TYPES:
        raise ValueError(f"Unsupported leak_type: {leak_type}")

    evidence = get_account_billing_evidence(account_id=account_id, billing_month_start=billing_month_start)
    acct = evidence["account_context"][0] if evidence["account_context"] else {}
    usage = evidence["usage_summary"][0] if evidence["usage_summary"] else {}
    invoices = evidence["invoices"]
    refunds = evidence["refunds"]
    payments = evidence.get("payments", [])

    currency = (
        (invoices[0].get("currency_code") if invoices else None)
        or acct.get("currency_code")
        or os.getenv("DEFAULT_CURRENCY", "INR")
    )

    findings: list[str] = []
    estimated_exposure = 0.0
    breakdown_inr: dict[str, float] = {}

    if leak_type == "all":
        for lt in SINGLE_LEAK_TYPES:
            lt_exp, lt_findings = _evaluate_single_leak_type(
                lt, billing_month_start, acct, usage, invoices, refunds, currency
            )
            breakdown_inr[lt] = round(lt_exp, 2)
            estimated_exposure += lt_exp
            findings.extend(f"[{lt}] {item}" for item in lt_findings)
    else:
        estimated_exposure, findings = _evaluate_single_leak_type(
            leak_type, billing_month_start, acct, usage, invoices, refunds, currency
        )

    report = {
        "leak_type": leak_type,
        "account_id": account_id,
        "company_name": acct.get("company_name"),
        "segment": acct.get("segment"),
        "currency_code": currency,
        "billing_month_start": billing_month_start,
        "estimated_exposure_inr": round(estimated_exposure, 2),
        "evidence_findings": findings,
        "reconciliation": _reconcile_period_payments(invoices, payments, refunds),
        "raw_counts": {
            "invoices": len(invoices),
            "payments": len(payments),
            "refunds": len(refunds),
            "usage_days": usage.get("usage_days", 0),
        },
    }
    if breakdown_inr:
        report["exposure_breakdown_inr"] = breakdown_inr

    narrative_meta = synthesize_grounded_narrative_with_meta(report)
    report["executive_summary"] = narrative_meta["narrative"]
    report["narrative_provenance"] = {
        "grounded": narrative_meta["grounded"],
        "fallback_used": narrative_meta["fallback_used"],
        "reason": narrative_meta["reason"],
    }
    return report


if __name__ == "__main__":
    sample = build_deterministic_report("all", account_id=5, billing_month_start="2026-09-01")
    print(json.dumps(sample, indent=2, default=str))