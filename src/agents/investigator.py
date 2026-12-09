import json
import os
from src.agents.sql_tools import get_account_billing_evidence
from src.agents.narrative_agent import synthesize_grounded_narrative
from src.agents.sql_tools import get_account_billing_evidence


def build_deterministic_report(leak_type: str, account_id: int, billing_month_start: str) -> dict:
    evidence = get_account_billing_evidence(account_id=account_id, billing_month_start=billing_month_start)
    acct = evidence["account_context"][0] if evidence["account_context"] else {}
    usage = evidence["usage_summary"][0] if evidence["usage_summary"] else {}
    invoices = evidence["invoices"]
    refunds = evidence["refunds"]

    findings = []
    estimated_exposure = 0.0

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

    for inv in invoices:
        inv_num = inv["invoice_number"]
        billed_ov = float(inv["overage_amount"] or 0.0)
        disc_amt = float(inv["discount_amount"] or 0.0)
        total_amt = float(inv["total_amount"] or 0.0)
        disc_exp = acct.get("discount_expires_at")

        if "-DUP" in str(inv_num) or len(invoices) > 1:
            findings.append(f"Multiple or duplicate invoices detected for period {billing_month_start}: {inv_num} (INR {total_amt:.2f}).")
            if "-DUP" in str(inv_num):
                estimated_exposure += total_amt

        if expected_overage > billed_ov + 0.01 and "-DUP" not in str(inv_num):
            gap = (expected_overage - billed_ov) * 1.18
            findings.append(
                f"Usage vs billing gap on {inv_num}: peak_seats={peak_seats} (included={inc_seats}), "
                f"api_calls={total_api} (included={inc_api}), billed_overage=INR {billed_ov:.2f}, expected_overage=INR {expected_overage:.2f}."
            )
            estimated_exposure += gap

        if disc_amt > 0 and disc_exp is not None and str(inv["issued_at"]) > str(disc_exp):
            leak_disc = disc_amt * 1.18
            findings.append(
                f"Expired discount active on {inv_num}: issued_at={inv['issued_at']} > discount_expires_at={disc_exp}, discount_amount=INR {disc_amt:.2f}."
            )
            estimated_exposure += leak_disc

    for ref in refunds:
        if ref.get("status") in ("approved", "processed"):
            ramt = float(ref.get("refund_amount") or 0.0)
            findings.append(
                f"Refund {ref['refund_id']} for INR {ramt:.2f} (approved_by={ref.get('approved_by')}, reason={ref.get('reason')})."
            )
            estimated_exposure += ramt

    report = {
        "leak_type": leak_type,
        "account_id": account_id,
        "company_name": acct.get("company_name"),
        "segment": acct.get("segment"),
        "billing_month_start": billing_month_start,
        "estimated_exposure_inr": round(estimated_exposure, 2),
        "evidence_findings": findings,
        "raw_counts": {
            "invoices": len(invoices),
            "refunds": len(refunds),
            "usage_days": usage.get("usage_days", 0),
        },
    }
    report["executive_summary"] = synthesize_grounded_narrative(report)
    return report


if __name__ == "__main__":
    sample = build_deterministic_report("underbilling_overage", account_id=14, billing_month_start="2026-07-01")
    print(json.dumps(sample, indent=2, default=str))