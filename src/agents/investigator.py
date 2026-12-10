import calendar
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import os
from sqlalchemy import text

from src.agents.narrative_agent import synthesize_grounded_narrative_with_meta
from src.agents.sql_tools import get_account_billing_evidence, get_engine_cached

SINGLE_LEAK_TYPES = (
    "underbilling_overage",
    "expired_discount_applied",
    "duplicate_invoice_charge",
    "anomalous_refund_spike",
)
SUPPORTED_LEAK_TYPES = set(SINGLE_LEAK_TYPES) | {"all"}

CENT = Decimal("0.01")
FOUR_DP = Decimal("0.0001")
TOLERANCE = Decimal("0.01")
ANOMALOUS_REFUND_RATIO_THRESHOLD = Decimal("0.25")
UNVERIFIED_APPROVERS = {"ops_override_bot", "system_auto", ""}


def _to_dec(val: object, default: str = "0") -> Decimal:
    if val is None or val == "":
        return Decimal(default)
    if isinstance(val, Decimal):
        return val
    try:
        return Decimal(str(val).strip())
    except (InvalidOperation, ValueError):
        return Decimal(default)


def _quantize_money(val: Decimal) -> Decimal:
    return val.quantize(CENT, rounding=ROUND_HALF_UP)


def _infer_tax_multiplier(inv: dict, acct: dict) -> Decimal:
    if inv.get("tax_rate") is not None:
        rate = _to_dec(inv.get("tax_rate"), "0.18")
        return Decimal("1") + rate

    base = _to_dec(inv.get("base_amount"))
    ov = _to_dec(inv.get("overage_amount"))
    disc = _to_dec(inv.get("discount_amount"))
    tax = _to_dec(inv.get("tax_amount"))
    taxable = base + ov - disc
    if taxable > Decimal("0") and tax >= Decimal("0"):
        return (Decimal("1") + (tax / taxable)).quantize(FOUR_DP, rounding=ROUND_HALF_UP)

    if acct.get("tax_rate") is not None:
        return Decimal("1") + _to_dec(acct.get("tax_rate"), "0.18")

    default_rate = _to_dec(os.getenv("DEFAULT_TAX_RATE", "0.18"), "0.18")
    return Decimal("1") + default_rate


def _refund_matches_billing_month(ref: dict, invoices: list[dict], billing_month_start: str) -> bool:
    period_invoice_ids = {
        inv["invoice_id"]
        for inv in invoices
        if inv.get("invoice_id") is not None
        and str(inv.get("billing_period_start") or "")[:10] == billing_month_start[:10]
    }
    if ref.get("invoice_id") is not None and period_invoice_ids:
        return ref.get("invoice_id") in period_invoice_ids
    if ref.get("billing_period_start"):
        return str(ref.get("billing_period_start"))[:10] == billing_month_start[:10]
    return True


def _check_usage_completeness(usage: dict, billing_month_start: str) -> tuple[bool, list[str]]:
    notes: list[str] = []
    usage_days = int(_to_dec(usage.get("usage_days"), "0"))
    failed_days = int(_to_dec(usage.get("failed_days"), "0"))

    expected_days: int | None = None
    try:
        parsed = date.fromisoformat(str(billing_month_start)[:10])
        expected_days = calendar.monthrange(parsed.year, parsed.month)[1]
    except ValueError:
        expected_days = None

    if failed_days > 0:
        notes.append(f"Usage ingestion has {failed_days} non-processed day(s) in {billing_month_start}.")

    if expected_days is not None and usage_days > 0 and usage_days < expected_days:
        notes.append(
            f"Usage ingestion incomplete for {billing_month_start}: observed {usage_days}/{expected_days} calendar days."
        )

    is_complete = (failed_days == 0) and (expected_days is None or usage_days == 0 or usage_days >= expected_days)
    return is_complete, notes


def _evaluate_single_leak_type(
    leak_type: str,
    billing_month_start: str,
    acct: dict,
    usage: dict,
    invoices: list[dict],
    invoice_lines: list[dict],
    payments: list[dict],
    refunds: list[dict],
    currency: str,
) -> tuple[Decimal, list[str]]:
    findings: list[str] = []
    exposure = Decimal("0.00")

    inc_seats = int(_to_dec(acct.get("included_seats"), "0"))
    seat_rate = _to_dec(acct.get("extra_seat_price"), "0")
    inc_api = int(_to_dec(acct.get("included_api_calls"), "0"))
    api_rate = _to_dec(acct.get("overage_rate_per_1k"), "0")

    peak_seats = int(_to_dec(usage.get("peak_active_seats"), "0"))
    total_api = int(_to_dec(usage.get("total_api_calls"), "0"))
    extra_seats = Decimal(max(0, peak_seats - inc_seats))
    extra_api_blocks = Decimal(max(0, (total_api - inc_api) // 1000))
    expected_overage = extra_seats * seat_rate + extra_api_blocks * api_rate

    disc_exp = acct.get("discount_expires_at")

    active_invoices = [inv for inv in invoices if inv.get("status") != "void"]
    sorted_invoices = sorted(
        active_invoices,
        key=lambda x: (str(x.get("issued_at") or ""), int(x.get("invoice_id") or 0)),
    )

    succeeded_by_inv: dict[object, Decimal] = {}
    for pay in payments:
        if pay.get("status") == "succeeded" and pay.get("invoice_id") is not None:
            inv_k = pay["invoice_id"]
            succeeded_by_inv[inv_k] = succeeded_by_inv.get(inv_k, Decimal("0")) + _to_dec(pay.get("amount_paid"))

    lines_by_inv: dict[object, list[dict]] = {}
    for line in invoice_lines:
        if line.get("invoice_id") is not None:
            lines_by_inv.setdefault(line["invoice_id"], []).append(line)

    for idx, inv in enumerate(sorted_invoices):
        inv_id = inv.get("invoice_id")
        inv_num = inv.get("invoice_number") or f"INV-{inv_id}"
        billed_ov = _to_dec(inv.get("overage_amount"))
        disc_amt = _to_dec(inv.get("discount_amount"))
        total_amt = _to_dec(inv.get("total_amount"))
        tax_mult = _infer_tax_multiplier(inv, acct)

        if leak_type == "duplicate_invoice_charge":
            if len(sorted_invoices) > 1:
                paid_amt = succeeded_by_inv.get(inv_id, Decimal("0"))
                line_count = len(lines_by_inv.get(inv_id, []))
                line_detail = f", lines={line_count}" if line_count > 0 else ""
                pay_detail = f", succeeded_paid={currency} {paid_amt:.2f}" if paid_amt > Decimal("0") else ""
                findings.append(
                    f"Multiple invoices detected for period {billing_month_start}: {inv_num} "
                    f"({currency} {total_amt:.2f}{line_detail}{pay_detail})."
                )
            if idx > 0:
                paid_amt = succeeded_by_inv.get(inv_id, Decimal("0"))
                charge_amt = paid_amt if paid_amt > Decimal("0") else total_amt
                exposure += _quantize_money(charge_amt)

        elif leak_type == "underbilling_overage":
            if idx == 0 and expected_overage > billed_ov + TOLERANCE:
                gap = _quantize_money((expected_overage - billed_ov) * tax_mult)
                findings.append(
                    f"Usage vs billing gap on {inv_num}: peak_seats={peak_seats} (included={inc_seats}), "
                    f"api_calls={total_api} (included={inc_api}), billed_overage={currency} {billed_ov:.2f}, "
                    f"expected_overage={currency} {expected_overage:.2f}."
                )
                exposure += gap

        elif leak_type == "expired_discount_applied":
            if disc_amt > Decimal("0") and disc_exp is not None and str(inv.get("issued_at") or "") > str(disc_exp):
                leak_disc = _quantize_money(disc_amt * tax_mult)
                findings.append(
                    f"Expired discount active on {inv_num}: issued_at={inv.get('issued_at')} > "
                    f"discount_expires_at={disc_exp}, discount_amount={currency} {disc_amt:.2f}."
                )
                exposure += leak_disc

    if leak_type == "anomalous_refund_spike":
        inv_total = sum(
            (_to_dec(i.get("total_amount")) for i in sorted_invoices),
            Decimal("0.00"),
        )
        matched_refunds = [
            ref for ref in refunds if _refund_matches_billing_month(ref, sorted_invoices, billing_month_start)
        ]
        settled_total = Decimal("0.00")
        approved_pending_total = Decimal("0.00")
        for ref in matched_refunds:
            status = str(ref.get("status") or "").lower()
            approver = str(ref.get("approved_by") or "").strip().lower()
            ramt = _quantize_money(_to_dec(ref.get("refund_amount")))
            ratio = (ramt / inv_total) if inv_total > Decimal("0") else Decimal("1")
            is_anomalous = (
                approver in UNVERIFIED_APPROVERS
                or ratio >= ANOMALOUS_REFUND_RATIO_THRESHOLD
            )
            if status == "processed":
                if is_anomalous:
                    settled_total += ramt
                    findings.append(
                        f"Anomalous settled refund {ref.get('refund_id')} (status=processed, ratio={ratio:.2f}) "
                        f"for {currency} {ramt:.2f} (approved_by={ref.get('approved_by')}, reason={ref.get('reason')})."
                    )
                else:
                    findings.append(
                        f"Routine refund {ref.get('refund_id')} (status=processed, ratio={ratio:.2f}) "
                        f"for {currency} {ramt:.2f} (approved_by={ref.get('approved_by')}, reason={ref.get('reason')})."
                    )
            elif status == "approved":
                approved_pending_total += ramt
                findings.append(
                    f"Approved refund {ref.get('refund_id')} (status=approved, awaiting settlement) for "
                    f"{currency} {ramt:.2f} (approved_by={ref.get('approved_by')}, reason={ref.get('reason')})."
                )
        exposure += _quantize_money(settled_total)
        if approved_pending_total > Decimal("0"):
            findings.append(
                f"Approved but unsettled refund total for {billing_month_start}: {currency} {approved_pending_total:.2f}."
            )

    return _quantize_money(exposure), findings


def _reconcile_period_payments(
    invoices: list[dict], payments: list[dict], refunds: list[dict]
) -> dict[str, object]:
    invoiced_total = sum(
        (_to_dec(i.get("total_amount")) for i in invoices if i.get("status") != "void"),
        Decimal("0.00"),
    )
    paid_total = sum(
        (_to_dec(p.get("amount_paid")) for p in payments if p.get("status") == "succeeded"),
        Decimal("0.00"),
    )
    settled_refund_total = sum(
        (_to_dec(r.get("refund_amount")) for r in refunds if r.get("status") == "processed"),
        Decimal("0.00"),
    )
    approved_refund_total = sum(
        (_to_dec(r.get("refund_amount")) for r in refunds if r.get("status") == "approved"),
        Decimal("0.00"),
    )
    net_collected = paid_total - settled_refund_total
    uncollected = invoiced_total - paid_total

    return {
        "invoiced_total": float(_quantize_money(invoiced_total)),
        "paid_total": float(_quantize_money(paid_total)),
        "settled_refund_total": float(_quantize_money(settled_refund_total)),
        "approved_refund_total": float(_quantize_money(approved_refund_total)),
        "refunded_total": float(_quantize_money(settled_refund_total + approved_refund_total)),
        "net_collected": float(_quantize_money(net_collected)),
        "uncollected_balance": float(_quantize_money(uncollected)),
        "is_fully_paid": abs(uncollected) <= TOLERANCE,
    }


def record_investigation_audit(report: dict, investigated_by: str = "system") -> None:
    """Append an immutable investigation snapshot to dbo.investigation_audit_log."""
    engine = get_engine_cached(role="readonly")
    prov = report.get("narrative_provenance") or {}
    payload_json = json.dumps(report, default=str)
    with engine.begin() as conn:
        conn.execute(
            text("""
                INSERT INTO dbo.investigation_audit_log (
                    account_id,
                    billing_month_start,
                    leak_type,
                    estimated_exposure,
                    currency_code,
                    usage_complete,
                    evidence_count,
                    narrative_grounded,
                    narrative_fallback_used,
                    report_payload_json,
                    investigated_by
                ) VALUES (
                    :account_id,
                    :billing_month_start,
                    :leak_type,
                    :estimated_exposure,
                    :currency_code,
                    :usage_complete,
                    :evidence_count,
                    :narrative_grounded,
                    :narrative_fallback_used,
                    :report_payload_json,
                    :investigated_by
                )
            """),
            {
                "account_id": int(report["account_id"]),
                "billing_month_start": str(report["billing_month_start"])[:10],
                "leak_type": str(report["leak_type"]),
                "estimated_exposure": Decimal(str(report.get("estimated_exposure", 0))),
                "currency_code": str(report.get("currency_code") or "INR"),
                "usage_complete": 1 if report.get("usage_complete", True) else 0,
                "evidence_count": len(report.get("evidence_findings") or []),
                "narrative_grounded": 1 if prov.get("grounded", True) else 0,
                "narrative_fallback_used": 1 if prov.get("fallback_used", False) else 0,
                "report_payload_json": payload_json,
                "investigated_by": investigated_by[:150],
            },
        )


def build_deterministic_report(
    leak_type: str,
    account_id: int,
    billing_month_start: str,
    persist_audit: bool = False,
    investigated_by: str = "system",
) -> dict:
    if leak_type not in SUPPORTED_LEAK_TYPES:
        raise ValueError(f"Unsupported leak_type: {leak_type}")

    evidence = get_account_billing_evidence(account_id=account_id, billing_month_start=billing_month_start)
    acct = evidence["account_context"][0] if evidence.get("account_context") else {}
    usage = evidence["usage_summary"][0] if evidence.get("usage_summary") else {}
    invoices = evidence.get("invoices") or []
    invoice_lines = evidence.get("invoice_lines") or []
    payments = evidence.get("payments") or []
    refunds = evidence.get("refunds") or []

    currency = (
        (invoices[0].get("currency_code") if invoices else None)
        or acct.get("currency_code")
        or os.getenv("DEFAULT_CURRENCY", "INR")
    )

    usage_complete, usage_notes = _check_usage_completeness(usage, billing_month_start)

    findings: list[str] = []
    estimated_exposure = Decimal("0.00")
    breakdown: dict[str, float] = {}

    if leak_type == "all":
        for lt in SINGLE_LEAK_TYPES:
            lt_exp, lt_findings = _evaluate_single_leak_type(
                lt,
                billing_month_start,
                acct,
                usage,
                invoices,
                invoice_lines,
                payments,
                refunds,
                currency,
            )
            breakdown[lt] = float(_quantize_money(lt_exp))
            estimated_exposure += lt_exp
            findings.extend(f"[{lt}] {item}" for item in lt_findings)
    else:
        estimated_exposure, findings = _evaluate_single_leak_type(
            leak_type,
            billing_month_start,
            acct,
            usage,
            invoices,
            invoice_lines,
            payments,
            refunds,
            currency,
        )

    findings.extend(f"[usage_ingestion] {note}" for note in usage_notes)

    rounded_exposure = float(_quantize_money(estimated_exposure))

    report: dict[str, object] = {
        "leak_type": leak_type,
        "account_id": account_id,
        "company_name": acct.get("company_name"),
        "segment": acct.get("segment"),
        "currency_code": currency,
        "billing_month_start": billing_month_start,
        "usage_complete": usage_complete,
        "estimated_exposure": rounded_exposure,
        "evidence_findings": findings,
        "reconciliation": _reconcile_period_payments(invoices, payments, refunds),
        "raw_counts": {
            "invoices": len(invoices),
            "invoice_lines": len(invoice_lines),
            "payments": len(payments),
            "refunds": len(refunds),
            "usage_days": int(_to_dec(usage.get("usage_days"), "0")),
            "failed_usage_days": int(_to_dec(usage.get("failed_days"), "0")),
        },
    }
    if breakdown:
        report["exposure_breakdown"] = breakdown

    narrative_meta = synthesize_grounded_narrative_with_meta(report)
    report["executive_summary"] = narrative_meta["narrative"]
    report["narrative_provenance"] = {
        "grounded": narrative_meta["grounded"],
        "fallback_used": narrative_meta["fallback_used"],
        "reason": narrative_meta["reason"],
    }

    if persist_audit:
        record_investigation_audit(report, investigated_by=investigated_by)

    return report


if __name__ == "__main__":
    sample = build_deterministic_report("all", account_id=5, billing_month_start="2026-09-01")
    print(json.dumps(sample, indent=2, default=str))