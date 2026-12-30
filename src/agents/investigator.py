import calendar
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import os
from sqlalchemy import text

from src.agents.narrative_agent import sanitize_untrusted_text, synthesize_grounded_narrative_with_meta
from src.agents.sql_tools import get_account_billing_evidence, tenant_connection

DETECTOR_NAME = "deterministic_rules"
DETECTOR_VERSION = "rules-v2"

SINGLE_LEAK_TYPES = (
    "underbilling_overage",
    "expired_discount_applied",
    "duplicate_invoice_charge",
    "anomalous_refund_spike",
    "payment_shortfall",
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


def _parse_ts(val: object) -> datetime | None:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val
    if isinstance(val, date):
        return datetime(val.year, val.month, val.day)
    try:
        return datetime.fromisoformat(str(val).strip().replace("Z", ""))
    except ValueError:
        return None


def _filter_evidence_as_of(
    invoices: list[dict],
    refunds: list[dict],
    as_of_date: str | None,
) -> tuple[list[dict], list[dict]]:
    if not as_of_date:
        return invoices, refunds
    cutoff = _parse_ts(as_of_date)
    if cutoff is None:
        raise ValueError(f"Invalid as_of_date: {as_of_date}")

    obs_invoices = [
        inv for inv in invoices
        if (_parse_ts(inv.get("issued_at")) is None or _parse_ts(inv.get("issued_at")) <= cutoff)
    ]
    obs_refunds = []
    for ref in refunds:
        status = str(ref.get("status") or "").lower()
        if status == "processed":
            ref_ts = _parse_ts(ref.get("refunded_at"))
            if ref_ts is not None and ref_ts <= cutoff:
                obs_refunds.append(ref)
        elif status == "approved":
            req_ts = _parse_ts(ref.get("requested_at"))
            if req_ts is not None and req_ts <= cutoff:
                obs_refunds.append(ref)
    return obs_invoices, obs_refunds


def verify_report_evidence(
    report: dict,
    evidence: dict,
    findings_detail: list[dict],
) -> dict[str, object]:
    """Deterministically validate ownership, currency consistency, evidence refs, finding IDs, and exposure sums."""
    errors: list[str] = []
    expected_aid = int(report["account_id"])
    expected_curr = str(report["currency_code"])

    inv_by_id = {inv.get("invoice_id"): inv for inv in (evidence.get("invoices") or []) if inv.get("invoice_id") is not None}
    ref_by_id = {ref.get("refund_id"): ref for ref in (evidence.get("refunds") or []) if ref.get("refund_id") is not None}

    for inv in evidence.get("invoices") or []:
        if inv.get("account_id") is not None and int(inv["account_id"]) != expected_aid:
            errors.append(f"invoice_account_mismatch:{inv.get('invoice_id')}")
        if inv.get("currency_code") and str(inv["currency_code"]).strip().upper() != expected_curr:
            errors.append(f"invoice_currency_mismatch:{inv.get('invoice_id')}:{inv.get('currency_code')}")

    seen_ids: set[str] = set()
    detail_sum = Decimal("0.00")
    for f in findings_detail:
        fid = str(f["finding_id"])
        if fid in seen_ids:
            errors.append(f"duplicate_finding_id:{fid}")
        seen_ids.add(fid)

        if int(f.get("account_id", -1)) != expected_aid:
            errors.append(f"finding_account_mismatch:{fid}")
        if str(f.get("currency_code", "")).strip().upper() != expected_curr:
            errors.append(f"finding_currency_mismatch:{fid}")

        f_inv_id = f.get("invoice_id")
        if f_inv_id is not None and f_inv_id not in inv_by_id:
            errors.append(f"missing_invoice_evidence:{fid}:{f_inv_id}")

        for ev_ref in f.get("evidence_refs") or []:
            if isinstance(ev_ref, str) and ev_ref.startswith("invoice:"):
                ref_id_val = ev_ref.split(":", 1)[1]
                if not any(str(k) == ref_id_val for k in inv_by_id):
                    errors.append(f"missing_evidence_ref:{fid}:{ev_ref}")
            elif isinstance(ev_ref, str) and ev_ref.startswith("refund:"):
                ref_id_val = ev_ref.split(":", 1)[1]
                if not any(str(k) == ref_id_val for k in ref_by_id):
                    errors.append(f"missing_evidence_ref:{fid}:{ev_ref}")

        exp = _to_dec(f.get("computed_exposure"))
        if exp < Decimal("0"):
            errors.append(f"negative_exposure:{fid}")
        detail_sum += exp

    report_exp = _to_dec(report.get("estimated_exposure"))
    if abs(detail_sum - report_exp) > TOLERANCE:
        errors.append(f"exposure_sum_mismatch:{detail_sum}!={report_exp}")

    return {"passed": len(errors) == 0, "errors": errors}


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
    account_id: int = 0,
    as_of_date: str | None = None,
    excluded_duplicate_invoice_ids: set[object] | None = None,
) -> tuple[Decimal, list[str], list[dict]]:
    findings: list[str] = []
    findings_detail: list[dict] = []
    exposure = Decimal("0.00")
    detected_at = datetime.now(timezone.utc).isoformat()
    sub_id = acct.get("subscription_id")

    def _add_detail(
        inv_id: object,
        amt: Decimal,
        evidence_refs: list[str],
        severity: str = "high",
        extra_id: object = None,
    ) -> None:
        q_amt = _quantize_money(amt)
        suffix = f":{extra_id}" if extra_id is not None else ""
        findings_detail.append(
            {
                "finding_id": f"{leak_type.upper()}:{account_id}:{billing_month_start}:{inv_id or 'PERIOD'}{suffix}",
                "account_id": account_id,
                "invoice_id": inv_id,
                "subscription_id": sub_id,
                "leak_type": leak_type,
                "detector_name": DETECTOR_NAME,
                "detector_version": DETECTOR_VERSION,
                "computed_exposure": float(q_amt),
                "currency_code": currency,
                "evidence_refs": evidence_refs,
                "detected_at": detected_at,
                "observation_cutoff": as_of_date,
                "severity": severity,
                "status": "open",
            }
        )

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
                q_charge = _quantize_money(charge_amt)
                exposure += q_charge
                _add_detail(inv_id, q_charge, [f"invoice:{inv_id}"])

        elif leak_type == "underbilling_overage":
            if idx == 0 and expected_overage > billed_ov + TOLERANCE:
                gap = _quantize_money((expected_overage - billed_ov) * tax_mult)
                findings.append(
                    f"Usage vs billing gap on {inv_num}: peak_seats={peak_seats} (included={inc_seats}), "
                    f"api_calls={total_api} (included={inc_api}), billed_overage={currency} {billed_ov:.2f}, "
                    f"expected_overage={currency} {expected_overage:.2f}."
                )
                exposure += gap
                _add_detail(inv_id, gap, [f"invoice:{inv_id}", f"usage:{billing_month_start}"])

        elif leak_type == "expired_discount_applied":
            if excluded_duplicate_invoice_ids and inv_id in excluded_duplicate_invoice_ids:
                continue
            if disc_amt > Decimal("0") and disc_exp is not None and str(inv.get("issued_at") or "") > str(disc_exp):
                leak_disc = _quantize_money(disc_amt * tax_mult)
                findings.append(
                    f"Expired discount active on {inv_num}: issued_at={inv.get('issued_at')} > "
                    f"discount_expires_at={disc_exp}, discount_amount={currency} {disc_amt:.2f}."
                )
                exposure += leak_disc
                _add_detail(inv_id, leak_disc, [f"invoice:{inv_id}"], severity="medium")

        elif leak_type == "payment_shortfall":
            if excluded_duplicate_invoice_ids and inv_id in excluded_duplicate_invoice_ids:
                continue
            inv_status = str(inv.get("status") or "").lower()
            if inv_status == "draft":
                continue
            paid_amt = succeeded_by_inv.get(inv_id, Decimal("0.00"))
            shortfall = _quantize_money(total_amt - paid_amt)
            # Exclude shortfalls covered by processed/approved refunds or non-overdue open invoices
            inv_refund_total = sum(
                (
                    _to_dec(r.get("refund_amount"))
                    for r in refunds
                    if r.get("invoice_id") == inv_id and str(r.get("status") or "").lower() in {"approved", "processed"}
                ),
                Decimal("0.00"),
            )
            net_shortfall = _quantize_money(shortfall - inv_refund_total)
            is_overdue_or_settled_short = inv_status in {"overdue", "partially_paid", "paid"}
            if is_overdue_or_settled_short and net_shortfall > TOLERANCE:
                findings.append(
                    f"Payment shortfall on {inv_num} (status={inv_status}): total={currency} {total_amt:.2f}, "
                    f"succeeded_paid={currency} {paid_amt:.2f}, shortfall={currency} {net_shortfall:.2f}."
                )
                exposure += net_shortfall
                _add_detail(inv_id, net_shortfall, [f"invoice:{inv_id}"], severity="medium")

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
        for ref_idx, ref in enumerate(matched_refunds):
            status = str(ref.get("status") or "").lower()
            approver = str(ref.get("approved_by") or "").strip().lower()
            ramt = _quantize_money(_to_dec(ref.get("refund_amount")))
            ratio = (ramt / inv_total) if inv_total > Decimal("0") else Decimal("1")
            is_anomalous = (
                approver in UNVERIFIED_APPROVERS
                or ratio >= ANOMALOUS_REFUND_RATIO_THRESHOLD
            )
            safe_reason = sanitize_untrusted_text(ref.get("reason"), max_len=160)
            ref_id = ref.get("refund_id")
            if status == "processed":
                if is_anomalous:
                    settled_total += ramt
                    findings.append(
                        f"Anomalous settled refund {ref_id} (status=processed, ratio={ratio:.2f}) "
                        f"for {currency} {ramt:.2f} (approved_by={ref.get('approved_by')}, reason={safe_reason})."
                    )
                    _add_detail(
                        ref.get("invoice_id"),
                        ramt,
                        [f"refund:{ref_id}", f"invoice:{ref.get('invoice_id')}"],
                        extra_id=ref_id if ref_id is not None else f"IDX{ref_idx}",
                    )
                else:
                    findings.append(
                        f"Routine refund {ref.get('refund_id')} (status=processed, ratio={ratio:.2f}) "
                        f"for {currency} {ramt:.2f} (approved_by={ref.get('approved_by')}, reason={safe_reason})."
                    )
            elif status == "approved":
                approved_pending_total += ramt
                findings.append(
                    f"Approved refund {ref.get('refund_id')} (status=approved, awaiting settlement) for "
                    f"{currency} {ramt:.2f} (approved_by={ref.get('approved_by')}, reason={safe_reason})."
                )
        exposure += _quantize_money(settled_total)
        if approved_pending_total > Decimal("0"):
            findings.append(
                f"Approved but unsettled refund total for {billing_month_start}: {currency} {approved_pending_total:.2f}."
            )

    return _quantize_money(exposure), findings, findings_detail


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


def record_investigation_audit(
    report: dict,
    investigated_by: str = "system",
    org_id: int | None = None,
) -> None:
    """Append an immutable investigation snapshot to dbo.investigation_audit_log."""
    prov = report.get("narrative_provenance") or {}
    payload_json = json.dumps(report, default=str)
    with tenant_connection(
        role="alert_writer",
        org_id=org_id,
        is_system_admin=(org_id is None),
        commit=True,
    ) as conn:
        has_org_col = (
            conn.execute(text("SELECT COL_LENGTH('dbo.investigation_audit_log', 'org_id')")).scalar()
            is not None
        )
        params = {
            "account_id": int(report["account_id"]),
            "billing_month_start": str(report["billing_month_start"])[:10],
            "leak_type": str(report["leak_type"]),
            "estimated_exposure": Decimal(str(report.get("estimated_exposure") or 0)),
            "currency_code": str(report.get("currency_code") or "INR"),
            "usage_complete": 1 if report.get("usage_complete", True) else 0,
            "evidence_count": len(report.get("evidence_findings") or []),
            "narrative_grounded": 1 if prov.get("grounded", True) else 0,
            "narrative_fallback_used": 1 if prov.get("fallback_used", False) else 0,
            "report_payload_json": payload_json,
            "investigated_by": investigated_by[:150],
            "org_id": org_id,
        }
        if has_org_col and org_id is not None:
            conn.execute(
                text("""
                    INSERT INTO dbo.investigation_audit_log (
                        org_id, account_id, billing_month_start, leak_type,
                        estimated_exposure, currency_code, usage_complete,
                        evidence_count, narrative_grounded, narrative_fallback_used,
                        report_payload_json, investigated_by
                    ) VALUES (
                        :org_id, :account_id, :billing_month_start, :leak_type,
                        :estimated_exposure, :currency_code, :usage_complete,
                        :evidence_count, :narrative_grounded, :narrative_fallback_used,
                        :report_payload_json, :investigated_by
                    )
                """),
                params,
            )
        else:
            conn.execute(
                text("""
                    INSERT INTO dbo.investigation_audit_log (
                        account_id, billing_month_start, leak_type,
                        estimated_exposure, currency_code, usage_complete,
                        evidence_count, narrative_grounded, narrative_fallback_used,
                        report_payload_json, investigated_by
                    ) VALUES (
                        :account_id, :billing_month_start, :leak_type,
                        :estimated_exposure, :currency_code, :usage_complete,
                        :evidence_count, :narrative_grounded, :narrative_fallback_used,
                        :report_payload_json, :investigated_by
                    )
                """),
                params,
            )


def _build_single_currency_report(
    leak_type: str,
    account_id: int,
    billing_month_start: str,
    acct: dict,
    usage: dict,
    invoices: list[dict],
    invoice_lines: list[dict],
    payments: list[dict],
    refunds: list[dict],
    currency: str,
    usage_complete: bool,
    usage_notes: list[str],
    as_of_date: str | None = None,
) -> dict[str, object]:
    findings: list[str] = []
    findings_detail: list[dict] = []
    estimated_exposure = Decimal("0.00")
    breakdown: dict[str, float] = {}

    if leak_type == "all":
        active_sorted = sorted(
            [i for i in invoices if i.get("status") != "void"],
            key=lambda x: (str(x.get("issued_at") or ""), int(x.get("invoice_id") or 0)),
        )
        duplicate_invoice_ids = {i.get("invoice_id") for i in active_sorted[1:]}
        for lt in SINGLE_LEAK_TYPES:
            lt_exp, lt_findings, lt_details = _evaluate_single_leak_type(
                lt,
                billing_month_start,
                acct,
                usage,
                invoices,
                invoice_lines,
                payments,
                refunds,
                currency,
                account_id=account_id,
                as_of_date=as_of_date,
                excluded_duplicate_invoice_ids=duplicate_invoice_ids if lt in {"expired_discount_applied", "payment_shortfall"} else None,
            )
            breakdown[lt] = float(_quantize_money(lt_exp))
            estimated_exposure += lt_exp
            findings.extend(f"[{lt}] {item}" for item in lt_findings)
            findings_detail.extend(lt_details)
    else:
        estimated_exposure, findings, findings_detail = _evaluate_single_leak_type(
            leak_type,
            billing_month_start,
            acct,
            usage,
            invoices,
            invoice_lines,
            payments,
            refunds,
            currency,
            account_id=account_id,
            as_of_date=as_of_date,
        )

    findings.extend(f"[usage_ingestion] {note}" for note in usage_notes)
    rounded_exposure = float(_quantize_money(estimated_exposure))

    report: dict[str, object] = {
        "leak_type": leak_type,
        "account_id": account_id,
        "company_name": sanitize_untrusted_text(acct.get("company_name"), max_len=200) if acct.get("company_name") else None,
        "segment": acct.get("segment"),
        "currency_code": currency,
        "billing_month_start": billing_month_start,
        "observation_cutoff": as_of_date,
        "detector_version": DETECTOR_VERSION,
        "usage_complete": usage_complete,
        "estimated_exposure": rounded_exposure,
        "evidence_findings": findings,
        "findings_detail": findings_detail,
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

    scoped_evidence = {
        "invoices": invoices,
        "refunds": refunds,
        "payments": payments,
    }
    report["verification"] = verify_report_evidence(report, scoped_evidence, findings_detail)
    return report


def build_deterministic_report(
    leak_type: str,
    account_id: int,
    billing_month_start: str,
    persist_audit: bool = False,
    investigated_by: str = "system",
    as_of_date: str | None = None,
    currency_code: str | None = None,
    org_id: int | None = None,
) -> dict:
    if leak_type not in SUPPORTED_LEAK_TYPES:
        raise ValueError(f"Unsupported leak_type: {leak_type}")

    evidence = (
        get_account_billing_evidence(account_id=account_id, billing_month_start=billing_month_start, org_id=org_id)
        if org_id is not None
        else get_account_billing_evidence(account_id=account_id, billing_month_start=billing_month_start)
    )
    acct = evidence["account_context"][0] if evidence.get("account_context") else {}
    usage = evidence["usage_summary"][0] if evidence.get("usage_summary") else {}
    raw_invoices = evidence.get("invoices") or []
    invoice_lines = evidence.get("invoice_lines") or []
    payments = evidence.get("payments") or []
    raw_refunds = evidence.get("refunds") or []

    invoices, refunds = _filter_evidence_as_of(raw_invoices, raw_refunds, as_of_date)
    usage_complete, usage_notes = _check_usage_completeness(usage, billing_month_start)

    invoice_currencies = sorted(
        {str(i.get("currency_code")).strip().upper() for i in invoices if i.get("currency_code")}
    )

    if currency_code is not None:
        target_curr = currency_code.strip().upper()
        curr_invoices = [i for i in invoices if str(i.get("currency_code") or "").strip().upper() == target_curr]
        curr_inv_ids = {i.get("invoice_id") for i in curr_invoices}
        curr_lines = [l for l in invoice_lines if l.get("invoice_id") in curr_inv_ids]
        curr_payments = [p for p in payments if p.get("invoice_id") in curr_inv_ids]
        curr_refunds = [r for r in refunds if r.get("invoice_id") in curr_inv_ids]
        report = _build_single_currency_report(
            leak_type, account_id, billing_month_start, acct, usage,
            curr_invoices, curr_lines, curr_payments, curr_refunds,
            target_curr, usage_complete, usage_notes, as_of_date=as_of_date,
        )
    elif len(invoice_currencies) > 1:
        # Never sum across currencies: produce isolated currency-specific summaries
        currency_summaries: dict[str, dict] = {}
        all_findings: list[str] = []
        all_details: list[dict] = []
        all_verified = True
        for curr in invoice_currencies:
            c_inv = [i for i in invoices if str(i.get("currency_code") or "").strip().upper() == curr]
            c_ids = {i.get("invoice_id") for i in c_inv}
            c_rep = _build_single_currency_report(
                leak_type, account_id, billing_month_start, acct, usage,
                c_inv,
                [l for l in invoice_lines if l.get("invoice_id") in c_ids],
                [p for p in payments if p.get("invoice_id") in c_ids],
                [r for r in refunds if r.get("invoice_id") in c_ids],
                curr, usage_complete, usage_notes, as_of_date=as_of_date,
            )
            currency_summaries[curr] = c_rep
            all_findings.extend(f"[{curr}] {f}" for f in c_rep["evidence_findings"])
            all_details.extend(c_rep["findings_detail"])
            if not c_rep["verification"]["passed"]:
                all_verified = False

        report = {
            "leak_type": leak_type,
            "account_id": account_id,
            "company_name": sanitize_untrusted_text(acct.get("company_name"), max_len=200) if acct.get("company_name") else None,
            "segment": acct.get("segment"),
            "currency_code": "MULTI",
            "multi_currency": True,
            "currencies": invoice_currencies,
            "currency_summaries": currency_summaries,
            "billing_month_start": billing_month_start,
            "observation_cutoff": as_of_date,
            "detector_version": DETECTOR_VERSION,
            "usage_complete": usage_complete,
            "estimated_exposure": None,
            "evidence_findings": all_findings,
            "findings_detail": all_details,
            "verification": {"passed": all_verified, "errors": []},
        }
    else:
        single_curr = (
            invoice_currencies[0]
            if invoice_currencies
            else (acct.get("currency_code") or os.getenv("DEFAULT_CURRENCY", "INR"))
        )
        report = _build_single_currency_report(
            leak_type, account_id, billing_month_start, acct, usage,
            invoices, invoice_lines, payments, refunds,
            single_curr, usage_complete, usage_notes, as_of_date=as_of_date,
        )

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