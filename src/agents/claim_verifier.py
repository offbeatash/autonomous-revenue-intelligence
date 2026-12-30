"""Deterministic claim-level evidence and financial verifier."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

from src.agents.narrative_agent import _is_strictly_grounded


def collect_valid_evidence_ids(
    report: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
) -> set[str]:
    ids: set[str] = set()
    bms = str(report.get("billing_month_start") or "")[:10]
    if bms:
        ids.add(f"usage:{bms}")
    if report.get("account_id") is not None:
        ids.add(f"account:{report['account_id']}")

    for detail in report.get("findings_detail") or []:
        if detail.get("finding_id"):
            ids.add(str(detail["finding_id"]))
        for ref in detail.get("evidence_refs") or []:
            ids.add(str(ref))

    if evidence:
        for inv in evidence.get("invoices") or []:
            if inv.get("invoice_id") is not None:
                ids.add(f"invoice:{inv['invoice_id']}")
        for pay in evidence.get("payments") or []:
            if pay.get("payment_id") is not None:
                ids.add(f"payment:{pay['payment_id']}")
        for ref in evidence.get("refunds") or []:
            if ref.get("refund_id") is not None:
                ids.add(f"refund:{ref['refund_id']}")
    return ids


def verify_claims(
    claims: list[dict[str, Any]],
    report: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically verify every claim's evidence IDs, numbers, dates, and currencies."""
    valid_ids = collect_valid_evidence_ids(report, evidence)
    source_json = json.dumps({"report": report, "evidence": evidence or {}}, default=str)

    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, raw in enumerate(claims):
        if not isinstance(raw, dict):
            rejected.append({"id": f"c_{idx}", "reason": "malformed_claim"})
            continue

        cid = str(raw.get("id") or f"c_{idx}")
        text = str(raw.get("text") or "").strip()
        ctype = str(raw.get("type") or "fact").lower()
        ev_ids = [str(x) for x in (raw.get("evidence_ids") or [])]

        if not text:
            rejected.append({"id": cid, "text": text, "reason": "empty_claim_text"})
            continue

        if ctype == "fact" and not ev_ids:
            rejected.append({"id": cid, "text": text, "reason": "missing_evidence_ids"})
            continue

        unknown_ids = [eid for eid in ev_ids if eid not in valid_ids]
        if unknown_ids:
            rejected.append({"id": cid, "text": text, "reason": f"unknown_evidence_ids:{unknown_ids}"})
            continue

        grounded, reason = _is_strictly_grounded(text, source_json)
        if not grounded:
            rejected.append({"id": cid, "text": text, "reason": reason})
            continue

        # Check account_id references if explicitly mentioned as 'account <N>'
        acct_mentions = re.findall(r"\baccount\s+(\d+)\b", text, re.IGNORECASE)
        expected_aid = str(report.get("account_id") or "")
        if expected_aid and any(m != expected_aid for m in acct_mentions):
            rejected.append({"id": cid, "text": text, "reason": "account_id_mismatch"})
            continue

        verified.append(
            {
                "id": cid,
                "text": text,
                "type": ctype if ctype in {"fact", "interpretation", "recommendation"} else "fact",
                "evidence_ids": ev_ids,
                "verification_status": "verified",
            }
        )

    return {
        "all_verified": len(rejected) == 0 and len(verified) > 0,
        "verified_claims": verified,
        "rejected_claims": rejected,
    }
