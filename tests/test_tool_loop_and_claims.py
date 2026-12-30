import json
from unittest.mock import MagicMock, patch

from src.agents.claim_verifier import verify_claims
from src.agents.narrative_agent import run_bounded_tool_loop
from src.agents.tool_registry import InvestigationToolRegistry


def _sample_report(usage_complete=True):
    return {
        "leak_type": "anomalous_refund_spike",
        "account_id": 14,
        "company_name": "Acme SaaS",
        "currency_code": "INR",
        "billing_month_start": "2026-09-01",
        "usage_complete": usage_complete,
        "estimated_exposure": 12500.0,
        "exposure_breakdown": {"anomalous_refund_spike": 12500.0},
        "findings_detail": [
            {
                "finding_id": "ANOMALOUS_REFUND_SPIKE:14:2026-09-01:101:5",
                "evidence_refs": ["refund:5", "invoice:101"],
            }
        ],
        "reconciliation": {"approved_refund_total": 0.0},
    }


def _sample_evidence():
    return {
        "invoices": [{"invoice_id": 101, "total_amount": 15000.0}],
        "refunds": [{"refund_id": 5, "invoice_id": 101, "refund_amount": 12500.0}],
    }


def test_tool_registry_blocks_unknown_tool_bad_args_and_cross_account():
    reg = InvestigationToolRegistry()
    assert reg.execute("drop_table", {"account_id": 14}, authorized_account_id=14)["error"] == "unknown_tool:drop_table"
    assert reg.execute("get_period_invoices", {"account_id": 14}, authorized_account_id=14)["error"].startswith("missing_arguments")
    assert reg.execute("get_account_context", {"account_id": 99}, authorized_account_id=14)["error"] == "cross_account_access_denied"


def test_claim_verifier_rejects_invented_ids_wrong_amounts_and_wrong_currency():
    rep = _sample_report()
    ev = _sample_evidence()
    res = verify_claims(
        [
            {"id": "c1", "text": "Account 14 had refund 5 of INR 12,500.00.", "type": "fact", "evidence_ids": ["refund:5"]},
            {"id": "c2", "text": "Refund 5 was INR 15,000.00.", "type": "fact", "evidence_ids": ["refund:999"]},
            {"id": "c3", "text": "Refund was USD 12,500.00.", "type": "fact", "evidence_ids": ["refund:5"]},
            {"id": "c4", "text": "Review refund approval policy.", "type": "recommendation", "evidence_ids": []},
        ],
        rep,
        ev,
    )
    assert len(res["verified_claims"]) == 2
    assert {c["id"] for c in res["verified_claims"]} == {"c1", "c4"}
    assert {c["id"] for c in res["rejected_claims"]} == {"c2", "c3"}


def test_tool_loop_skips_simple_case_and_executes_ambiguous_case(monkeypatch):
    monkeypatch.delenv("DISABLE_NARRATIVE_LLM", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")

    # Simple case -> no LLM call
    simple = run_bounded_tool_loop(_sample_report(usage_complete=True), _sample_evidence())
    assert simple["used_tool_loop"] is False
    assert simple["reason"] == "not_ambiguous"

    # Ambiguous case -> 1 tool call + final verified claims
    r1 = MagicMock()
    r1.choices = [MagicMock(message=MagicMock(content=json.dumps({"action": "tool", "tool": "get_period_refunds", "arguments": {"account_id": 14, "billing_month_start": "2026-09-01"}})))]
    r2 = MagicMock()
    r2.choices = [MagicMock(message=MagicMock(content=json.dumps({"action": "final", "claims": [{"id": "c1", "text": "Account 14 had INR 12,500.00 refund on 2026-09-01.", "type": "fact", "evidence_ids": ["refund:5"]}]})))]

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [r1, r2]

    with patch("src.agents.tool_registry.fetch_period_refunds", return_value=[{"refund_id": 5, "refund_amount": 12500.0}]):
        out = run_bounded_tool_loop(_sample_report(usage_complete=False), _sample_evidence(), org_id=1, client=mock_client)
    assert out["used_tool_loop"] is True
    assert out["fallback_used"] is False
    assert len(out["tool_calls"]) == 1
    assert len(out["claims"]) == 1


def test_tool_loop_prevents_repeated_calls_max_iter_and_handles_malformed_output(monkeypatch):
    monkeypatch.delenv("DISABLE_NARRATIVE_LLM", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")

    dup_resp = MagicMock()
    dup_resp.choices = [MagicMock(message=MagicMock(content=json.dumps({"action": "tool", "tool": "get_account_context", "arguments": {"account_id": 14}})))]
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [dup_resp, dup_resp]

    with patch("src.agents.tool_registry.fetch_account_context", return_value=[{"account_id": 14}]):
        rep_out = run_bounded_tool_loop(_sample_report(usage_complete=False), _sample_evidence(), client=mock_client)
    assert rep_out["fallback_used"] is True
    assert rep_out["reason"] == "repeated_tool_call"

    bad_client = MagicMock()
    bad_client.chat.completions.create.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content="not-json"))])
    mal_out = run_bounded_tool_loop(_sample_report(usage_complete=False), _sample_evidence(), client=bad_client)
    assert mal_out["fallback_used"] is True
    assert "llm_or_parse_error" in mal_out["reason"]
