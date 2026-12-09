from unittest.mock import MagicMock, patch
import pytest

from src.agents.investigator import build_deterministic_report
from src.agents.narrative_agent import synthesize_grounded_narrative
from src.agents.sql_tools import run_safe_select


def test_run_safe_select_blocks_write_and_multi_statement():
    with pytest.raises(ValueError):
        run_safe_select("DELETE FROM dbo.invoices")
    with pytest.raises(ValueError):
        run_safe_select("SELECT 1; SELECT 2")


def test_build_deterministic_report_calculates_overage_with_gst():
    mock_evidence = {
        "account_context": [
            {
                "company_name": "Test Corp",
                "segment": "SMB",
                "included_seats": 5,
                "extra_seat_price": 1000.0,
                "included_api_calls": 100000,
                "overage_rate_per_1k": 50.0,
                "discount_expires_at": None,
            }
        ],
        "invoices": [
            {
                "invoice_number": "INV-202607-00001",
                "overage_amount": 0.0,
                "discount_amount": 0.0,
                "total_amount": 15000.0,
                "issued_at": "2026-07-31 06:00:00",
            }
        ],
        "usage_summary": [
            {
                "usage_days": 31,
                "peak_active_seats": 7,
                "total_api_calls": 120000,
            }
        ],
        "refunds": [],
    }

    with patch("src.agents.investigator.get_account_billing_evidence", return_value=mock_evidence):
        report = build_deterministic_report("underbilling_overage", account_id=1, billing_month_start="2026-07-01")

    # (2 extra seats * 1000 + 20 * 50) * 1.18 = 3000 * 1.18 = 3540.0
    assert report["estimated_exposure_inr"] == 3540.0
    assert len(report["evidence_findings"]) == 1


def test_synthesize_grounded_narrative_falls_back_without_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    report = {
        "leak_type": "underbilling_overage",
        "account_id": 14,
        "company_name": "Vanguard Digital 015",
        "billing_month_start": "2026-07-01",
        "estimated_exposure_inr": 13924.0,
        "evidence_findings": ["Usage vs billing gap on INV-202607-00179."],
    }

    summary = synthesize_grounded_narrative(report)
    assert "14" in summary
    assert "Vanguard Digital 015" in summary
    assert "13,924.00" in summary


def test_synthesize_grounded_narrative_blocks_ungrounded_numbers(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    report = {
        "leak_type": "underbilling_overage",
        "account_id": 14,
        "company_name": "Vanguard Digital 015",
        "billing_month_start": "2026-07-01",
        "estimated_exposure_inr": 13924.0,
        "evidence_findings": ["Usage vs billing gap on INV-202607-00179."],
    }

    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(message=MagicMock(content="Estimated exposure is INR 99,999.00 for account 14."))
    ]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response

    with patch("src.agents.narrative_agent.OpenAI", return_value=mock_client):
        summary = synthesize_grounded_narrative(report)

    assert "99,999.00" not in summary
    assert "13,924.00" in summary