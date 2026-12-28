import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.agents.investigator import build_deterministic_report
from src.agents.narrative_agent import synthesize_grounded_narrative
from src.agents.sql_tools import _execute_parameterized_select
from src.api.main import app
from src.detection.anomaly_detector import (
    score_ml_features,
    train_and_save_model_artifact,
)


def test_run_safe_select_blocks_write_multi_statement_and_eval_schema():
    with pytest.raises(ValueError):
        _execute_parameterized_select("DELETE FROM dbo.invoices")
    with pytest.raises(ValueError):
        _execute_parameterized_select("SELECT 1; SELECT 2")
    with pytest.raises(PermissionError):
        _execute_parameterized_select("SELECT * FROM evaluation.eval_leakage_ground_truth")


def test_build_deterministic_report_uses_dynamic_tax_and_reconciliation():
    mock_evidence = {
        "account_context": [
            {
                "company_name": "Test Corp",
                "segment": "SMB",
                "currency_code": "USD",
                "included_seats": 5,
                "extra_seat_price": 100.0,
                "included_api_calls": 100000,
                "overage_rate_per_1k": 10.0,
                "discount_expires_at": None,
            }
        ],
        "invoices": [
            {
                "invoice_id": 1,
                "invoice_number": "INV-202607-00001",
                "billing_period_start": "2026-07-01",
                "base_amount": 1000.0,
                "overage_amount": 0.0,
                "discount_amount": 0.0,
                "tax_amount": 100.0,
                "total_amount": 1100.0,
                "currency_code": "USD",
                "status": "paid",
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
        "payments": [
            {
                "payment_id": 1,
                "invoice_id": 1,
                "amount_paid": 1100.0,
                "status": "succeeded",
            }
        ],
    }

    with patch(
        "src.agents.investigator.get_account_billing_evidence",
        return_value=mock_evidence,
    ):
        report = build_deterministic_report(
            "underbilling_overage",
            account_id=1,
            billing_month_start="2026-07-01",
        )

    assert report["currency_code"] == "USD"
    assert report["estimated_exposure"] == 440.0
    assert "estimated_exposure_inr" not in report
    assert report["reconciliation"]["is_fully_paid"] is True


def test_synthesize_grounded_narrative_blocks_ungrounded_numbers_and_dates(
    monkeypatch,
):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")

    report = {
        "leak_type": "underbilling_overage",
        "account_id": 14,
        "company_name": "Vanguard Digital 015",
        "currency_code": "INR",
        "billing_month_start": "2026-07-01",
        "estimated_exposure_inr": 13924.0,
        "evidence_findings": [
            "Usage vs billing gap on INV-202607-00179."
        ],
    }

    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=(
                    "Exposure is INR 99,999.00 on "
                    "2026-12-25 for account 14."
                )
            )
        )
    ]

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response

    with patch(
        "src.agents.narrative_agent.OpenAI",
        return_value=mock_client,
    ):
        summary = synthesize_grounded_narrative(report)

    assert "99,999.00" not in summary
    assert "2026-12-25" not in summary
    assert "13,924.00" in summary


def test_api_validation_and_auth(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("ALLOW_DEV_API_KEY", "1")
    monkeypatch.setenv("API_KEY", "unit-test-secret")
    monkeypatch.setenv("ALLOW_ALL_ACCOUNTS", "1")
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/leaks/summary").status_code == 401

    bad_date = client.post(
        "/investigate",
        headers={"X-API-Key": "unit-test-secret"},
        json={
            "leak_type": "all",
            "account_id": 1,
            "billing_month_start": "2026-07-15",
        },
    )

    assert bad_date.status_code in (400, 422)


def test_score_ml_features_out_of_sample_and_artifact_persistence(tmp_path: Path):
    rows = []
    for acct_id in range(1, 15):
        for m in range(1, 10):
            is_normal_refund = acct_id == 2 and m == 3
            is_spike = acct_id == 1 and m == 9
            refund_amt = 13000.0 if is_spike else (1500.0 if is_normal_refund else 0.0)
            rows.append(
                {
                    "account_id": acct_id,
                    "segment": "SMB",
                    "billing_month": f"2026-{m:02d}-01",
                    "currency_code": "INR",
                    "usage_complete": True,
                    "invoice_count": 1,
                    "gross_billed_amount": 15000.0,
                    "refund_count": 1 if refund_amt > 0 else 0,
                    "total_refund_amount": refund_amt,
                    "refund_to_billing_ratio": round(refund_amt / 15000.0, 4),
                }
            )

    df = pd.DataFrame(rows)
    artifact_file = tmp_path / "iforest_test.joblib"
    artifact = train_and_save_model_artifact(df, artifact_path=artifact_file)
    assert artifact_file.exists()
    assert artifact["model_version"] == "iforest-v2"

    scored = score_ml_features(df, artifact_path=artifact_file)
    spike_row = scored[(scored["account_id"] == 1) & (scored["billing_month"] == "2026-09-01")].iloc[0]
    assert bool(spike_row["is_ml_anomaly"]) is True


@pytest.mark.skipif(not os.getenv("MSSQL_AGENT_PASSWORD"), reason="Live DB credentials not configured")
def test_live_db_agent_readonly_cannot_read_evaluation():
    with pytest.raises(Exception):
        _execute_parameterized_select("SELECT COUNT(*) AS c FROM evaluation.eval_leakage_ground_truth")


def test_fail_closed_tenant_auth_on_summary_and_investigate(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("ALLOW_DEV_API_KEY", "1")
    monkeypatch.setenv("API_KEY", "unit-test-secret")
    monkeypatch.delenv("ALLOWED_ACCOUNT_IDS", raising=False)
    monkeypatch.delenv("ALLOW_ALL_ACCOUNTS", raising=False)
    client = TestClient(app)

    assert client.get("/leaks/summary", headers={"X-API-Key": "unit-test-secret"}).status_code == 403
    assert (
        client.post(
            "/investigate",
            headers={"X-API-Key": "unit-test-secret"},
            json={"leak_type": "all", "account_id": 1, "billing_month_start": "2026-07-01"},
        ).status_code
        == 403
    )

    monkeypatch.setenv("ALLOWED_ACCOUNT_IDS", "1, 5")
    monkeypatch.setenv("PERSIST_INVESTIGATION_AUDIT", "0")
    with patch("src.api.main.build_deterministic_report", return_value={"leak_type": "all", "account_id": 1}):
        allowed_resp = client.post(
            "/investigate",
            headers={"X-API-Key": "unit-test-secret"},
            json={"leak_type": "all", "account_id": 1, "billing_month_start": "2026-07-01"},
        )
        assert allowed_resp.status_code == 200


def test_patch_alert_writes_immutable_history(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("ALLOW_DEV_API_KEY", "1")
    monkeypatch.setenv("API_KEY", "unit-test-secret")
    monkeypatch.setenv("ALLOWED_ACCOUNT_IDS", "14")
    client = TestClient(app)

    mock_conn = MagicMock()
    mock_conn.execute.return_value.rowcount = 1
    mock_conn.execute.return_value.scalar.return_value = None

    with (
        patch("src.api.main.fetch_alert_by_id", return_value={"alert_id": 7, "account_id": 14, "status": "open"}),
        patch("src.api.main.tenant_connection") as mock_tc,
    ):
        mock_tc.return_value.__enter__.return_value = mock_conn
        resp = client.patch(
            "/alerts/7",
            headers={"X-API-Key": "unit-test-secret"},
            json={"status": "acknowledged", "assigned_to": "revops_lead", "resolution_notes": "Reviewing invoice"},
        )

    assert resp.status_code == 200
    assert resp.json() == {
        "alert_id": 7,
        "previous_status": "open",
        "status": "acknowledged",
        "changed_by": "user:0:dev-service@local",
    }
    assert mock_conn.execute.call_count == 3