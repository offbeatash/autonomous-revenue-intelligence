import json
import logging
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api.main import app
from src.auth.security import AuthContext, create_access_token
from src.jobs.investigation_jobs import create_investigation_job, execute_investigation_job
from src.observability.logger import (
    JsonLogFormatter,
    correlation_id_var,
    record_application_event,
    redact_sensitive,
)


def test_structured_json_logging_and_redaction():
    tok = correlation_id_var.set("corr-abc-123")
    try:
        fmt = JsonLogFormatter()
        rec = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
        parsed = json.loads(fmt.format(rec))
        assert parsed["correlation_id"] == "corr-abc-123"
        assert "timestamp_utc" in parsed

        redacted = redact_sensitive(
            {"password": "secret", "nested": {"jwt_token": "abc", "account_id": 5}}
        )
        assert redacted["password"] == "[REDACTED]"
        assert redacted["nested"]["jwt_token"] == "[REDACTED]"
        assert redacted["nested"]["account_id"] == 5
    finally:
        correlation_id_var.reset(tok)


def test_record_application_event_handles_db_failure_gracefully():
    bad_engine = MagicMock()
    bad_engine.begin.side_effect = RuntimeError("DB offline")
    ok = record_application_event("api_test", "api", org_id=1, engine=bad_engine)
    assert ok is False


def test_api_correlation_id_and_async_job_endpoints(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-jwt-secret-key-at-least-32-bytes")
    token = create_access_token(AuthContext(user_id=1, email="a@org1.com", org_id=1, role="analyst"))
    hdr = {"Authorization": f"Bearer {token}", "X-Correlation-ID": "trace-xyz-999"}
    client = TestClient(app)

    h = client.get("/health", headers=hdr)
    assert h.status_code == 200
    assert h.headers["X-Correlation-ID"] == "trace-xyz-999"

    with (
        patch("src.api.main.verify_account_in_org", return_value=True),
        patch("src.api.main.create_investigation_job", return_value=({"job_id": "job1", "org_id": 1, "status": "queued", "correlation_id": "trace-xyz-999"}, True)),
        patch("src.api.main.execute_investigation_job") as spy_exec,
    ):
        resp = client.post(
            "/investigations/jobs",
            headers=hdr,
            json={"leak_type": "all", "account_id": 5, "billing_month_start": "2026-09-01"},
        )
    assert resp.status_code == 202
    assert resp.json()["job_id"] == "job1"
    assert spy_exec.called

    with patch("src.api.main.get_investigation_job", return_value=None):
        not_found = client.get("/investigations/jobs/other_org_job", headers=hdr)
    assert not_found.status_code == 404


def test_async_job_idempotency_and_execution_persistence():
    mock_conn = MagicMock()
    mock_conn.execute.return_value.mappings.return_value.first.return_value = {
        "job_id": "existing_1",
        "org_id": 1,
        "account_id": 5,
        "billing_month_start": "2026-09-01",
        "leak_type": "all",
        "status": "completed",
        "idempotency_key": "k1",
        "correlation_id": "c1",
        "created_at": "2026-09-01",
    }
    mock_engine = MagicMock()
    mock_engine.begin.return_value.__enter__.return_value = mock_conn

    job, created = create_investigation_job(
        org_id=1, account_id=5, billing_month_start="2026-09-01",
        leak_type="all", created_by="user:1:a@org1.com", idempotency_key="k1", engine=mock_engine,
    )
    assert created is False
    assert job["job_id"] == "existing_1"

    with (
        patch("src.jobs.investigation_jobs.build_deterministic_report", return_value={"account_id": 5, "billing_month_start": "2026-09-01", "leak_type": "all", "estimated_exposure": 0.0, "currency_code": "INR"}),
        patch("src.jobs.investigation_jobs.run_bounded_tool_loop", return_value={"used_tool_loop": False, "ambiguity_reasons": [], "claims": [], "rejected_claims": [], "reason": "not_ambiguous", "fallback_used": True, "narrative": "ok"}),
        patch("src.jobs.investigation_jobs.record_investigation_audit"),
        patch("src.jobs.investigation_jobs.record_application_event"),
    ):
        res = execute_investigation_job(
            job_id="job_new", org_id=1, account_id=5, billing_month_start="2026-09-01",
            leak_type="all", created_by="user:1:a@org1.com", correlation_id="c2", engine=mock_engine,
        )
    assert res["status"] == "completed"
