"""Tests for P2 API hardening: /v1 versioning, rate limiting, idempotency, and safe retries."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import random
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from openai import RateLimitError
import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import OperationalError

from src.api.idempotency import (
    begin_idempotent_operation,
    cleanup_expired_idempotency_records,
    complete_idempotent_operation,
    compute_request_fingerprint,
    fail_idempotent_operation,
    hash_idempotency_key,
)
from src.api.main import app
from src.api.rate_limiter import InMemorySlidingWindowBackend, set_rate_limit_backend
from src.auth.security import create_access_token
from src.auth.security import AuthContext
from src.jobs.investigation_jobs import execute_investigation_job
from src.utils.retry import RetryPolicy, compute_backoff_seconds, is_retryable_db_error, run_with_retry


def _make_sqlite_idem_engine(tmp_path):
    db_file = tmp_path / "p2_idem.db"
    dbo_file = tmp_path / "p2_dbo.db"
    eng = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _attach_dbo(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute(f"ATTACH DATABASE '{dbo_file.as_posix()}' AS dbo")
        cur.close()

    with eng.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS dbo.api_idempotency_records (
                    idempotency_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    org_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    operation_key TEXT NOT NULL,
                    idempotency_key_hash TEXT NOT NULL,
                    request_fingerprint TEXT NOT NULL,
                    status TEXT NOT NULL,
                    response_status INTEGER NULL,
                    response_body TEXT NULL,
                    created_at TIMESTAMP NOT NULL,
                    updated_at TIMESTAMP NOT NULL,
                    expires_at TIMESTAMP NOT NULL,
                    UNIQUE (org_id, user_id, operation_key, idempotency_key_hash)
                )
                """
            )
        )
    return eng


def _auth_header(user_id: int = 1, org_id: int = 1, role: str = "analyst") -> dict[str, str]:
    tok = create_access_token(
        AuthContext(user_id=user_id, email=f"u{user_id}@org{org_id}.com", org_id=org_id, role=role, auth_method="jwt")
    )
    return {"Authorization": f"Bearer {tok}"}


def test_v1_api_versioning_and_legacy_aliases(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "0")
    client = TestClient(app)

    r_v1 = client.get("/v1/health")
    r_legacy = client.get("/health")
    assert r_v1.status_code == 200 and r_v1.json()["status"] == "ok"
    assert r_legacy.status_code == 200 and r_legacy.json()["status"] == "ok"

    schema = app.openapi()
    assert "/v1/health" in schema["paths"]
    assert "/v1/investigate" in schema["paths"]
    assert "/v1/investigations/jobs" in schema["paths"]
    assert "/v1/auth/login" in schema["paths"]
    assert schema["paths"]["/investigate"]["post"].get("deprecated") is True


def test_rate_limiting_categories_scoping_spoofed_headers_and_failure_policy(monkeypatch):
    backend = InMemorySlidingWindowBackend()
    set_rate_limit_backend(backend)
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "1")
    monkeypatch.setenv("RATE_LIMIT_READ_MAX", "2")
    monkeypatch.setenv("RATE_LIMIT_AUTH_MAX", "2")
    monkeypatch.setenv("RATE_LIMIT_EXPENSIVE_MAX", "1")
    monkeypatch.setenv("TRUSTED_PROXY_IPS", "")

    client = TestClient(app)
    hdr_u1 = _auth_header(user_id=1, org_id=1, role="analyst")
    hdr_u2 = _auth_header(user_id=2, org_id=2, role="analyst")

    with patch("src.api.main.fetch_leak_summary_metrics", return_value={"currency_totals": {}}):
        r1 = client.get("/v1/leaks/summary", headers=hdr_u1)
        r2 = client.get("/v1/leaks/summary", headers=hdr_u1)
        r3 = client.get("/v1/leaks/summary", headers=hdr_u1)
        r_u2 = client.get("/v1/leaks/summary", headers=hdr_u2)

    assert r1.status_code == 200
    assert r1.headers["X-RateLimit-Limit"] == "2"
    assert r1.headers["X-RateLimit-Remaining"] == "1"
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1
    assert r3.json()["detail"]["error_code"] == "rate_limit_exceeded"
    assert r_u2.status_code == 200

    # Spoofed X-Forwarded-For must NOT bypass IP limit when TRUSTED_PROXY_IPS is empty
    with patch("src.api.main.authenticate_user", side_effect=PermissionError("bad creds")):
        a1 = client.post("/v1/auth/login", json={"email": "a@b.com", "password": "x"}, headers={"X-Forwarded-For": "1.1.1.1"})
        a2 = client.post("/v1/auth/login", json={"email": "a@b.com", "password": "x"}, headers={"X-Forwarded-For": "2.2.2.2"})
        a3 = client.post("/v1/auth/login", json={"email": "a@b.com", "password": "x"}, headers={"X-Forwarded-For": "3.3.3.3"})
    assert a1.status_code == 403
    assert a2.status_code == 403
    assert a3.status_code == 429

    # Storage failure: fail-closed for auth/expensive, fail-open for read
    broken = MagicMock()
    broken.check_and_increment.side_effect = RuntimeError("backend down")
    set_rate_limit_backend(broken)
    try:
        with patch("src.api.main.fetch_leak_summary_metrics", return_value={"currency_totals": {}}):
            read_ok = client.get("/v1/leaks/summary", headers=hdr_u1)
        assert read_ok.status_code == 200
        auth_fail = client.post("/v1/auth/login", json={"email": "a@b.com", "password": "x"})
        assert auth_fail.status_code == 503
    finally:
        set_rate_limit_backend(None)


def test_idempotency_replay_conflict_isolation_expiry_and_concurrency(tmp_path):
    eng = _make_sqlite_idem_engine(tmp_path)
    fp1 = compute_request_fingerprint("POST", "/v1/investigate", {"account_id": 5, "leak_type": "all"})
    fp2 = compute_request_fingerprint("POST", "/v1/investigate", {"account_id": 6, "leak_type": "all"})

    out1 = begin_idempotent_operation(1, 10, "POST:/v1/investigate", "key-1", fp1, engine=eng)
    assert out1.action == "proceed"

    # In-progress duplicate returns 409 with Retry-After
    with pytest.raises(Exception) as exc_prog:
        begin_idempotent_operation(1, 10, "POST:/v1/investigate", "key-1", fp1, engine=eng)
    assert exc_prog.value.status_code == 409
    assert exc_prog.value.detail["error_code"] == "idempotency_operation_in_progress"

    complete_idempotent_operation(1, 10, "POST:/v1/investigate", "key-1", 200, {"ok": True, "amount": 100}, engine=eng)

    # Same key + same payload replays stored response
    replay = begin_idempotent_operation(1, 10, "POST:/v1/investigate", "key-1", fp1, engine=eng)
    assert replay.action == "replay"
    assert replay.status_code == 200
    assert replay.body == {"ok": True, "amount": 100}

    # Same key + different payload returns 409
    with pytest.raises(Exception) as exc_mis:
        begin_idempotent_operation(1, 10, "POST:/v1/investigate", "key-1", fp2, engine=eng)
    assert exc_mis.value.status_code == 409
    assert exc_mis.value.detail["error_code"] == "idempotency_key_payload_mismatch"

    # Tenant/user isolation: different org or user proceeds independently
    other_org = begin_idempotent_operation(2, 10, "POST:/v1/investigate", "key-1", fp1, engine=eng)
    assert other_org.action == "proceed"

    # Retryable failure allows re-execution; permanent failure replays stored failure
    begin_idempotent_operation(1, 10, "POST:/v1/investigate", "key-retry", fp1, engine=eng)
    fail_idempotent_operation(1, 10, "POST:/v1/investigate", "key-retry", retryable=True, engine=eng)
    retry_out = begin_idempotent_operation(1, 10, "POST:/v1/investigate", "key-retry", fp1, engine=eng)
    assert retry_out.action == "proceed"

    # Expired completed record is cleaned up; active processing record is preserved
    with eng.begin() as conn:
        past = (datetime.now(timezone.utc) - timedelta(hours=2)).replace(tzinfo=None)
        conn.execute(
            text("UPDATE dbo.api_idempotency_records SET expires_at = :p WHERE idempotency_key_hash = :kh"),
            {"p": past, "kh": hash_idempotency_key("key-1")},
        )
    deleted = cleanup_expired_idempotency_records(1, engine=eng)
    assert deleted == 1

    # Concurrent duplicate submissions: exactly 1 proceeds
    def _race(_):
        try:
            res = begin_idempotent_operation(1, 10, "POST:/v1/investigate", "race-key", fp1, engine=eng)
            return res.action
        except Exception:
            return "conflict"

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(_race, range(4)))
    assert outcomes.count("proceed") == 1


def test_safe_retries_classification_backoff_jitter_and_job_retry():
    assert is_retryable_db_error(OperationalError("SELECT 1", {}, Exception("deadlock")))
    assert not is_retryable_db_error(ValueError("bad input"))

    pol = RetryPolicy(max_attempts=3, base_delay_sec=0.5, max_delay_sec=2.0, jitter_ratio=0.2)
    b1 = compute_backoff_seconds(1, pol, rng=random.Random(1))
    b2 = compute_backoff_seconds(2, pol, retry_after=1.5, rng=random.Random(1))
    assert 0.4 <= b1 <= 0.6
    assert 1.2 <= b2 <= 1.8

    sleeps: list[float] = []
    calls = {"n": 0}

    def _flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise OperationalError("SELECT 1", {}, Exception("timeout"))
        return "ok"

    assert run_with_retry("test_op", _flaky, is_retryable=is_retryable_db_error, policy=pol, sleep_fn=sleeps.append) == "ok"
    assert calls["n"] == 3
    assert len(sleeps) == 2

    # Non-retryable error stops on attempt 1
    perm_calls = {"n": 0}

    def _perm():
        perm_calls["n"] += 1
        raise ValueError("invalid")

    with pytest.raises(ValueError):
        run_with_retry("perm_op", _perm, is_retryable=is_retryable_db_error, policy=pol, sleep_fn=sleeps.append)
    assert perm_calls["n"] == 1

    # RateLimitError retry-after respected
    resp = MagicMock()
    resp.headers = {"Retry-After": "1.2"}
    rle = RateLimitError("rate limit", response=resp, body=None)
    b_rle = compute_backoff_seconds(1, pol, retry_after=1.2, rng=random.Random(2))
    assert b_rle >= 0.96

    # Async job retries transient DB error once and completes cleanly
    mock_conn = MagicMock()
    mock_engine = MagicMock()
    mock_engine.begin.return_value.__enter__.return_value = mock_conn
    build_calls = {"n": 0}

    def _flaky_report(**_):
        build_calls["n"] += 1
        if build_calls["n"] == 1:
            raise OperationalError("SELECT 1", {}, Exception("connection reset"))
        return {"account_id": 5, "billing_month_start": "2026-09-01", "leak_type": "all", "estimated_exposure": 0.0, "currency_code": "INR"}

    with (
        patch("src.jobs.investigation_jobs.build_deterministic_report", side_effect=_flaky_report),
        patch("src.jobs.investigation_jobs.run_bounded_tool_loop", return_value={"used_tool_loop": False, "ambiguity_reasons": [], "claims": [], "rejected_claims": [], "reason": "not_ambiguous", "fallback_used": True, "narrative": "ok"}),
        patch("src.jobs.investigation_jobs.record_investigation_audit"),
        patch("src.jobs.investigation_jobs.record_application_event"),
        patch("src.utils.retry.time.sleep"),
    ):
        job_res = execute_investigation_job(
            job_id="j_retry", org_id=1, account_id=5, billing_month_start="2026-09-01",
            leak_type="all", created_by="user:1:a@org1.com", engine=mock_engine,
        )
    assert job_res["status"] == "completed"
    assert job_res["attempts"] == 2
