from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import jwt
import pytest
from sqlalchemy import create_engine

from src.agents.sql_tools import (
    _account_filter_sql,
    _execute_parameterized_select,
    fetch_leak_summary_metrics,
)
from src.api.main import app
from src.auth.security import (
    AuthContext,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def _jwt_headers(monkeypatch, user_id=10, email="analyst@org1.com", org_id=1, role="analyst") -> dict[str, str]:
    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-jwt-secret-key-at-least-32-bytes")
    token = create_access_token(AuthContext(user_id=user_id, email=email, org_id=org_id, role=role))
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT 1; DROP TABLE dbo.invoices",
        "EXEC xp_cmdshell 'whoami'",
        "SELECT * FROM sys.sp_who",
        "SELECT * INTO dbo.stolen FROM dbo.accounts",
        "SELECT * FROM OPENROWSET('SQLNCLI', 'Server=x;', 'SELECT 1')",
        "WAITFOR DELAY '00:00:05'; SELECT 1",
        "SELECT /* comment */ 1; /* stacked */ DELETE FROM dbo.accounts",
        "SELECT * FROM evaluation.eval_leakage_ground_truth",
    ],
)
def test_sql_guard_blocks_malicious_patterns(bad_sql: str):
    with pytest.raises((ValueError, PermissionError)):
        _execute_parameterized_select(bad_sql)


def test_sql_guard_allows_valid_cte_on_sqlite():
    engine = create_engine("sqlite:///:memory:")
    with patch("src.agents.sql_tools.get_engine_cached", return_value=engine):
        rows = _execute_parameterized_select("WITH cte AS (SELECT 1 AS val) SELECT val FROM cte", max_rows=10)
    assert rows == [{"val": 1}]


def test_account_filter_fails_closed():
    clause, params = _account_filter_sql("account_id", set())
    assert clause == " AND 1 = 0"
    assert params == {}

    with pytest.raises(PermissionError, match="authorization context"):
        _account_filter_sql("account_id", None, allow_unrestricted=False)


def test_argon2_and_jwt_expiry_and_prod_dev_key_rejected(monkeypatch):
    pw_hash = hash_password("StrongPass!2026")
    assert pw_hash.startswith("$argon2")
    assert verify_password("StrongPass!2026", pw_hash) is True
    assert verify_password("WrongPass!2026", pw_hash) is False

    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-jwt-secret-key-at-least-32-bytes")
    expired = jwt.encode(
        {
            "sub": "1",
            "email": "a@b.com",
            "org_id": 1,
            "role": "viewer",
            "exp": int((datetime.now(timezone.utc) - timedelta(minutes=5)).timestamp()),
        },
        "unit-test-jwt-secret-key-at-least-32-bytes",
        algorithm="HS256",
    )
    with pytest.raises(Exception):
        decode_access_token(expired)

    # Production mode must reject dev static API key
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("ALLOW_DEV_API_KEY", "1")
    monkeypatch.setenv("API_KEY", "dev-key")
    client = TestClient(app)
    resp = client.get("/auth/me", headers={"X-API-Key": "dev-key"})
    assert resp.status_code == 401


def test_role_based_access_control(monkeypatch):
    client = TestClient(app)
    viewer_hdr = _jwt_headers(monkeypatch, user_id=2, email="viewer@org1.com", org_id=1, role="viewer")
    analyst_hdr = _jwt_headers(monkeypatch, user_id=3, email="analyst@org1.com", org_id=1, role="analyst")

    # Viewer cannot investigate, patch alerts, or add org members
    assert (
        client.post(
            "/investigate",
            headers=viewer_hdr,
            json={"leak_type": "all", "account_id": 1, "billing_month_start": "2026-07-01"},
        ).status_code
        == 403
    )
    assert (
        client.patch(
            "/alerts/1",
            headers=viewer_hdr,
            json={"status": "acknowledged"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/orgs/members",
            headers=viewer_hdr,
            json={"email": "x@y.com", "password": "Password123!", "role": "viewer"},
        ).status_code
        == 403
    )

    # Analyst cannot add org members
    assert (
        client.post(
            "/orgs/members",
            headers=analyst_hdr,
            json={"email": "x@y.com", "password": "Password123!", "role": "viewer"},
        ).status_code
        == 403
    )


def test_audit_actor_integrity_and_mandatory_persistence(monkeypatch):
    client = TestClient(app)
    analyst_hdr = _jwt_headers(monkeypatch, user_id=42, email="real_analyst@org1.com", org_id=1, role="analyst")

    mock_conn = MagicMock()
    mock_conn.execute.return_value.rowcount = 1
    mock_conn.execute.return_value.scalar.return_value = 1

    with (
        patch("src.api.main.fetch_alert_by_id", return_value={"alert_id": 7, "account_id": 14, "status": "open"}),
        patch("src.api.main.verify_account_in_org", return_value=True),
        patch("src.api.main.tenant_connection") as mock_tc,
    ):
        mock_tc.return_value.__enter__.return_value = mock_conn
        resp = client.patch(
            "/alerts/7",
            headers=analyst_hdr,
            # Attacker tries to spoof assigned_to as actor
            json={"status": "acknowledged", "assigned_to": "spoofed_admin"},
        )
    assert resp.status_code == 200
    assert resp.json()["changed_by"] == "user:42:real_analyst@org1.com"

    # Mandatory audit failure must NOT return 200
    no_raise_client = TestClient(app, raise_server_exceptions=False)
    monkeypatch.setenv("PERSIST_INVESTIGATION_AUDIT", "1")
    with (
        patch("src.api.main.verify_account_in_org", return_value=True),
        patch("src.api.main.build_deterministic_report", return_value={"leak_type": "all", "account_id": 1, "billing_month_start": "2026-07-01"}),
        patch("src.api.main.record_investigation_audit", side_effect=RuntimeError("DB write failed")),
    ):
        inv_resp = no_raise_client.post(
            "/investigate",
            headers=analyst_hdr,
            json={"leak_type": "all", "account_id": 1, "billing_month_start": "2026-07-01"},
        )
    assert inv_resp.status_code == 500


def test_refund_summary_uses_anomalies_and_separates_currencies():
    side_effects = [
        [{"currency_code": "INR", "cnt": 2, "est_amount": 1000.0}],
        [{"currency_code": "INR", "cnt": 1, "est_amount": 500.0}],
        [],
        [
            {"currency_code": "INR", "cnt": 1, "est_amount": 9000.0},
            {"currency_code": "USD", "cnt": 1, "est_amount": 400.0},
        ],
        [{"currency_code": "INR", "cnt": 1, "est_amount": 250.0}],
    ]
    with patch("src.agents.sql_tools._execute_parameterized_select", side_effect=side_effects) as spy_sel:
        summary = fetch_leak_summary_metrics(org_id=1, allow_unrestricted=True)
    assert summary["payment_shortfall"]["cnt"] == 1

    # Confirm 4th query targets dbo.leakage_alerts (not raw dbo.refunds)
    fourth_sql = spy_sel.call_args_list[3].args[0]
    assert "dbo.leakage_alerts" in fourth_sql
    assert "anomalous_refund_spike" in fourth_sql
    assert summary["anomalous_refund_spike"]["est_inr"] is None
    assert summary["anomalous_refund_spike"]["by_currency"]["INR"]["est_amount"] == 9000.0
    assert summary["anomalous_refund_spike"]["by_currency"]["USD"]["est_amount"] == 400.0


def test_production_mode_rejects_weak_jwt_insecure_tls_public_reg_and_audit_bypass(monkeypatch):
    from src.agents.sql_tools import get_engine_cached

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", "short-weak-key")
    monkeypatch.setenv("MSSQL_TRUST_SERVER_CERTIFICATE", "yes")
    monkeypatch.delenv("ALLOW_PUBLIC_REGISTRATION", raising=False)

    # Weak JWT secret rejected in production
    with pytest.raises(Exception) as exc_info:
        create_access_token(AuthContext(user_id=1, email="a@b.com", org_id=1, role="admin"))
    assert "503" in str(exc_info.value)

    # Insecure TLS rejected in production
    get_engine_cached.cache_clear()
    with pytest.raises(RuntimeError, match="MSSQL_TRUST_SERVER_CERTIFICATE=no"):
        get_engine_cached(role="readonly")
    get_engine_cached.cache_clear()

    # Public registration disabled by default in production
    client = TestClient(app, raise_server_exceptions=False)
    reg_resp = client.post(
        "/auth/register",
        json={"email": "x@y.com", "password": "Password123!", "org_name": "Org X"},
    )
    assert reg_resp.status_code == 403

    # PERSIST_INVESTIGATION_AUDIT=0 cannot disable mandatory audit in production
    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-jwt-secret-key-at-least-32-bytes")
    monkeypatch.setenv("PERSIST_INVESTIGATION_AUDIT", "0")
    hdr = _jwt_headers(monkeypatch, user_id=5, email="prod_analyst@org1.com", org_id=1, role="analyst")
    with (
        patch("src.api.main.verify_account_in_org", return_value=True),
        patch("src.api.main.build_deterministic_report", return_value={"leak_type": "all", "account_id": 1, "billing_month_start": "2026-07-01"}),
        patch("src.api.main.record_investigation_audit", side_effect=RuntimeError("Audit DB down")),
    ):
        inv_resp = client.post(
            "/investigate",
            headers=hdr,
            json={"leak_type": "all", "account_id": 1, "billing_month_start": "2026-07-01"},
        )
    assert inv_resp.status_code == 500


def test_tenant_connection_invalidates_pool_conn_if_reset_fails():
    from src.agents.sql_tools import tenant_connection

    mock_conn = MagicMock()
    # First execute (set org_id) succeeds; reset in finally raises
    mock_conn.execute.side_effect = [None, RuntimeError("reset failed")]
    mock_engine = MagicMock()
    mock_engine.connect.return_value = mock_conn

    with patch("src.agents.sql_tools.get_engine_cached", return_value=mock_engine):
        with tenant_connection(role="readonly", org_id=1):
            pass

    mock_conn.invalidate.assert_called_once()
    mock_conn.close.assert_called_once()
