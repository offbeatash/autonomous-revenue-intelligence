from datetime import date
import hmac
import logging
import os
import time
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text

from src.agents.investigator import build_deterministic_report, record_investigation_audit
from src.agents.sql_tools import (
    _execute_parameterized_select,
    fetch_alert_by_id,
    fetch_alerts_rows,
    fetch_leak_summary_metrics,
    fetch_ml_feature_rows,
    fetch_reconciliation_rows,
    get_engine_cached,
)
from src.detection.anomaly_detector import score_ml_features

logger = logging.getLogger(__name__)
app = FastAPI(title="Autonomous Revenue Intelligence API", version="0.3.0")

_ML_CACHE: dict[str, object] = {"ts": 0.0, "df": None}
_ML_CACHE_TTL_SEC = 60.0

VALID_LEAK_TYPES = {
    "all",
    "underbilling_overage",
    "expired_discount_applied",
    "duplicate_invoice_charge",
    "anomalous_refund_spike",
}
VALID_ALERT_STATUSES = {"open", "acknowledged", "resolved", "false_positive"}


def _get_scored_ml_df(allowed: set[int] | None) -> pd.DataFrame:
    cache_key = f"{os.getenv('ALLOW_ALL_ACCOUNTS', '')}:{os.getenv('ALLOWED_ACCOUNT_IDS', '')}"
    now = time.monotonic()
    if (
        _ML_CACHE["df"] is not None
        and _ML_CACHE.get("key") == cache_key
        and (now - float(_ML_CACHE["ts"])) < _ML_CACHE_TTL_SEC
    ):
        return _ML_CACHE["df"]  # type: ignore[return-value]

    rows = fetch_ml_feature_rows(allowed_account_ids=allowed, max_rows=2000)
    if not rows:
        empty_df = pd.DataFrame()
        _ML_CACHE.update({"ts": now, "key": cache_key, "df": empty_df})
        return empty_df

    scored = score_ml_features(pd.DataFrame(rows))
    _ML_CACHE.update({"ts": now, "key": cache_key, "df": scored})
    return scored


def _validate_billing_month_start(value: str) -> str:
    try:
        parsed = date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError("billing_month_start must be a valid ISO date (YYYY-MM-DD).") from exc
    if parsed.day != 1:
        raise ValueError("billing_month_start must be the first day of the month (YYYY-MM-01).")
    return parsed.isoformat()


@app.exception_handler(ValueError)
def value_error_handler(_: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(PermissionError)
def permission_error_handler(_: Request, exc: PermissionError):
    return JSONResponse(status_code=403, content={"detail": str(exc)})


@app.exception_handler(Exception)
def unhandled_error_handler(_: Request, exc: Exception):
    logger.exception("Unhandled API error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    expected_key = os.getenv("API_KEY", "").strip()
    if not expected_key:
        raise HTTPException(status_code=503, detail="API_KEY is not configured on the server.")
    if not x_api_key or not hmac.compare_digest(x_api_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def get_authorized_account_ids() -> set[int] | None:
    if os.getenv("ALLOW_ALL_ACCOUNTS", "").strip() == "1":
        return None
    raw_allowed = os.getenv("ALLOWED_ACCOUNT_IDS", "").strip()
    if not raw_allowed:
        return set()
    return {int(item.strip()) for item in raw_allowed.split(",") if item.strip().isdigit()}


def authorize_account_access(account_id: int) -> None:
    allowed = get_authorized_account_ids()
    if allowed is None:
        return
    if int(account_id) not in allowed:
        raise HTTPException(status_code=403, detail="Not authorized for this account_id.")


class InvestigationRequest(BaseModel):
    leak_type: str
    account_id: int = Field(gt=0)
    billing_month_start: str

    @field_validator("billing_month_start")
    @classmethod
    def check_billing_month(cls, v: str) -> str:
        return _validate_billing_month_start(v)


class AlertUpdateRequest(BaseModel):
    status: str
    assigned_to: str | None = Field(default=None, max_length=150)
    resolution_notes: str | None = Field(default=None, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/leaks/summary", dependencies=[Depends(require_api_key)])
def leaks_summary():
    allowed = get_authorized_account_ids()
    if allowed is not None and len(allowed) == 0:
        raise HTTPException(status_code=403, detail="No authorized accounts configured.")
    return fetch_leak_summary_metrics(allowed_account_ids=allowed)


@app.get("/reconciliation", dependencies=[Depends(require_api_key)])
def reconciliation_summary(
    only_discrepancies: bool = Query(default=True),
    limit: int = Query(default=50, ge=1, le=500),
):
    allowed = get_authorized_account_ids()
    if allowed is not None and len(allowed) == 0:
        raise HTTPException(status_code=403, detail="No authorized accounts configured.")
    rows = fetch_reconciliation_rows(
        only_discrepancies=only_discrepancies,
        allowed_account_ids=allowed,
        max_rows=limit,
    )
    return {"count": len(rows), "items": rows}


@app.get("/ml/anomalies", dependencies=[Depends(require_api_key)])
def ml_anomalies(limit: int = Query(default=25, ge=1, le=200)):
    allowed = get_authorized_account_ids()
    if allowed is not None and len(allowed) == 0:
        raise HTTPException(status_code=403, detail="No authorized accounts configured.")
    df = _get_scored_ml_df(allowed)
    if df.empty:
        return {"total_scored_rows": 0, "flagged_count": 0, "anomalies": []}

    flagged = df[
        (df["total_refund_amount"] > 0)
        & ((df["is_ml_anomaly"]) | (df["refund_to_billing_ratio"] >= 0.5))
    ].sort_values("anomaly_score", ascending=False)

    records = [
        {
            "account_id": int(r["account_id"]),
            "segment": r["segment"],
            "billing_month": pd.Timestamp(r["billing_month"]).strftime("%Y-%m-%d"),
            "gross_billed_amount": round(float(r["gross_billed_amount"] or 0.0), 2),
            "total_refund_amount": round(float(r["total_refund_amount"] or 0.0), 2),
            "refund_to_billing_ratio": round(float(r["refund_to_billing_ratio"] or 0.0), 4),
            "anomaly_score": round(float(r["anomaly_score"] or 0.0), 4),
        }
        for _, r in flagged.head(limit).iterrows()
    ]
    return {
        "total_scored_rows": int(len(df)),
        "flagged_count": int(len(flagged)),
        "anomalies": records,
    }


@app.get("/alerts", dependencies=[Depends(require_api_key)])
def list_alerts(status: str | None = Query(default=None), limit: int = Query(default=50, ge=1, le=500)):
    if status and status not in VALID_ALERT_STATUSES:
        raise HTTPException(status_code=400, detail="Invalid alert status.")
    allowed = get_authorized_account_ids()
    if allowed is not None and len(allowed) == 0:
        raise HTTPException(status_code=403, detail="No authorized accounts configured.")
    rows = fetch_alerts_rows(status=status, allowed_account_ids=allowed, max_rows=limit)
    return {"count": len(rows), "alerts": rows}


@app.get("/alerts/{alert_id}/history", dependencies=[Depends(require_api_key)])
def get_alert_history(alert_id: int, limit: int = Query(default=50, ge=1, le=200)):
    existing = fetch_alert_by_id(alert_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    authorize_account_access(int(existing["account_id"]))

    rows = _execute_parameterized_select(
        """
        SELECT history_id, alert_id, account_id, previous_status, new_status,
               assigned_to, resolution_notes, changed_by, changed_at
        FROM dbo.leakage_alert_history
        WHERE alert_id = :aid
        ORDER BY history_id DESC
        """,
        params={"aid": int(alert_id)},
        max_rows=limit,
    )
    return {"alert_id": alert_id, "count": len(rows), "history": rows}


@app.patch("/alerts/{alert_id}", dependencies=[Depends(require_api_key)])
def update_alert(alert_id: int, req: AlertUpdateRequest):
    if req.status not in VALID_ALERT_STATUSES:
        raise HTTPException(status_code=400, detail="Invalid alert status.")

    existing = fetch_alert_by_id(alert_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    account_id = int(existing["account_id"])
    previous_status = str(existing.get("status") or "")
    authorize_account_access(account_id)

    writer_engine = get_engine_cached(role="alert_writer")
    with writer_engine.begin() as conn:
        res = conn.execute(
            text("""
                UPDATE dbo.leakage_alerts
                SET status = :st,
                    assigned_to = COALESCE(:assigned_to, assigned_to),
                    resolution_notes = COALESCE(:notes, resolution_notes),
                    updated_at = SYSUTCDATETIME()
                WHERE alert_id = :aid
            """),
            {
                "st": req.status,
                "assigned_to": req.assigned_to,
                "notes": req.resolution_notes,
                "aid": int(alert_id),
            },
        )
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail="Alert not found.")

        conn.execute(
            text("""
                INSERT INTO dbo.leakage_alert_history (
                    alert_id, account_id, previous_status, new_status,
                    assigned_to, resolution_notes, changed_by
                ) VALUES (
                    :aid, :account_id, :prev_st, :new_st,
                    :assigned_to, :notes, :changed_by
                )
            """),
            {
                "aid": int(alert_id),
                "account_id": account_id,
                "prev_st": previous_status,
                "new_st": req.status,
                "assigned_to": req.assigned_to,
                "notes": req.resolution_notes,
                "changed_by": req.assigned_to or "api_user",
            },
        )

    return {"alert_id": alert_id, "previous_status": previous_status, "status": req.status}


@app.post("/investigate", dependencies=[Depends(require_api_key)])
def investigate(req: InvestigationRequest):
    if req.leak_type not in VALID_LEAK_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported leak_type")
    authorize_account_access(req.account_id)
    report = build_deterministic_report(
        leak_type=req.leak_type,
        account_id=req.account_id,
        billing_month_start=req.billing_month_start,
    )
    if os.getenv("PERSIST_INVESTIGATION_AUDIT", "1").strip() == "1":
        try:
            record_investigation_audit(report, investigated_by="api_user")
        except Exception as exc:
            logger.warning("Skipped investigation audit log persistence: %s", exc)
    return report


@app.get("/investigate/account", dependencies=[Depends(require_api_key)])
def investigate_account_get(
    leak_type: str = Query(...),
    account_id: int = Query(..., gt=0),
    billing_month_start: str = Query(...),
):
    return investigate(
        InvestigationRequest(
            leak_type=leak_type,
            account_id=account_id,
            billing_month_start=billing_month_start,
        )
    )