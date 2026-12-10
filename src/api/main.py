from datetime import date
import hmac
import logging
import os
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text

from src.agents.investigator import build_deterministic_report
from src.agents.sql_tools import get_engine_cached, run_safe_select
from src.detection.anomaly_detector import score_ml_features

logger = logging.getLogger(__name__)
app = FastAPI(title="Autonomous Revenue Intelligence API", version="0.2.0")

VALID_LEAK_TYPES = {
    "all",
    "underbilling_overage",
    "expired_discount_applied",
    "duplicate_invoice_charge",
    "anomalous_refund_spike",
}
VALID_ALERT_STATUSES = {"open", "acknowledged", "resolved", "false_positive"}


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


def authorize_account_access(account_id: int) -> None:
    raw_allowed = os.getenv("ALLOWED_ACCOUNT_IDS", "").strip()
    if not raw_allowed:
        return
    allowed_ids = {int(item.strip()) for item in raw_allowed.split(",") if item.strip().isdigit()}
    if account_id not in allowed_ids:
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
    underbill = run_safe_select(
        "SELECT COUNT(*) AS cnt, COALESCE(SUM(underbilled_overage_gap * (1.0 + effective_tax_rate)), 0) AS est_inr "
        "FROM dbo.vw_monthly_usage_vs_billing WHERE underbilled_overage_gap > 0.01"
    )
    exp_disc = run_safe_select(
        "SELECT COUNT(*) AS cnt, COALESCE(SUM(estimated_leak_with_tax), 0) AS est_inr "
        "FROM dbo.vw_expired_discount_leaks"
    )
    dup_inv = run_safe_select(
        "SELECT COUNT(*) AS cnt, COALESCE(SUM(duplicate_charge_amount), 0) AS est_inr "
        "FROM dbo.vw_duplicate_invoice_leaks"
    )
    anom_refund = run_safe_select(
        "SELECT COUNT(*) AS cnt, COALESCE(SUM(refund_amount), 0) AS est_inr "
        "FROM dbo.refunds WHERE status IN ('approved', 'processed')"
    )
    return {
        "underbilling_overage": underbill[0],
        "expired_discount_applied": exp_disc[0],
        "duplicate_invoice_charge": dup_inv[0],
        "anomalous_refund_spike": anom_refund[0],
    }


@app.get("/reconciliation", dependencies=[Depends(require_api_key)])
def reconciliation_summary(
    only_discrepancies: bool = Query(default=True),
    limit: int = Query(default=50, ge=1, le=500),
):
    where_clause = (
        "WHERE reconciliation_status NOT IN ('reconciled', 'voided')"
        if only_discrepancies
        else ""
    )
    rows = run_safe_select(
        f"SELECT * FROM dbo.vw_payment_reconciliation {where_clause}",
        max_rows=limit,
    )
    return {"count": len(rows), "items": rows}


@app.get("/ml/anomalies", dependencies=[Depends(require_api_key)])
def ml_anomalies(limit: int = Query(default=25, ge=1, le=200)):
    rows = run_safe_select("SELECT * FROM dbo.vw_account_month_ml_features", max_rows=2000)
    if not rows:
        return {"total_scored_rows": 0, "flagged_count": 0, "anomalies": []}

    df = score_ml_features(pd.DataFrame(rows))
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
    if status:
        if status not in VALID_ALERT_STATUSES:
            raise HTTPException(status_code=400, detail="Invalid alert status.")
        rows = run_safe_select(
            "SELECT * FROM dbo.leakage_alerts WHERE status = :st",
            params={"st": status},
            max_rows=limit,
        )
    else:
        rows = run_safe_select("SELECT * FROM dbo.leakage_alerts", max_rows=limit)
    return {"count": len(rows), "alerts": rows}


@app.patch("/alerts/{alert_id}", dependencies=[Depends(require_api_key)])
def update_alert(alert_id: int, req: AlertUpdateRequest):
    if req.status not in VALID_ALERT_STATUSES:
        raise HTTPException(status_code=400, detail="Invalid alert status.")
    engine = get_engine_cached(readonly=False)
    with engine.begin() as conn:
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
    return {"alert_id": alert_id, "status": req.status}


@app.post("/investigate", dependencies=[Depends(require_api_key)])
def investigate(req: InvestigationRequest):
    if req.leak_type not in VALID_LEAK_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported leak_type")
    authorize_account_access(req.account_id)
    return build_deterministic_report(
        leak_type=req.leak_type,
        account_id=req.account_id,
        billing_month_start=req.billing_month_start,
    )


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