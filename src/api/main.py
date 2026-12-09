import hmac
import os
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from src.agents.investigator import build_deterministic_report
from src.agents.sql_tools import run_safe_select

app = FastAPI(title="Autonomous Revenue Intelligence API", version="0.1.0")

VALID_LEAK_TYPES = {
    "all",
    "underbilling_overage",
    "expired_discount_applied",
    "duplicate_invoice_charge",
    "anomalous_refund_spike",
}


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    expected_key = os.getenv("API_KEY", "").strip()
    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API_KEY is not configured on the server.",
        )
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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/leaks/summary", dependencies=[Depends(require_api_key)])
def leaks_summary():
    underbill = run_safe_select(
        "SELECT COUNT(*) AS cnt, COALESCE(SUM(underbilled_overage_gap * 1.18), 0) AS est_inr "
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
