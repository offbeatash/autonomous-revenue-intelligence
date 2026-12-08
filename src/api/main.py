from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.agents.investigator import build_deterministic_report
from src.agents.sql_tools import run_safe_select

app = FastAPI(title="Autonomous Revenue Intelligence API", version="0.1.0")


class InvestigationRequest(BaseModel):
    leak_type: str
    account_id: int
    billing_month_start: str


@app.get("/health")
def health():
    rows = run_safe_select("SELECT COUNT(*) AS accounts_count FROM dbo.accounts")
    return {"status": "ok", "accounts_count": rows[0]["accounts_count"]}


@app.get("/leaks/summary")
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
    return {
        "underbilling_overage": underbill[0],
        "expired_discount_applied": exp_disc[0],
        "duplicate_invoice_charge": dup_inv[0],
    }


@app.post("/investigate")
def investigate(req: InvestigationRequest):
    if req.leak_type not in {
        "underbilling_overage",
        "expired_discount_applied",
        "duplicate_invoice_charge",
        "anomalous_refund_spike",
    }:
        raise HTTPException(status_code=400, detail="Unsupported leak_type")
    return build_deterministic_report(
        leak_type=req.leak_type,
        account_id=req.account_id,
        billing_month_start=req.billing_month_start,
    )


@app.get("/investigate/account")
def investigate_account_get(
    leak_type: str = Query(...),
    account_id: int = Query(...),
    billing_month_start: str = Query(...),
):
    return investigate(
        InvestigationRequest(
            leak_type=leak_type,
            account_id=account_id,
            billing_month_start=billing_month_start,
        )
    )