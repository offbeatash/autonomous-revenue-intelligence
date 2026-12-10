import hmac
import os
from fastapi import Depends, FastAPI, Header, HTTPException, Query
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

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

ML_FEATURE_COLS = [
    "refund_count",
    "total_refund_amount",
    "refund_to_billing_ratio",
    "mom_billing_change_pct",
    "invoice_count",
]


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


def _score_ml_anomalies() -> pd.DataFrame:
    rows = run_safe_select(
        "SELECT * FROM dbo.vw_account_month_ml_features",
        max_rows=2000,
    )
    if not rows:
        return pd.DataFrame(columns=["account_id", "billing_month", "is_ml_anomaly", "anomaly_score"])

    df = pd.DataFrame(rows)
    df["billing_month"] = pd.to_datetime(df["billing_month"])
    df = df.sort_values(["account_id", "billing_month"]).reset_index(drop=True)
    df["gross_billed_amount"] = pd.to_numeric(df["gross_billed_amount"], errors="coerce").fillna(0.0)
    df["total_refund_amount"] = pd.to_numeric(df["total_refund_amount"], errors="coerce").fillna(0.0)
    df["refund_to_billing_ratio"] = pd.to_numeric(df["refund_to_billing_ratio"], errors="coerce").fillna(0.0)
    df["refund_count"] = pd.to_numeric(df["refund_count"], errors="coerce").fillna(0.0)
    df["invoice_count"] = pd.to_numeric(df["invoice_count"], errors="coerce").fillna(0.0)

    df["prev_billing_amt"] = df.groupby("account_id")["gross_billed_amount"].shift(1)
    df["mom_billing_change_pct"] = np.where(
        df["prev_billing_amt"] > 0,
        (df["gross_billed_amount"] - df["prev_billing_amt"]) / df["prev_billing_amt"],
        0.0,
    )

    train_mask = df["billing_month"] < pd.Timestamp("2026-07-01")
    fit_mask = train_mask if train_mask.any() else pd.Series([True] * len(df))

    X_fit = df.loc[fit_mask, ML_FEATURE_COLS].fillna(0.0).values
    X_all = df[ML_FEATURE_COLS].fillna(0.0).values

    scaler = StandardScaler()
    scaler.fit(X_fit)

    iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=42)
    iso.fit(scaler.transform(X_fit))

    X_all_scaled = scaler.transform(X_all)
    preds = iso.predict(X_all_scaled)
    df["is_ml_anomaly"] = preds == -1
    df["anomaly_score"] = -iso.decision_function(X_all_scaled)
    return df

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


@app.get("/ml/anomalies", dependencies=[Depends(require_api_key)])
def ml_anomalies(limit: int = Query(default=25, ge=1, le=200)):
    df = _score_ml_anomalies()
    flagged = df[
        (df["total_refund_amount"] > 0)
        & ((df["is_ml_anomaly"]) | (df["refund_to_billing_ratio"].fillna(0.0) >= 0.5))
    ].sort_values("anomaly_score", ascending=False)

    records = []
    for _, r in flagged.head(limit).iterrows():
        records.append(
            {
                "account_id": int(r["account_id"]),
                "segment": r["segment"],
                "billing_month": pd.Timestamp(r["billing_month"]).strftime("%Y-%m-%d"),
                "gross_billed_amount": round(float(r["gross_billed_amount"] or 0.0), 2),
                "total_refund_amount": round(float(r["total_refund_amount"] or 0.0), 2),
                "refund_to_billing_ratio": round(float(r["refund_to_billing_ratio"] or 0.0), 4),
                "anomaly_score": round(float(r["anomaly_score"] or 0.0), 4),
            }
        )

    return {
        "total_scored_rows": int(len(df)),
        "flagged_count": int(len(flagged)),
        "anomalies": records,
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