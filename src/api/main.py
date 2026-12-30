from datetime import date, datetime, timezone
import logging
import os
import threading
import time
from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text

from src.agents.investigator import build_deterministic_report, record_investigation_audit
from src.agents.sql_tools import (
    MAX_ALLOWED_ROWS,
    fetch_alert_by_id,
    fetch_alert_history_rows,
    fetch_alerts_rows,
    fetch_leak_summary_metrics,
    fetch_ml_feature_rows,
    fetch_reconciliation_rows,
    tenant_connection,
    verify_account_in_org,
)
from src.api.idempotency import (
    begin_idempotent_operation,
    complete_idempotent_operation,
    compute_request_fingerprint,
    fail_idempotent_operation,
)
from src.api.rate_limiter import enforce_rate_limit
from src.auth.security import (
    AuthContext,
    add_organization_member,
    authenticate_user,
    create_access_token,
    get_current_context,
    issue_refresh_token,
    register_user_and_org,
    require_roles,
    revoke_refresh_token,
    rotate_refresh_token,
)
from src.detection.anomaly_detector import (
    DEFAULT_ARTIFACT_PATH,
    FEATURE_SCHEMA_VERSION,
    MODEL_VERSION,
    is_flagged_refund_anomaly,
    score_ml_features,
)
from src.jobs.investigation_jobs import (
    create_investigation_job,
    execute_investigation_job,
    get_investigation_job,
)
from src.observability.logger import (
    configure_structured_logging,
    correlation_id_var,
    new_correlation_id,
    request_id_var,
)
from src.utils.retry import is_retryable_db_error, is_retryable_llm_error

configure_structured_logging()
logger = logging.getLogger(__name__)
app = FastAPI(title="Autonomous Revenue Intelligence API", version="1.5.0")
v1_router = APIRouter()


@app.middleware("http")
async def correlation_middleware(request: Request, call_next):
    corr = request.headers.get("X-Correlation-ID") or new_correlation_id()
    req_id = new_correlation_id()
    t1 = correlation_id_var.set(corr)
    t2 = request_id_var.set(req_id)
    try:
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = corr
        return response
    finally:
        correlation_id_var.reset(t1)
        request_id_var.reset(t2)

_ML_CACHE: dict[str, object] = {"ts": 0.0, "df": None, "key": None}
_ML_CACHE_LOCK = threading.Lock()
_ML_CACHE_TTL_SEC = 60.0

VALID_LEAK_TYPES = {
    "all",
    "underbilling_overage",
    "expired_discount_applied",
    "duplicate_invoice_charge",
    "anomalous_refund_spike",
    "payment_shortfall",
}
VALID_ALERT_STATUSES = {"open", "acknowledged", "resolved", "false_positive"}


def _validate_as_of_date(value: str | None) -> str | None:
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        if len(raw) == 10:
            parsed_d = date.fromisoformat(raw)
            return f"{parsed_d.isoformat()}T23:59:59"
        parsed_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed_dt.tzinfo is not None:
            parsed_dt = parsed_dt.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed_dt.strftime("%Y-%m-%dT%H:%M:%S")
    except ValueError as exc:
        raise ValueError(
            "as_of_date must be a valid ISO date (YYYY-MM-DD) or ISO datetime (YYYY-MM-DDTHH:MM:SS)."
        ) from exc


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


def _actor_label(ctx: AuthContext) -> str:
    return f"user:{ctx.user_id}:{ctx.email}"[:150]


def get_authorized_account_ids(ctx: AuthContext) -> set[int] | None:
    """In dev_api_key mode, optionally restrict by ALLOWED_ACCOUNT_IDS; JWT mode scopes by ctx.org_id."""
    if ctx.auth_method == "dev_api_key":
        if os.getenv("ALLOW_ALL_ACCOUNTS", "").strip() == "1":
            return None
        raw_allowed = os.getenv("ALLOWED_ACCOUNT_IDS", "").strip()
        if not raw_allowed:
            return set()
        return {int(part.strip()) for part in raw_allowed.split(",") if part.strip()}
    return None


def _authorize_account_access(account_id: int, ctx: AuthContext) -> None:
    allowed = get_authorized_account_ids(ctx)
    if allowed is not None and account_id not in allowed:
        raise HTTPException(status_code=403, detail="Account access denied.")
    if ctx.auth_method == "jwt":
        if not verify_account_in_org(account_id=account_id, org_id=ctx.org_id):
            raise HTTPException(status_code=403, detail="Account does not belong to your organization.")


def _get_scored_ml_df(
    ctx: AuthContext,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    if not DEFAULT_ARTIFACT_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="ML model artifact not found. Run batch training before querying /ml/anomalies.",
        )

    normalized_as_of = _validate_as_of_date(as_of_date)
    allowed = get_authorized_account_ids(ctx)
    cache_key = (
        f"org={ctx.org_id}:"
        f"allow={sorted(allowed) if allowed is not None else 'org_all'}:"
        f"{normalized_as_of or 'latest'}"
    )
    with _ML_CACHE_LOCK:
        now = time.monotonic()
        if (
            _ML_CACHE["df"] is not None
            and _ML_CACHE.get("key") == cache_key
            and (now - float(_ML_CACHE["ts"])) < _ML_CACHE_TTL_SEC
        ):
            return _ML_CACHE["df"]  # type: ignore[return-value]

        rows = fetch_ml_feature_rows(
            allowed_account_ids=allowed,
            max_rows=MAX_ALLOWED_ROWS,
            as_of_date=normalized_as_of,
            org_id=ctx.org_id,
            allow_unrestricted=(ctx.auth_method == "jwt" or os.getenv("ALLOW_ALL_ACCOUNTS", "").strip() == "1"),
        )
        if not rows:
            empty_df = pd.DataFrame()
            _ML_CACHE.update({"ts": time.monotonic(), "key": cache_key, "df": empty_df})
            return empty_df

        scored = score_ml_features(pd.DataFrame(rows), artifact_path=DEFAULT_ARTIFACT_PATH)
        _ML_CACHE.update({"ts": time.monotonic(), "key": cache_key, "df": scored})
        return scored


class RegisterRequest(BaseModel):
    email: str
    password: str
    org_name: str = Field(..., min_length=2, max_length=200)
    full_name: str | None = Field(default=None, max_length=200)


class LoginRequest(BaseModel):
    email: str
    password: str
    org_id: int | None = Field(default=None, gt=0)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=16)


class AddMemberRequest(BaseModel):
    email: str
    password: str
    role: str = Field(..., pattern="^(admin|analyst|viewer)$")
    full_name: str | None = Field(default=None, max_length=200)


class InvestigationRequest(BaseModel):
    leak_type: str = Field(..., description="One of: all, underbilling_overage, expired_discount_applied, duplicate_invoice_charge, anomalous_refund_spike")
    account_id: int = Field(..., gt=0)
    billing_month_start: str

    @field_validator("billing_month_start")
    @classmethod
    def check_month_start(cls, v: str) -> str:
        return _validate_billing_month_start(v)


class AlertUpdateRequest(BaseModel):
    status: str
    assigned_to: str | None = Field(default=None, max_length=150)
    resolution_notes: str | None = Field(default=None, max_length=1000)


@v1_router.get("/health")
def health():
    return {"status": "ok"}


@v1_router.post("/auth/register", status_code=201)
def auth_register(req: RegisterRequest, request: Request, response: Response):
    enforce_rate_limit(request, response, category="auth")
    app_env = os.getenv("APP_ENV", "development").strip().lower()
    default_reg = "0" if app_env == "production" else "1"
    if os.getenv("ALLOW_PUBLIC_REGISTRATION", default_reg).strip() != "1":
        raise HTTPException(
            status_code=403,
            detail="Public registration is disabled. Contact an organization administrator.",
        )
    ctx = register_user_and_org(
        email=req.email,
        password=req.password,
        org_name=req.org_name,
        full_name=req.full_name,
    )
    access_token = create_access_token(ctx)
    refresh_token = issue_refresh_token(ctx)
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "user_id": ctx.user_id,
        "email": ctx.email,
        "org_id": ctx.org_id,
        "role": ctx.role,
    }


@v1_router.post("/auth/login")
def auth_login(req: LoginRequest, request: Request, response: Response):
    enforce_rate_limit(request, response, category="auth")
    ctx = authenticate_user(email=req.email, password=req.password, org_id=req.org_id)
    access_token = create_access_token(ctx)
    refresh_token = issue_refresh_token(ctx)
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "user_id": ctx.user_id,
        "email": ctx.email,
        "org_id": ctx.org_id,
        "role": ctx.role,
    }


@v1_router.post("/auth/refresh")
def auth_refresh(req: RefreshRequest, request: Request, response: Response):
    enforce_rate_limit(request, response, category="auth")
    ctx, new_refresh = rotate_refresh_token(req.refresh_token)
    access_token = create_access_token(ctx)
    return {
        "access_token": access_token,
        "refresh_token": new_refresh,
        "token_type": "bearer",
        "org_id": ctx.org_id,
        "role": ctx.role,
    }


@v1_router.post("/auth/logout")
def auth_logout(req: RefreshRequest):
    revoke_refresh_token(req.refresh_token)
    return {"status": "revoked"}


@v1_router.get("/auth/me")
def auth_me(request: Request, response: Response, ctx: AuthContext = Depends(get_current_context)):
    enforce_rate_limit(request, response, category="read", org_id=ctx.org_id, user_id=ctx.user_id)
    return {
        "user_id": ctx.user_id,
        "email": ctx.email,
        "org_id": ctx.org_id,
        "role": ctx.role,
        "auth_method": ctx.auth_method,
    }


@v1_router.post("/orgs/members", status_code=201)
def create_org_member(
    req: AddMemberRequest,
    ctx: AuthContext = Depends(require_roles("admin")),
):
    return add_organization_member(
        org_id=ctx.org_id,
        email=req.email,
        password=req.password,
        role=req.role,
        full_name=req.full_name,
    )


@v1_router.get("/leaks/summary")
def leaks_summary(
    request: Request,
    response: Response,
    ctx: AuthContext = Depends(require_roles("admin", "analyst", "viewer")),
):
    enforce_rate_limit(request, response, category="read", org_id=ctx.org_id, user_id=ctx.user_id)
    allowed = get_authorized_account_ids(ctx)
    if allowed is not None and len(allowed) == 0:
        raise HTTPException(status_code=403, detail="No authorized accounts configured.")
    return fetch_leak_summary_metrics(
        allowed_account_ids=allowed,
        org_id=ctx.org_id,
        allow_unrestricted=(ctx.auth_method == "jwt" or os.getenv("ALLOW_ALL_ACCOUNTS", "").strip() == "1"),
    )


@v1_router.get("/reconciliation")
def reconciliation_summary(
    request: Request,
    response: Response,
    only_discrepancies: bool = Query(default=True),
    limit: int = Query(default=50, ge=1, le=500),
    ctx: AuthContext = Depends(require_roles("admin", "analyst", "viewer")),
):
    enforce_rate_limit(request, response, category="read", org_id=ctx.org_id, user_id=ctx.user_id)
    allowed = get_authorized_account_ids(ctx)
    if allowed is not None and len(allowed) == 0:
        raise HTTPException(status_code=403, detail="No authorized accounts configured.")
    rows = fetch_reconciliation_rows(
        only_discrepancies=only_discrepancies,
        allowed_account_ids=allowed,
        max_rows=limit,
        org_id=ctx.org_id,
        allow_unrestricted=(ctx.auth_method == "jwt" or os.getenv("ALLOW_ALL_ACCOUNTS", "").strip() == "1"),
    )
    return {"count": len(rows), "items": rows}


@v1_router.get("/ml/anomalies")
def ml_anomalies(
    request: Request,
    response: Response,
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    as_of_date: str | None = Query(default=None),
    ctx: AuthContext = Depends(require_roles("admin", "analyst", "viewer")),
):
    enforce_rate_limit(request, response, category="read", org_id=ctx.org_id, user_id=ctx.user_id)
    allowed = get_authorized_account_ids(ctx)
    if allowed is not None and len(allowed) == 0:
        raise HTTPException(status_code=403, detail="No authorized accounts configured.")
    df = _get_scored_ml_df(ctx, as_of_date=as_of_date)
    if df.empty:
        return {
            "model_version": MODEL_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "total_scored_rows": 0,
            "flagged_count": 0,
            "anomalies": [],
        }

    flagged = df[is_flagged_refund_anomaly(df)].sort_values(
        ["anomaly_score", "account_id", "billing_month", "currency_code"],
        ascending=[False, True, True, True],
        na_position="last",
    )
    page = flagged.iloc[offset : offset + limit]

    records = [
        {
            "account_id": int(r["account_id"]),
            "segment": r["segment"],
            "currency_code": str(r.get("currency_code") or "INR"),
            "billing_month": pd.Timestamp(r["billing_month"]).strftime("%Y-%m-%d"),
            "gross_billed_amount": round(float(r["gross_billed_amount"] or 0.0), 2),
            "total_refund_amount": round(float(r["total_refund_amount"] or 0.0), 2),
            "refund_to_billing_ratio": round(float(r["refund_to_billing_ratio"] or 0.0), 4),
            "anomaly_score": round(float(r["anomaly_score"] or 0.0), 4),
            "score_threshold": round(float(r["score_threshold"] or 0.0), 4),
            "usage_complete": bool(r["usage_complete"]),
            "model_version": str(r.get("model_version") or MODEL_VERSION),
            "feature_schema_version": str(r.get("feature_schema_version") or FEATURE_SCHEMA_VERSION),
        }
        for _, r in page.iterrows()
    ]
    return {
        "model_version": MODEL_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "total_scored_rows": int(len(df)),
        "flagged_count": int(len(flagged)),
        "anomalies": records,
    }


@v1_router.get("/alerts")
def list_alerts(
    request: Request,
    response: Response,
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    ctx: AuthContext = Depends(require_roles("admin", "analyst", "viewer")),
):
    enforce_rate_limit(request, response, category="read", org_id=ctx.org_id, user_id=ctx.user_id)
    if status and status not in VALID_ALERT_STATUSES:
        raise HTTPException(status_code=400, detail="Invalid alert status.")
    allowed = get_authorized_account_ids(ctx)
    if allowed is not None and len(allowed) == 0:
        raise HTTPException(status_code=403, detail="No authorized accounts configured.")
    rows = fetch_alerts_rows(
        status=status,
        allowed_account_ids=allowed,
        max_rows=limit,
        org_id=ctx.org_id,
        allow_unrestricted=(ctx.auth_method == "jwt" or os.getenv("ALLOW_ALL_ACCOUNTS", "").strip() == "1"),
    )
    return {"count": len(rows), "alerts": rows}


@v1_router.get("/alerts/{alert_id}/history")
def get_alert_history(
    alert_id: int,
    request: Request,
    response: Response,
    limit: int = Query(default=50, ge=1, le=200),
    ctx: AuthContext = Depends(require_roles("admin", "analyst", "viewer")),
):
    enforce_rate_limit(request, response, category="read", org_id=ctx.org_id, user_id=ctx.user_id)
    existing = fetch_alert_by_id(alert_id, org_id=ctx.org_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    _authorize_account_access(int(existing["account_id"]), ctx)

    rows = fetch_alert_history_rows(alert_id=alert_id, org_id=ctx.org_id, max_rows=limit)
    return {"alert_id": alert_id, "count": len(rows), "history": rows}


@v1_router.patch("/alerts/{alert_id}")
def update_alert(
    alert_id: int,
    req: AlertUpdateRequest,
    ctx: AuthContext = Depends(require_roles("admin", "analyst")),
):
    if req.status not in VALID_ALERT_STATUSES:
        raise HTTPException(status_code=400, detail="Invalid alert status.")

    existing = fetch_alert_by_id(alert_id, org_id=ctx.org_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    account_id = int(existing["account_id"])
    previous_status = str(existing.get("status") or "")
    _authorize_account_access(account_id, ctx)

    actor = _actor_label(ctx)
    with tenant_connection(role="alert_writer", org_id=ctx.org_id, commit=True) as conn:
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

        has_org_col = (
            conn.execute(text("SELECT COL_LENGTH('dbo.leakage_alert_history', 'org_id')")).scalar()
            is not None
        )
        if has_org_col:
            conn.execute(
                text("""
                    INSERT INTO dbo.leakage_alert_history (
                        org_id, alert_id, account_id, previous_status, new_status,
                        assigned_to, resolution_notes, changed_by
                    ) VALUES (
                        :org_id, :aid, :account_id, :prev_st, :new_st,
                        :assigned_to, :notes, :changed_by
                    )
                """),
                {
                    "org_id": ctx.org_id,
                    "aid": int(alert_id),
                    "account_id": account_id,
                    "prev_st": previous_status,
                    "new_st": req.status,
                    "assigned_to": req.assigned_to,
                    "notes": req.resolution_notes,
                    "changed_by": actor,
                },
            )
        else:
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
                    "changed_by": actor,
                },
            )

    return {
        "alert_id": alert_id,
        "previous_status": previous_status,
        "status": req.status,
        "changed_by": actor,
    }


@v1_router.post("/investigate")
def investigate(
    req: InvestigationRequest,
    request: Request,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ctx: AuthContext = Depends(require_roles("admin", "analyst")),
):
    enforce_rate_limit(request, response, category="expensive", org_id=ctx.org_id, user_id=ctx.user_id)
    if req.leak_type not in VALID_LEAK_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported leak_type")
    _authorize_account_access(req.account_id, ctx)

    idem_key = (idempotency_key or "").strip() or None
    op_key = "POST:/v1/investigate"
    if idem_key:
        fp = compute_request_fingerprint("POST", op_key, req.model_dump())
        outcome = begin_idempotent_operation(
            org_id=ctx.org_id,
            user_id=ctx.user_id,
            operation_key=op_key,
            raw_idempotency_key=idem_key,
            request_fingerprint=fp,
        )
        if outcome.action == "replay":
            return JSONResponse(status_code=outcome.status_code or 200, content=outcome.body)

    try:
        report = build_deterministic_report(
            leak_type=req.leak_type,
            account_id=req.account_id,
            billing_month_start=req.billing_month_start,
            org_id=ctx.org_id if ctx.auth_method == "jwt" else None,
        )
        app_env = os.getenv("APP_ENV", "development").strip().lower()
        must_persist = app_env == "production" or os.getenv("PERSIST_INVESTIGATION_AUDIT", "1").strip() == "1"
        if must_persist:
            # Mandatory audit persistence: never swallow failures and claim success
            record_investigation_audit(
                report,
                investigated_by=_actor_label(ctx),
                org_id=ctx.org_id,
            )
    except Exception as exc:
        if idem_key:
            fail_idempotent_operation(
                org_id=ctx.org_id,
                user_id=ctx.user_id,
                operation_key=op_key,
                raw_idempotency_key=idem_key,
                retryable=is_retryable_db_error(exc) or is_retryable_llm_error(exc),
            )
        raise

    if idem_key:
        complete_idempotent_operation(
            org_id=ctx.org_id,
            user_id=ctx.user_id,
            operation_key=op_key,
            raw_idempotency_key=idem_key,
            status_code=200,
            response_body=report,
        )
    return report


class AsyncInvestigationJobRequest(InvestigationRequest):
    idempotency_key: str | None = Field(default=None, max_length=150)


@v1_router.post("/investigations/jobs", status_code=202)
def create_async_investigation_job(
    req: AsyncInvestigationJobRequest,
    background_tasks: BackgroundTasks,
    request: Request,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ctx: AuthContext = Depends(require_roles("admin", "analyst")),
):
    enforce_rate_limit(request, response, category="expensive", org_id=ctx.org_id, user_id=ctx.user_id)
    if req.leak_type not in VALID_LEAK_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported leak_type")
    _authorize_account_access(req.account_id, ctx)

    header_idem = (idempotency_key or "").strip() or None
    effective_idem = header_idem or req.idempotency_key
    op_key = "POST:/v1/investigations/jobs"
    if header_idem:
        fp = compute_request_fingerprint(
            "POST",
            op_key,
            {
                "leak_type": req.leak_type,
                "account_id": req.account_id,
                "billing_month_start": req.billing_month_start,
            },
        )
        outcome = begin_idempotent_operation(
            org_id=ctx.org_id,
            user_id=ctx.user_id,
            operation_key=op_key,
            raw_idempotency_key=header_idem,
            request_fingerprint=fp,
        )
        if outcome.action == "replay":
            return JSONResponse(status_code=outcome.status_code or 202, content=outcome.body)

    try:
        job, created = create_investigation_job(
            org_id=ctx.org_id,
            account_id=req.account_id,
            billing_month_start=req.billing_month_start,
            leak_type=req.leak_type,
            created_by=_actor_label(ctx),
            idempotency_key=effective_idem,
            correlation_id=correlation_id_var.get(),
        )
        if created:
            background_tasks.add_task(
                execute_investigation_job,
                job_id=job["job_id"],
                org_id=ctx.org_id,
                account_id=req.account_id,
                billing_month_start=req.billing_month_start,
                leak_type=req.leak_type,
                created_by=_actor_label(ctx),
                correlation_id=job.get("correlation_id"),
            )
    except Exception as exc:
        if header_idem:
            fail_idempotent_operation(
                org_id=ctx.org_id,
                user_id=ctx.user_id,
                operation_key=op_key,
                raw_idempotency_key=header_idem,
                retryable=is_retryable_db_error(exc),
            )
        raise

    if header_idem:
        complete_idempotent_operation(
            org_id=ctx.org_id,
            user_id=ctx.user_id,
            operation_key=op_key,
            raw_idempotency_key=header_idem,
            status_code=202,
            response_body=job,
        )
    return job


@v1_router.get("/investigations/jobs/{job_id}")
def get_async_investigation_job(
    job_id: str,
    request: Request,
    response: Response,
    ctx: AuthContext = Depends(require_roles("admin", "analyst", "viewer")),
):
    enforce_rate_limit(request, response, category="read", org_id=ctx.org_id, user_id=ctx.user_id)
    job = get_investigation_job(job_id=job_id, org_id=ctx.org_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Investigation job not found.")
    return job


@v1_router.get("/investigate/account")
def investigate_account_get(
    request: Request,
    response: Response,
    leak_type: str = Query(...),
    account_id: int = Query(..., gt=0),
    billing_month_start: str = Query(...),
    ctx: AuthContext = Depends(require_roles("admin", "analyst")),
):
    return investigate(
        InvestigationRequest(
            leak_type=leak_type,
            account_id=account_id,
            billing_month_start=billing_month_start,
        ),
        request=request,
        response=response,
        idempotency_key=None,
        ctx=ctx,
    )


app.include_router(v1_router, prefix="/v1")
app.include_router(v1_router, deprecated=True, tags=["legacy-deprecated"])
