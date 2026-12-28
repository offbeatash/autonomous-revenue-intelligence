# Architecture & Schema — Autonomous Revenue Intelligence

## 1. System Overview

Autonomous Revenue Intelligence is a **production-oriented B2B SaaS revenue-leakage detection and investigation platform** built on **Microsoft SQL Server**, **Python (FastAPI + scikit-learn)**, and **Streamlit**, with an optional **single-shot grounded LLM narrative summarizer**.

> **Deterministic Financial Boundary:** All exposure, tax, reconciliation, and ML anomaly calculations are executed deterministically in SQL Server and Python (`Decimal`). The LLM only summarizes pre-computed JSON reports and is strictly validated against source numbers, dates, and ISO-4217 currencies.

## 2. Main Modules

- `database/`: Schema, indexes, least-privilege roles (`agent_readonly`, `alert_writer`), audit views, v1.2 point-in-time TVF (`dbo.fn_account_month_ml_features`), and v1.3 auth/tenancy/RLS migration (`06_schema_v1_3_auth_and_tenancy.sql`).
- `src/auth/security.py`: Argon2 password hashing, short-lived HS256 JWT access tokens, SHA-256 hashed rotating refresh tokens with replay detection, and role-based dependencies (`admin`, `analyst`, `viewer`).
- `src/agents/sql_tools.py`: Pooled SQLAlchemy engines with DBAPI `cursor.timeout` enforcement, `tenant_connection()` (`SESSION_CONTEXT` setup and guaranteed reset), fail-closed account filtering, and typed parameterized fetchers.
- `src/detection/anomaly_detector.py`: Out-of-sample, per-currency `StandardScaler` + `IsolationForest` training/scoring (`artifacts/iforest_v2.joblib`) and `dbo.ml_anomaly_scores` persistence.
- `src/agents/investigator.py`: Deterministic exposure calculator, double-count prevention, `verify_report_evidence()`, and mandatory `dbo.investigation_audit_log` writer.
- `src/agents/narrative_agent.py`: Single-shot OpenAI-compatible (Groq) narrative summarizer with prompt-injection sanitization and strict number/date/ISO-4217 grounding fallback.
- `src/api/main.py`: FastAPI application exposing `/auth/*`, `/orgs/members`, `/leaks/summary`, `/reconciliation`, `/ml/anomalies`, `/alerts*`, and `/investigate*`.
- `src/ui/app.py`: Streamlit dashboard with JWT sign-in, currency-aware summary metrics, ML anomalies, reconciliation, and interactive investigation.

## 3. Data Flow

1. **Detection & ML Pipeline:** SQL Server `dbo.fn_account_month_ml_features(@as_of_date)` aggregates invoices, processed refunds (`refunded_at <= @as_of_date`), correlated usage (`[billing_period_start, billing_period_end]`), and currency-matched subscriptions. Python computes `mom_billing_change_pct` grouped by `(account_id, currency_code)` and scores each currency independently.
2. **API & Investigation:** Authenticated requests resolve `AuthContext(user_id, email, org_id, role)` from JWT. Database queries run inside `tenant_connection(org_id=ctx.org_id)` so SQL Server Row-Level Security (`security.TenantIsolationPolicy`) and explicit `org_id` filters both enforce tenant boundaries.
3. **Audit & Alerting:** `PATCH /alerts/{id}` updates the alert and appends to `dbo.leakage_alert_history` atomically. `POST /investigate` persists `dbo.investigation_audit_log` with server-derived actor identity (`user:<id>:<email>`) and fails closed if audit persistence fails.

## 4. Database Design & Multi-Tenancy (v1.3)

- **Auth & Org Tables:** `dbo.organizations`, `dbo.users`, `dbo.organization_memberships` (`admin`, `analyst`, `viewer`), `dbo.refresh_tokens`.
- **Tenant-Scoped Tables (`org_id` + RLS):** `dbo.accounts`, `dbo.leakage_alerts`, `dbo.investigation_audit_log`, `dbo.leakage_alert_history`.
- **RLS Policy:** `security.fn_tenant_access_predicate(@org_id)` checks `SESSION_CONTEXT(N'is_system_admin') = 1 OR @org_id = TRY_CAST(SESSION_CONTEXT(N'org_id') AS INT)`. `tenant_connection()` always resets `SESSION_CONTEXT` to `NULL` in `finally` before returning connections to the pool.
