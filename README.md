# Autonomous Revenue Intelligence

A **B2B SaaS Revenue Leakage Detection & Investigation Platform** built on **Microsoft SQL Server**, **Python (FastAPI + scikit-learn)**, and **Streamlit**, using deterministic SQL/Python rules for financial calculations, per-currency Isolation Forest scoring for refund anomalies, and an optional single-shot grounded LLM summarizer for executive narratives.

> **Core Engineering Principle:** LLMs never calculate, invent, or modify financial amounts. Deterministic SQL views/TVFs and Python `Decimal` rules compute all exposures; the optional LLM only summarizes pre-computed JSON reports under strict number, date, and ISO-4217 currency validation.

---

## Architecture Summary

* **Deterministic Rule Engine (5 Categories):** SQL views and `src/agents/investigator.py` detect `underbilling_overage`, `expired_discount_applied`, `duplicate_invoice_charge`, `anomalous_refund_spike`, and `payment_shortfall` with evidence verification.
* **Out-of-Sample ML & Drift Monitoring:** `dbo.fn_account_month_ml_features(@as_of_date)` + `src/detection/anomaly_detector.py` train/score per-currency `IsolationForest` models (`iforest-v2`), monitored via PSI/KS drift checks (`src/monitoring/drift.py`, [docs/MODEL_CARD.md](docs/MODEL_CARD.md)).
* **Bounded Tool Loop & Claim Grounding:** Ambiguous cases use `src/agents/tool_registry.py` (max 3 iterations, allowlisted read-only tools) and `src/agents/claim_verifier.py` (rejects ungrounded numbers, dates, currencies, or invented evidence IDs) with deterministic fallback.
* **Observability & Async Jobs:** `src/observability/logger.py` (JSON logs, correlation IDs, redaction, `dbo.application_events`) and `src/jobs/investigation_jobs.py` (`POST /v1/investigations/jobs`, `GET /v1/investigations/jobs/{job_id}`).
* **Multi-Tenant Auth & RLS (v1.3):** Argon2 password hashing, short-lived JWT access tokens, SHA-256 hashed rotating refresh tokens with replay detection, role-based access (`admin`, `analyst`, `viewer`), dedicated `db_auth_service` database role, and SQL Server Row-Level Security (`security.TenantIsolationPolicy` on all 13 tenant-owned tables via `SESSION_CONTEXT('org_id')`, with no `SESSION_CONTEXT` admin bypass).
* **Single-Shot Grounded Narrative:** `src/agents/narrative_agent.py` (optional Groq/OpenAI-compatible endpoint, no autonomous tool calling) sanitizes untrusted DB text and falls back to deterministic text if any ungrounded number, date, or ISO-4217 currency appears.

See [docs/02-architecture-and-schema.md](docs/02-architecture-and-schema.md) for module details and schema design.

---

## Repository Structure

```text
autonomous-revenue-intelligence/
├── .github/workflows/ci.yml                   # Unit, MSSQL integration & Docker build CI
├── database/
│   ├── 01_schema.sql                          # Core SaaS tables & evaluation schema
│   ├── 02_index_and_security.sql              # Indexes + agent_readonly & alert_writer roles
│   ├── 03_audit_views.sql                     # Deterministic leakage & reconciliation views
│   ├── 04_p3_ml_and_audit_history.sql         # ML score persistence & immutable audit tables
│   ├── 05_schema_v1_2_point_in_time_and_history.sql # Point-in-time TVF & multi-currency scores
│   └── 06_schema_v1_3_auth_and_tenancy.sql    # Auth tables, org_id tenancy & SQL Server RLS
├── docs/
│   ├── 01-project-overview.md
│   └── 02-architecture-and-schema.md
├── src/
│   ├── agents/                                # investigator.py, narrative_agent.py, sql_tools.py
│   ├── api/main.py                            # FastAPI routes, JWT/RBAC, investigation & alerts
│   ├── auth/security.py                       # Argon2, JWT, refresh-token rotation & dependencies
│   ├── data_gen/                              # generate_saas_data.py (v1.1) & generate_saas_data_v2.py
│   ├── detection/anomaly_detector.py          # Out-of-sample per-currency Isolation Forest
│   ├── evals/run_evals.py                     # Split evaluation harness
│   └── ui/app.py                              # Streamlit dashboard with JWT sign-in
├── tests/                                     # Unit, security, API, generator & MSSQL integration tests
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── pyproject.toml
└── requirements.txt
```

---

## Local Setup & Database Migrations

1. **Create virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate.bat | Linux/Mac: source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   ```
   Configure `.env` with your SQL Server credentials and a strong `JWT_SECRET_KEY` (`python -c "import secrets; print(secrets.token_urlsafe(48))"`). For local development, `MSSQL_TRUST_SERVER_CERTIFICATE=yes` may be used; production deployments must set `MSSQL_ENCRYPT=yes` and `MSSQL_TRUST_SERVER_CERTIFICATE=no`.

2. **Database setup & migrations (in order):**
   Back up `RevenueIntelligenceDB` before applying migrations (`BACKUP DATABASE RevenueIntelligenceDB TO DISK = '...' WITH INIT`).
   Execute against `RevenueIntelligenceDB`:
   1. `database/01_schema.sql`
   2. `database/02_index_and_security.sql`
   3. `database/03_audit_views.sql`
   4. `database/04_p3_ml_and_audit_history.sql`
   5. `database/05_schema_v1_2_point_in_time_and_history.sql`
   6. `database/06_schema_v1_3_auth_and_tenancy.sql` (adds auth tables, `org_id` tenancy, `default-dev-org`, and RLS)

   Verify migrations:
   ```sql
   SELECT version, applied_at FROM dbo.schema_migrations ORDER BY version;
   ```

3. **Train ML model, start API & Streamlit:**
   ```bash
   python -m src.detection.anomaly_detector
   uvicorn src.api.main:app --reload
   streamlit run src/ui/app.py
   ```
   Register an initial organization admin via `POST /auth/register`, then sign in via Streamlit's sidebar or `POST /auth/login`.
   *(Legacy static `X-API-Key` is disabled by default and only permitted when `APP_ENV=development` and `ALLOW_DEV_API_KEY=1`; it is rejected in `APP_ENV=production`.)*

---

## Docker Deployment

The included `Dockerfile` runs as non-root `appuser` with Microsoft ODBC Driver 18 and no embedded secrets:

```bash
# Connect API + Streamlit to existing host SQL Server (recommended on 8 GB RAM machines)
docker compose up --build

# Or include an optional SQL Server 2022 Developer container (>= 2 GB RAM)
docker compose --profile mssql up --build
```

---

## Testing & CI

* **Unit, API, Security & Generator Tests (runs in CI without SQL Server):**
  ```bash
  pytest tests/test_guards_and_report.py tests/test_point_in_time_and_currency.py tests/test_auth_and_security.py tests/test_evaluation_v2.py tests/test_tool_loop_and_claims.py tests/test_observability_and_jobs.py tests/test_drift_monitoring.py tests/test_p2_api_hardening.py -v
  ```
* **Live DB Security Test:** `test_live_db_agent_readonly_cannot_read_evaluation` runs automatically when `MSSQL_AGENT_PASSWORD` is configured.
* **Real SQL Server Integration Tests (disposable `RevenueIntelligenceDB_Test`, also runs in GitHub Actions `mssql-integration-tests` job):**
  ```powershell
  $env:RUN_MSSQL_INTEGRATION_TESTS="1"; pytest tests/test_mssql_integration.py -v
  ```

---

## API Versioning, Rate Limiting, Idempotency & Retries (P2)

* **API Versioning (`/v1`):** All public routes are served under `/v1/...` (e.g., `/v1/health`, `/v1/auth/login`, `/v1/investigate`, `/v1/investigations/jobs`, `/v1/alerts`, `/v1/ml/anomalies`). Legacy unversioned paths are kept temporarily as OpenAPI-deprecated aliases and should be retired in the next major release.
* **Rate Limiting:** Sliding-window limits protect `auth` (IP-scoped, fail-closed), `expensive` investigation/job endpoints (`org_id` + `user_id` scoped, fail-closed), and `read` endpoints (fail-open). Exceeding limits returns `429` with `Retry-After` and `X-RateLimit-*` headers. `X-Forwarded-For` is trusted only when the peer IP matches `TRUSTED_PROXY_IPS`. Default in-memory storage is single-process (not shared across multiple replicas).
* **Idempotency Keys:** `POST /v1/investigate` and `POST /v1/investigations/jobs` accept an `Idempotency-Key` header backed by `dbo.api_idempotency_records` (`database/08_schema_p2_api_hardening.sql`), scoped by `(org_id, user_id, operation_key, idempotency_key_hash)` with SHA-256 request fingerprinting (`409` on payload mismatch or in-progress conflict). Auth/token endpoints are excluded from response caching.
* **Safe Bounded Retries:** Transient SQL Server/connection errors (read-only queries and tracked async jobs) and LLM `RateLimitError`/timeouts use bounded exponential backoff with jitter (`src/utils/retry.py`). Validation, auth, guardrail, and deterministic business errors are never retried.

Example idempotent investigation call:
```bash
curl -X POST http://localhost:8000/v1/investigate \
  -H "Authorization: Bearer <ACCESS_TOKEN>" \
  -H "Idempotency-Key: inv-acc1-2026-09-01" \
  -H "Content-Type: application/json" \
  -d '{"leak_type":"all","account_id":1,"billing_month_start":"2026-09-01"}'
```

---

## Known Limitations

* **v1.1 Synthetic Dataset:** `dbo.usage_events.processed_at` is `NULL` on all 43,800 v1.1 rows (`created_at` reflects batch load time), and `dbo.subscriptions` lacks `updated_at` / historical status transitions. Historical usage availability on v1.1 falls back to `event_date <= CAST(@as_of_date AS DATE)`.
* **Synthetic Evaluation Metrics:** High precision/recall on synthetic datasets reflects planted billing scenarios and must not be interpreted as real-world production accuracy.
* **Git History Note:** An early commit (`997c17e`) contained a hardcoded development password in `database/02_indexes_and_security.sql`. That credential has been rotated; if the repository is public, rewrite history with `git-filter-repo` before release.
