Here is an updated `README.md` reflecting the F01–F24 changes—including `invoice_lines`, `leakage_alerts`, `vw_payment_reconciliation`, out-of-sample split `Recall: 1.000` (`FN=0`), strict LLM grounding checks, Streamlit UI integration, and accurate repository layout:

```markdown
# Autonomous Revenue Intelligence

An end-to-end **B2B SaaS Revenue Leakage Detection & Autonomous Investigation Platform** built on **Microsoft SQL Server (MSSQL)**, **Python**, **Classical ML/Statistical Anomaly Detection**, and **Grounded Multi-Agent Orchestration**.

> **Core Engineering Principle:** LLMs should never guess financial numbers. Deterministic SQL rules and statistical/ML models isolate anomalies first; AI agents operate under strict read-only database permissions to gather supporting evidence, test hypotheses, and generate auditable reports.

---

## Problem Statement

B2B SaaS businesses silently lose recurring revenue through billing edge cases—unbilled seat/API overages, expired promotional discounts that remain active, duplicate invoice charges, and unverified refund spikes. Traditional BI dashboards report aggregate MRR drops after the fact, forcing RevOps and data teams to manually cross-examine usage logs, subscription snapshots, and payment ledgers.

This platform automates both **detection** (via deterministic SQL audit views + out-of-sample Isolation Forest anomaly scoring) and **root-cause investigation** (via tool-constrained AI agents backed by transaction reconciliation, alert lifecycle tracking, and automated evaluation benchmarks).

---

## Architecture Overview

```text
+-------------------------------------------------------------------+
|                  MSSQL: RevenueIntelligenceDB                     |
|  [dbo] accounts, plans, subscriptions, usage_events, invoices,    |
|        invoice_lines, payments, refunds, leakage_alerts + Views   |
|  [evaluation] eval_leakage_ground_truth (isolated from agent)     |
+---------------------------------+---------------------------------+
                                  |
            +---------------------+---------------------+
            | (Admin / ETL)                             | (agent_readonly: SELECT on dbo only)
            v                                           v
+-------------------------------+       +-----------------------------------+
|  Detection & ML Layer         |       |  Agentic Investigation Layer      |
|  - Deterministic SQL Views    |       |  - Read-Only SQL Query Guardrails |
|  - Payment Reconciliation     |       |  - Dynamic Tax & Currency Math    |
|  - Train-Fitted IsolationForest |     |  - Grounded Audit Report Builder  |
+---------------+---------------+       +-----------------+-----------------+
                |                                         |
                +--------------------+--------------------+
                                     v
                +-----------------------------------------+
                |  API, UI & Alert Lifecycle Layer        |
                |  - FastAPI (/leaks/summary, /ml/anomalies,|
                |    /reconciliation, /alerts, /investigate|
                |  - Streamlit Dashboard & pytest Suite   |
                +-----------------------------------------+

```

---

## Repository Structure

```text
autonomous-revenue-intelligence/
├── .github/
│   └── workflows/
│       └── ci.yml                     # Automated pytest runner on push / PR
├── database/
│   ├── 01_schema.sql                          # Normalized SaaS tables, invoice_lines, leakage_alerts & eval schema
│   ├── 02_index_and_security.sql              # Lookup indexes + least-privilege agent_readonly & alert_writer users
│   ├── 03_audit_views.sql                     # Deterministic leakage & reconciliation views
│   ├── 04_p3_ml_and_audit_history.sql         # ML score persistence & immutable audit/alert history tables
│   └── 05_schema_v1_2_point_in_time_and_history.sql # Canonical point-in-time TVF, wrapper view & schema_migrations
├── docs/
│   ├── 01-project-overview.md         # Problem scope, objectives, and MVP roadmap
│   └── 02-architecture-and-schema.md  # Data model and system design notes
├── src/
│   ├── agents/
│   │   ├── investigator.py            # Deterministic exposure calculator & report builder
│   │   ├── narrative_agent.py         # Grounded LLM summary + strict number/date/currency guard
│   │   └── sql_tools.py               # Pooled SQLAlchemy engine + read-only query guardrails
│   ├── api/
│   │   └── main.py                    # FastAPI routes, API key auth, validation & error handling
│   ├── data_gen/
│   │   └── generate_saas_data.py      # Safe reset guard + deterministic SaaS & leak generator
│   ├── detection/
│   │   └── anomaly_detector.py        # Out-of-sample Isolation Forest + alert sync
│   ├── evals/
│   │   └── run_evals.py               # Benchmark evaluation suite across splits
│   └── ui/
│       └── app.py                     # Streamlit dashboard for summaries, ML anomalies & investigations
├── tests/
│   └── test_guards_and_report.py      # Unit, API validation & DB security tests
├── .env.example
├── .gitignore
├── docker-compose.yml
├── pyproject.toml
├── README.md
└── requirements.txt

```

---

## Key Engineering Highlights

* **Historical Pricing & Line Modelling:** `dbo.subscriptions` and `dbo.invoice_lines` preserve contract pricing and item-level billing breakdowns so catalog updates never alter historical audits.
* **Billing-Period Refund Attribution:** Refunds join to `dbo.invoices` on `invoice_id` so anomalies map to `billing_period_start` rather than settlement month.
* **Least-Privilege Database Isolation:** Ground-truth labels live in `evaluation.eval_leakage_ground_truth`. `agent_readonly` has `SELECT` on `dbo` only and is denied access to `evaluation`.
* **SQL Query & Row-Limit Guardrails:** `run_safe_select()` in `src/agents/sql_tools.py` enforces read-only `SELECT`/`WITH` statements, blocks DDL/DML and `evaluation` queries, and enforces an outer `TOP` cap.
* **Grounded Narratives & Alert Lifecycle:** `narrative_agent.py` rejects ungrounded numbers, dates, or currencies before falling back to deterministic text, while `dbo.leakage_alerts` tracks alert triage (`open`, `acknowledged`, `resolved`, `false_positive`).

---

## Benchmarks & Evaluation (`seed=42`)

### 1. Seeded Dataset (`120` accounts, `12` months, `69` planted cases)

* **Operational Data:** `43,800` daily `usage_events` rows, `1,446` `invoices`, `1,446` `payments`, `9` `refunds`.
* **Leakage Scenarios:** `underbilling_overage`, `expired_discount_applied`, `duplicate_invoice_charge`, and `anomalous_refund_spike` across `train`, `validation`, and `test` splits (`INR 1,637,752.40` total planted exposure).

### 2. Detection & Investigation Metrics

* **Out-of-Sample Detection (Fitted on `< 2026-07-01`):** `Recall: 1.000` (`FN: 0`) across `train`, `validation`, and `test` splits (`9` refund anomaly rows flagged out of `1,440` account-months).
* **Investigation Suite (`test` split — `31` cases):**
* **Evidence Coverage Rate:** `1.0` (`100%` of investigated cases returned concrete evidence findings)
* **Leak Type Accuracy:** `1.0`
* **Latency:** `37.24 ms` P50 | `226.45 ms` P95
* **MAE (`INR`):** `2708.29` — primarily driven by stacked leaks on the same account-month (for example, `account_id=5` in `2026-09-01` combining overage underbilling and expired discount exposure in a single report).



---

## Quickstart & Commands

### 1. Environment & Database Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

```

Update `.env` with your MSSQL credentials and ODBC driver (check installed drivers via `python -c "import pyodbc; print(pyodbc.drivers())"`). Execute `database/01_schema.sql`, `database/02_index_and_security.sql`, `database/03_audit_views.sql`, `database/04_p3_ml_and_audit_history.sql`, and `database/05_schema_v1_2_point_in_time_and_history.sql` against `RevenueIntelligenceDB`.

---

## Architecture v1.2 — Point-in-Time Features, Multi-Currency & Known Limitations

* **Canonical Point-in-Time SQL Features (`dbo.fn_account_month_ml_features(@as_of_date)`):**
  * Refunds are attributed to their original invoice `billing_period_start`, restricted to `status = 'processed'` with `refunded_at IS NOT NULL` and `refunded_at <= @as_of_date`. Approved-but-unprocessed refunds are tracked separately and never mixed into processed refund totals.
  * Invoices are bounded by `issued_at <= @as_of_date` and grouped by `(account_id, billing_period_start, currency_code)`.
  * `dbo.vw_account_month_ml_features` is a backward-compatible wrapper calling `dbo.fn_account_month_ml_features(NULL)`.
* **Multi-Currency ML Pipeline & Unified Serving:**
  * Month-over-month billing changes group by `["account_id", "currency_code"]`.
  * `train_and_save_model_artifact()` fits an independent `StandardScaler` + `IsolationForest` per `currency_code` on `billing_month < train_cutoff` with no silent fallback to validation/test rows.
  * FastAPI `/ml/anomalies` loads the saved artifact (`artifacts/iforest_v2.joblib`) and applies the shared `is_flagged_refund_anomaly()` gate (returning `503` if no artifact is present).
* **Known Limitations of the v1.1 Synthetic Dataset:**
  * `dbo.usage_events.processed_at` is `NULL` on all 43,800 v1.1 rows (`created_at` reflects batch load time); historical usage availability on v1.1 falls back to `event_date <= CAST(@as_of_date AS DATE)`.
  * `dbo.subscriptions` has no `updated_at` or v1.1 history rows; `dbo.subscription_status_history` and `dbo.usage_ingestion_history` are provisioned in v1.2 for future datasets (see `src/data_gen/generate_saas_data_v2.py`).
* **Migration v1.2 Runbook (Backup, Verify, Recover):**
  * **Backup:** Take a full database backup before executing `database/05_schema_v1_2_point_in_time_and_history.sql` (`BACKUP DATABASE RevenueIntelligenceDB TO DISK = ...`).
  * **Verify:** Confirm `SELECT * FROM dbo.schema_migrations WHERE version = '1.2'` returns 1 row and `SELECT COUNT(*) FROM dbo.vw_account_month_ml_features` matches expected row counts.
  * **Recover:** `05_schema_v1_2_point_in_time_and_history.sql` runs inside `SET XACT_ABORT ON` + `BEGIN TRY / BEGIN TRANSACTION / COMMIT / ROLLBACK`, so any mid-script failure rolls back cleanly and can be retried after fixing the underlying issue.

### Test Categories

* **Unit & Mocked Integration Tests (`pytest -v`):** Covers ML pipeline isolation, multi-currency preprocessing/persistence, API validation/cache/pagination, deterministic finding verification, ISO-4217 grounding, prompt-injection sanitization, and v2 synthetic data generation (`21` tests).
* **Live DB Security Test (`tests/test_guards_and_report.py`):** `test_live_db_agent_readonly_cannot_read_evaluation` verifies `agent_readonly` is denied `SELECT` on `evaluation.eval_leakage_ground_truth` (`1` test, skipped if `MSSQL_AGENT_PASSWORD` is unset).
* **Real SQL Server Integration & E2E Tests (`RUN_MSSQL_INTEGRATION_TESTS=1 pytest tests/test_mssql_integration.py -v`):** Provisions a disposable `RevenueIntelligenceDB_Test` database, runs `05_schema_v1_2_point_in_time_and_history.sql` (including idempotency & rollback), validates `dbo.fn_account_month_ml_features(@as_of_date)` across all temporal/currency/usage scenarios, and runs the full E2E training/scoring/API parity pipeline (`3` tests).

### Git Release Checklist

- [ ] Verify `git status` contains only intended release files (no `.env`, secrets, or temporary artifacts).
- [ ] Run full test suite: `RUN_MSSQL_INTEGRATION_TESTS=1 pytest -v`.
- [ ] Back up live `RevenueIntelligenceDB` before applying `database/05_schema_v1_2_point_in_time_and_history.sql`.
- [ ] Apply migration v1.2 and verify `dbo.schema_migrations` contains `1.2`.
- [ ] Re-run `python -m src.detection.anomaly_detector` to generate v1.2 `artifacts/iforest_v2.joblib` and persist `ml_anomaly_scores`.
- [ ] Tag release after post-migration smoke check of `/health` and `/ml/anomalies`.

### 2. Generate Data, Run Detection, API, UI & Tests

```bash
# Seed database and inject ground-truth leaks (set ALLOW_NON_LOCAL_RESET=1 if target host is non-local)
python -m src.data_gen.generate_saas_data

# Run deterministic SQL + Isolation Forest detection benchmark
python -m src.detection.anomaly_detector

# Run single-account investigation sample
python -m src.agents.investigator

# Run evaluation suite on test split
python -m src.evals.run_evals

# Start FastAPI server
uvicorn src.api.main:app --reload

# Start Streamlit dashboard
streamlit run src/ui/app.py

# Run unit and validation tests
pytest -q

```

---


```

```