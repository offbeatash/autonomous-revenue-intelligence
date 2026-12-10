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
│   ├── 01_schema.sql                  # Normalized SaaS tables, invoice_lines, leakage_alerts & eval schema
│   ├── 02_indexes_and_security.sql    # Lookup indexes + least-privilege agent_readonly user
│   └── 03_audit_views.sql             # Deterministic leakage, reconciliation & ML feature views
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

Update `.env` with your MSSQL credentials and ODBC driver (check installed drivers via `python -c "import pyodbc; print(pyodbc.drivers())"`). Execute `database/01_schema.sql`, `database/02_indexes_and_security.sql` (supplying `AGENT_PASSWORD`), and `database/03_audit_views.sql` against `RevenueIntelligenceDB`.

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