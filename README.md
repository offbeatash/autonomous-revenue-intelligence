```markdown
# Autonomous Revenue Intelligence

An end-to-end **B2B SaaS Revenue Leakage Detection & Autonomous Investigation Platform** built on **Microsoft SQL Server (MSSQL)**, **Python**, **Classical ML/Statistical Anomaly Detection**, and **Grounded Multi-Agent Orchestration**.

> **Core Engineering Principle:** LLMs should never guess financial numbers. Deterministic SQL rules and statistical/ML models isolate anomalies first; AI agents operate under strict read-only database permissions to gather supporting evidence, test hypotheses, and generate auditable reports.

---

## Problem Statement
B2B SaaS businesses silently lose recurring revenue through billing edge cases—unbilled seat/API overages, expired promotional discounts that remain active, duplicate invoice charges, and unverified refund spikes. Traditional BI dashboards report aggregate MRR drops after the fact, forcing RevOps and data teams to manually cross-examine usage logs, subscription snapshots, and payment ledgers.

This platform automates both **detection** (via deterministic SQL audit views + Isolation Forest anomaly scoring) and **root-cause investigation** (via tool-constrained AI agents backed by automated evaluation benchmarks).

---

## Architecture Overview

```text
+-------------------------------------------------------------------+
|                  MSSQL: RevenueIntelligenceDB                     |
|  [dbo] accounts, plans, subscriptions, usage_events, invoices,    |
|        payments, refunds + SQL Audit Views                        |
|  [evaluation] eval_leakage_ground_truth (isolated from agent)     |
+---------------------------------+---------------------------------+
                                  |
            +---------------------+---------------------+
            | (Admin / ETL)                             | (agent_readonly: SELECT on dbo only)
            v                                           v
+-------------------------------+       +-----------------------------------+
|  Detection & ML Layer         |       |  Agentic Investigation Layer      |
|  - Deterministic SQL Views    |       |  - Read-Only SQL Query Guardrails |
|  - Isolation Forest & Ratios  |       |  - Grounded Audit Report Builder  |
+---------------+---------------+       +-----------------+-----------------+
                |                                         |
                +--------------------+--------------------+
                                     v
                +-----------------------------------------+
                |  EvalOps & API Layer                    |
                |  - Precision / Recall vs Ground Truth   |
                |  - Evidence Coverage, MAE & Latency     |
                |  - FastAPI Endpoints & pytest CI        |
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
│   ├── 01_schema.sql                  # Normalized SaaS tables + evaluation schema
│   ├── 02_indexes_and_security.sql    # Lookup indexes + least-privilege agent_readonly user
│   └── 03_audit_views.sql             # Deterministic leakage & ML feature views
├── docs/
    └── 01-project-overview.md 
│   └── 02-architecture-and-schema.md     # Problem scope, objectives, and MVP roadmap
├── src/
│   ├── agents/
│   │   ├── investigator.py
│   │   └── sql_tools.py
│   ├── api/
│   │   └── main.py
│   ├── data_gen/
│   │   └── generate_saas_data.py
│   ├── detection/
│   │   └── anomaly_detector.py
│   └── evals/
│       └── run_evals.py
├── tests/
│   └── test_guards_and_report.py
├── .env.example
├── .gitignore
├── .python-version
├── docker-compose.yml
├── pyproject.toml
├── README.md
└── requirements.txt

```

---

## Key Engineering Highlights

* **Historical Pricing Snapshots:** `dbo.subscriptions` stores contract pricing (`base_monthly_price`, `included_seats`, `extra_seat_price`, `included_api_calls`, `overage_rate_per_1k`) so catalog updates never alter historical billing audits.
* **Least-Privilege Database Isolation:** Ground-truth labels live in `evaluation.eval_leakage_ground_truth`. The `agent_readonly` SQL login has `SELECT` rights on `dbo` only and is explicitly denied `SELECT` on `evaluation`.
* **SQL Injection & Write Guardrails:** `run_safe_select()` in `src/agents/sql_tools.py` rejects non-`SELECT`/`WITH` statements, multi-statement queries, forbidden DDL/DML keywords, and access to `evaluation.eval_leakage_ground_truth`, while enforcing row limits (`TOP`).

---

## Benchmarks & Evaluation (`seed=42`)

### 1. Seeded Dataset (`120` accounts, `12` months, `69` planted cases)

* **Operational Data:** `43,800` daily `usage_events` rows, `1,446` `invoices`, `1,446` `payments`, `9` `refunds`.
* **Leakage Scenarios:** `underbilling_overage`, `expired_discount_applied`, `duplicate_invoice_charge`, and `anomalous_refund_spike` across `train`, `validation`, and `test` splits (`INR 1,637,752.40` total planted exposure).

### 2. Detection & Investigation Metrics

* **Anomaly Detection (All 69 Ground-Truth Cases):** `Precision: 1.000` | `Recall: 0.957` (`66` TP, `0` FP, `3` FN on month-settled refund timing).
* **Investigation Suite (`test` split — `31` cases):**
* **Evidence Coverage Rate:** `1.0` (`100%` of investigated cases returned concrete evidence findings)
* **Leak Type Accuracy:** `1.0`
* **Latency:** `37.24 ms` P50 | `226.45 ms` P95
* **MAE (`INR`):** `2708.29` — primarily driven by **stacked leaks on the same account-month** (for example, `account_id=5` in `2026-09-01` has both an overage underbilling of `INR 32,332.00` and an expired discount of `INR 7,965.00`, summing to `INR 40,297.00` in the combined account-month report versus single-row ground-truth figures).



---

## Quickstart & Commands

### 1. Environment & Database Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt pytest
cp .env.example .env

```

Update `.env` with your MSSQL credentials and ODBC driver (check installed drivers via `python -c "import pyodbc; print(pyodbc.drivers())"`). Execute `database/01_schema.sql`, `database/02_indexes_and_security.sql`, and `database/03_audit_views.sql` against `RevenueIntelligenceDB`.

### 2. Generate Data, Run Detection, Evals & API

```bash
# Seed database and inject ground-truth leaks
python src/data_gen/generate_saas_data.py

# Run deterministic SQL + Isolation Forest detection benchmark
python src/detection/anomaly_detector.py

# Run single-account investigation sample
python -m src.agents.investigator

# Run evaluation suite on test split
python -m src.evals.run_evals

# Start FastAPI server
uvicorn src.api.main:app --reload

# Run unit tests
pytest -q

```

---

## Project Status

* [x] **Phase 1:** MSSQL schema, indexes, `agent_readonly` security, and deterministic data/leak generator
* [x] **Phase 2:** Deterministic SQL audit views & Isolation Forest anomaly detection
* [x] **Phase 3:** Read-only SQL guardrails, evidence-backed investigator, FastAPI endpoints, evaluation harness, and `pytest` unit tests
* [ ] **Phase 4:** Optional LLM narrative synthesis (strictly grounded in deterministic findings) & `#BuildInPublic` walkthrough

```

```