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
|  - Deterministic SQL Views    |       |  - Hypothesis & SQL Evidence Agent  |
|  - Isolation Forest & Ratios  |       |  - Grounded Audit Report Builder    |
+---------------+---------------+       +-----------------+-----------------+
                |                                         |
                +--------------------+--------------------+
                                     v
                +-----------------------------------------+
                |  EvalOps & API Layer                    |
                |  - Precision / Recall vs Ground Truth   |
                |  - Groundedness, Latency & Cost Evals   |
                +-----------------------------------------+