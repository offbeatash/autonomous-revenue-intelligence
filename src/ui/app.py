import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "").strip()
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

st.set_page_config(page_title="Autonomous Revenue Intelligence", layout="wide")
st.title("Autonomous Revenue Intelligence")
st.caption("Deterministic SQL + ML anomaly detection with grounded investigation reports")


try:
    summary_res = requests.get(f"{API_BASE_URL}/leaks/summary", headers=HEADERS, timeout=10)
    summary_res.raise_for_status()
    summary = summary_res.json()

    c1, c2, c3 = st.columns(3)
    ub = summary.get("underbilling_overage", {})
    ed = summary.get("expired_discount_applied", {})
    di = summary.get("duplicate_invoice_charge", {})

    c1.metric("Underbilling Overages", f"{ub.get('cnt', 0)} cases", f"INR {float(ub.get('est_inr', 0)):,.2f}")
    c2.metric("Expired Discounts", f"{ed.get('cnt', 0)} cases", f"INR {float(ed.get('est_inr', 0)):,.2f}")
    c3.metric("Duplicate Invoices", f"{di.get('cnt', 0)} cases", f"INR {float(di.get('est_inr', 0)):,.2f}")
except Exception as exc:
    st.warning(f"Could not load /leaks/summary from {API_BASE_URL}: {exc}")

st.divider()


st.subheader("Investigate Account Billing Period")
col1, col2, col3 = st.columns(3)
with col1:
    account_id = st.number_input("Account ID", min_value=1, max_value=500, value=14, step=1)
with col2:
    billing_month_start = st.text_input("Billing Month Start (YYYY-MM-DD)", value="2026-07-01")
with col3:
    leak_type = st.selectbox(
        "Leak Type",
        [
            "all",
            "underbilling_overage",
            "expired_discount_applied",
            "duplicate_invoice_charge",
            "anomalous_refund_spike",
        ],
    )

if st.button("Run Investigation", type="primary"):
    try:
        res = requests.post(
            f"{API_BASE_URL}/investigate",
            json={
                "leak_type": leak_type,
                "account_id": int(account_id),
                "billing_month_start": billing_month_start.strip(),
            },
            headers=HEADERS,
            timeout=30,
        )
        res.raise_for_status()
        report = res.json()

        st.metric("Estimated Exposure", f"INR {float(report.get('estimated_exposure_inr', 0)):,.2f}")
        if report.get("executive_summary"):
            st.info(report["executive_summary"])

        st.markdown("**Evidence Findings**")
        for item in report.get("evidence_findings", []):
            st.write(f"- {item}")

        with st.expander("Raw Investigation JSON"):
            st.json(report)
    except Exception as exc:
        st.error(f"Investigation failed: {exc}")