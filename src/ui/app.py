import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
DEV_API_KEY = os.getenv("API_KEY", "").strip() if os.getenv("ALLOW_DEV_API_KEY", "0").strip() == "1" else ""

st.set_page_config(page_title="Autonomous Revenue Intelligence", layout="wide")
st.title("Autonomous Revenue Intelligence")
st.caption("Deterministic SQL + ML anomaly detection with grounded investigation reports")

with st.sidebar:
    st.subheader("Authentication")
    if "access_token" not in st.session_state:
        st.session_state["access_token"] = ""
    if "user_email" not in st.session_state:
        st.session_state["user_email"] = ""

    if st.session_state["access_token"]:
        st.success(f"Signed in as {st.session_state['user_email'] or 'JWT user'}")
        if st.button("Sign Out"):
            st.session_state["access_token"] = ""
            st.session_state["user_email"] = ""
            st.rerun()
    else:
        login_email = st.text_input("Email", key="login_email")
        login_pw = st.text_input("Password", type="password", key="login_pw")
        if st.button("Sign In"):
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/v1/auth/login",
                    json={"email": login_email, "password": login_pw},
                    timeout=10,
                )
                resp.raise_for_status()
                data = resp.json()
                st.session_state["access_token"] = data["access_token"]
                st.session_state["user_email"] = data.get("email", login_email)
                st.rerun()
            except Exception as exc:
                st.error(f"Sign in failed: {exc}")

if st.session_state.get("access_token"):
    HEADERS = {"Authorization": f"Bearer {st.session_state['access_token']}"}
elif DEV_API_KEY:
    HEADERS = {"X-API-Key": DEV_API_KEY}
else:
    HEADERS = {}


def _format_summary_metric(metric: dict) -> str:
    by_curr = metric.get("by_currency") or {}
    if not by_curr:
        return f"INR {float(metric.get('est_inr') or 0):,.2f}"
    return " | ".join(f"{c} {float(v.get('est_amount', 0)):,.2f}" for c, v in sorted(by_curr.items()))


try:
    summary_res = requests.get(f"{API_BASE_URL}/v1/leaks/summary", headers=HEADERS, timeout=10)
    summary_res.raise_for_status()
    summary = summary_res.json()

    c1, c2, c3, c4, c5 = st.columns(5)
    ub = summary.get("underbilling_overage", {})
    ed = summary.get("expired_discount_applied", {})
    di = summary.get("duplicate_invoice_charge", {})
    ar = summary.get("anomalous_refund_spike", {})
    ps = summary.get("payment_shortfall", {})

    c1.metric("Underbilling Overages", f"{ub.get('cnt', 0)} cases", _format_summary_metric(ub))
    c2.metric("Expired Discounts", f"{ed.get('cnt', 0)} cases", _format_summary_metric(ed))
    c3.metric("Duplicate Invoices", f"{di.get('cnt', 0)} cases", _format_summary_metric(di))
    c4.metric("Refund Spikes", f"{ar.get('cnt', 0)} cases", _format_summary_metric(ar))
    c5.metric("Payment Shortfalls", f"{ps.get('cnt', 0)} cases", _format_summary_metric(ps))
except Exception as exc:
    st.warning(f"Could not load /leaks/summary from {API_BASE_URL}: {exc}")

st.divider()

tab_ml, tab_recon, tab_investigate = st.tabs(
    ["ML Anomalies", "Payment Reconciliation", "Account Investigation"]
)

with tab_ml:
    try:
        ml_res = requests.get(f"{API_BASE_URL}/v1/ml/anomalies", params={"limit": 25}, headers=HEADERS, timeout=100)
        if ml_res.status_code == 503:
            st.warning("ML model artifact not found. Run batch training (`python -m src.detection.anomaly_detector`) first.")
        else:
            ml_res.raise_for_status()
            ml_data = ml_res.json()
            st.caption(
                f"Flagged {ml_data.get('flagged_count', 0)} account-months out of "
                f"{ml_data.get('total_scored_rows', 0)} scored rows "
                f"(model={ml_data.get('model_version', 'unknown')}, "
                f"schema={ml_data.get('feature_schema_version', 'unknown')})"
            )
            if ml_data.get("anomalies"):
                st.dataframe(ml_data["anomalies"], use_container_width=True)
            else:
                st.info("No ML refund anomalies flagged for the current scope.")
    except Exception as exc:
        st.info(f"ML anomaly feed unavailable: {exc}")

with tab_recon:
    try:
        rec_res = requests.get(
            f"{API_BASE_URL}/v1/reconciliation",
            params={"only_discrepancies": True, "limit": 50},
            headers=HEADERS,
            timeout=15,
        )
        rec_res.raise_for_status()
        rec_data = rec_res.json()
        st.caption(f"Invoices with payment/refund discrepancies: {rec_data.get('count', 0)}")
        if rec_data.get("items"):
            st.dataframe(rec_data["items"], use_container_width=True)
        else:
            st.success("All non-void invoices are reconciled.")
    except Exception as exc:
        st.info(f"Reconciliation feed unavailable: {exc}")

with tab_investigate:
    col1, col2, col3 = st.columns(3)
    with col1:
        account_id = st.number_input("Account ID", min_value=1, max_value=500, value=14, step=1)
    with col2:
        billing_month_start = st.text_input("Billing Month Start (YYYY-MM-01)", value="2026-07-01")
    with col3:
        leak_type = st.selectbox(
            "Leak Type",
            [
                "all",
                "underbilling_overage",
                "expired_discount_applied",
                "duplicate_invoice_charge",
                "anomalous_refund_spike",
                "payment_shortfall",
            ],
        )

    if st.button("Run Investigation", type="primary"):
        try:
            res = requests.post(
                f"{API_BASE_URL}/v1/investigate",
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

            if report.get("multi_currency") and report.get("currency_summaries"):
                st.warning("Multi-currency account-month: exposures are reported separately per currency.")
                curr_cols = st.columns(len(report["currency_summaries"]))
                for idx, (curr_code, curr_rep) in enumerate(report["currency_summaries"].items()):
                    curr_exp = curr_rep.get("estimated_exposure") or 0.0
                    curr_cols[idx].metric(
                        f"Estimated Exposure ({curr_code})",
                        f"{float(curr_exp):,.2f}",
                    )
            else:
                exposure_val = report.get("estimated_exposure", report.get("estimated_exposure_inr", 0)) or 0
                st.metric(
                    f"Estimated Exposure ({report.get('currency_code', 'INR')})",
                    f"{float(exposure_val):,.2f}",
                )
            if report.get("reconciliation"):
                st.markdown("**Period Payment Reconciliation**")
                st.json(report["reconciliation"])
            if report.get("executive_summary"):
                st.info(report["executive_summary"])

            st.markdown("**Evidence Findings**")
            for item in report.get("evidence_findings", []):
                st.write(f"- {item}")

            with st.expander("Raw Investigation JSON"):
                st.json(report)
        except Exception as exc:
            st.error(f"Investigation failed: {exc}")

    st.divider()
    st.markdown("**Asynchronous Narrative Job**")
    if st.button("Queue Async Investigation Job"):
        try:
            job_res = requests.post(
                f"{API_BASE_URL}/v1/investigations/jobs",
                json={
                    "leak_type": leak_type,
                    "account_id": int(account_id),
                    "billing_month_start": billing_month_start.strip(),
                },
                headers=HEADERS,
                timeout=15,
            )
            job_res.raise_for_status()
            st.session_state["last_job_id"] = job_res.json()["job_id"]
            st.info(f"Job queued: {st.session_state['last_job_id']} (status={job_res.json().get('status')})")
        except Exception as exc:
            st.error(f"Failed to queue async job: {exc}")

    if st.session_state.get("last_job_id"):
        if st.button("Refresh Async Job Status"):
            try:
                st_res = requests.get(
                    f"{API_BASE_URL}/v1/investigations/jobs/{st.session_state['last_job_id']}",
                    headers=HEADERS,
                    timeout=15,
                )
                st_res.raise_for_status()
                job_data = st_res.json()
                st.write(f"Status: `{job_data.get('status')}`")
                if job_data.get("status") == "completed" and job_data.get("result"):
                    st.success(job_data["result"].get("executive_summary", "Completed."))
                elif job_data.get("status") == "failed":
                    st.error(f"Job failed: {job_data.get('error_message')}")
            except Exception as exc:
                st.error(f"Could not fetch job status: {exc}")