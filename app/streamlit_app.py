"""
Streamlit front-end for the Explainable Loan Underwriter.

Run (with the API already running on :8000):
    streamlit run app/streamlit_app.py
"""
import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.environ.get("LOAN_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Explainable Loan Underwriter AI", page_icon="🧠", layout="wide")

st.title("🧠⚖️ Explainable Loan Underwriter AI")
st.caption("Human-in-the-loop credit decisioning — PD scoring, SHAP explanations, "
           "Fairlearn bias audit, and counterfactual recourse recommendations.")

tab_score, tab_fairness, tab_audit = st.tabs(["📋 Score an Application", "⚖️ Fairness Dashboard", "🧾 Audit Log"])

# ----------------------------------------------------------------------------
with tab_score:
    st.subheader("Applicant Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 18, 100, 34)
        annual_income = st.number_input("Annual income (£)", 9000, 200000, 32000, step=1000)
        employment_length = st.number_input("Employment length (yrs)", 0.0, 45.0, 3.5)
        credit_history_len = st.number_input("Credit history length (yrs)", 0.0, 50.0, 6.0)

    with col2:
        credit_utilisation = st.slider("Credit utilisation (%)", 0, 100, 78)
        num_late_payments = st.number_input("Late payments (last 2 yrs)", 0, 20, 2)
        num_open_accounts = st.number_input("Open accounts", 0, 30, 5)
        savings_balance = st.number_input("Savings balance (£)", 0, 100000, 900, step=100)

    with col3:
        monthly_debt = st.number_input("Monthly debt payments (£)", 0, 10000, 420, step=10)
        loan_amount = st.number_input("Requested loan amount (£)", 500, 100000, 15000, step=500)
        loan_term = st.selectbox("Loan term (months)", [12, 24, 36, 48, 60], index=2)
        officer_id = st.text_input("Loan officer ID", "L.Officer_01")

    if st.button("Score Application", type="primary", use_container_width=True):
        payload = {
            "age": age, "annual_income_gbp": annual_income,
            "employment_length_yrs": employment_length,
            "credit_history_len_yrs": credit_history_len,
            "credit_utilisation_pct": credit_utilisation,
            "num_late_payments_2yr": num_late_payments,
            "num_open_accounts": num_open_accounts,
            "savings_balance_gbp": savings_balance,
            "monthly_debt_payments_gbp": monthly_debt,
            "loan_amount_gbp": loan_amount,
            "loan_term_months": loan_term,
            "officer_id": officer_id,
        }
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
            resp.raise_for_status()
            result = resp.json()
        except Exception as e:
            st.error(f"API error: {e}. Is the FastAPI server running (`uvicorn api.main:app`)?")
            st.stop()

        st.divider()
        decision = result["decision"]
        colA, colB, colC = st.columns(3)
        colA.metric("Recommendation", "✅ APPROVE" if decision == "APPROVE" else "❌ DECLINE")
        colB.metric("PD Score (risk of default)", f"{result['pd_score']*100:.1f}%")
        colC.metric("Approval Probability", f"{result['approval_probability']*100:.1f}%")

        st.markdown("#### 🔍 Key Contributing Factors (SHAP)")
        factors_df = pd.DataFrame(result["top_factors"])
        fig = go.Figure(go.Bar(
            x=factors_df["shap_value"],
            y=factors_df["display_name"],
            orientation="h",
            marker_color=["#d64550" if d == "increases_risk" else "#2a9d8f"
                          for d in factors_df["direction"]],
        ))
        fig.update_layout(xaxis_title="SHAP contribution (→ increases risk)", height=320,
                           margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
        for sentence in result["plain_english_factors"]:
            st.write(f"- {sentence}")

        st.markdown("#### 🔁 Counterfactual Recommendation")
        cf = result["counterfactual"]
        st.info(cf["narrative"])
        if cf["changes"]:
            st.table(pd.DataFrame(cf["changes"]))

        st.caption(f"Audit record: `{result['audit_record_id']}` · Model: `{result['model_version']}`")

# ----------------------------------------------------------------------------
with tab_fairness:
    st.subheader("Fairlearn Bias Audit — Gender (protected, audit-only attribute)")
    st.caption("Gender is never used as a model input. This dashboard checks whether "
               "model decisions still produce disparate outcomes across groups (a proxy "
               "for indirect / structural bias) — a core requirement under UK FCA Consumer Duty "
               "and general fair-lending expectations.")
    try:
        resp = requests.get(f"{API_URL}/fairness", timeout=10)
        resp.raise_for_status()
        by_group = pd.DataFrame(resp.json()["by_group"])
        st.dataframe(by_group, use_container_width=True)

        fig = go.Figure(go.Bar(x=by_group["group"], y=by_group["approval_rate"]))
        fig.update_layout(yaxis_title="Approval rate", yaxis_tickformat=".0%", height=320)
        st.plotly_chart(fig, use_container_width=True)

        dp_ratio = by_group["approval_rate"].min() / by_group["approval_rate"].max()
        if dp_ratio >= 0.8:
            st.success(f"Demographic parity ratio ≈ {dp_ratio:.2f} — within the commonly used "
                       "four-fifths (80%) rule of thumb.")
        else:
            st.warning(f"Demographic parity ratio ≈ {dp_ratio:.2f} — below the four-fifths rule; "
                       "flag for compliance review.")
    except Exception as e:
        st.error(f"Could not load fairness report: {e}. Run `python -m src.train` first.")

# ----------------------------------------------------------------------------
with tab_audit:
    st.subheader("Recent Decisions (Audit Trail)")
    try:
        resp = requests.get(f"{API_URL}/audit-log", timeout=10)
        resp.raise_for_status()
        records = resp.json()["records"]
        if not records:
            st.info("No decisions logged yet — score an application first.")
        else:
            flat = []
            for r in records:
                flat.append({
                    "timestamp": r["timestamp_utc"], "officer": r["officer_id"],
                    "decision": r["decision"], "pd_score": r["pd_score"],
                    "model_version": r["model_version"], "record_id": r["record_id"],
                })
            st.dataframe(pd.DataFrame(flat), use_container_width=True)
    except Exception as e:
        st.error(f"Could not load audit log: {e}")
