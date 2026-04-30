# app.py  — run with:  python -m streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── Load your saved model and scaler ──────────────────────────────────────────
model  = joblib.load('best_churn_model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title="Churn Prediction", layout="centered")
st.title("Customer Churn Prediction")
st.caption("Customer Churn Prediction and Retention Decision Support System")

# ── Input form ────────────────────────────────────────────────────────────────
st.subheader("Customer details")

col1, col2 = st.columns(2)

with col1:
    contract        = st.selectbox("Contract type",
                        ["Month-to-month", "One year", "Two year"])
    monthly_charges = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0)
    tenure          = st.number_input("Tenure (months)", 0, 120, 6)
    payment_method  = st.selectbox("Payment method",
                        ["Electronic check", "Mailed check",
                         "Bank transfer (automatic)", "Credit card (automatic)"])

with col2:
    internet        = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    online_security = st.selectbox("Online security", ["No", "Yes"])
    tech_support    = st.selectbox("Tech support",    ["No", "Yes"])
    senior_citizen  = st.selectbox("Senior citizen",  ["No", "Yes"])

# ── Predict button ────────────────────────────────────────────────────────────
if st.button("Predict churn risk", use_container_width=True, type="primary"):

    # ── Build input DataFrame ─────────────────────────────────────────────────
    input_dict = {
        'Tenure Months'    : [tenure],
        'Monthly Charges'  : [monthly_charges],
        'Total Charges'    : [monthly_charges * tenure],
        'Contract'         : [0 if contract == "Month-to-month" else
                               (1 if contract == "One year" else 2)],
        'Payment Method'   : [0 if payment_method == "Bank transfer (automatic)" else
                               (1 if payment_method == "Credit card (automatic)" else
                                (2 if payment_method == "Electronic check" else 3))],
        'Internet Service' : [0 if internet == "DSL" else
                               (1 if internet == "Fiber optic" else 2)],
        'Online Security'  : [0 if online_security == "No" else 2],
        'Tech Support'     : [0 if tech_support == "No" else 2],
        'Senior Citizen'   : [0 if senior_citizen == "No" else 1],
        'Tenure Group'     : [0 if tenure <= 12 else
                               (1 if tenure <= 24 else
                                (2 if tenure <= 48 else 3))],
        'Charges Per Month': [monthly_charges / (tenure + 1)],
        'Service Count'    : [(1 if online_security == "Yes" else 0) +
                               (1 if tech_support == "Yes" else 0)],
        'High Risk Flag'   : [1 if (contract == "Month-to-month" and
                                    payment_method == "Electronic check" and
                                    online_security == "No") else 0],
        'Charge Category'  : [0 if monthly_charges <= 35 else
                               (1 if monthly_charges <= 65 else
                                (2 if monthly_charges <= 95 else 3))],
    }

    # ── Match exact column order ──────────────────────────────────────────────
    if hasattr(scaler, 'feature_names_in_'):
        expected_cols = list(scaler.feature_names_in_)
    elif hasattr(model, 'feature_names_in_'):
        expected_cols = list(model.feature_names_in_)
    else:
        expected_cols = list(input_dict.keys())

    for col in expected_cols:
        if col not in input_dict:
            input_dict[col] = [0]

    input_df   = pd.DataFrame(input_dict)[expected_cols]
    scaled_arr = scaler.transform(input_df)
    scaled_df  = pd.DataFrame(scaled_arr, columns=expected_cols)
    churn_prob = model.predict_proba(scaled_df)[0][1]
    pct        = round(churn_prob * 100, 1)

    # ── Risk tier ─────────────────────────────────────────────────────────────
    if churn_prob >= 0.70:
        risk = "High"
    elif churn_prob >= 0.40:
        risk = "Medium"
    else:
        risk = "Low"

    # ── Show prediction ───────────────────────────────────────────────────────
    st.divider()
    color = "🔴" if risk == "High" else ("🟡" if risk == "Medium" else "🟢")
    st.metric(f"{color} Churn probability", f"{pct}%",
              delta=f"{risk} risk", delta_color="inverse")
    st.progress(churn_prob)

    # ── Why this customer is at risk ──────────────────────────────────────────
    st.subheader("Why this customer is at risk")
    factors = []
    if contract == "Month-to-month":
        factors.append("Month-to-month contract — no commitment, can leave anytime")
    if monthly_charges > 65:
        factors.append(f"High monthly charges (${monthly_charges:.0f}) — price sensitivity")
    if tenure < 12:
        factors.append(f"Short tenure ({int(tenure)} months) — still evaluating the service")
    if payment_method == "Electronic check":
        factors.append("Electronic check — highest churn-rate payment method (45%)")
    if online_security == "No":
        factors.append("No online security — low perceived service value")
    if tech_support == "No":
        factors.append("No tech support — unresolved issues may push them to leave")
    if not factors:
        factors.append("No major risk signals detected in this profile")

    for f in factors:
        st.warning(f, icon="⚠️")

    # ── Recommended retention action (rule-based) ─────────────────────────────
    st.subheader("Recommended retention action")

    if risk == "High" and contract == "Month-to-month" and monthly_charges > 65:
        st.success("Offer a contract upgrade discount", icon="✅")
        st.write("This customer is paying a high price with no lock-in. "
                 "A discount for switching to annual reduces their cost "
                 "and removes the freedom to cancel monthly.")
        st.info("**Offer:** 20% discount if they upgrade to a 1-year contract today")
        st.warning("**Urgency:** Phone call within 24 hours by account manager")

    elif risk == "High" and tenure >= 24:
        st.success("Priority loyalty retention call", icon="✅")
        st.write("This is a long-term customer showing sudden churn signals. "
                 "They carry high lifetime value — losing them is very costly. "
                 "A personal call with a loyalty reward shows the business values them.")
        st.info("**Offer:** Dedicated account manager + loyalty reward (rate reduction or free upgrade)")
        st.warning("**Urgency:** Senior agent call within 48 hours")

    elif risk == "High" and online_security == "No" and tech_support == "No":
        st.success("Offer a free service bundle", icon="✅")
        st.write("This customer has no protection or support services — they may feel "
                 "they are not getting full value. Adding these for free increases "
                 "perceived value and reduces motivation to leave.")
        st.info("**Offer:** Free 3-month trial of Online Security + Tech Support bundle")
        st.warning("**Urgency:** Email + in-app notification within 72 hours")

    elif risk == "High" and payment_method == "Electronic check":
        st.success("Incentivise payment method switch", icon="✅")
        st.write("Electronic check is the payment method most strongly linked to churn "
                 "in this dataset (45% churn rate). Switching to automatic payment "
                 "reduces friction and improves retention.")
        st.info("**Offer:** $10/month permanent discount for switching to bank auto-pay")
        st.warning("**Urgency:** SMS + email campaign within 1 week")

    elif risk == "High" and tenure < 12:
        st.success("New customer success outreach", icon="✅")
        st.write("This new customer is already showing churn signals — they may not "
                 "have fully experienced the product value yet. Early support "
                 "dramatically improves new customer retention.")
        st.info("**Offer:** Free 1-on-1 onboarding call + first month credit applied")
        st.warning("**Urgency:** Welcome call within 48 hours")

    elif risk == "High":
        st.success("Priority retention outreach", icon="✅")
        st.write("This customer is at high risk of churning. "
                 "A personalised outreach with an incentive can prevent loss.")
        st.info("**Offer:** Personalised discount or loyalty reward")
        st.warning("**Urgency:** Contact within 48 hours")

    elif risk == "Medium":
        st.info("Proactive satisfaction check-in", icon="ℹ️")
        st.write("Moderate risk detected. A low-effort check-in now prevents "
                 "this customer becoming high risk later.")
        st.info("**Offer:** Satisfaction survey + 500 loyalty points reward")
        st.caption("Contact within 2 weeks via email")

    else:
        st.success("No urgent action needed", icon="✅")
        st.write("This customer shows low churn risk. "
                 "Maintain the relationship through regular communication.")
        st.caption("Include in next monthly newsletter batch")