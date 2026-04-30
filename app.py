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

# ── Input form ─────────────────────────────────────────────────────────────────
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

# ── Predict button ─────────────────────────────────────────────────────────────
if st.button("Predict churn risk", use_container_width=True, type="primary"):

    # ── Build input DataFrame ─────────────────────────────────────────────────
    input_dict = {
        'Tenure Months'    : [tenure],
        'Monthly Charges'  : [monthly_charges],
        'Total Charges'    : [monthly_charges * tenure],

        # Contract: LabelEncoder alphabetical order
        # Month-to-month=0, One year=1, Two year=2
        'Contract' : [0 if contract == "Month-to-month" else
                      (1 if contract == "One year" else 2)],

        # Payment Method: alphabetical order
        # Bank transfer (automatic)=0, Credit card (automatic)=1,
        # Electronic check=2, Mailed check=3
        'Payment Method' : [0 if payment_method == "Bank transfer (automatic)" else
                            (1 if payment_method == "Credit card (automatic)" else
                             (2 if payment_method == "Electronic check" else 3))],

        # Internet Service: alphabetical order
        # DSL=0, Fiber optic=1, No=2
        'Internet Service' : [0 if internet == "DSL" else
                               (1 if internet == "Fiber optic" else 2)],

        # Online Security: alphabetical order
        # No=0, No internet service=1, Yes=2
        'Online Security' : [0 if online_security == "No" else 2],

        # Tech Support: alphabetical order
        # No=0, No internet service=1, Yes=2
        'Tech Support'    : [0 if tech_support == "No" else 2],

        # Senior Citizen: already 0/1 from your fix earlier
        'Senior Citizen'  : [0 if senior_citizen == "No" else 1],

        # Engineered features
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

    # ── Match exact column order the model was trained on ─────────────────────
    if hasattr(scaler, 'feature_names_in_'):
        expected_cols = list(scaler.feature_names_in_)
    elif hasattr(model, 'feature_names_in_'):
        expected_cols = list(model.feature_names_in_)
    else:
        expected_cols = list(input_dict.keys())

    # Fill any missing columns with 0
    for col in expected_cols:
        if col not in input_dict:
            input_dict[col] = [0]

    # Build DataFrame in exact column order
    input_df   = pd.DataFrame(input_dict)[expected_cols]

    # Scale then predict — both receive named DataFrames (fixes the warning)
    scaled_arr = scaler.transform(input_df)
    scaled_df  = pd.DataFrame(scaled_arr, columns=expected_cols)
    churn_prob = model.predict_proba(scaled_df)[0][1]
    pct        = round(churn_prob * 100, 1)

    # ── Risk tier ──────────────────────────────────────────────────────────────
    if churn_prob >= 0.70:
        risk = "High"
    elif churn_prob >= 0.40:
        risk = "Medium"
    else:
        risk = "Low"

    # ── Show prediction result ─────────────────────────────────────────────────
    st.divider()
    color = "🔴" if risk == "High" else ("🟡" if risk == "Medium" else "🟢")
    st.metric(f"{color} Churn probability", f"{pct}%",
              delta=f"{risk} risk", delta_color="inverse")
    st.progress(churn_prob)

    # ── Why this customer is at risk ───────────────────────────────────────────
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

    # ── Recommended retention action (AI-powered) ─────────────────────────────
    st.subheader("Recommended retention action")

    import anthropic

    # Build a plain-English description of this customer for Claude
    customer_summary = f"""
    You are a customer retention specialist at a telecom company.
    
    A customer has been flagged by our churn prediction model.
    
    Customer profile:
    - Churn probability : {pct}% ({risk} risk)
    - Contract type     : {contract}
    - Monthly charges   : ${monthly_charges:.0f}
    - Tenure            : {int(tenure)} months
    - Payment method    : {payment_method}
    - Internet service  : {internet}
    - Online security   : {online_security}
    - Tech support      : {tech_support}
    - Senior citizen    : {senior_citizen}
    
    Based on this specific customer profile, provide a retention recommendation.
    
    Your response must follow this exact structure:
    
    ACTION: (one short sentence — what should the business do)
    
    WHY: (2-3 sentences — explain why this customer is at risk based on their specific profile)
    
    OFFER: (one specific offer or incentive to retain this customer)
    
    URGENCY: (how quickly should the business act and through which channel)
    
    Keep the tone professional and practical. Be specific to this customer's profile.
    Do not use generic advice. Do not use bullet points inside sections.
    """

    with st.spinner("Generating personalised recommendation..."):
        try:
            import os
            client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
            message  = client.messages.create(
                model      = "claude-sonnet-4-20250514",
                max_tokens = 400,
                messages   = [{"role": "user", "content": customer_summary}]
            )
            response = message.content[0].text

            # ── Parse the structured response ─────────────────────────────────
            lines   = response.strip().split('\n')
            section = {"ACTION": "", "WHY": "", "OFFER": "", "URGENCY": ""}
            current = None

            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("ACTION:"):
                    current = "ACTION"
                    section["ACTION"] = line.replace("ACTION:", "").strip()
                elif line.startswith("WHY:"):
                    current = "WHY"
                    section["WHY"] = line.replace("WHY:", "").strip()
                elif line.startswith("OFFER:"):
                    current = "OFFER"
                    section["OFFER"] = line.replace("OFFER:", "").strip()
                elif line.startswith("URGENCY:"):
                    current = "URGENCY"
                    section["URGENCY"] = line.replace("URGENCY:", "").strip()
                elif current:
                    # Multi-line continuation
                    section[current] += " " + line

            # ── Display nicely ─────────────────────────────────────────────────
            if section["ACTION"]:
                st.success(section["ACTION"], icon="✅")
            if section["WHY"]:
                st.write(section["WHY"])
            if section["OFFER"]:
                st.info(f"**Offer:** {section['OFFER']}")
            if section["URGENCY"]:
                st.warning(f"**Urgency:** {section['URGENCY']}")

            # Fallback if parsing failed
            if not any(section.values()):
                st.write(response)

        except Exception as e:
            # Fallback to rule-based if API fails
            st.warning(f"AI recommendation unavailable ({str(e)}). "
                       f"Using rule-based fallback.")

            if risk == "High" and contract == "Month-to-month" and monthly_charges > 65:
                st.success("Offer a contract upgrade discount", icon="✅")
                st.info("**Offer:** 20% discount for upgrading to a 1-year contract")
                st.warning("**Urgency:** Phone call within 24 hours")
            elif risk == "High":
                st.success("Priority retention outreach", icon="✅")
                st.info("**Offer:** Loyalty reward or personalised discount")
                st.warning("**Urgency:** Contact within 48 hours")
            elif risk == "Medium":
                st.info("Proactive satisfaction check-in", icon="ℹ️")
                st.caption("Contact within 2 weeks via email")
            else:
                st.success("No urgent action needed — routine monthly touchpoint", icon="✅")