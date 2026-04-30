# app.py  — run with:  python -m streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

# ── Load model and scaler ─────────────────────────────────────────────────────
model  = joblib.load('best_churn_model.pkl')
scaler = joblib.load('scaler.pkl')

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Churn Prediction System",
    page_icon  = "📊",
    layout     = "wide"
)

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Overview",
    "🔍 Predict Customer",
    "ℹ️ About"
])

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":

    st.title("📊 Customer Churn Prediction System")
    st.caption("Customer Churn Prediction and Retention Decision Support System")
    st.divider()

    # ── Model performance metrics ─────────────────────────────────────────────
    st.subheader("Model performance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AUC-ROC",   "84.6%", "✓ Target 80%")
    m2.metric("Recall",    "82.3%", "Catches 82/100 churners")
    m3.metric("F1 Score",  "63.4%", "Best achieved")
    m4.metric("Accuracy",  "77.9%", "Overall")

    st.divider()

    # ── Model comparison chart ────────────────────────────────────────────────
    st.subheader("Model comparison")

    model_data = pd.DataFrame({
        'Model'  : ['Logistic Regression', 'Random Forest',
                    'XGBoost', 'LightGBM'],
        'AUC-ROC': [83.93, 84.62, 82.97, 84.01],
        'F1'     : [62.36, 63.43, 61.60, 61.15],
        'Recall' : [73.53, 75.13, 62.83, 64.17],
    })

    col1, col2 = st.columns(2)

    with col1:
        fig_auc = px.bar(
            model_data, x='Model', y='AUC-ROC',
            title='AUC-ROC by model',
            color='AUC-ROC',
            color_continuous_scale='Teal',
            range_y=[80, 86]
        )
        fig_auc.add_hline(y=80, line_dash="dash",
                          line_color="red",
                          annotation_text="Target 80%")
        fig_auc.update_layout(showlegend=False,
                               plot_bgcolor='rgba(0,0,0,0)',
                               paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_auc, use_container_width=True)

    with col2:
        fig_f1 = px.bar(
            model_data, x='Model', y=['F1', 'Recall'],
            title='F1 Score vs Recall by model',
            barmode='group',
            color_discrete_sequence=['#378ADD', '#1D9E75']
        )
        fig_f1.update_layout(plot_bgcolor='rgba(0,0,0,0)',
                              paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_f1, use_container_width=True)

    st.divider()

    # ── Top churn drivers ─────────────────────────────────────────────────────
    st.subheader("Top churn drivers (from SHAP analysis)")

    shap_data = pd.DataFrame({
        'Feature'   : ['Contract', 'Monthly Charges', 'Dependents',
                       'Tenure Months', 'Internet Service',
                       'Total Charges', 'Online Security',
                       'Tech Support', 'Charges Per Month',
                       'Payment Method'],
        'Importance': [1.2465, 0.9597, 0.8493, 0.5392,
                       0.3909, 0.3863, 0.3731, 0.3601,
                       0.3132, 0.2923]
    }).sort_values('Importance')

    fig_shap = px.bar(
        shap_data, x='Importance', y='Feature',
        orientation='h',
        title='Mean SHAP value — higher = stronger churn predictor',
        color='Importance',
        color_continuous_scale='Reds'
    )
    fig_shap.update_layout(showlegend=False,
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_shap, use_container_width=True)

    st.divider()

    # ── Key business insights ─────────────────────────────────────────────────
    st.subheader("Key business insights from data")

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Month-to-month churn", "42.7%",
              "vs 11% for 2-year contracts")
    i2.metric("Electronic check churn", "45.3%",
              "Highest of all payment methods")
    i3.metric("No online security churn", "41.8%",
              "vs 14% with security")
    i4.metric("New customer churn", "High",
              "Tenure < 12 months at risk")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT CUSTOMER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Predict Customer":

    st.title("🔍 Predict Customer Churn Risk")
    st.caption("Enter customer details below and click Predict")
    st.divider()

    # ── Input form ────────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Contract & billing")
        contract        = st.selectbox("Contract type",
                            ["Month-to-month", "One year", "Two year"])
        monthly_charges = st.number_input("Monthly charges ($)",
                            0.0, 200.0, 70.0)
        tenure          = st.number_input("Tenure (months)", 0, 120, 6)
        payment_method  = st.selectbox("Payment method",
                            ["Electronic check", "Mailed check",
                             "Bank transfer (automatic)",
                             "Credit card (automatic)"])

    with col2:
        st.subheader("Services & profile")
        internet        = st.selectbox("Internet service",
                            ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online security", ["No", "Yes"])
        tech_support    = st.selectbox("Tech support",    ["No", "Yes"])
        senior_citizen  = st.selectbox("Senior citizen",  ["No", "Yes"])

    st.divider()

    # ── Predict button ────────────────────────────────────────────────────────
    if st.button("Predict churn risk",
                 use_container_width=True, type="primary"):

        # ── Build input ───────────────────────────────────────────────────────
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

        if churn_prob >= 0.70:
            risk = "High"
        elif churn_prob >= 0.40:
            risk = "Medium"
        else:
            risk = "Low"

        # ── Results layout ────────────────────────────────────────────────────
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            # Gauge chart
            gauge_color = ("#D85A30" if risk == "High"
                           else ("#FAC775" if risk == "Medium"
                                 else "#1D9E75"))

            fig_gauge = go.Figure(go.Indicator(
                mode  = "gauge+number+delta",
                value = pct,
                title = {"text": "Churn probability (%)"},
                delta = {"reference": 50},
                gauge = {
                    "axis"    : {"range": [0, 100]},
                    "bar"     : {"color": gauge_color},
                    "steps"   : [
                        {"range": [0,  40], "color": "#E1F5EE"},
                        {"range": [40, 70], "color": "#FAEEDA"},
                        {"range": [70, 100],"color": "#FAECE7"},
                    ],
                    "threshold": {
                        "line" : {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": 70
                    }
                }
            ))
            fig_gauge.update_layout(
                height=300,
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='gray'
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with res_col2:
            # Risk summary
            st.subheader("Risk summary")
            if risk == "High":
                st.error(f"🔴 HIGH RISK — {pct}% churn probability")
            elif risk == "Medium":
                st.warning(f"🟡 MEDIUM RISK — {pct}% churn probability")
            else:
                st.success(f"🟢 LOW RISK — {pct}% churn probability")

            st.write("**Customer profile summary:**")
            st.write(f"- Contract   : {contract}")
            st.write(f"- Charges    : ${monthly_charges:.0f}/month")
            st.write(f"- Tenure     : {int(tenure)} months")
            st.write(f"- Payment    : {payment_method}")
            st.write(f"- Security   : {online_security} | "
                     f"Tech support: {tech_support}")

        st.divider()

        # ── Risk factors ──────────────────────────────────────────────────────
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

        st.divider()

        # ── Recommendation ────────────────────────────────────────────────────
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
                     "They carry high lifetime value — losing them is very costly.")
            st.info("**Offer:** Dedicated account manager + loyalty reward")
            st.warning("**Urgency:** Senior agent call within 48 hours")

        elif risk == "High" and online_security == "No" and tech_support == "No":
            st.success("Offer a free service bundle", icon="✅")
            st.write("No protection or support services means low perceived value. "
                     "Adding these for free increases retention motivation.")
            st.info("**Offer:** Free 3-month trial of Online Security + Tech Support")
            st.warning("**Urgency:** Email + in-app notification within 72 hours")

        elif risk == "High" and payment_method == "Electronic check":
            st.success("Incentivise payment method switch", icon="✅")
            st.write("Electronic check is the payment method most strongly linked "
                     "to churn (45% churn rate). Auto-pay reduces friction.")
            st.info("**Offer:** $10/month discount for switching to bank auto-pay")
            st.warning("**Urgency:** SMS + email campaign within 1 week")

        elif risk == "High" and tenure < 12:
            st.success("New customer success outreach", icon="✅")
            st.write("New customer already showing churn signals — early support "
                     "dramatically improves retention.")
            st.info("**Offer:** Free 1-on-1 onboarding call + first month credit")
            st.warning("**Urgency:** Welcome call within 48 hours")

        elif risk == "High":
            st.success("Priority retention outreach", icon="✅")
            st.write("This customer is at high risk. Personalised outreach "
                     "with an incentive can prevent loss.")
            st.info("**Offer:** Personalised discount or loyalty reward")
            st.warning("**Urgency:** Contact within 48 hours")

        elif risk == "Medium":
            st.info("Proactive satisfaction check-in", icon="ℹ️")
            st.write("Moderate risk detected. A low-effort check-in now "
                     "prevents this customer becoming high risk later.")
            st.info("**Offer:** Satisfaction survey + 500 loyalty points reward")
            st.caption("Contact within 2 weeks via email")

        else:
            st.success("No urgent action needed", icon="✅")
            st.write("This customer shows low churn risk. "
                     "Maintain the relationship through regular communication.")
            st.caption("Include in next monthly newsletter batch")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":

    st.title("ℹ️ About this project")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Project overview")
        st.write("""
        This system predicts customer churn risk for SaaS and
        subscription-based businesses using machine learning.
        It goes beyond prediction by providing specific
        retention recommendations for each at-risk customer.
        """)

        st.subheader("Project title")
        st.info("Customer Churn Prediction and Retention "
                "Decision Support System")

        st.subheader("Student")
        st.write("S.S Senadeera")
        st.write("Master of Data Science and AI")
        st.write("University of Moratuwa")

    with col2:
        st.subheader("Dataset")
        st.write("""
        - Source  : Telco Customer Churn (IBM/Kaggle)
        - Records : 7,043 customers
        - Features: 33 columns
        - Target  : Churn Label (Yes/No)
        - Churn rate: 26.5%
        """)

        st.subheader("Methods used")
        st.write("""
        - Data cleaning and EDA
        - Feature engineering (5 new features)
        - SMOTE for class imbalance handling
        - 4 ML models trained and compared
        - SHAP for explainability
        - Rule-based retention engine
        """)

    st.divider()

    st.subheader("Model performance summary")

    perf_data = {
        'Model'    : ['Logistic Regression', 'Random Forest',
                      'XGBoost', 'LightGBM'],
        'AUC-ROC'  : ['83.93%', '84.62%', '82.97%', '84.01%'],
        'F1 Score' : ['62.36%', '63.43%', '61.60%', '61.15%'],
        'Recall'   : ['73.53%', '75.13%', '62.83%', '64.17%'],
        'Status'   : ['✓ AUC passed', '✓ AUC passed',
                      '✓ AUC passed', '✓ AUC passed']
    }
    st.dataframe(pd.DataFrame(perf_data), use_container_width=True)

    st.divider()

    st.subheader("Technology stack")
    t1, t2, t3, t4 = st.columns(4)
    t1.success("Python 3.13")
    t2.success("Scikit-learn")
    t3.success("LightGBM / XGBoost")
    t4.success("Streamlit")
    t1.info("Pandas / NumPy")
    t2.info("SHAP")
    t3.info("Plotly")
    t4.info("Joblib")

    st.divider()
    st.caption("Built as part of MSc Data Science and AI capstone project "
               "— University of Moratuwa 2026")