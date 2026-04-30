# app.py  — run with:  python -m streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

# ── Load model and scaler ─────────────────────────────────────────────────────
model  = joblib.load('best_churn_model.pkl')
scaler = joblib.load('scaler.pkl')

# ── Load metrics from main.py output files ────────────────────────────────────
with open('model_metrics.json', 'r') as f:
    model_metrics = json.load(f)

with open('business_insights.json', 'r') as f:
    business_insights = json.load(f)

with open('dataset_summary.json', 'r') as f:
    dataset_summary = json.load(f)

shap_data = pd.read_csv('shap_importance.csv')

# ── Build model comparison dataframe from real metrics ────────────────────────
model_df = pd.DataFrame([
    {
        'Model'   : name,
        'AUC-ROC' : vals['AUC-ROC'],
        'F1'      : vals['F1 Score'],
        'Recall'  : vals['Recall'],
        'Accuracy': vals['Accuracy'],
    }
    for name, vals in model_metrics.items()
]).sort_values('AUC-ROC', ascending=False)

# ── Best model stats for headline metrics ─────────────────────────────────────
best_name = model_df.iloc[0]['Model']
best      = model_metrics[best_name]

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Churn Prediction System",
    layout     = "wide"
)

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "Overview",
    "Predict Customer",
    "About"
])

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "Overview":

    st.title("Customer Churn Prediction System")
    st.caption("Customer Churn Prediction and Retention Decision Support System")
    st.divider()

    # ── Dataset summary ───────────────────────────────────────────────────────
    st.subheader("Dataset summary")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total customers",
              f"{dataset_summary['total_customers']:,}")
    d2.metric("Churn rate",
              f"{dataset_summary['churn_rate']}%")
    d3.metric("Churned customers",
              f"{dataset_summary['churned']:,}")
    d4.metric("Features used",
              f"{dataset_summary['total_features']}")

    st.divider()

    # ── Best model headline metrics ───────────────────────────────────────────
    st.subheader(f"Best model performance — {best_name}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AUC-ROC",
              f"{best['AUC-ROC']}%",
              "Target was 80%")
    m2.metric("Recall",
              f"{best['Recall']}%",
              f"Catches {round(best['Recall'])} in 100 churners")
    m3.metric("F1 Score",
              f"{best['F1 Score']}%")
    m4.metric("Accuracy",
              f"{best['Accuracy']}%")

    st.divider()

    # ── Model comparison chart ────────────────────────────────────────────────
    st.subheader("Model comparison")
    col1, col2 = st.columns(2)

    with col1:
        fig_auc = px.bar(
            model_df, x='Model', y='AUC-ROC',
            title='AUC-ROC by model',
            color='AUC-ROC',
            color_continuous_scale='Teal',
            range_y=[
                model_df['AUC-ROC'].min() - 2,
                model_df['AUC-ROC'].max() + 2
            ]
        )
        fig_auc.add_hline(
            y=80, line_dash="dash",
            line_color="red",
            annotation_text="Target 80%"
        )
        fig_auc.update_layout(
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_auc, use_container_width=True)

    with col2:
        fig_f1 = px.bar(
            model_df, x='Model', y=['F1', 'Recall'],
            title='F1 Score vs Recall by model',
            barmode='group',
            color_discrete_sequence=['#378ADD', '#1D9E75']
        )
        fig_f1.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_f1, use_container_width=True)

    st.divider()

    # ── SHAP feature importance ───────────────────────────────────────────────
    st.subheader("Top churn drivers (from SHAP analysis)")

    shap_sorted = shap_data.sort_values('Importance', ascending=True)

    fig_shap = px.bar(
        shap_sorted, x='Importance', y='Feature',
        orientation='h',
        title='Mean SHAP value — higher = stronger churn predictor',
        color='Importance',
        color_continuous_scale='Reds'
    )
    fig_shap.update_layout(
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    st.plotly_chart(fig_shap, use_container_width=True)

    st.divider()

    # ── Business insights from real data ──────────────────────────────────────
    st.subheader("Key business insights from data")

    insight_cols = st.columns(len(business_insights))
    for i, (col_name, data) in enumerate(business_insights.items()):
        insight_cols[i].metric(
            label = f"{col_name} churn",
            value = f"{data['churn_rate']}%",
            delta = f"Highest: {data['worst_value']}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT CUSTOMER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Predict Customer":

    st.title("Predict Customer Churn Risk")
    st.caption("Enter customer details below and click Predict")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Contract and billing")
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
        st.subheader("Services and profile")
        internet        = st.selectbox("Internet service",
                            ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online security", ["No", "Yes"])
        tech_support    = st.selectbox("Tech support",    ["No", "Yes"])
        senior_citizen  = st.selectbox("Senior citizen",  ["No", "Yes"])

    st.divider()

    if st.button("Predict churn risk",
                 use_container_width=True, type="primary"):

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

        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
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
                        "line"     : {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value"    : 70
                    }
                }
            ))
            fig_gauge.update_layout(
                height        = 300,
                paper_bgcolor = 'rgba(0,0,0,0)',
                font_color    = 'gray'
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with res_col2:
            st.subheader("Risk summary")
            if risk == "High":
                st.error(f"HIGH RISK — {pct}% churn probability")
            elif risk == "Medium":
                st.warning(f"MEDIUM RISK — {pct}% churn probability")
            else:
                st.success(f"LOW RISK — {pct}% churn probability")

            st.write("**Customer profile summary:**")
            st.write(f"- Contract  : {contract}")
            st.write(f"- Charges   : ${monthly_charges:.0f}/month")
            st.write(f"- Tenure    : {int(tenure)} months")
            st.write(f"- Payment   : {payment_method}")
            st.write(f"- Security  : {online_security} | "
                     f"Tech support: {tech_support}")

        st.divider()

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
            st.warning(f)

        st.divider()

        st.subheader("Recommended retention action")

        if risk == "High" and contract == "Month-to-month" and monthly_charges > 65:
            st.success("Offer a contract upgrade discount")
            st.write("This customer is paying a high price with no lock-in. "
                     "A discount for switching to annual reduces their cost "
                     "and removes the freedom to cancel monthly.")
            st.info("**Offer:** 20% discount if they upgrade to a 1-year contract today")
            st.warning("**Urgency:** Phone call within 24 hours by account manager")

        elif risk == "High" and tenure >= 24:
            st.success("Priority loyalty retention call")
            st.write("This is a long-term customer showing sudden churn signals. "
                     "They carry high lifetime value — losing them is very costly.")
            st.info("**Offer:** Dedicated account manager + loyalty reward")
            st.warning("**Urgency:** Senior agent call within 48 hours")

        elif risk == "High" and online_security == "No" and tech_support == "No":
            st.success("Offer a free service bundle")
            st.write("No protection or support services means low perceived value. "
                     "Adding these for free increases retention motivation.")
            st.info("**Offer:** Free 3-month trial of Online Security + Tech Support")
            st.warning("**Urgency:** Email + in-app notification within 72 hours")

        elif risk == "High" and payment_method == "Electronic check":
            st.success("Incentivise payment method switch")
            st.write("Electronic check is the payment method most strongly linked "
                     "to churn (45% churn rate). Auto-pay reduces friction.")
            st.info("**Offer:** $10/month discount for switching to bank auto-pay")
            st.warning("**Urgency:** SMS + email campaign within 1 week")

        elif risk == "High" and tenure < 12:
            st.success("New customer success outreach")
            st.write("New customer already showing churn signals — early support "
                     "dramatically improves retention.")
            st.info("**Offer:** Free 1-on-1 onboarding call + first month credit")
            st.warning("**Urgency:** Welcome call within 48 hours")

        elif risk == "High":
            st.success("Priority retention outreach")
            st.write("This customer is at high risk. Personalised outreach "
                     "with an incentive can prevent loss.")
            st.info("**Offer:** Personalised discount or loyalty reward")
            st.warning("**Urgency:** Contact within 48 hours")

        elif risk == "Medium":
            st.info("Proactive satisfaction check-in")
            st.write("Moderate risk detected. A low-effort check-in now "
                     "prevents this customer becoming high risk later.")
            st.info("**Offer:** Satisfaction survey + 500 loyalty points reward")
            st.caption("Contact within 2 weeks via email")

        else:
            st.success("No urgent action needed")
            st.write("This customer shows low churn risk. "
                     "Maintain the relationship through regular communication.")
            st.caption("Include in next monthly newsletter batch")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "About":

    st.title("About this project")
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
        st.write(f"""
        - Source     : Telco Customer Churn (IBM/Kaggle)
        - Records    : {dataset_summary['total_customers']:,} customers
        - Churn rate : {dataset_summary['churn_rate']}%
        - Churned    : {dataset_summary['churned']:,} customers
        - Stayed     : {dataset_summary['stayed']:,} customers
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

    # ── Model table — loaded from real metrics ────────────────────────────────
    st.subheader("Model performance summary")

    perf_rows = []
    for name, vals in model_metrics.items():
        perf_rows.append({
            'Model'    : name,
            'AUC-ROC'  : f"{vals['AUC-ROC']}%",
            'F1 Score' : f"{vals['F1 Score']}%",
            'Recall'   : f"{vals['Recall']}%",
            'Accuracy' : f"{vals['Accuracy']}%",
            'AUC target': 'Passed' if vals['AUC-ROC'] > 80 else 'Below target'
        })

    st.dataframe(
        pd.DataFrame(perf_rows),
        use_container_width=True
    )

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