# Customer Churn Prediction and Retention Decision Support System

**Student:** S.S Senadeera  
**Program:** Master of Data Science and Artificial Intelligence  
**University:** University of Moratuwa  
**Module:** CS5998 Capstone Project  
**Duration:** 12 weeks

---

## Live Demo

**Public URL:** https://churn-prediction-app-azkhn6qxaebhc4mpzmqvh9.streamlit.app/

---

## Project Overview

This project builds an end-to-end machine learning system that predicts customer churn risk for telecom and SaaS businesses. It goes beyond standard churn prediction by adding a rule-based retention decision engine — giving business teams a specific recommended action for each at-risk customer, not just a probability score.

The system addresses a real business problem: acquiring a new customer costs 5 to 25 times more than retaining an existing one. By identifying which customers are likely to leave before they actually cancel, businesses can act early and reduce revenue loss.

**Project type:** Prediction + Classification  
**Data type:** Tabular  
**Technique category:** Machine Learning, Feature Engineering, SHAP Explainability  
**System context:** End-to-end pipeline with interactive dashboard and deployed web application

---

## What the System Does

A business user opens the web dashboard, enters a customer profile (contract type, monthly charges, tenure, services used), and the system returns three things:

1. A churn probability percentage with a visual risk gauge
2. A list of reasons why that specific customer is at risk, backed by data
3. A specific retention recommendation — for example, offering a contract discount, a free service bundle, or a priority retention call — with a suggested offer and urgency level

---

## Dataset

| Property | Value |
|---|---|
| Source | Telco Customer Churn Dataset (IBM / Kaggle) |
| Records | 7,043 customers |
| Features | 33 columns |
| Target variable | Churn Label (Yes / No) |
| Churn rate | 26.5% |
| Data type | Tabular |

**Download:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn

---

## Project Structure

```
New folder (5)/
│
├── main.py                  # Full ML pipeline — data cleaning, EDA,
│                            # feature engineering, model training, SHAP
│
├── app.py                   # Streamlit web dashboard
│
├── best_churn_model.pkl     # Saved trained model (LightGBM)
├── scaler.pkl               # Saved StandardScaler
│
├── model_metrics.json       # Model performance results (auto-generated)
├── shap_importance.csv      # SHAP feature importance (auto-generated)
├── business_insights.json   # EDA insights (auto-generated)
├── dataset_summary.json     # Dataset statistics (auto-generated)
│
├── requirements.txt         # Python dependencies
│
├── Telco_customer_churn.xlsx  # Raw dataset
│
├── 01_churn_overview.png       # Chart: churn distribution
├── 02_numeric_features.png     # Chart: numeric features vs churn
├── 03_categorical_features.png # Chart: categorical features vs churn
├── 04_correlation_heatmap.png  # Chart: feature correlation matrix
├── 06_smote_balance.png        # Chart: before and after SMOTE
├── 07_model_comparison.png     # Chart: model metrics comparison
├── 08_confusion_matrices.png   # Chart: confusion matrices all models
├── 09_shap_summary.png         # Chart: SHAP feature importance
├── 10_fixed_models.png         # Chart: tuned model results
└── 11_retention_engine.png     # Chart: retention recommendation breakdown
```

---

## Pipeline Overview

```
Raw Data (CSV)
     │
     ▼
Phase 1: Data Loading and Exploration
     │   pandas, shape check, column types, missing values
     ▼
Phase 2: Data Cleaning and EDA
     │   fix TotalCharges, encode target, visualize churn patterns
     ▼
Phase 3: Feature Engineering
     │   5 new features created, SMOTE for class balance,
     │   StandardScaler for normalization
     ▼
Phase 4: Model Training and Comparison
     │   4 models: Logistic Regression, Random Forest,
     │   XGBoost, LightGBM — GridSearchCV tuning, SHAP explainability
     ▼
Phase 4.5: Retention Decision Engine
     │   rule-based system maps churn risk + customer profile
     │   to a specific retention action
     ▼
Phase 5: Streamlit Dashboard
     │   3 pages: Overview, Predict Customer, About
     │   gauge chart, risk factors, recommendations
     ▼
Phase 6: Deployment
         Streamlit Cloud — free, public URL
```

---

## Feature Engineering

Five new features were created from the original columns:

| Feature | Description | Why it helps |
|---|---|---|
| Tenure Group | New / Developing / Established / Loyal | Captures lifecycle stage better than raw months |
| Charges Per Month | Total Charges divided by Tenure | Reveals price-to-value perception |
| Service Count | Number of add-on services subscribed | More services = more invested = less likely to churn |
| High Risk Flag | 1 if month-to-month + electronic check + no security | Combines three strongest churn signals |
| Charge Category | Low / Medium / High / Very High | Discretizes charges into business-meaningful bands |

---

## Model Results

All four models were trained on SMOTE-balanced data and evaluated on an untouched 20% test set.

| Model | AUC-ROC | F1 Score | Recall | Accuracy |
|---|---|---|---|---|
| Logistic Regression | 83.93% | 62.36% | 73.53% | 76.44% |
| Random Forest | 84.62% | 63.43% | 75.13% | 77.93% |
| XGBoost | 82.97% | 61.60% | 62.83% | 79.21% |
| LightGBM | 84.01% | 61.15% | 64.17% | 78.35% |

**Target:** AUC-ROC > 80% — all four models passed  
**Best model selected:** Random Forest (Tuned) — AUC-ROC 84.62%, Recall 75.13%

**Note on F1 score:** The F1 target of 75% was not reached. This is expected with a 26.5% churn rate — class imbalance structurally limits F1 on the minority class. AUC-ROC is the more appropriate metric here as it measures ranking ability rather than classification threshold performance. Industry benchmarks for Telco churn F1 typically fall between 55% and 70%.

---

## Top Churn Drivers (SHAP Analysis)

SHAP (SHapley Additive Explanations) was used to explain individual predictions and identify the most influential features globally.

| Rank | Feature | SHAP Importance |
|---|---|---|
| 1 | Contract | 1.2465 |
| 2 | Monthly Charges | 0.9597 |
| 3 | Dependents | 0.8493 |
| 4 | Tenure Months | 0.5392 |
| 5 | Internet Service | 0.3909 |
| 6 | Total Charges | 0.3863 |
| 7 | Online Security | 0.3731 |
| 8 | Tech Support | 0.3601 |
| 9 | Charges Per Month | 0.3132 |
| 10 | Payment Method | 0.2923 |

---

## Key Business Insights

These were derived from the data, not assumed:

- Month-to-month contracts have a 42.7% churn rate versus 11% for two-year contracts
- Electronic check payment has the highest churn rate of all payment methods at 45.3%
- Customers with no online security churn at 41.8% versus 14% for those with it
- New customers (under 12 months tenure) are disproportionately likely to churn
- Fiber optic internet users churn more than DSL users despite paying more

---

## Retention Decision Engine

The engine reads the churn probability from the model and the customer profile, then applies business rules to generate a specific recommendation. There are 8 rules covering different risk profiles:

| Rule | Condition | Action |
|---|---|---|
| 1 | High risk + month-to-month + high charges | Offer 20% discount for 1-year contract upgrade |
| 2 | High risk + tenure over 24 months | Priority loyalty retention call |
| 3 | High risk + no security + no tech support | Free 3-month service bundle trial |
| 4 | High risk + electronic check | $10/month discount for switching to auto-pay |
| 5 | High risk + tenure under 12 months | Free onboarding call + first month credit |
| 6 | Medium risk | Proactive satisfaction check-in + loyalty points |
| 7 | Low risk | Routine loyalty newsletter |

---

## How to Run Locally

**Step 1 — Clone the repository**
```bash
git clone https://github.com/sachithri123/churn-prediction-app.git
cd churn-prediction-app
```

**Step 2 — Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 3 — Run the full ML pipeline**
```bash
python main.py
```
This trains the models and saves `best_churn_model.pkl`, `scaler.pkl`, and the four JSON/CSV metric files.

**Step 4 — Launch the dashboard**
```bash
python -m streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## Requirements

```
streamlit
pandas
numpy
scikit-learn
xgboost
lightgbm
joblib
plotly
imbalanced-learn
shap
```

Full list in `requirements.txt`

---

## Hardware Used

- CPU: Intel Core i5 (Dell laptop)
- RAM: 8 GB
- OS: Windows 11
- Python: 3.13
- No GPU required — all models run on CPU

---

## Random Seeds

All experiments use `random_state=42` for reproducibility:

```python
train_test_split(..., random_state=42)
SMOTE(random_state=42)
RandomForestClassifier(random_state=42)
XGBClassifier(random_state=42)
LGBMClassifier(random_state=42)
GridSearchCV(...) — applied to models with random_state=42
```

---

## Reproducibility Checklist

- Dependencies listed in `requirements.txt`
- Hardware specified above
- Random seeds fixed at 42 throughout
- Dataset is publicly available on Kaggle (link above)
- Train/test split: 80% training, 20% testing, stratified by churn label
- SMOTE applied only to training data — test set is untouched
- Preprocessing steps fully described in main.py comments
- Hyperparameters documented in GridSearchCV calls in main.py
- Model architecture: tree-based ensembles — no neural network layers

---

## Dashboard Pages

**Overview page**
Shows dataset summary, best model performance metrics, model comparison bar charts, SHAP feature importance chart, and key business insights. All values are loaded dynamically from files generated by main.py — no hardcoded numbers.

**Predict Customer page**
Takes 8 customer inputs, runs the trained model, displays a gauge chart with churn probability, lists the specific risk factors for that customer, and shows a tailored retention recommendation with a specific offer and urgency level.

**About page**
Documents the project title, student details, dataset summary, methods used, model performance table, and technology stack.

---

## Limitations and Trade-offs

- F1 score did not reach the 75% target due to structural class imbalance (26.5% churn rate). AUC-ROC of 84.6% confirms the model ranks customers correctly and is usable in practice.
- The retention rules are based on patterns observed in this specific dataset. Different business contexts may require different rule thresholds.
- The model was trained on a telecom dataset. Direct generalisation to other industries (banking, e-commerce) would require retraining on domain-specific data.
- SMOTE generates synthetic samples which may not perfectly represent real minority class customers. This is a known trade-off accepted in exchange for improved recall.
- Churn Score and Churn Reason columns were dropped from features as they are outputs of an existing scoring system, not inputs a business would have at prediction time.

---

## Technology Stack

| Category | Tool |
|---|---|
| Language | Python 3.13 |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost, LightGBM |
| Class balancing | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Model persistence | Joblib |
| Deployment | Streamlit Cloud (free tier) |
| Version control | GitHub |

---

## Academic Integrity Note

This project was completed individually. All code was written and understood by the student. AI tools were used responsibly for debugging assistance and code explanation. All decisions — including feature selection, model choice, hyperparameter ranges, rule design, and evaluation strategy — were made and can be justified by the student.

---

*Built as part of CS5998 Capstone Project — Master of Data Science and AI — University of Moratuwa — 2026*



