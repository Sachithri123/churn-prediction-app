# Customer Churn Prediction and Retention Decision Support System

This project is an end-to-end data science and AI capstone project for predicting customer churn and recommending retention actions.

The system goes beyond a normal prediction model. It predicts the probability that a customer may churn, explains the main risk factors, and recommends a practical retention action such as a contract discount, priority retention call, service recovery bundle, payment method incentive, onboarding support, or proactive check-in.

## Project Scope

| Item | Description |
|---|---|
| Problem type | Binary classification and decision support |
| Data type | Tabular customer data |
| Technique category | Machine learning, analytics, explainability |
| System context | End-to-end pipeline with Streamlit application |
| Target variable | `Churn Label` |
| Final output | Churn probability, risk tier, reasons, retention recommendation |

## Dataset

- Dataset: Telco Customer Churn dataset
- Records: 7,043 customers
- Original columns: 33
- Target: `Churn Label`
- Churn rate: 26.5%

> Note: Add the exact dataset download link used in your final submission.

## Main Features

- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Feature engineering
- Class imbalance handling with SMOTE
- Model training and comparison
- Hyperparameter tuning and threshold tuning
- SHAP-based feature importance
- Rule-based retention recommendation engine
- Streamlit app for interactive prediction

## Models Used

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 76.44% | 54.13% | 73.53% | 62.36% | 83.93% |
| Random Forest | 77.93% | 57.97% | 61.23% | 59.56% | 83.26% |
| XGBoost | 79.21% | 60.41% | 62.83% | 61.60% | 82.97% |
| LightGBM | 78.35% | 58.39% | 64.17% | 61.15% | 84.01% |
| Tuned Random Forest, threshold 0.45 | - | 54.88% | 75.13% | 63.43% | 84.62% |

Final selected model: **Tuned Random Forest with threshold 0.45**.

The F1 score did not reach the original 75% target, but the final model achieved **AUC-ROC = 84.62%**, which indicates strong ranking ability for identifying high-risk customers.

## Top Churn Drivers

SHAP analysis identified the following important churn drivers:

1. Contract
2. Monthly Charges
3. Dependents
4. Tenure Months
5. Online Security
6. Total Charges
7. Internet Service
8. Tech Support
9. Charges Per Month
10. Payment Method

## Retention Recommendation Rules

The app converts prediction results into business actions:

| Customer Condition | Recommended Action |
|---|---|
| High risk + month-to-month + high monthly charges | Offer contract upgrade discount |
| High risk + long tenure | Priority loyalty retention call |
| High risk + no online security + no tech support | Free service recovery bundle |
| High risk + electronic check | Payment method switch incentive |
| High risk + new customer | New customer success outreach |
| Other high-risk customer | Priority retention outreach |
| Medium risk | Proactive satisfaction check-in |
| Low risk | Routine loyalty touch |

## Project Structure

Recommended repository structure:

```text
churn-retention-system/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── best_churn_model.pkl
├── scaler.pkl
│
├── data/
│   └── telco_customer_churn.csv
│
├── notebooks/
│   └── churn_analysis.ipynb
│
├── reports/
│   └── Final_Capstone_Report_Churn_Decision_Support.docx
│
└── images/
    ├── model_comparison_chart.png
    ├── eda_risk_factors_chart.png
    └── system_architecture_diagram.png
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Mac/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Training Pipeline

If your training file is `main.py`, run:

```bash
python main.py
```

The training script should create:

```text
best_churn_model.pkl
scaler.pkl
```

These files are loaded by the Streamlit app.

## Run the Streamlit App

```bash
python -m streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## How to Use the App

1. Select the customer contract type.
2. Enter monthly charges and tenure months.
3. Select payment method, internet service, online security, tech support and senior citizen status.
4. Click **Predict churn risk**.
5. Review the churn probability, risk level, reasons and recommended retention action.

## Reproducibility Notes

- Use `random_state=42` for train/test split, SMOTE and model training.
- Use an 80/20 stratified train/test split.
- Apply SMOTE only on the training data.
- Fit the scaler only on training data.
- Do not use leakage columns such as `Churn Reason`, `Churn Score` or `Churn Value` as model inputs.

## Limitations

- The dataset is public and may not fully represent every real business.
- The F1 score is affected by class imbalance and limited behavioural data.
- The recommendation engine is rule-based, so it is explainable but may not cover every possible customer situation perfectly.
- The Streamlit app is suitable for demonstration but would need authentication, monitoring and logging for production use.

## Future Improvements

- Add real customer usage and support ticket data.
- Add campaign outcome data to learn which retention actions work best.
- Add model monitoring for data drift.
- Deploy with a secure API backend.
- Add user authentication and role-based access.

## Author

Student Name: [Insert Student Name]  
Course: CS5998 | Master of Data Science & Artificial Intelligence  
University: [Insert University Name]
