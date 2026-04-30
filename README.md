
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



