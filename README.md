# Customer Churn ETL + Prediction Dashboard

---

## What it does

This project is an end-to-end customer churn analysis system built across
three layers — data engineering, machine learning, and an interactive
business dashboard.

```
Raw CSV (IBM Telco dataset)
  │
  ▼
┌─────────────────────────────────────────────┐
│  ETL Pipeline  (src/etl.py)                 │
│  Extract  → load CSV, auto-detect format    │
│  Validate → check nulls, duplicates,        │
│             types, and required columns      │
│  Transform→ engineer tenure_band,           │
│             service_count, charges_per_month │
│             is_high_value, risk_score_raw    │
│  Load     → write clean_dataset.csv,        │
│             at_risk.csv, summary_stats.json  │
└──────────────────────┬──────────────────────┘
                       │  clean_dataset.csv
                       ▼
┌─────────────────────────────────────────────┐
│  Prediction Model  (src/model.py)           │
│  Features → numeric scaling + one-hot +     │
│             ordinal contract encoding        │
│  Train    → logistic regression, 80/20 split│
│             5-fold cross-validation          │
│  Evaluate → AUC-ROC 0.864, F1 0.64,        │
│             CV AUC 0.864 ± 0.006            │
│  Score    → churn_probability per customer  │
│             risk_tier: Low / At Risk /       │
│             High Risk                        │
│             recommended_action per row       │
└──────────────────────┬──────────────────────┘
                       │  scored DataFrame
                       ▼
┌─────────────────────────────────────────────┐
│  Streamlit Dashboard  (app.py)              │
│  Section 1 → data load + quality report     │
│  Section 2 → KPI header (churn rate,        │
│              revenue at risk, high-risk      │
│              customer count)                 │
│  Section 3 → churn by contract & tenure,   │
│              feature importance chart,       │
│              risk tier donut                 │
│  Section 4 → filterable at-risk table       │
│              with CSV export                 │
└─────────────────────────────────────────────┘
```

**Key capabilities:**
- Accepts both the IBM Kaggle Telco format (50 columns) and the standard
  15-column format — the ETL normalises either automatically
- Model achieves **AUC-ROC 0.864** on 7,043 real customers
- Identifies **2,386 High Risk customers** representing significant monthly
  revenue exposure
- Each at-risk customer receives a plain-English recommended retention action:
  discount offer, tech support bundle, account review, or check-in call
- Fully tested with 18 pytest unit tests covering the ETL and model layers

---

## Business context

Customer churn is one of the costliest, yet most preventable, problems in subscription businesses.
Acquiring a new customer costs 5–7× more than retaining an existing one, and even a 5% reduction
in churn can increase profitability by 25–95% (Harvard Business Review).
This project demonstrates how a lightweight ETL + ML pipeline can translate raw CRM data
into actionable retention priorities — before a single churned invoice hits the P&L.

---

## Project structure

```
customer-churn/
├── app.py                      ← Streamlit dashboard
├── requirements.txt
├── .streamlit/
│   └── config.toml
├── src/
│   ├── __init__.py
│   ├── etl.py                  ← ChurnETL pipeline class
│   └── model.py                ← ChurnModel class
├── tests/
│   ├── __init__.py
│   ├── test_etl.py
│   └── test_model.py
├── data/
│   └── sample/
│       └── telco.csv           ← IBM Telco dataset (from Kaggle)
└── output/
    ├── clean_dataset.csv
    ├── at_risk.csv
    └── summary_stats.json
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the dashboard
streamlit run app.py
```

---

## Run ETL only (CLI)

```bash
python src/etl.py --input data/sample/telco.csv --output output/
```

Produces `output/clean_dataset.csv`, `output/at_risk.csv`, `output/summary_stats.json`.

---

## Train the model (CLI)

```bash
python src/model.py --data output/clean_dataset.csv --save output/model.pkl
```

---

## Run tests

```bash
pytest tests/ -v
```

---

## Deploy to Streamlit Cloud

1. Push this repository to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io) and connect your repo.
3. Set **Main file path** to `app.py`.
4. Click **Deploy** — no secrets required for the sample data flow.

---

## Key findings from sample data

> _Placeholder — run the pipeline on the real IBM Telco dataset and fill in your findings here._

Example:
- Month-to-month customers churn at **~42%**, vs **~11%** on two-year contracts.
- Fibre optic customers with no tech support have the highest combined risk score.
- Customers in the 0–12 month tenure band are **3× more likely** to churn than those past 48 months.

---

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Data wrangling | pandas 2.x |
| Machine learning | scikit-learn 1.x |
| Dashboard | Streamlit 1.32+ |
| Visualisation | Plotly 5.x |
| Testing | pytest 7.x |
| Packaging | pip / requirements.txt |

---

## Extending this project

- **Add a Random Forest model** and compare AUC vs logistic regression using the same evaluation harness.
- **Schedule ETL with Airflow** to run on fresh CRM exports weekly and append to a historical store.
- **Connect live to a CRM API** (Salesforce, HubSpot) instead of a static CSV.
- **Add email alerts** when a high-value customer enters the High Risk tier via SendGrid or AWS SES.
- **Build a cost-benefit model**: retention spend vs expected lifetime value (LTV) saved.

---

## Data source

This project uses the IBM Telco Customer Churn dataset from Kaggle:
<https://www.kaggle.com/datasets/blastchar/telco-customer-churn>

Download it and place the file at `data/sample/telco.csv`. The ETL pipeline
auto-detects the Kaggle column format and normalises it before processing.

---

## Author

Theophilus Nyarko-Mensah · [LinkedIn](https://www.linkedin.com/in/theophilus-nyarko-mensah-8b2063129)
