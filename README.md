# E-Commerce Customer Repeat-Purchase Prediction System

An end-to-end Machine Learning pipeline and interactive **Streamlit** web application that predicts whether an existing customer will make a repeat purchase within the next **30 days**.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Logistic%20Regression-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Testing](https://img.shields.io/badge/Tests-Passing-brightgreen?logo=pytest&logoColor=white)](tests/)

---

## Business Objective

Can we predict which customers will come back and buy again?

In e-commerce, retaining existing customers is up to **5x cheaper** than acquiring new ones. This project analyzes real transaction data (~1 million orders over 2 years from a UK online retailer) to accurately flag repeat buyers, allowing marketing teams to target high-propensity customers with personalized retention campaigns instead of blasting costly untargeted discounts.

![Evaluation Summary](docs/Measured_Evidence.png)

---

## What Does This Project Do?

1. **Cleans Messy Sales Data:** Automatically removes duplicate transactions, segregates cancellations/returns from valid purchases, and resolves missing customer identifiers.
2. **Engineers Temporal Signals (RFM):** Computes customer recency, purchase frequency, monetary totals, and inter-purchase intervals without peeking into future data.
3. **Trains & Benchmarks ML Models:** Compares multiple classification algorithms (Baseline Prior, Decision Trees, Random Forest, and Logistic Regression) and deploys Logistic Regression for production inference.
4. **Interactive Web Dashboard:** A live **Streamlit** application displaying revenue trends, customer risk/propensity scoring, and exportable CSV target lists for marketing outreach.

---

## Model Performance on Unseen Future Data

The model was tested against **4 months of completely unseen future transactions** (August to November 2011). Here is how it performed:

| Metric | Model Score | Business Interpretation |
| :--- | :---: | :--- |
| **Base Rate** | **20.8%** | In normal operations, only ~21 out of 100 customers return within 30 days. |
| **Top 10% Lift** | **3.14x** | Customers in the model's top decile are **over 3 times more likely to purchase** than average. |
| **ROC-AUC** | **0.791** | High discriminative power in ranking returning buyers above non-returning customers. |
| **Precision** | **53.0%** | When the model flags a customer, it is correct 53% of the time (more than 2.5x the baseline). |
| **Recall** | **50.4%** | Captures over half of all returning buyers within the evaluation window. |

---

## Preventing Temporal Data Leakage

### What is Data Leakage?
Data leakage occurs when a machine learning model accidentally learns from future data during training. For example, when predicting whether a customer will return in July, information from August or September cannot be used.

### How Data Leakage Was Prevented:
- **Strict Temporal Train/Test Split:** Models were trained on historical records (2010 to early 2011) and tested strictly on later periods (late 2011), with a safety buffer between windows.
- **Point-in-Time Feature Calculations:** When computing RFM metrics, all orders placed after the designated cutoff timestamp are strictly ignored.
- **Automated Regression Leakage Test:** A dedicated unit test in [`tests/test_features.py`](tests/test_features.py) intentionally mutates future transactions and mathematically asserts that historical feature vectors remain 100% invariant.

---

## Quick Start (Running on Windows)

You only need **Python 3.9+** installed. Double-click **`START_WINDOWS.bat`**, or run these commands in PowerShell:

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Ingest data and train model (~3 minutes on first run)
python -m src.pipeline

# 4. Launch the web dashboard
streamlit run app.py
```

Your browser will automatically open to `http://localhost:8501`.

---

## Running Automated Tests

To run the full suite of unit tests, feature calculations, and data leakage verification:

```powershell
python -m unittest discover -s tests -v
```

---

## Project Architecture

```text
ecommerce-customer-repeat-prediction/
├── app.py                     # Streamlit interactive web application
├── START_WINDOWS.bat          # 1-click Windows runner
├── requirements.txt           # Project dependencies
├── docs/                      # Model charts & measured evidence
├── src/                       # Core ML source code
│   ├── pipeline.py            # End-to-end data ingestion & model training
│   ├── features.py            # Point-in-time RFM feature engineering
│   └── data.py                # Data cleaning & preprocessing
└── tests/                     # Unit testing & data leakage checks
    └── test_features.py       # Strict temporal invariants test
```

---

## Data Source & Citation

This project utilizes the **Online Retail II** dataset from the UCI Machine Learning Repository:  
*Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.*  
Available via [DOI: 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D) (CC BY 4.0).
