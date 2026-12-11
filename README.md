# Retention Lens

This project forecasts the next 180 days of gross purchase revenue for existing customers of a UK online retailer. It uses both years of the UCI Online Retail II dataset.

- **Repeat purchase.** Logistic regression estimates the probability of a purchase in the next 180 days.
- **Conditional spending.** Linear regression fits log gross GBP spend among returning buyers. A training-based smearing factor converts predictions back to pounds.
- **Expected CLV.** The pipeline multiplies purchase probability by predicted spending given a purchase.
- **Customer segments.** K-Means groups the latest customer snapshot using recency, order frequency, and gross spending. Segment profiles summarize their predicted CLV and recent behavior.

## Run on Windows

Install Python 3.12 alongside your current Python version, then run `START_WINDOWS.bat` from the repository root. You can also run these commands in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.pipeline
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The first run fetches the source workbook from UCI and caches it in `data/raw`. Scoring exports appear in `data/processed` and model metrics in `artifacts/clv_metrics.json`.

## PostgreSQL and Power BI

Run `./RUN_ETL.ps1` after configuring a local database and credentials. Use `./RUN_ETL.ps1 -LoadOnly` to reload verified outputs without training again. The loader refreshes the `retention` schema in one transaction.

Open the Power BI project in the `powerbi` directory. The report includes sales, customer opportunities, retention cohorts, and held-out model evaluation. Power Query imports the PostgreSQL warehouse, and the semantic model includes DAX measures and dimension relationships.

See the [Windows and Power BI setup guide](docs/WINDOWS_AND_POWER_BI.md).

## Reporting

| Export | Contents |
| --- | --- |
| `clv_customer_predictions.csv` | Latest purchase probability, conditional spending, CLV and segment per customer |
| `clv_segments.csv` | Segment counts, typical behavior and aggregate predicted CLV |
| `clv_model_performance.csv` | Metrics from the held-out 180-day test set |
| `daily_sales.csv`, `cohort_retention.csv`, `monthly_retention.csv` | Daily sales reconciliation, cohort retention and monthly customer trends |
| `customers.csv`, `calendar.csv`, `sales_orders.csv` | Customer and date dimensions and order-level sales |

See the [data dictionary](docs/DATA_DICTIONARY.md) and [model card](docs/MODEL_CARD.md) for definitions and evaluation details.

## Data source

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. [DOI 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D). CC BY 4.0.
