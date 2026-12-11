# Data dictionary

Each export is under `data/processed`. Currency values are in GBP. Model and customer exports use identified customers with at least one purchase before the snapshot. In `sales_orders.csv`, `UNKNOWN` denotes anonymous purchases, which contribute to reporting totals.

| File | Grain | Fields used in reporting |
| --- | --- | --- |
| `clv_customer_predictions.csv` | One row per identified customer at the latest snapshot | `customer_id`, `snapshot_date`, `country` from the last observed purchase, `purchase_probability_180d` from 0 to 1, `conditional_spending_180d` in GBP among expected buyers, their product `predicted_clv_180d`, and `segment_id` |
| `clv_segments.csv` | One row per segment at the latest snapshot | Counts, medians for recency, orders and revenue, average purchase probability, and average and total predicted CLV |
| `clv_model_performance.csv` | One row for the test snapshot | Classification ROC-AUC, average precision and Brier score, conditional spend MAE, CLV MAE, RMSE, R², WAPE and aggregate bias |
| `clv_train_snapshots.csv`, `clv_validation_snapshots.csv`, `clv_test_snapshots.csv` | One row per customer and snapshot date | Historical features and realized `target_purchase_180d` and `target_revenue_180d` over the next 180 days |
| `clv_test_predictions.csv` | One row per customer in the held-out snapshot | Test features and targets alongside the model predictions |
| `customers.csv` | One row per known customer | First observed purchase, last observed country and first observed purchase month |
| `calendar.csv` | One row per date | Date, calendar month and year |
| `sales_orders.csv` | One row per purchase invoice | Order ID, customer ID, invoice timestamp, date, month, gross revenue, units, country and repeat-order flag |
| `known_customer_orders.csv` | One row per identified customer and purchase invoice | Customer ID, order ID, date, revenue and country |
| `fact_sales.csv`, `fact_credits.csv` | One row per cleaned invoice line | Sales revenue for positive purchase lines and credit amount for negative-quantity lines |
| `daily_sales.csv` | One row per date | Gross sales, credits, net invoiced sales, orders and units |
| `cohort_retention.csv` | One row per acquisition cohort and report month | Cohort size, active unique customers, months since first observed purchase and active share of the cohort |
| `monthly_retention.csv` | One row per active complete month | New and returning customers, share of the prior month's active customers who returned, and returning share of the current month |

Read customer IDs as text, snapshot and order dates as dates or timestamps, probabilities and rates as decimals, and money as currency. Segment IDs are ordered by the monetary centroid within each run. A customer can change segments after retraining.
