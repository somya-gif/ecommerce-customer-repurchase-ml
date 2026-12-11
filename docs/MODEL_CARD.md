# Model card

The model estimates gross purchase revenue in GBP for the next 180 calendar days for customers with an identified purchase before the scoring date. The estimate multiplies the logistic regression purchase probability by the linear regression estimate of conditional spending among buyers.

The spending model uses log(1 + GBP) and log-transformed predictors to compress long tails. Predicted log spend stays within the range observed among training buyers before retransformation. Duan's smearing factor, the mean exponentiated training log residual, corrects the downward bias of direct exponentiation. Classifier preprocessing is selected using validation Brier score, and the spending feature set using validation CLV MAE. Training fits all preprocessing and estimation parameters. The held-out snapshot measures the final pipeline and baselines.

The historical feature set includes recency, tenure, order frequency, gross spend, changes in purchase activity over recent lookback windows, and the customer's last observed country indicator. The features use purchases strictly before the cutoff. The target window includes the cutoff day and ends just before day 180. Gross spend excludes credit transactions.

| Split | Snapshot dates |
| --- | --- |
| Training | 2010-04-01, 2010-05-01, 2010-06-01 |
| Validation | 2010-12-01 |
| Test | 2011-06-01 |

Each split's outcomes mature before the following split begins. Read the generated `artifacts/clv_metrics.json` for classification metrics, regression metrics and baseline comparisons. The [measured results](../README.md#measured-results) show that historical spend had the lowest prediction error on the held-out snapshot. The reports treat the two-stage model as exploratory and show the baseline comparison alongside its scores.

K-Means is fit separately on the latest scoring population. It uses log-transformed and standardized recency, order count over the previous 180 days and gross revenue over the previous 180 days. It describes customer behavior at the scoring date and does not feed back into CLV prediction.

This benchmark covers one retailer and the history observed in the dataset. Forecast value represents gross 180-day purchasing activity. Customer margin, refunds, discounting and value beyond this horizon are outside the model scope.
