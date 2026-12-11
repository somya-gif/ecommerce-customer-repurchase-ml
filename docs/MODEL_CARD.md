# Model card

The model estimates gross purchase revenue in GBP for the next 180 calendar days for customers with an identified purchase before the scoring date. The estimate multiplies the logistic regression purchase probability by the linear regression estimate of conditional spending among buyers.

The spending model uses log(1 + GBP) and log-transformed predictors to compress long tails. Validation compares uncapped spending with spending capped at the 99.5th percentile of training buyers. Predicted log spend stays within the fitted target range before retransformation. Duan's smearing factor, the mean exponentiated training log residual, corrects the downward bias of direct exponentiation.

The purchase model adjusts the logistic intercept to the observed purchase rate in the later validation snapshot. The adjustment preserves the model's purchase ranking while adapting estimated probabilities to newer data. Classifier preprocessing is selected on validation using Brier score, and spending feature and cap options are selected on validation using CLV MAE. The held-out snapshot measures the selected pipeline and baselines.

The historical feature set includes recency, tenure, order frequency, gross spend, changes in purchase activity over recent lookback windows, and the customer's last observed country indicator. The features use purchases strictly before the cutoff. The target window includes the cutoff day and ends just before day 180. Gross spend excludes credit transactions.

| Split | Snapshot dates |
| --- | --- |
| Training | 2010-04-01, 2010-05-01, 2010-06-01 |
| Validation | 2010-12-01 |
| Test | 2011-06-01 |

Each split's outcomes mature before the following split begins. The pipeline writes metrics and baseline comparisons to `artifacts/clv_metrics.json`.

K-Means is fit separately on the latest scoring population. It uses log-transformed and standardized recency, order count over the previous 180 days and gross revenue over the previous 180 days. It describes customer behavior at the scoring date and does not feed back into CLV prediction.

This benchmark covers one retailer and the history observed in the dataset. Forecast value represents gross 180-day purchasing activity. Customer margin, refunds, discounting and value beyond this horizon are outside the model scope.
