"""Build K-Means behavioral segments for the latest customer snapshot."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

RFM_COLUMNS = ['recency_days', 'orders_180d', 'revenue_180d']
SEGMENT_COUNT = 4


def segment_customers(predictions):
    """Fit descriptive segments from features available at the scoring cutoff."""
    rfm = predictions[RFM_COLUMNS]
    if len(rfm.drop_duplicates()) < SEGMENT_COUNT:
        raise ValueError(f'Segmentation requires {SEGMENT_COUNT} distinct RFM profiles.')

    model = make_pipeline(
        FunctionTransformer(np.log1p, inverse_func=np.expm1, check_inverse=False),
        StandardScaler(),
        KMeans(n_clusters=SEGMENT_COUNT, n_init=20, random_state=42),
    )
    labels = model.fit_predict(rfm)
    centers = model[:-1].inverse_transform(model[-1].cluster_centers_)
    # Number the clusters by ascending monetary centroid for the report.
    ordered_labels = np.lexsort((np.arange(SEGMENT_COUNT), centers[:, 2]))
    segment_ids = np.empty(SEGMENT_COUNT, dtype=int)
    segment_ids[ordered_labels] = np.arange(1, SEGMENT_COUNT + 1)

    scored = predictions.assign(segment_id=segment_ids[labels])
    summary = scored.groupby('segment_id', as_index=False).agg(
        customer_count=('customer_id', 'size'),
        median_recency_days=('recency_days', 'median'),
        median_orders_180d=('orders_180d', 'median'),
        median_revenue_180d=('revenue_180d', 'median'),
        mean_purchase_probability_180d=('purchase_probability_180d', 'mean'),
        mean_predicted_clv_180d=('predicted_clv_180d', 'mean'),
        total_predicted_clv_180d=('predicted_clv_180d', 'sum'),
    )
    summary.insert(0, 'snapshot_date', scored.snapshot_date.iloc[0])
    return scored, summary
