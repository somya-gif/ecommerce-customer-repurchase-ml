"""Two-stage gross revenue estimator; selection uses validation only."""
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, average_precision_score, brier_score_loss
from .clv_features import CLV_FEATURES

RECENT_RFM = ['recency_days', 'orders_180d', 'revenue_180d']
SPENDING_FEATURES = {
    'recent_rfm': RECENT_RFM,
    'recent_rfm_and_tenure': [*RECENT_RFM, 'tenure_days', 'is_uk'],
}


def signed_log1p(features):
    """Compress numerical tails while retaining the no-gap sentinel."""
    return np.sign(features) * np.log1p(np.abs(features))


def scaled_estimator(estimator, log_features):
    steps = [FunctionTransformer(signed_log1p)] if log_features else []
    return make_pipeline(*steps, StandardScaler(), estimator)


def predict(bundle, frame):
    p = bundle['classifier'].predict_proba(frame[CLV_FEATURES])[:, 1]
    log_spend = bundle['regressor'].predict(frame[bundle['spending_columns']])
    log_spend = np.clip(log_spend, *bundle['training_log_spend_range'])
    spend = np.maximum(np.exp(log_spend) * bundle['smearing'] - 1, 0)
    return frame.assign(purchase_probability_180d=p,
                        conditional_spending_180d=spend,
                        predicted_clv_180d=p * spend)


def fit(train, validation):
    x = train[CLV_FEATURES]
    y = train.target_purchase_180d
    if y.nunique() != 2:
        raise ValueError('Training requires buyers and non-buyers.')
    classifiers = []
    for log_features in (False, True):
        classifier = scaled_estimator(
            LogisticRegression(max_iter=2000, random_state=42), log_features
        ).fit(x, y)
        p = classifier.predict_proba(validation[CLV_FEATURES])[:, 1]
        brier = brier_score_loss(validation.target_purchase_180d, p)
        classifiers.append((brier, log_features, classifier))
    _, log_features, classifier = min(classifiers, key=lambda candidate: candidate[0])
    classification_comparison = [
        {'log_features': uses_log, 'validation_brier': float(brier)}
        for brier, uses_log, _ in classifiers
    ]
    buyers = train.loc[y == 1]
    log_target = np.log1p(buyers.target_revenue_180d.to_numpy())
    candidates = []
    for name, columns in SPENDING_FEATURES.items():
        features = buyers[columns]
        regressor = scaled_estimator(LinearRegression(), log_features=True).fit(features, log_target)
        smearing = float(np.mean(np.exp(log_target - regressor.predict(features))))
        bundle = dict(
            classifier=classifier, classifier_log_features=log_features,
            classifier_validation=classification_comparison,
            regressor=regressor, log_target=True, smearing=smearing,
            spending_model=name, spending_columns=columns,
            training_log_spend_range=(float(log_target.min()), float(log_target.max())),
        )
        scored = predict(bundle, validation)
        error = mean_absolute_error(validation.target_revenue_180d, scored.predicted_clv_180d)
        candidates.append((error, bundle))
    best = min(candidates, key=lambda item: item[0])[1]
    return best, [
        {'spending_model': b['spending_model'], 'validation_clv_mae': float(e)}
        for e, b in candidates
    ]


def evaluate(scored):
    y = scored.target_revenue_180d.to_numpy()
    pred = scored.predicted_clv_180d.to_numpy()
    binary = scored.target_purchase_180d.to_numpy()
    p = scored.purchase_probability_180d.to_numpy()
    positive = binary == 1
    total = y.sum()
    return {
        'customers': len(y),
        'roc_auc': float(roc_auc_score(binary, p)) if np.unique(binary).size == 2 else None,
        'average_precision': float(average_precision_score(binary, p)) if positive.any() else None,
        'brier': float(brier_score_loss(binary, p)),
        'conditional_mae': float(mean_absolute_error(y[positive], scored.conditional_spending_180d.to_numpy()[positive])) if positive.any() else None,
        'clv_mae': float(mean_absolute_error(y, pred)),
        'clv_rmse': float(np.sqrt(mean_squared_error(y, pred))),
        'clv_r2': float(r2_score(y, pred)) if len(y) > 1 else None,
        'clv_wape': float(np.abs(y-pred).sum()/total) if total else None,
        'aggregate_bias': float((pred.sum()-total)/total) if total else None,
    }
