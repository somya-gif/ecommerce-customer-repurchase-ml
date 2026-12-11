"""Two-stage gross revenue estimator; selection uses validation only."""
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, average_precision_score, brier_score_loss
from .clv_features import CLV_FEATURES


def predict(bundle, frame):
    x = frame[CLV_FEATURES]
    p = bundle['classifier'].predict_proba(x)[:, 1]
    raw = bundle['regressor'].predict(x)
    if bundle['log_target']:
        raw = np.exp(raw) * bundle['smearing'] - 1
    spend = np.maximum(raw, 0)
    return frame.assign(purchase_probability_180d=p,
                        conditional_spending_180d=spend,
                        predicted_clv_180d=p * spend)


def fit(train, validation):
    x = train[CLV_FEATURES]
    y = train.target_purchase_180d
    if y.nunique() != 2:
        raise ValueError('Training requires buyers and non-buyers.')
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    classifier.fit(x, y)
    buyers = train.loc[y == 1]
    target = buyers.target_revenue_180d.to_numpy()
    candidates = []
    for log_target in (False, True):
        regressor = make_pipeline(StandardScaler(), LinearRegression())
        transformed = np.log1p(target) if log_target else target
        regressor.fit(buyers[CLV_FEATURES], transformed)
        smearing = float(np.mean(np.exp(transformed - regressor.predict(buyers[CLV_FEATURES])))) if log_target else 1.0
        bundle = dict(classifier=classifier, regressor=regressor, log_target=log_target, smearing=smearing)
        scored = predict(bundle, validation)
        error = mean_absolute_error(validation.target_revenue_180d, scored.predicted_clv_180d)
        candidates.append((error, bundle))
    best = min(candidates, key=lambda item: item[0])[1]
    return best, [{'log_target': b['log_target'], 'validation_clv_mae': float(e)} for e, b in candidates]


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
