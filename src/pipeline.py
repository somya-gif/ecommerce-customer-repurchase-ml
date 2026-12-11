"""Retention Lens 2.0: train and export 180-day gross CLV predictions."""
import json
import urllib.request
import zipfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .features import quality_and_clean
from .clv_features import CLV_FEATURES, clv_snapshot, temporal_splits
from .clv_model import fit, predict, evaluate
from .segmentation import segment_customers

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
ARTIFACTS = ROOT / 'artifacts'
DATA_URL = 'https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip'

def dump_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')

def export_analytics_tables(purchases: pd.DataFrame, credits: pd.DataFrame, orders: pd.DataFrame, end_date: pd.Timestamp):
    """
    Exports clean analytical tables used by Power BI:
    - sales_orders.csv
    - customers.csv
    - calendar.csv
    - daily_sales.csv
    - cohort_retention.csv
    - monthly_retention.csv
    """
    # 1. Sales orders (preserving anonymous transactions in totals)
    all_orders = (
        purchases.assign(customer_id=purchases.customer_id.fillna('UNKNOWN'))
        .groupby('order_id', as_index=False)
        .agg(
            customer_id=('customer_id', 'first'),
            order_date=('order_date', 'min'),
            revenue=('revenue', 'sum'),
            units=('quantity', 'sum'),
            country=('country', 'first'),
        )
    )
    all_orders = all_orders.sort_values(['order_date', 'order_id'])
    all_orders['is_repeat_order'] = (
        (all_orders.groupby('customer_id').cumcount() > 0) & (all_orders.customer_id != 'UNKNOWN')
    ).astype(int)
    all_orders['date'] = all_orders.order_date.dt.strftime('%Y-%m-%d')
    all_orders['month'] = all_orders.order_date.dt.strftime('%Y-%m')
    all_orders.to_csv(DATA / 'sales_orders.csv', index=False)

    # 2. Customers dimension
    customers = (
        orders.sort_values('order_date')
        .groupby('customer_id', as_index=False)
        .agg(
            first_observed_purchase=('order_date', 'min'),
            country=('country', 'last'),
        )
    )
    customers['cohort'] = customers.first_observed_purchase.dt.strftime('%Y-%m')
    customers.to_csv(DATA / 'customers.csv', index=False)

    # 3. Calendar dimension
    calendar_df = pd.DataFrame({
        'date': pd.date_range(purchases.order_date.min().normalize(), end_date, freq='D')
    })
    calendar_df['month'] = calendar_df.date.dt.strftime('%Y-%m')
    calendar_df['year'] = calendar_df.date.dt.year
    calendar_df['date'] = calendar_df.date.dt.strftime('%Y-%m-%d')
    calendar_df.to_csv(DATA / 'calendar.csv', index=False)

    # 4. Daily sales aggregates
    daily = (
        all_orders.groupby('date', as_index=False)
        .agg(gross_sales=('revenue', 'sum'), orders=('order_id', 'size'), units=('units', 'sum'))
    )
    credit_daily = (
        credits.assign(date=credits.order_date.dt.strftime('%Y-%m-%d'))
        .groupby('date')
        .credit_amount.sum()
    )

    daily = calendar_df[['date']].merge(daily, on='date', how='left').fillna(0)
    daily['credits'] = daily.date.map(credit_daily).fillna(0)
    daily['net_invoiced_sales'] = daily.gross_sales - daily.credits
    daily['month'] = daily.date.str[:7]
    daily.to_csv(DATA / 'daily_sales.csv', index=False)

    # 5. Cohort retention matrix (complete months only)
    complete_orders = orders[orders.order_date < end_date.to_period('M').start_time].copy()
    complete_orders['month'] = complete_orders.order_date.dt.to_period('M')
    first_purchase_month = orders.groupby('customer_id').order_date.min().dt.to_period('M')
    complete_orders['cohort'] = complete_orders.customer_id.map(first_purchase_month)

    cohort_counts = complete_orders.groupby(['cohort', 'month']).customer_id.nunique()
    cohort_sizes = first_purchase_month.value_counts()
    last_month = end_date.to_period('M') - 1

    cohort_rows = []
    for cohort in sorted(first_purchase_month.unique()):
        for month in pd.period_range(cohort, last_month, freq='M'):
            active = int(cohort_counts.get((cohort, month), 0))
            base_size = int(cohort_sizes[cohort])
            cohort_rows.append({
                'cohort': str(cohort),
                'month': str(month),
                'month_index': month.ordinal - cohort.ordinal,
                'active_customers': active,
                'cohort_size': base_size,
                'retention_rate': active / base_size,
            })
    pd.DataFrame(cohort_rows).to_csv(DATA / 'cohort_retention.csv', index=False)

    # 6. Monthly retention and returning customer mix
    monthly_rows = []
    for month, group in complete_orders.groupby('month'):
        active_set = set(group.customer_id)
        prev_set = set(complete_orders.loc[complete_orders.month == month - 1, 'customer_id'])
        returning_count = sum(first_purchase_month[cust] < month for cust in active_set)
        retained_count = len(active_set & prev_set)

        monthly_rows.append({
            'month': str(month),
            'active_customers': len(active_set),
            'new_observed_customers': len(active_set) - returning_count,
            'returning_customers': returning_count,
            'previous_month_customers': len(prev_set),
            'retained_from_previous_month': retained_count,
            'monthly_retention_rate': retained_count / len(prev_set) if prev_set else np.nan,
            'returning_customer_share': returning_count / len(active_set),
        })
    pd.DataFrame(monthly_rows).to_csv(DATA / 'monthly_retention.csv', index=False)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    raw_dir = ROOT / 'data/raw'
    raw_dir.mkdir(exist_ok=True)

    xlsx_path = raw_dir / 'online_retail_II.xlsx'
    archive_path = raw_dir / 'online_retail_ii.zip'

    # Download source workbook if not locally present
    if not xlsx_path.exists():
        if not archive_path.exists():
            print(f'Downloading UCI dataset from {DATA_URL}...', flush=True)
            partial = archive_path.with_suffix('.part')
            urllib.request.urlretrieve(DATA_URL, partial)
            with zipfile.ZipFile(partial) as source_zip:
                source_zip.getinfo('online_retail_II.xlsx')
            partial.replace(archive_path)
        with zipfile.ZipFile(archive_path) as z:
            partial = xlsx_path.with_suffix('.part')
            partial.write_bytes(z.read('online_retail_II.xlsx'))
            partial.replace(xlsx_path)

    print('Reading and parsing transactions from Excel...', flush=True)
    source = pd.concat(pd.read_excel(xlsx_path, sheet_name=None).values(), ignore_index=True)

    print('Cleaning raw data...', flush=True)
    purchases, credits, orders, audit = quality_and_clean(source)

    # Use midnight of the last recorded day as the observation boundary
    observation_end = pd.Timestamp(audit['max_timestamp']).normalize()

    orders.to_csv(DATA / 'known_customer_orders.csv', index=False)
    dump_json(ARTIFACTS / 'data_quality.json', audit)

    print('Exporting analytics tables...', flush=True)
    export_analytics_tables(purchases, credits, orders, observation_end)

    splits = temporal_splits(orders, observation_end)
    train, validation, test = (splits[k] for k in ('train', 'validation', 'test'))
    for name, frame in splits.items():
        frame.to_csv(DATA / f'clv_{name}_snapshots.csv', index=False)
    bundle, comparison = fit(train, validation)
    scored = predict(bundle, test)
    scored.to_csv(DATA / 'clv_test_predictions.csv', index=False)
    metrics = evaluate(scored)
    direct = make_pipeline(StandardScaler(), LinearRegression())
    direct.fit(train[CLV_FEATURES], train.target_revenue_180d)
    actual = test.target_revenue_180d.to_numpy()
    baselines = {}
    for name, estimate in {
        'historical_180d_revenue': test.revenue_180d.to_numpy(),
        'direct_linear': np.maximum(direct.predict(test[CLV_FEATURES]), 0),
        'training_mean': np.full(len(test), train.target_revenue_180d.mean()),
    }.items():
        baselines[name] = {'mae': float(np.abs(actual-estimate).mean()),
                           'rmse': float(np.sqrt(np.mean((actual-estimate)**2)))}
    latest = predict(bundle, clv_snapshot(orders, observation_end))
    latest, segment_summary = segment_customers(latest)
    segment_summary.to_csv(DATA / 'clv_segments.csv', index=False)
    latest['model_version'] = 'clv-v2-calibrated'
    latest.to_csv(DATA / 'clv_customer_predictions.csv', index=False)
    purchases.to_csv(DATA / 'fact_sales.csv', index=False)
    credits.to_csv(DATA / 'fact_credits.csv', index=False)
    joblib.dump(bundle, ARTIFACTS / 'clv_model.joblib', compress=3)
    report = {'horizon_days': 180, 'currency': 'GBP', 'validation_candidates': comparison,
              'classifier_validation': bundle['classifier_validation'],
              'classifier_log_features': bundle['classifier_log_features'],
              'purchase_intercept_adjustment': bundle['purchase_intercept_adjustment'],
              'selected_spending_model': bundle['spending_model'],
              'spending_cap_quantile': bundle['spending_cap_quantile'],
              'smearing_factor': bundle['smearing'],
              'selected_log_target': bundle['log_target'], 'test': metrics, 'baselines': baselines,
              'splits': {k: sorted(v.snapshot_date.dt.strftime('%Y-%m-%d').unique().tolist()) for k,v in splits.items()}}
    dump_json(ARTIFACTS / 'clv_metrics.json', report)
    pd.DataFrame([metrics]).to_csv(DATA / 'clv_model_performance.csv', index=False)
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
