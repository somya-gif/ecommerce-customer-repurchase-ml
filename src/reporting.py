"""Reporting aggregates for the notebook workflow."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
ARTIFACTS = ROOT / 'artifacts'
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
