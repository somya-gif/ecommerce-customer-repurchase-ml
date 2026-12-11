"""Point-in-time features and gross revenue targets for Retention Lens 2.0."""
import pandas as pd
from .features import FEATURES, snapshot

HORIZON = 180
CLV_FEATURES = [*FEATURES, 'orders_180d', 'revenue_180d']


def clv_snapshot(orders, cutoff, with_label=False, observation_end=None):
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=HORIZON)
    if with_label and (observation_end is None or end > pd.Timestamp(observation_end)):
        raise ValueError('Full 180-day outcome window required.')
    frame = snapshot(orders, cutoff).set_index('customer_id')
    recent = orders.loc[
        (orders.order_date >= cutoff - pd.Timedelta(days=HORIZON))
        & (orders.order_date < cutoff)
    ].groupby('customer_id')
    frame['orders_180d'] = recent.order_id.nunique().reindex(frame.index, fill_value=0)
    frame['revenue_180d'] = recent.revenue.sum().reindex(frame.index, fill_value=0)
    if with_label:
        future = orders.loc[
            (orders.order_date >= cutoff) & (orders.order_date < end)
        ].groupby('customer_id').revenue.sum()
        frame['target_revenue_180d'] = future.reindex(frame.index, fill_value=0)
        frame['target_purchase_180d'] = (frame.target_revenue_180d > 0).astype(int)
    return frame.reset_index()


def temporal_splits(orders, observation_end):
    """Fixed UCI benchmark; labels mature before the next split begins."""
    dates = {
        'train': pd.date_range('2010-04-01', '2010-06-01', freq='MS'),
        'validation': pd.DatetimeIndex(['2010-12-01']),
        'test': pd.DatetimeIndex(['2011-06-01']),
    }
    for left, right in [('train', 'validation'), ('validation', 'test')]:
        if dates[left].max() + pd.Timedelta(days=HORIZON) > dates[right].min():
            raise ValueError('Outcome windows overlap across splits.')
    return {
        name: pd.concat([
            clv_snapshot(orders, d, True, observation_end) for d in cutoffs
        ], ignore_index=True)
        for name, cutoffs in dates.items()
    }
