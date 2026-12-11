"""
Integration tests verifying generated artifacts, reconciliations, and split boundaries.
"""

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from src.clv_features import HORIZON
from src.clv_model import predict

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'


class ArtifactIntegrity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not (DATA / 'clv_customer_predictions.csv').exists():
            raise unittest.SkipTest("Run 'python -m src.pipeline' first to generate processed data for integration tests.")

    def test_export_scores_match_model(self):
        """Verifies exported probabilities match direct model predictions."""
        bundle = joblib.load(ROOT / 'artifacts/clv_model.joblib')
        df = pd.read_csv(DATA / 'clv_customer_predictions.csv', float_precision='round_trip')
        scored = predict(bundle, df)
        score_columns = ['purchase_probability_180d', 'conditional_spending_180d', 'predicted_clv_180d']
        np.testing.assert_allclose(scored[score_columns], df[score_columns], atol=1e-10)
        self.assertTrue(df.customer_id.is_unique)
        self.assertTrue(df.purchase_probability_180d.between(0, 1).all())
        segments = pd.read_csv(DATA / 'clv_segments.csv').set_index('segment_id')
        pd.testing.assert_series_equal(
            segments.customer_count, df.groupby('segment_id').size(), check_names=False
        )
        np.testing.assert_allclose(
            segments.total_predicted_clv_180d, df.groupby('segment_id').predicted_clv_180d.sum()
        )

    def test_sales_reconcile(self):
        """Verifies daily aggregates reconcile with order-level totals and audit logs."""
        daily = pd.read_csv(DATA / 'daily_sales.csv')
        orders = pd.read_csv(DATA / 'sales_orders.csv')
        quality = json.loads((ROOT / 'artifacts/data_quality.json').read_text())

        self.assertAlmostEqual(daily.gross_sales.sum(), quality['gross_sales_gbp'], places=5)
        self.assertAlmostEqual(orders.revenue.sum(), quality['gross_sales_gbp'], places=5)
        self.assertAlmostEqual(daily.credits.sum(), quality['credits_gbp'], places=5)
        self.assertEqual(int(daily.orders.sum()), len(orders))

    def test_cohorts_mature_and_valid(self):
        """Verifies cohort retention boundaries and completeness."""
        cohorts = pd.read_csv(DATA / 'cohort_retention.csv')
        self.assertTrue(cohorts.retention_rate.between(0, 1).all())
        self.assertTrue((cohorts.loc[cohorts.month_index == 0, 'retention_rate'] == 1).all())
        self.assertLess(cohorts.month.max(), '2011-12')

    def test_splits_purged_and_unique(self):
        """Verifies train, validation, and test splits have temporal buffers and unique snapshots."""
        splits = [
            pd.read_csv(DATA / f'clv_{split}_snapshots.csv', parse_dates=['snapshot_date'])
            for split in ['train', 'validation', 'test']
        ]
        for current_split, next_split in zip(splits, splits[1:]):
            self.assertLessEqual(
                current_split.snapshot_date.max() + pd.Timedelta(days=HORIZON),
                next_split.snapshot_date.min(),
            )
        for split_df in splits:
            self.assertFalse(split_df.duplicated(['customer_id', 'snapshot_date']).any())


if __name__ == '__main__':
    unittest.main()
