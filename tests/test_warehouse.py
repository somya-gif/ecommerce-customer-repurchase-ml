"""Integration checks for publishing forecasts and transactional refreshes."""

import os
import unittest
from unittest.mock import patch

import pandas as pd
import psycopg

from src import etl
from src.pipeline import DATA


@unittest.skipUnless(os.environ.get('PGDATABASE'), 'Set PostgreSQL connection settings to test ETL.')
class WarehouseTests(unittest.TestCase):
    def test_refresh_is_complete_and_repeatable(self):
        expected_sales = pd.read_csv(DATA / 'daily_sales.csv')
        expected_predictions = pd.read_csv(DATA / 'clv_customer_predictions.csv')
        with psycopg.connect(connect_timeout=5, autocommit=True) as connection:
            first = etl.refresh(connection)
            self.assertEqual(etl.refresh(connection), first)
            actual = connection.execute("""
                SELECT
                    (SELECT sum(gross_sales) FROM retention.daily_sales),
                    (SELECT count(*) FROM retention.clv_customer_predictions),
                    (SELECT sum(customer_count) FROM retention.clv_segments),
                    (SELECT coalesce(sum(predicted_clv_180d), 0) FROM retention.clv_customer_predictions),
                    (SELECT count(*) FROM retention.clv_baselines)
            """).fetchone()
        self.assertAlmostEqual(float(actual[0]), expected_sales.gross_sales.sum(), places=4)
        self.assertEqual(actual[1], len(expected_predictions))
        self.assertEqual(actual[2], actual[1])
        self.assertAlmostEqual(actual[3], expected_predictions.predicted_clv_180d.sum(), places=4)
        self.assertEqual(actual[4], 4)

    def test_failed_refresh_preserves_published_tables(self):
        with psycopg.connect(connect_timeout=5, autocommit=True) as connection:
            etl.refresh(connection)
            with patch.object(etl, 'load_csv', side_effect=ValueError('unreadable export')):
                with self.assertRaisesRegex(ValueError, 'unreadable export'):
                    etl.refresh(connection)
            predictions, = connection.execute(
                'SELECT count(*) FROM retention.clv_customer_predictions'
            ).fetchone()
            self.assertGreater(predictions, 0)
