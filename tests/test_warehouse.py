"""Exercise the MySQL publication against a dedicated integration-test database."""
import os
import unittest
from unittest.mock import patch

import pandas as pd


@unittest.skipUnless(os.getenv("RETENTION_TEST_MYSQL_URL"), "Dedicated MySQL test database required")
class WarehouseTests(unittest.TestCase):
    def test_publish_and_recover(self):
        from sqlalchemy import create_engine
        from src.mysql_store import publish

        engine = create_engine(os.environ["RETENTION_TEST_MYSQL_URL"])
        self.addCleanup(engine.dispose)
        table = "publication_test"
        data = pd.DataFrame({"customer_id": ["001", "002"], "prediction": [12.5, 0.0]})
        with patch("src.mysql_store.datasets", return_value=[(table, data)]):
            for _ in range(2):
                self.assertEqual(publish(engine)[table], 2)

        def broken_run():
            yield table, data.iloc[:1]
            raise ValueError("interrupted")

        with patch("src.mysql_store.datasets", broken_run), self.assertRaisesRegex(ValueError, "interrupted"):
            publish(engine)
        observed = pd.read_sql_table(table, engine).sort_values("customer_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(observed, data)
