import unittest

import numpy as np
from scipy.special import expit

from src.clv_model import calibrate_purchase_intercept


class PurchaseCalibrationTests(unittest.TestCase):
    def test_calibration_matches_recent_rate_and_preserves_ranking(self):
        logits = np.array([3.0, -0.5, 1.0, 4.0])
        observed = np.array([0, 0, 0, 1])
        adjusted = expit(logits + calibrate_purchase_intercept(logits, observed))
        self.assertAlmostEqual(adjusted.mean(), observed.mean())
        np.testing.assert_array_equal(adjusted.argsort(), logits.argsort())

    def test_calibration_requires_both_outcomes(self):
        with self.assertRaisesRegex(ValueError, 'buyers and non-buyers'):
            calibrate_purchase_intercept(np.array([0.0, 1.0]), np.array([0, 0]))
