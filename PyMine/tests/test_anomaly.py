"""Pure-Python unittest coverage for pymine.anomaly (no numpy)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pymine.anomaly import ZScoreAnomaly, LOFAnomaly
from pymine.exceptions import NotFittedError, InvalidParameterError


class TestZScoreAnomaly(unittest.TestCase):
    def setUp(self):
        # Tight cluster around zero — anything far away is an outlier.
        self.train = [[0.0], [0.1], [-0.1], [0.05], [-0.05],
                      [0.02], [-0.02], [0.03]]
        self.model = ZScoreAnomaly(threshold=3)
        self.model.fit(self.train)

    def test_flags_outlier(self):
        self.assertEqual(self.model.predict([[10.0]])[0], 1)

    def test_passes_inlier(self):
        self.assertEqual(self.model.predict([[0.0]])[0], 0)

    def test_predict_before_fit(self):
        with self.assertRaises(NotFittedError):
            ZScoreAnomaly().predict([[1.0]])

    def test_bad_threshold(self):
        with self.assertRaises(InvalidParameterError):
            ZScoreAnomaly(threshold=0)

    def test_what_if_keys(self):
        result = self.model.what_if([0.0], 0, 10.0)
        self.assertIn("changed", result)
        self.assertIn("new_prediction", result)


class TestLOFAnomaly(unittest.TestCase):
    def setUp(self):
        self.X = [[0, 0], [0, 1], [1, 0], [1, 1], [10, 10]]
        self.model = LOFAnomaly(k=3, threshold=1.5)
        self.model.fit(self.X)

    def test_predict_returns_binary_labels(self):
        labels = self.model.predict(self.X)
        self.assertEqual(len(labels), len(self.X))
        self.assertTrue(all(v in (0, 1) for v in labels))

    def test_predict_before_fit(self):
        with self.assertRaises(NotFittedError):
            LOFAnomaly().predict([[1, 2]])

    def test_bad_k(self):
        with self.assertRaises(InvalidParameterError):
            LOFAnomaly(k=0)

    def test_bad_threshold(self):
        with self.assertRaises(InvalidParameterError):
            LOFAnomaly(threshold=0)

    def test_what_if_keys(self):
        result = self.model.what_if([0, 0], 0, 10)
        self.assertIn("changed", result)


if __name__ == "__main__":
    unittest.main()
