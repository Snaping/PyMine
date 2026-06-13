"""Pure-Python unittest coverage for pymine.evaluation metrics."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pymine.evaluation import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    silhouette_score,
    calinski_harabasz_score,
    explain_confusion,
    explain_score,
    what_if_change_prediction,
)
from pymine.exceptions import DimensionMismatchError, DataValidationError


class TestClassificationMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        y = [0, 1, 2, 0, 1, 2]
        self.assertAlmostEqual(accuracy_score(y, y), 1.0)
        self.assertAlmostEqual(precision_score(y, y), 1.0, places=5)
        self.assertAlmostEqual(recall_score(y, y), 1.0, places=5)
        self.assertAlmostEqual(f1_score(y, y), 1.0, places=5)

    def test_partial_accuracy(self):
        self.assertEqual(accuracy_score([0, 1, 0, 1], [0, 1, 1, 1]), 0.75)

    def test_confusion_matrix(self):
        cm = confusion_matrix([0, 1, 0, 1], [0, 1, 1, 1])
        self.assertEqual(cm[0][0], 1)
        self.assertEqual(cm[0][1], 1)
        self.assertEqual(cm[1][1], 2)
        self.assertEqual(cm[1][0], 0)


class TestClusteringMetrics(unittest.TestCase):
    def setUp(self):
        self.X = [[0, 0], [0, 1], [10, 10], [10, 11]]
        self.labels = [0, 0, 1, 1]

    def test_silhouette_high_for_separated(self):
        self.assertGreater(silhouette_score(self.X, self.labels), 0.5)

    def test_calinski_harabasz_positive(self):
        self.assertGreater(calinski_harabasz_score(self.X, self.labels), 0.0)


class TestExplainers(unittest.TestCase):
    def test_explain_confusion_is_string(self):
        out = explain_confusion([0, 1], [0, 1])
        self.assertIsInstance(out, str)
        self.assertIn("Confusion Matrix", out)

    def test_explain_score_is_string(self):
        out = explain_score([0, 1, 1], [0, 1, 0])
        self.assertIsInstance(out, str)
        self.assertIn("Accuracy", out)


class TestWhatIf(unittest.TestCase):
    def test_reverts_prediction_list(self):
        y_true = [0, 1, 0]
        y_pred = [0, 1, 0]
        cm = what_if_change_prediction(y_true, y_pred, 0, 1)
        self.assertIsInstance(cm, dict)
        # The helper must restore y_pred to its original state.
        self.assertEqual(y_pred, [0, 1, 0])


class TestValidation(unittest.TestCase):
    def test_empty_raises(self):
        with self.assertRaises(DataValidationError):
            accuracy_score([], [])

    def test_length_mismatch_raises(self):
        with self.assertRaises(DimensionMismatchError):
            accuracy_score([0, 1], [0])


if __name__ == "__main__":
    unittest.main()
