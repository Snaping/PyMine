"""Pure-Python unittest coverage for pymine.utils (no pandas/numpy)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _load_iris import load_iris
from pymine import utils
from pymine.dataset import Dataset
from pymine.exceptions import DimensionMismatchError, DataValidationError


class TestInformationTheory(unittest.TestCase):
    def test_entropy_balanced(self):
        self.assertAlmostEqual(utils.entropy([0, 0, 1, 1]), 1.0, places=10)

    def test_entropy_pure(self):
        self.assertAlmostEqual(utils.entropy([1, 1, 1]), 0.0, places=10)

    def test_gini_balanced(self):
        self.assertAlmostEqual(utils.gini([0, 0, 1, 1]), 0.5, places=10)


class TestDistances(unittest.TestCase):
    def test_euclidean(self):
        self.assertAlmostEqual(utils.euclidean_distance([0, 0], [3, 4]), 5.0)

    def test_manhattan(self):
        self.assertAlmostEqual(utils.manhattan_distance([0, 0], [3, 4]), 7.0)

    def test_minkowski_p1_matches_manhattan(self):
        self.assertAlmostEqual(
            utils.minkowski_distance([0, 0], [3, 4], p=1), 7.0
        )

    def test_cosine_identical_is_zero(self):
        self.assertAlmostEqual(utils.cosine_distance([1, 0], [1, 0]), 0.0)


class TestSplitAndNormalize(unittest.TestCase):
    def setUp(self):
        self.X, self.y, _ = load_iris()

    def test_split_sizes(self):
        Xtr, Xte, ytr, yte = utils.train_test_split(
            self.X, self.y, test_size=0.3, random_state=0
        )
        self.assertEqual(len(Xtr) + len(Xte), len(self.X))
        self.assertEqual(len(Xtr), len(ytr))
        self.assertEqual(len(Xte), len(yte))

    def test_split_reproducible(self):
        a = utils.train_test_split(self.X, self.y, random_state=42)
        b = utils.train_test_split(self.X, self.y, random_state=42)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[2], b[2])

    def test_zscore_normalize_mean_zero(self):
        norm = utils.z_score_normalize(self.X)
        for j in range(len(self.X[0])):
            col_mean = sum(row[j] for row in norm) / len(norm)
            self.assertAlmostEqual(col_mean, 0.0, places=6)


class TestValidation(unittest.TestCase):
    def test_consistent_lengths_raises(self):
        with self.assertRaises(DimensionMismatchError):
            utils.check_consistent_lengths([[1], [2]], [1])

    def test_check_2d_raises(self):
        with self.assertRaises(DataValidationError):
            utils.check_2d([1, 2, 3])

    def test_check_numerical_raises(self):
        with self.assertRaises(DataValidationError):
            utils.check_numerical([[1, "a"]])

    def test_as_X_y_with_dataset(self):
        ds = Dataset([[1, 2], [3, 4]], target=[0, 1])
        X, y = utils.as_X_y(ds)
        self.assertEqual(X, [[1, 2], [3, 4]])
        self.assertEqual(y, [0, 1])


if __name__ == "__main__":
    unittest.main()
