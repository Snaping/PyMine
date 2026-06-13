"""Unit tests for the unified pymine.dataset.Dataset container."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _load_iris import load_iris
from pymine.dataset import Dataset
from pymine.exceptions import DataValidationError

try:
    import numpy  # noqa: F401
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


class TestConstruction(unittest.TestCase):
    def test_shape_and_props(self):
        ds = Dataset([[1, 2, 3], [4, 5, 6]], target=[0, 1])
        self.assertEqual(ds.shape, (2, 3))
        self.assertEqual(ds.n_samples, 2)
        self.assertEqual(ds.n_features, 3)
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.y, [0, 1])

    def test_default_feature_names(self):
        ds = Dataset([[1, 2], [3, 4]])
        self.assertEqual(ds.columns, ["feature_0", "feature_1"])

    def test_named_columns(self):
        ds = Dataset([[1, 2]], feature_names=["a", "b"])
        self.assertEqual(ds.columns, ["a", "b"])


class TestIndexing(unittest.TestCase):
    def setUp(self):
        self.ds = Dataset(
            [[1, 10], [2, 20], [3, 30]],
            target=[0, 1, 0],
            feature_names=["x", "y"],
        )

    def test_column_by_name(self):
        self.assertEqual(self.ds["x"], [1, 2, 3])
        self.assertEqual(self.ds["y"], [10, 20, 30])

    def test_column_subset(self):
        sub = self.ds[["y"]]
        self.assertIsInstance(sub, Dataset)
        self.assertEqual(sub.columns, ["y"])
        self.assertEqual(sub.X, [[10], [20], [30]])

    def test_row_int(self):
        self.assertEqual(self.ds[1], [2, 20])

    def test_row_slice(self):
        sub = self.ds[0:2]
        self.assertIsInstance(sub, Dataset)
        self.assertEqual(sub.n_samples, 2)
        self.assertEqual(sub.X, [[1, 10], [2, 20]])

    def test_target_column_access(self):
        self.assertEqual(self.ds["target"], [0, 1, 0])

    def test_unknown_column_raises(self):
        with self.assertRaises(DataValidationError):
            _ = self.ds["z"]


class TestSplit(unittest.TestCase):
    def setUp(self):
        X, y, names = load_iris()
        self.ds = Dataset(X, target=y, feature_names=names)

    def test_split_sizes(self):
        train, test = self.ds.train_test_split(test_size=0.2, random_state=0)
        self.assertEqual(train.n_samples + test.n_samples, self.ds.n_samples)

    def test_split_reproducible(self):
        t1, _ = self.ds.train_test_split(test_size=0.2, random_state=7)
        t2, _ = self.ds.train_test_split(test_size=0.2, random_state=7)
        self.assertEqual(t1.X, t2.X)
        self.assertEqual(t1.y, t2.y)

    def test_stratify_preserves_classes(self):
        train, test = self.ds.train_test_split(
            test_size=0.2, random_state=0, stratify=True
        )
        self.assertEqual(set(train.y) | set(test.y), set(self.ds.y))


class TestDatasetPreprocessing(unittest.TestCase):
    def setUp(self):
        X, y, names = load_iris()
        self.ds = Dataset(X, target=y, feature_names=names)

    def test_standardize_mean_zero(self):
        std = self.ds.standardize()
        for j in range(std.n_features):
            col = [row[j] for row in std.X]
            self.assertAlmostEqual(sum(col) / len(col), 0.0, places=6)

    def test_normalize_range(self):
        norm = self.ds.normalize()
        for row in norm.X:
            for v in row:
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0 + 1e-6)


@unittest.skipUnless(_HAS_NUMPY, "NumPy not installed")
class TestNumpyInterop(unittest.TestCase):
    def test_to_numpy_shape(self):
        ds = Dataset([[1, 2], [3, 4]], target=[0, 1])
        arr = ds.to_numpy()
        self.assertEqual(arr.shape, (2, 2))

    def test_from_numpy_roundtrip(self):
        arr = numpy.array([[1, 2], [3, 4]])
        rebuilt = Dataset.from_numpy(arr, target=[0, 1])
        self.assertEqual(rebuilt.X, [[1, 2], [3, 4]])


if __name__ == "__main__":
    unittest.main()
