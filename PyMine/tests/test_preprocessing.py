"""Pure-Python unittest coverage for pymine.preprocessing (no pandas/numpy)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pymine.preprocessing import (
    MinMaxScaler,
    ZScoreScaler,
    SimpleImputer,
    LabelEncoder,
    OneHotEncoder,
    what_if_transform,
)
from pymine.exceptions import NotFittedError, InvalidParameterError


class TestMinMaxScaler(unittest.TestCase):
    def test_scales_to_unit_range(self):
        scaler = MinMaxScaler()
        out = scaler.fit_transform([[0], [5], [10]])
        self.assertAlmostEqual(out[0][0], 0.0, places=5)
        self.assertAlmostEqual(out[2][0], 1.0, places=5)

    def test_transform_before_fit(self):
        with self.assertRaises(NotFittedError):
            MinMaxScaler().transform([[1, 2]])


class TestZScoreScaler(unittest.TestCase):
    def test_mean_zero_after_transform(self):
        scaler = ZScoreScaler()
        out = scaler.fit_transform([[1], [2], [3]])
        mean = sum(row[0] for row in out) / len(out)
        self.assertAlmostEqual(mean, 0.0, places=6)

    def test_transform_before_fit(self):
        with self.assertRaises(NotFittedError):
            ZScoreScaler().transform([[1, 2]])


class TestSimpleImputer(unittest.TestCase):
    def test_mean_fills_missing(self):
        imputer = SimpleImputer(strategy="mean")
        out = imputer.fit_transform([[1.0], [3.0], [None]])
        self.assertEqual(out[2][0], 2.0)

    def test_bad_strategy_raises(self):
        with self.assertRaises(InvalidParameterError):
            SimpleImputer(strategy="nonsense")

    def test_transform_before_fit(self):
        with self.assertRaises(NotFittedError):
            SimpleImputer().transform([[1]])


class TestLabelEncoder(unittest.TestCase):
    def test_roundtrip(self):
        enc = LabelEncoder()
        y = ["a", "b", "a", "c"]
        enc.fit(y)
        self.assertEqual(enc.inverse_transform(enc.transform(y)), y)

    def test_transform_before_fit(self):
        with self.assertRaises(NotFittedError):
            LabelEncoder().transform(["a"])


class TestOneHotEncoder(unittest.TestCase):
    def test_rows_are_onehot(self):
        enc = OneHotEncoder()
        enc.fit(["a", "b", "c"])
        out = enc.transform(["a", "b", "c"])
        for row in out:
            self.assertEqual(sum(row), 1)
            self.assertEqual(len(row), 3)

    def test_transform_before_fit(self):
        with self.assertRaises(NotFittedError):
            OneHotEncoder().transform(["a"])


class TestWhatIfTransform(unittest.TestCase):
    def test_returns_expected_keys(self):
        scaler = MinMaxScaler()
        scaler.fit([[0, 0], [10, 10]])
        result = what_if_transform(scaler, [5, 5], 0, 10.0)
        for key in ("original_input", "transformed", "modified_input",
                    "transformed_modified", "difference"):
            self.assertIn(key, result)


if __name__ == "__main__":
    unittest.main()
