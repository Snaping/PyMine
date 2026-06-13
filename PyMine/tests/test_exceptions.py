"""Verify the unified PyMineError hierarchy is raised on bad input."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pymine.classifiers import DecisionTreeClassifier, NaiveBayesClassifier
from pymine.clustering import KMeans, DBSCAN
from pymine.association import Apriori
from pymine.preprocessing import SimpleImputer, MinMaxScaler
from pymine.dataset import Dataset
from pymine.exceptions import (
    PyMineError,
    DataValidationError,
    DimensionMismatchError,
    InvalidParameterError,
    NotFittedError,
)


class TestInvalidParameters(unittest.TestCase):
    def test_kmeans_bad_k(self):
        with self.assertRaises(InvalidParameterError):
            KMeans(k=0)

    def test_tree_bad_depth(self):
        with self.assertRaises(InvalidParameterError):
            DecisionTreeClassifier(max_depth=0)

    def test_tree_bad_min_split(self):
        with self.assertRaises(InvalidParameterError):
            DecisionTreeClassifier(min_samples_split=1)

    def test_dbscan_bad_eps(self):
        with self.assertRaises(InvalidParameterError):
            DBSCAN(eps=0)

    def test_nb_bad_alpha(self):
        with self.assertRaises(InvalidParameterError):
            NaiveBayesClassifier(alpha=-1)

    def test_imputer_bad_strategy(self):
        with self.assertRaises(InvalidParameterError):
            SimpleImputer(strategy="nonsense")


class TestNotFitted(unittest.TestCase):
    def test_tree_predict_before_fit(self):
        with self.assertRaises(NotFittedError):
            DecisionTreeClassifier().predict([[1, 2, 3]])

    def test_kmeans_predict_before_fit(self):
        with self.assertRaises(NotFittedError):
            KMeans(k=2).predict([[1, 2]])

    def test_scaler_transform_before_fit(self):
        with self.assertRaises(NotFittedError):
            MinMaxScaler().transform([[1, 2]])

    def test_apriori_rules_before_fit(self):
        with self.assertRaises(NotFittedError):
            Apriori().generate_rules()


class TestDataValidation(unittest.TestCase):
    def test_dataset_empty(self):
        with self.assertRaises(DataValidationError):
            Dataset([])

    def test_dataset_ragged(self):
        with self.assertRaises(DimensionMismatchError):
            Dataset([[1, 2], [3]])

    def test_dataset_unknown_column(self):
        ds = Dataset([[1, 2], [3, 4]], feature_names=["a", "b"])
        with self.assertRaises(DataValidationError):
            _ = ds["nope"]

    def test_tree_dimension_mismatch(self):
        clf = DecisionTreeClassifier(max_depth=2)
        clf.fit([[0, 0], [1, 1], [0, 1], [1, 0]], [0, 1, 0, 1])
        with self.assertRaises(DimensionMismatchError):
            clf.predict([[1, 2, 3]])

    def test_apriori_bad_support(self):
        with self.assertRaises(InvalidParameterError):
            Apriori().fit([["a", "b"]], min_support=2)

    def test_apriori_empty(self):
        with self.assertRaises(DataValidationError):
            Apriori().fit([], min_support=0.5)


class TestHierarchy(unittest.TestCase):
    def test_all_subclasses_of_pymineerror(self):
        for exc in (DataValidationError, DimensionMismatchError,
                    InvalidParameterError, NotFittedError):
            self.assertTrue(issubclass(exc, PyMineError))

    def test_caught_as_pymineerror(self):
        with self.assertRaises(PyMineError):
            KMeans(k=-5)


if __name__ == "__main__":
    unittest.main()
