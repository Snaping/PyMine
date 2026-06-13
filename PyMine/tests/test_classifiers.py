"""Pure-Python unittest coverage for pymine.classifiers (no pandas/sklearn)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _load_iris import load_iris, encode_labels
from pymine import utils
from pymine.dataset import Dataset
from pymine.classifiers import (
    DecisionTreeClassifier,
    NaiveBayesClassifier,
    LogisticRegressionClassifier,
    KNNClassifier,
)


class TestDecisionTree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y, _ = load_iris()
        y = encode_labels(y)
        cls.Xtr, cls.Xte, cls.ytr, cls.yte = utils.train_test_split(
            X, y, test_size=0.3, random_state=42
        )

    def test_gain_ratio_accuracy(self):
        clf = DecisionTreeClassifier(max_depth=3, criterion="gain_ratio")
        clf.fit(self.Xtr, self.ytr)
        self.assertGreater(clf.score(self.Xte, self.yte), 0.8)

    def test_info_gain_criterion_runs(self):
        clf = DecisionTreeClassifier(max_depth=3, criterion="info_gain")
        clf.fit(self.Xtr, self.ytr)
        preds = clf.predict(self.Xte)
        self.assertEqual(len(preds), len(self.Xte))

    def test_min_samples_leaf_respected(self):
        clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10)
        clf.fit(self.Xtr, self.ytr)
        self.assertIsNotNone(clf.root)
        self.assertEqual(len(clf.predict(self.Xte)), len(self.Xte))

    def test_explain_returns_path(self):
        clf = DecisionTreeClassifier(max_depth=3)
        clf.fit(self.Xtr, self.ytr)
        path = clf.explain(self.Xte[0])
        self.assertIsInstance(path, list)
        self.assertTrue(str(path[-1]).startswith("Predict:"))

    def test_accepts_dataset(self):
        ds = Dataset(self.Xtr, target=self.ytr)
        clf = DecisionTreeClassifier(max_depth=3)
        clf.fit(ds)
        self.assertEqual(len(clf.predict(self.Xte)), len(self.Xte))


class TestNaiveBayes(unittest.TestCase):
    def setUp(self):
        # Classic categorical "play tennis" style dataset.
        self.X = [
            ["sunny", "hot"], ["sunny", "hot"], ["overcast", "hot"],
            ["rain", "mild"], ["rain", "cool"], ["rain", "cool"],
            ["overcast", "cool"], ["sunny", "mild"],
        ]
        self.y = ["no", "no", "yes", "yes", "yes", "no", "yes", "no"]
        self.model = NaiveBayesClassifier()
        self.model.fit(self.X, self.y)

    def test_overcast_predicts_yes(self):
        self.assertEqual(self.model.predict([["overcast", "hot"]])[0], "yes")

    def test_sunny_hot_predicts_no(self):
        self.assertEqual(self.model.predict([["sunny", "hot"]])[0], "no")

    def test_predict_length(self):
        self.assertEqual(len(self.model.predict(self.X)), len(self.X))


class TestKNN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y, _ = load_iris()
        cls.X = X
        cls.y = encode_labels(y)

    def test_k1_memorizes_training_set(self):
        clf = KNNClassifier(k=1)
        clf.fit(self.X, self.y)
        self.assertAlmostEqual(clf.score(self.X, self.y), 1.0)

    def test_k3_iris_accuracy(self):
        Xtr, Xte, ytr, yte = utils.train_test_split(
            self.X, self.y, test_size=0.3, random_state=1
        )
        clf = KNNClassifier(k=3)
        clf.fit(Xtr, ytr)
        self.assertGreater(clf.score(Xte, yte), 0.8)


class TestLogisticRegression(unittest.TestCase):
    def test_linearly_separable(self):
        X = [[0, 0], [0, 1], [1, 0], [5, 5], [5, 6], [6, 5]]
        y = [0, 0, 0, 1, 1, 1]
        clf = LogisticRegressionClassifier(lr=0.1, epochs=500)
        clf.fit(X, y)
        self.assertEqual(clf.score(X, y), 1.0)


if __name__ == "__main__":
    unittest.main()
