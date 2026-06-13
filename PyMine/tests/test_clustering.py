"""Pure-Python unittest coverage for pymine.clustering + clustering metrics."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _load_iris import load_iris
from pymine.clustering import (
    KMeans,
    HierarchicalClustering,
    DBSCAN,
    elbow_method,
    recommend_k,
)
from pymine.evaluation import silhouette_score, calinski_harabasz_score
from pymine.exceptions import InvalidParameterError


class TestKMeans(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, _, _ = load_iris()

    def test_fit_basics(self):
        model = KMeans(k=3, init="kmeans++", random_state=0, tol=1e-4)
        model.fit(self.X)
        self.assertEqual(len(model.labels_), len(self.X))
        self.assertEqual(len(model.centroids), 3)
        self.assertIsInstance(model.inertia_, float)
        self.assertGreaterEqual(model.inertia_, 0.0)
        self.assertGreaterEqual(model.n_iter_, 1)

    def test_reproducible_with_seed(self):
        a = KMeans(k=3, random_state=0).fit(self.X)
        b = KMeans(k=3, random_state=0).fit(self.X)
        self.assertEqual(a.labels_, b.labels_)

    def test_random_init_runs(self):
        model = KMeans(k=3, init="random", random_state=1)
        model.fit(self.X)
        self.assertEqual(len(model.labels_), len(self.X))

    def test_predict_matches_labels(self):
        model = KMeans(k=3, random_state=0).fit(self.X)
        self.assertEqual(model.predict(self.X), model.labels_)


class TestChoosingK(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, _, _ = load_iris()

    def test_elbow_method_shape_and_trend(self):
        results = elbow_method(self.X, k_range=range(1, 6), random_state=0)
        self.assertEqual(len(results), 5)
        self.assertEqual([k for k, _ in results], [1, 2, 3, 4, 5])
        # Inertia for k=1 should be no smaller than for k=5.
        self.assertGreaterEqual(results[0][1], results[-1][1])

    def test_recommend_k_in_range(self):
        k = recommend_k(self.X, k_range=range(1, 6), random_state=0)
        self.assertIsInstance(k, int)
        self.assertIn(k, range(1, 6))


class TestHierarchical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, _, _ = load_iris()

    def test_labels(self):
        model = HierarchicalClustering(n_clusters=3).fit(self.X)
        self.assertEqual(len(model.labels_), len(self.X))
        self.assertLessEqual(len(set(model.labels_)), 3)


class TestDBSCAN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, _, _ = load_iris()

    def test_labels_structure(self):
        model = DBSCAN(eps=0.5, min_samples=5).fit(self.X)
        labels = model.predict(self.X)
        self.assertEqual(len(labels), len(self.X))
        self.assertTrue(all(isinstance(v, int) for v in labels))


class TestClusteringMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, _, _ = load_iris()
        cls.labels = KMeans(k=3, random_state=0).fit(cls.X).labels_

    def test_silhouette_in_range(self):
        s = silhouette_score(self.X, self.labels)
        self.assertGreaterEqual(s, -1.0)
        self.assertLessEqual(s, 1.0)

    def test_calinski_harabasz_positive(self):
        ch = calinski_harabasz_score(self.X, self.labels)
        self.assertGreater(ch, 0.0)

    def test_calinski_harabasz_single_cluster_raises(self):
        with self.assertRaises(InvalidParameterError):
            calinski_harabasz_score(self.X, [0] * len(self.X))


if __name__ == "__main__":
    unittest.main()
