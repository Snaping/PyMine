"""
PyMine Clustering Module with Explainability, Teaching Mode, and Reverse-Mode Logic.

Algorithms:
- KMeans                 (K-Means++ init, tol-based convergence, inertia_)
- HierarchicalClustering (agglomerative, single-link on centroids)
- DBSCAN                 (density-based)

Helpers:
- elbow_method(X, k_range) -> [(k, inertia), ...]
- recommend_k(X, k_range)  -> suggested k via the knee/elbow heuristic

No NumPy required.
"""

import math
import random

from . import utils
from .exceptions import InvalidParameterError


class BaseClustering:
    def fit(self, X): ...
    def predict(self, X): ...
    def explain(self, x, mode='text'): ...
    def explain_prediction(self, cluster_label): ...
    def what_if(self, x, feature_index, new_value): ...


class KMeans(BaseClustering):
    """K-Means clustering.

    Args:
        k (int): number of clusters (>= 1).
        max_iters (int): maximum number of Lloyd iterations (upper bound).
        tol (float): convergence threshold; iteration stops once the largest
            centroid movement between two steps is ``<= tol``.
        init (str): ``'kmeans++'`` (default, more stable seeding via D^2
            weighting) or ``'random'``.
        random_state (int | None): seed for reproducible initialization.
        mode (str): ``'student'`` enables extra teaching output.
        verbose (bool): print per-iteration centroid movement.

    Attributes (after fit):
        centroids (list[list[float]]): final cluster centers.
        labels_ (list[int]): cluster index assigned to each training point.
        inertia_ (float): sum of squared distances of points to their centroid.
        n_iter_ (int): number of iterations actually run.
    """

    def __init__(self, k=3, max_iters=100, tol=1e-4, init='kmeans++',
                 random_state=None, mode='default', verbose=False):
        if not isinstance(k, int) or k < 1:
            raise InvalidParameterError("k must be an int >= 1.")
        if not isinstance(max_iters, int) or max_iters < 1:
            raise InvalidParameterError("max_iters must be an int >= 1.")
        if tol < 0:
            raise InvalidParameterError("tol must be >= 0.")
        if init not in ("kmeans++", "random"):
            raise InvalidParameterError("init must be 'kmeans++' or 'random'.")
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.init = init
        self.random_state = random_state
        self.mode = mode
        self.verbose = verbose
        self.centroids = []
        self.labels_ = []
        self.inertia_ = None
        self.n_iter_ = 0

    @staticmethod
    def _sqdist(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b))

    def _distance(self, a, b):
        return math.sqrt(self._sqdist(a, b))

    def _init_centroids(self, X, rng):
        if self.init == "random":
            return [list(c) for c in rng.sample(X, self.k)]
        # K-Means++: pick the first center at random, then sample each subsequent
        # center with probability proportional to its squared distance (D^2) to
        # the nearest existing center.
        centroids = [list(rng.choice(X))]
        while len(centroids) < self.k:
            d2 = [min(self._sqdist(x, c) for c in centroids) for x in X]
            total = sum(d2)
            if total == 0:
                centroids.append(list(rng.choice(X)))
                continue
            r = rng.random() * total
            acc = 0.0
            chosen = X[-1]
            for x, w in zip(X, d2):
                acc += w
                if acc >= r:
                    chosen = x
                    break
            centroids.append(list(chosen))
        return centroids

    def _assign_clusters(self, X, centroids=None):
        centroids = self.centroids if centroids is None else centroids
        labels = []
        for x in X:
            dists = [self._sqdist(x, c) for c in centroids]
            labels.append(dists.index(min(dists)))
        return labels

    def _update_centroids(self, X, labels, rng):
        new_centroids = []
        for i in range(self.k):
            cluster_points = [X[j] for j in range(len(X)) if labels[j] == i]
            if cluster_points:
                new_centroids.append(
                    [sum(dim) / len(dim) for dim in zip(*cluster_points)]
                )
            else:
                # Re-seed an empty cluster with a random point.
                new_centroids.append(list(rng.choice(X)))
        return new_centroids

    def _compute_inertia(self, X, labels, centroids):
        return sum(self._sqdist(X[j], centroids[labels[j]]) for j in range(len(X)))

    def fit(self, X, y=None):
        X = utils.as_X(X)
        if self.k > len(X):
            raise InvalidParameterError(
                f"k={self.k} cannot exceed the number of samples ({len(X)})."
            )
        rng = random.Random(self.random_state)
        self.centroids = self._init_centroids(X, rng)

        it = 0
        for it in range(1, self.max_iters + 1):
            labels = self._assign_clusters(X, self.centroids)
            new_centroids = self._update_centroids(X, labels, rng)
            shift = max(
                self._distance(nc, c)
                for nc, c in zip(new_centroids, self.centroids)
            )
            if self.verbose:
                print(f"Iteration {it}: max centroid shift = {shift:.6g}")
                if self.mode == "student":
                    for idx, c in enumerate(new_centroids):
                        print(f"  Centroid {idx}: {c}")
            self.centroids = new_centroids
            if shift <= self.tol:
                if self.verbose:
                    print(f"Converged at iteration {it} "
                          f"(shift {shift:.6g} <= tol {self.tol}).")
                break

        self.labels_ = self._assign_clusters(X, self.centroids)
        self.inertia_ = self._compute_inertia(X, self.labels_, self.centroids)
        self.n_iter_ = it
        return self

    def predict(self, X):
        utils.check_fitted(self, "centroids")
        X = utils.as_X(X)
        return self._assign_clusters(X, self.centroids)

    def explain(self, x, mode='text'):
        utils.check_fitted(self, "centroids")
        label = self.predict([x])[0]
        centroid = self.centroids[label]
        if mode == 'pseudocode':
            conditions = [f"feature_{i} ~= {round(ci, 2)}" for i, ci in enumerate(centroid)]
            return "IF " + " AND ".join(conditions) + f" THEN cluster = {label}"
        return f"Point {x} assigned to cluster {label} based on proximity to centroid {centroid}"

    def explain_prediction(self, cluster_label):
        utils.check_fitted(self, "centroids")
        if 0 <= cluster_label < len(self.centroids):
            explanation = f"Typical features for cluster {cluster_label}:\n"
            explanation += "\n".join(
                f"  feature_{i} ~= {round(v, 2)}"
                for i, v in enumerate(self.centroids[cluster_label])
            )
            return explanation
        return f"Cluster {cluster_label} does not exist."

    def what_if(self, x, feature_index, new_value):
        utils.check_fitted(self, "centroids")
        original_label = self.predict([x])[0]
        new_x = list(x)
        new_x[feature_index] = new_value
        new_label = self.predict([new_x])[0]
        return {
            "original_input": x,
            "modified_input": new_x,
            "original_cluster": original_label,
            "new_cluster": new_label,
            "changed": original_label != new_label,
        }


class HierarchicalClustering(BaseClustering):
    def __init__(self, n_clusters=2, mode='default', verbose=False):
        if not isinstance(n_clusters, int) or n_clusters < 1:
            raise InvalidParameterError("n_clusters must be an int >= 1.")
        self.n_clusters = n_clusters
        self.labels_ = []
        self.clusters = None
        self.mode = mode
        self.verbose = verbose

    @staticmethod
    def _distance(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _merge_closest(self, clusters):
        min_dist = float('inf')
        best_pair = (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = self._distance(clusters[i][0], clusters[j][0])
                if d < min_dist:
                    min_dist = d
                    best_pair = (i, j)
        return best_pair

    def fit(self, X, y=None):
        X = utils.as_X(X)
        if self.n_clusters > len(X):
            raise InvalidParameterError(
                f"n_clusters={self.n_clusters} cannot exceed the number of "
                f"samples ({len(X)})."
            )
        clusters = [[x] for x in X]
        while len(clusters) > self.n_clusters:
            i, j = self._merge_closest(clusters)
            merged = clusters[i] + clusters[j]
            centroid = [sum(dim) / len(dim) for dim in zip(*merged)]
            clusters[i] = [centroid]
            del clusters[j]
            if self.verbose:
                print(f"Merged clusters {i} and {j}, remaining: {len(clusters)}")
        self.clusters = clusters
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        utils.check_fitted(self, "clusters")
        X = utils.as_X(X)
        labels = []
        for x in X:
            distances = [self._distance(x, cluster[0]) for cluster in self.clusters]
            labels.append(distances.index(min(distances)))
        return labels

    def explain(self, x, mode='text'):
        utils.check_fitted(self, "clusters")
        label = self.predict([x])[0]
        centroid = self.clusters[label][0]
        if mode == 'pseudocode':
            conditions = [f"feature_{i} ~= {round(ci, 2)}" for i, ci in enumerate(centroid)]
            return "IF " + " AND ".join(conditions) + f" THEN cluster = {label}"
        return f"Point {x} is closest to cluster {label} centroid {centroid}"

    def explain_prediction(self, cluster_label):
        utils.check_fitted(self, "clusters")
        if 0 <= cluster_label < len(self.clusters):
            centroid = self.clusters[cluster_label][0]
            return "\n".join(f"feature_{i} ~= {round(v, 2)}" for i, v in enumerate(centroid))
        return f"Cluster {cluster_label} does not exist."

    def what_if(self, x, feature_index, new_value):
        utils.check_fitted(self, "clusters")
        original_label = self.predict([x])[0]
        new_x = list(x)
        new_x[feature_index] = new_value
        new_label = self.predict([new_x])[0]
        return {
            "original_input": x,
            "modified_input": new_x,
            "original_cluster": original_label,
            "new_cluster": new_label,
            "changed": original_label != new_label,
        }


class DBSCAN(BaseClustering):
    def __init__(self, eps=0.5, min_samples=5, mode='default', verbose=False):
        if eps <= 0:
            raise InvalidParameterError("eps must be > 0.")
        if not isinstance(min_samples, int) or min_samples < 1:
            raise InvalidParameterError("min_samples must be an int >= 1.")
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = []
        self.mode = mode
        self.verbose = verbose

    @staticmethod
    def _distance(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def fit(self, X, y=None):
        X = utils.as_X(X)
        self._X = X
        labels = [-1] * len(X)
        cluster_id = 0
        for i in range(len(X)):
            if labels[i] != -1:
                continue
            neighbors = self._region_query(X, i)
            if len(neighbors) < self.min_samples:
                labels[i] = -1
            else:
                self._expand_cluster(X, labels, i, neighbors, cluster_id)
                cluster_id += 1
        self.labels_ = labels
        return self

    def _region_query(self, X, idx):
        neighbors = []
        for i in range(len(X)):
            if self._distance(X[idx], X[i]) <= self.eps:
                neighbors.append(i)
        return neighbors

    def _expand_cluster(self, X, labels, idx, neighbors, cluster_id):
        labels[idx] = cluster_id
        i = 0
        while i < len(neighbors):
            point_idx = neighbors[i]
            if labels[point_idx] == -1:
                labels[point_idx] = cluster_id
            elif labels[point_idx] == -1:
                labels[point_idx] = cluster_id
                more_neighbors = self._region_query(X, point_idx)
                if len(more_neighbors) >= self.min_samples:
                    neighbors.extend(more_neighbors)
            i += 1

    def predict(self, X):
        utils.check_fitted(self, "labels_")
        return self.labels_

    def explain(self, x, mode='text'):
        return "DBSCAN assigns based on density. Use .explain_prediction(cluster_id) for cluster insight."

    def explain_prediction(self, cluster_label):
        return (f"Cluster {cluster_label}: Formed from core points with density "
                f">= {self.min_samples} within radius {self.eps}.")

    def what_if(self, x, feature_index, new_value):
        return {
            "message": "DBSCAN is density-based. Changing one feature may or may "
                       "not affect cluster membership based on neighbors."
        }


# ----------------------------------------------------------------------------
# Choosing k: Elbow method
# ----------------------------------------------------------------------------
def elbow_method(X, k_range=range(1, 10), **kmeans_kwargs):
    """Run K-Means for several k and return ``[(k, inertia), ...]``.

    Plotting inertia vs. k typically shows an "elbow" where adding clusters
    stops yielding large gains. ``kmeans_kwargs`` are forwarded to ``KMeans``
    (e.g. ``random_state``, ``init``).
    """
    X = utils.as_X(X)
    results = []
    for k in k_range:
        if k > len(X):
            break
        model = KMeans(k=k, **kmeans_kwargs)
        model.fit(X)
        results.append((k, model.inertia_))
    return results


def recommend_k(X, k_range=range(1, 10), **kmeans_kwargs):
    """Suggest a value of k using the knee/elbow heuristic.

    Computes inertia across ``k_range`` (via :func:`elbow_method`), normalizes
    both axes to [0, 1], and returns the k whose point lies farthest from the
    straight line joining the first and last points (the "knee").
    """
    results = elbow_method(X, k_range=k_range, **kmeans_kwargs)
    if not results:
        return None
    if len(results) < 3:
        return results[0][0]

    ks = [r[0] for r in results]
    ys = [r[1] for r in results]
    kmin, kmax = min(ks), max(ks)
    ymin, ymax = min(ys), max(ys)

    def nx(k):
        return (k - kmin) / (kmax - kmin) if kmax > kmin else 0.0

    def ny(v):
        return (v - ymin) / (ymax - ymin) if ymax > ymin else 0.0

    x1, y1 = nx(ks[0]), ny(ys[0])
    x2, y2 = nx(ks[-1]), ny(ys[-1])
    denom = math.hypot(x2 - x1, y2 - y1)

    best_k, best_d = ks[0], -1.0
    for k, v in zip(ks, ys):
        px, py = nx(k), ny(v)
        num = abs((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1)
        d = num / denom if denom else 0.0
        if d > best_d:
            best_d, best_k = d, k
    return best_k
