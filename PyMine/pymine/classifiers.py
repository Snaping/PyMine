"""
PyMine Classifiers Module
--------------------------
Interpretable, educational-first classifiers with explainability, teaching-mode
verbosity, what-if analysis, and pseudocode insights.

Included Models:
- DecisionTreeClassifier   (pre-pruning + gain-ratio splitting)
- NaiveBayesClassifier     (pure-Python, Laplace smoothing)
- LogisticRegressionClassifier
- KNNClassifier

Core Features:
- BaseClassifier interface
- .explain(x), .explain_prediction(y), .what_if(x, changes)
- Teaching mode for verbose step-by-step insights
- Every estimator accepts either a Dataset or raw (X, y) lists.
- No NumPy required.
"""

import math
from collections import Counter

from . import utils
from .exceptions import InvalidParameterError


class BaseClassifier:
    def fit(self, X, y=None): raise NotImplementedError
    def predict(self, X): raise NotImplementedError
    def predict_proba(self, X): raise NotImplementedError

    def score(self, X, y=None):
        X, y = utils.as_X_y(X, y, numeric=False)
        if y is None:
            raise InvalidParameterError(
                "score() requires labels: pass y, or a Dataset that has a target."
            )
        preds = self.predict(X)
        return sum(p == t for p, t in zip(preds, y)) / len(y)

    def explain(self, x, **kwargs): raise NotImplementedError
    def explain_prediction(self, y): raise NotImplementedError

    def what_if(self, x_dict, changes_dict):
        """What-if analysis by modifying features in a sparse dict input.

        Accepts: x_dict = {feature_idx: value}, changes_dict = {feature_idx: new_value}
        Returns the prediction before and after the change.
        """
        utils.check_fitted(self, "n_features")
        x = [0] * self.n_features
        for idx, val in x_dict.items():
            x[idx] = val
        x_changed = x.copy()
        for idx, val in changes_dict.items():
            x_changed[idx] = val

        original = self.predict([x])[0]
        changed = self.predict([x_changed])[0]
        return {
            "original_input": x,
            "changed_input": x_changed,
            "original_prediction": original,
            "new_prediction": changed,
            "changed": original != changed,
        }


# ----------------------
# DECISION TREE CLASSIFIER
# ----------------------
class TreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self):
        return self.value is not None


class DecisionTreeClassifier(BaseClassifier):
    """A binary decision tree with pre-pruning and gain-ratio splitting.

    Args:
        max_depth (int | None): maximum tree depth; ``None`` for unlimited.
        min_samples_split (int): minimum samples a node must have to be split
            (>= 2). Nodes with fewer samples become leaves.
        min_samples_leaf (int): minimum samples required in EACH child for a
            split to be accepted (>= 1). Reduces overfitting to tiny partitions.
        criterion (str): ``'gain_ratio'`` (default) normalizes information gain
            by the split's intrinsic value, reducing the bias toward features
            with many distinct values. ``'info_gain'`` uses raw information gain.
        mode (str | None): ``'student'`` prints the path taken during predict.
    """

    def __init__(self, max_depth=5, min_samples_split=2, min_samples_leaf=1,
                 criterion="gain_ratio", mode=None):
        if max_depth is not None and (not isinstance(max_depth, int) or max_depth < 1):
            raise InvalidParameterError("max_depth must be None or an int >= 1.")
        if not isinstance(min_samples_split, int) or min_samples_split < 2:
            raise InvalidParameterError("min_samples_split must be an int >= 2.")
        if not isinstance(min_samples_leaf, int) or min_samples_leaf < 1:
            raise InvalidParameterError("min_samples_leaf must be an int >= 1.")
        if criterion not in ("gain_ratio", "info_gain"):
            raise InvalidParameterError(
                "criterion must be 'gain_ratio' or 'info_gain'."
            )
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.mode = mode
        self.root = None

    # --- impurity / split scoring ---
    @staticmethod
    def _entropy(labels):
        total = len(labels)
        if total == 0:
            return 0.0
        counts = Counter(labels)
        return -sum((c / total) * math.log2(c / total) for c in counts.values())

    def _split_score(self, parent, left, right):
        """Information gain, optionally normalized into a gain ratio."""
        n = len(parent)
        info_gain = self._entropy(parent) - (
            len(left) / n * self._entropy(left)
            + len(right) / n * self._entropy(right)
        )
        if self.criterion == "info_gain":
            return info_gain
        # gain ratio: divide by the split's intrinsic information (split info)
        split_info = 0.0
        for part in (left, right):
            if part:
                p = len(part) / n
                split_info -= p * math.log2(p)
        if split_info == 0.0:
            return 0.0
        return info_gain / split_info

    def _best_split(self, indices):
        """Find the (feature, threshold) maximizing the split score.

        Operates over index subsets of ``self._X`` / ``self._y`` to avoid
        copying full rows at every level of the recursion.
        """
        best_score, best_feat, best_thresh = 0.0, None, None
        labels = [self._y[i] for i in indices]
        for feat in range(self.n_features):
            thresholds = set(self._X[i][feat] for i in indices)
            for t in thresholds:
                left, right = [], []
                for i in indices:
                    (left if self._X[i][feat] <= t else right).append(i)
                if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                    continue
                score = self._split_score(
                    labels,
                    [self._y[i] for i in left],
                    [self._y[i] for i in right],
                )
                if score > best_score:
                    best_score, best_feat, best_thresh = score, feat, t
        return best_feat, best_thresh

    @staticmethod
    def _majority(labels):
        return Counter(labels).most_common(1)[0][0]

    def _build(self, indices, depth):
        labels = [self._y[i] for i in indices]
        # Stopping conditions (pre-pruning):
        if len(set(labels)) == 1:
            return TreeNode(value=labels[0])
        if self.max_depth is not None and depth >= self.max_depth:
            return TreeNode(value=self._majority(labels))
        if len(indices) < self.min_samples_split:
            return TreeNode(value=self._majority(labels))

        feat, thresh = self._best_split(indices)
        if feat is None:
            return TreeNode(value=self._majority(labels))

        left = [i for i in indices if self._X[i][feat] <= thresh]
        right = [i for i in indices if self._X[i][feat] > thresh]
        return TreeNode(
            feat, thresh,
            self._build(left, depth + 1),
            self._build(right, depth + 1),
        )

    def fit(self, X, y=None):
        X, y = utils.as_X_y(X, y)
        if y is None:
            raise InvalidParameterError("DecisionTreeClassifier.fit requires labels y.")
        self._X = X
        self._y = y
        self.n_features = len(X[0])
        self.classes = sorted(set(y), key=lambda v: str(v))
        self.root = self._build(list(range(len(X))), 0)
        return self

    def _predict_node(self, x, node):
        if node.is_leaf():
            return node.value
        if self.mode == "student":
            side = "left" if x[node.feature] <= node.threshold else "right"
            print(f"If feature[{node.feature}] <= {node.threshold} -> {side}")
        nxt = node.left if x[node.feature] <= node.threshold else node.right
        return self._predict_node(x, nxt)

    def predict(self, X):
        utils.check_fitted(self, "root")
        X = utils.as_X(X)
        if len(X[0]) != self.n_features:
            from .exceptions import DimensionMismatchError
            raise DimensionMismatchError(
                f"Model was trained on {self.n_features} features but received "
                f"{len(X[0])}."
            )
        return [self._predict_node(x, self.root) for x in X]

    def explain(self, x, mode="logic"):
        utils.check_fitted(self, "root")
        node = self.root
        explanation = []
        while not node.is_leaf():
            if mode == "pseudocode":
                explanation.append(
                    f"If feature[{node.feature}] <= {node.threshold} -> go left"
                )
            else:
                explanation.append((node.feature, node.threshold, x[node.feature]))
            node = node.left if x[node.feature] <= node.threshold else node.right
        explanation.append(f"Predict: {node.value}")
        return explanation

    def explain_prediction(self, y_hat):
        utils.check_fitted(self, "root")
        result = []

        def trace(node, path):
            if node.is_leaf():
                if node.value == y_hat:
                    result.append(path[:])
                return
            path.append((node.feature, node.threshold, "left"))
            trace(node.left, path)
            path.pop()
            path.append((node.feature, node.threshold, "right"))
            trace(node.right, path)
            path.pop()

        trace(self.root, [])
        return result


# ----------------------
# NAIVE BAYES CLASSIFIER
# ----------------------
class NaiveBayesClassifier(BaseClassifier):
    """Categorical Naive Bayes with Laplace smoothing (pure Python)."""

    def __init__(self, alpha=1.0):
        if alpha < 0:
            raise InvalidParameterError("alpha (Laplace smoothing) must be >= 0.")
        self.alpha = alpha

    def fit(self, X, y=None):
        X, y = utils.as_X_y(X, y, numeric=False)
        if y is None:
            raise InvalidParameterError("NaiveBayesClassifier.fit requires labels y.")
        n = len(y)
        self.n_features = len(X[0])
        self.classes = sorted(set(y), key=lambda v: str(v))

        class_counts = Counter(y)
        self.class_probs = {c: class_counts[c] / n for c in self.classes}

        # All distinct values seen per feature (for the smoothing denominator).
        self.feature_values = [
            set(row[f] for row in X) for f in range(self.n_features)
        ]

        self.feature_probs = {}
        for c in self.classes:
            self.feature_probs[c] = {}
            rows_c = [X[i] for i in range(n) if y[i] == c]
            total_c = len(rows_c)
            for f in range(self.n_features):
                col_counts = Counter(row[f] for row in rows_c)
                n_vals = len(self.feature_values[f])
                denom = total_c + self.alpha * n_vals
                self.feature_probs[c][f] = {
                    val: (col_counts.get(val, 0) + self.alpha) / denom
                    for val in self.feature_values[f]
                }
        return self

    def _predict_one(self, x):
        scores = {}
        for c in self.classes:
            prob = self.class_probs[c]
            for f, val in enumerate(x):
                prob *= self.feature_probs[c][f].get(val, 1e-6)
            scores[c] = prob
        return max(scores, key=scores.get)

    def predict(self, X):
        utils.check_fitted(self, "feature_probs")
        X = utils.as_X(X, numeric=False)
        return [self._predict_one(x) for x in X]

    def explain(self, x):
        utils.check_fitted(self, "feature_probs")
        explanation = {}
        for c in self.classes:
            probs = [self.feature_probs[c][f].get(val, 1e-6) for f, val in enumerate(x)]
            explanation[c] = (self.class_probs[c], probs)
        return explanation

    def explain_prediction(self, y_hat):
        return (
            f"Typical feature values leading to '{y_hat}' would have high "
            "conditional probabilities for that class."
        )


# ----------------------
# LOGISTIC REGRESSION CLASSIFIER
# ----------------------
class LogisticRegressionClassifier(BaseClassifier):
    def __init__(self, lr=0.1, epochs=100):
        if lr <= 0:
            raise InvalidParameterError("lr (learning rate) must be > 0.")
        if not isinstance(epochs, int) or epochs < 1:
            raise InvalidParameterError("epochs must be an int >= 1.")
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y=None):
        X, y = utils.as_X_y(X, y)
        if y is None:
            raise InvalidParameterError("LogisticRegressionClassifier.fit requires labels y.")
        self.n_features = len(X[0])
        self.weights = [0.0] * (self.n_features + 1)  # bias + features
        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                pred = self._sigmoid(self._linear(xi))
                error = yi - pred
                self.weights[0] += self.lr * error  # bias
                for j in range(len(xi)):
                    self.weights[j + 1] += self.lr * error * xi[j]
        return self

    def _linear(self, x):
        return self.weights[0] + sum(w * xj for w, xj in zip(self.weights[1:], x))

    @staticmethod
    def _sigmoid(z):
        # Clamp to avoid math.exp overflow on extreme inputs.
        if z < -60:
            return 0.0
        if z > 60:
            return 1.0
        return 1 / (1 + math.exp(-z))

    def predict(self, X):
        utils.check_fitted(self, "weights")
        X = utils.as_X(X)
        return [int(self._sigmoid(self._linear(x)) >= 0.5) for x in X]

    def explain(self, x):
        utils.check_fitted(self, "weights")
        z = self._linear(x)
        return ({f"w{i}": w for i, w in enumerate(self.weights)},
                f"z = {z:.4f} -> sigmoid = {self._sigmoid(z):.4f}")

    def explain_prediction(self, y_hat):
        return (
            f"Prediction of {y_hat} typically occurs when the linear combination "
            f"w.x {'>' if y_hat == 1 else '<'} 0"
        )


# ----------------------
# K-NEAREST NEIGHBORS
# ----------------------
class KNNClassifier(BaseClassifier):
    def __init__(self, k=3):
        if not isinstance(k, int) or k < 1:
            raise InvalidParameterError("k must be an int >= 1.")
        self.k = k

    def fit(self, X, y=None):
        X, y = utils.as_X_y(X, y)
        if y is None:
            raise InvalidParameterError("KNNClassifier.fit requires labels y.")
        self.X_train = X
        self.y_train = y
        self.n_features = len(X[0])
        return self

    def predict(self, X):
        utils.check_fitted(self, "X_train")
        X = utils.as_X(X)
        return [self._predict_one(x) for x in X]

    def _predict_one(self, x):
        dists = [(self._euclidean(x, xt), y) for xt, y in zip(self.X_train, self.y_train)]
        top_k = sorted(dists, key=lambda d: d[0])[:self.k]
        labels = [y for _, y in top_k]
        return Counter(labels).most_common(1)[0][0]

    @staticmethod
    def _euclidean(a, b):
        return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))

    def explain(self, x):
        utils.check_fitted(self, "X_train")
        dists = [(self._euclidean(x, xt), y) for xt, y in zip(self.X_train, self.y_train)]
        return sorted(dists, key=lambda d: d[0])[:self.k]

    def explain_prediction(self, y_hat):
        return f"Class '{y_hat}' is chosen by majority among the closest {self.k} neighbors."
