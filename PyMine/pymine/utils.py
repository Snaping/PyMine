"""
utils.py - PyMine Utility Module

This module contains helper functions and shared logic used across the PyMine library.
It includes mathematical computations, distance metrics, entropy/gini calculations,
logging utilities, data validation helpers, and other reusable components.

These utilities are intended to promote clean architecture, modularity, and clarity.
All functions are built with educational readability in mind.
"""

import math
from collections import Counter

from .exceptions import (
    DataValidationError,
    DimensionMismatchError,
    InvalidParameterError,
    NotFittedError,
)

# ================================
# MATHEMATICAL / INFORMATION THEORY FUNCTIONS
# ================================

def entropy(y):
    """
    Calculate the entropy of a list of labels.

    Args:
        y (list): Target class labels

    Returns:
        float: Entropy value
    """
    total = len(y)
    counts = Counter(y)
    return -sum((count / total) * math.log2(count / total)
               for count in counts.values() if count > 0)

def gini(y):
    """
    Calculate the Gini impurity of a list of labels.

    Args:
        y (list): Target class labels

    Returns:
        float: Gini impurity
    """
    total = len(y)
    counts = Counter(y)
    return 1.0 - sum((count / total) ** 2 for count in counts.values())


# ================================
# DISTANCE METRICS (For KNN and Clustering)
# ================================

def euclidean_distance(a, b):
    """Calculate Euclidean distance between two vectors"""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def manhattan_distance(a, b):
    """Calculate Manhattan (L1) distance between two vectors"""
    return sum(abs(x - y) for x, y in zip(a, b))

def minkowski_distance(a, b, p=3):
    """Calculate Minkowski distance between two vectors"""
    return sum(abs(x - y) ** p for x, y in zip(a, b)) ** (1 / p)

def cosine_distance(a, b):
    """Calculate Cosine distance between two vectors"""
    dot_product = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x ** 2 for x in a))
    mag_b = math.sqrt(sum(y ** 2 for y in b))
    if mag_a == 0 or mag_b == 0:
        return 1.0  # Maximum distance if either vector is zero
    cosine_sim = dot_product / (mag_a * mag_b)
    return 1 - cosine_sim


# ================================
# DATA SPLITTING & NORMALIZATION
# ================================

def train_test_split(X, y, test_size=0.2, shuffle=True, random_state=None):
    """
    Split dataset into training and testing subsets.

    Args:
        X (list): Features
        y (list): Labels
        test_size (float): Proportion of test data, in the open interval (0, 1)
        shuffle (bool): Whether to shuffle before splitting (default True)
        random_state (int | None): Seed for reproducible shuffling

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    import random

    check_consistent_lengths(X, y)
    if not 0.0 < test_size < 1.0:
        raise InvalidParameterError(
            f"test_size must be a float in the open interval (0, 1), got {test_size!r}."
        )

    data = list(zip(X, y))
    if shuffle:
        random.Random(random_state).shuffle(data)

    split_idx = int(len(data) * (1 - test_size))
    if split_idx == 0 or split_idx == len(data):
        raise InvalidParameterError(
            f"test_size={test_size} on {len(data)} samples leaves an empty "
            "train or test set. Choose a different test_size or provide more data."
        )

    train, test = data[:split_idx], data[split_idx:]
    X_train, y_train = zip(*train)
    X_test, y_test = zip(*test)
    return list(X_train), list(X_test), list(y_train), list(y_test)

def z_score_normalize(X):
    """
    Apply z-score normalization (standardization) to features

    Args:
        X (list of list): 2D array of features

    Returns:
        list of list: Normalized features
    """
    transposed = list(zip(*X))
    normalized = []
    for feature in transposed:
        mean = sum(feature) / len(feature)
        std = math.sqrt(sum((x - mean) ** 2 for x in feature) / len(feature))
        std = std if std > 0 else 1e-8
        normalized.append([(x - mean) / std for x in feature])
    return list(map(list, zip(*normalized)))


# ================================
# LOGGING / PRINT UTILITIES (Verbose Mode)
# ================================

def log_step(message, verbose=True):
    """
    Print a log message only if verbose mode is active

    Args:
        message (str): Message to print
        verbose (bool): Flag for logging
    """
    if verbose:
        print(f"[PyMine] {message}")


def print_ascii_tree(node, depth=0):
    """
    Recursively print a decision tree using ASCII formatting.
    Used for visualizing trees in the terminal.
    """
    indent = "  " * depth
    if hasattr(node, 'value') and node.value is not None:
        print(f"{indent}Predict: {node.value}")
    else:
        print(f"{indent}Feature {node.feature} <= {node.threshold:.4f}")
        print_ascii_tree(node.left, depth + 1)
        print(f"{indent}Feature {node.feature} > {node.threshold:.4f}")
        print_ascii_tree(node.right, depth + 1)


# ================================
# VALIDATION / SANITY CHECK HELPERS
# ================================

def check_consistent_lengths(X, y):
    """Ensure X and y contain the same number of samples."""
    if len(X) != len(y):
        raise DimensionMismatchError(
            f"X and y have mismatched lengths: {len(X)} samples in X but "
            f"{len(y)} labels in y."
        )

def check_not_empty(X):
    """Ensure X contains at least one sample."""
    if X is None or len(X) == 0:
        raise DataValidationError(
            "Input data is empty; expected at least one sample."
        )

def check_2d(X):
    """Ensure X is a sequence of rows (list/tuple of list/tuple)."""
    if not all(isinstance(row, (list, tuple)) for row in X):
        raise DataValidationError(
            "X must be 2D: a list of rows, where each row is a list or tuple "
            "of feature values."
        )

def check_rectangular(X):
    """Ensure every row in X has the same number of features."""
    if len(X) == 0:
        return
    width = len(X[0])
    for i, row in enumerate(X):
        if len(row) != width:
            raise DimensionMismatchError(
                f"All rows in X must have the same number of features; "
                f"row 0 has {width} but row {i} has {len(row)}."
            )

def check_numerical(X):
    """Ensure every value in X is an int or float (booleans allowed)."""
    for i, row in enumerate(X):
        for j, val in enumerate(row):
            if not isinstance(val, (int, float)):
                raise DataValidationError(
                    f"All feature values must be numeric, but X[{i}][{j}] is "
                    f"{val!r} ({type(val).__name__})."
                )

def check_feature_count(x, n_features):
    """Ensure a single sample x has the expected number of features."""
    if len(x) != n_features:
        raise DimensionMismatchError(
            f"Expected {n_features} features per sample but got {len(x)}."
        )

def check_fitted(estimator, attrs):
    """Raise NotFittedError unless every named attribute is set and non-empty.

    Args:
        estimator: the model instance to check.
        attrs (str | list[str]): attribute name(s) that ``fit`` populates.
    """
    if isinstance(attrs, str):
        attrs = [attrs]
    for a in attrs:
        val = getattr(estimator, a, None)
        if val is None or (hasattr(val, "__len__") and len(val) == 0):
            raise NotFittedError(
                f"This {type(estimator).__name__} instance is not fitted yet. "
                "Call 'fit' with training data before using this method."
            )


def _is_dataset(obj):
    """Duck-typed check for a Dataset, with a lazy import to avoid cycles."""
    try:
        from .dataset import Dataset
    except Exception:
        return False
    return isinstance(obj, Dataset)


def as_X_y(data, y=None, validate=True, numeric=True):
    """Coerce supervised input into ``(X, y)`` lists.

    Accepts either a :class:`~pymine.dataset.Dataset` (features/labels are read
    from it) or a raw 2D ``X`` plus separate ``y``. This is the single entry
    point estimators use so they transparently support both calling styles.

    Args:
        data: a Dataset, or a 2D list/tuple of feature rows.
        y: labels, used only when ``data`` is not a Dataset.
        validate (bool): run structural checks (default True).
        numeric (bool): also require feature values to be numeric (default
            True). Pass ``False`` for algorithms that accept categorical
            features, e.g. Naive Bayes.

    Returns:
        tuple: ``(X, y)`` as plain lists (``y`` may be ``None`` for unlabeled).
    """
    if _is_dataset(data):
        X, y = data.X, data.y
    else:
        X = data
    if validate:
        check_not_empty(X)
        check_2d(X)
        check_rectangular(X)
        if numeric:
            check_numerical(X)
        if y is not None:
            check_consistent_lengths(X, y)
    return X, y


def as_X(data, validate=True, numeric=True):
    """Coerce unsupervised/prediction input into an ``X`` list.

    Accepts a :class:`~pymine.dataset.Dataset` or a raw 2D list and returns the
    feature matrix as a plain list of rows. See :func:`as_X_y` for ``numeric``.
    """
    X, _ = as_X_y(data, None, validate=validate, numeric=numeric)
    return X


# ================================
# EXPLAINABILITY HELPERS
# ================================

def format_explanation_dict(d):
    """
    Nicely formats an explanation dictionary into a readable string.
    Useful for .explain(x) methods.
    """
    return "\n".join(f"{k}: {v}" for k, v in d.items())


# ================================
# END OF UTILS MODULE
# ================================
