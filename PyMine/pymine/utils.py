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

from .exceptions import DataValidationError, DimensionMismatchError, InvalidParameterError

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

def train_test_split(X, y, test_size=0.2):
    """
    Split dataset into training and testing subsets

    Args:
        X (list): Features
        y (list): Labels
        test_size (float): Proportion of test data

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    from random import shuffle
    data = list(zip(X, y))
    shuffle(data)
    split_idx = int(len(data) * (1 - test_size))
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
    """确保 X 和 y 的样本数一致"""
    n_x = len(X) if hasattr(X, '__len__') else len(list(X))
    n_y = len(y) if hasattr(y, '__len__') else len(list(y))
    if n_x != n_y:
        raise DimensionMismatchError(
            f"样本数量不匹配: X 有 {n_x} 个样本，y 有 {n_y} 个样本"
        )

def check_2d(X):
    """确保 X 是二维结构（支持列表和 numpy 数组）"""
    # numpy arrays have .ndim
    if hasattr(X, 'ndim'):
        if X.ndim < 2:
            raise DataValidationError("X 必须是二维结构")
        return
    if not all(isinstance(row, (list, tuple)) for row in X):
        raise DataValidationError("X 必须是二维列表或元组列表")

def check_numerical(X):
    """确保 X 中所有值为数值类型"""
    for i, row in enumerate(X):
        for j, val in enumerate(row):
            if not isinstance(val, (int, float)):
                raise DataValidationError(
                    f"特征值必须是数值类型，但在第 {i} 行第 {j} 列发现 {type(val).__name__}: {val}"
                )

def check_not_empty(X, name="数据集"):
    """确保数据集不为空"""
    if X is None:
        raise DataValidationError(f"{name} 不能为 None")
    if hasattr(X, '__len__') and len(X) == 0:
        raise DataValidationError(f"{name} 不能为空")

def check_fitted(model, method_name):
    """确保模型已训练"""
    from .exceptions import NotFittedError
    if not hasattr(model, '_fitted') or not model._fitted:
        raise NotFittedError(
            f"在调用 {method_name}() 之前，请先调用 fit() 训练模型"
        )

def validate_parameter(value, name, valid_range=None, valid_types=None):
    """通用参数校验"""
    if valid_types and not isinstance(value, valid_types):
        raise InvalidParameterError(
            f"参数 {name} 必须是 {valid_types} 类型，但收到 {type(value).__name__}"
        )
    if valid_range is not None:
        if value < valid_range[0] or value > valid_range[1]:
            raise InvalidParameterError(
                f"参数 {name} 必须在 {valid_range} 范围内，但收到 {value}"
            )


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
