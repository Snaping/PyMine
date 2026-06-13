"""Shared, dependency-free Iris loader for the PyMine test-suite.

Reads ``tests/Iris.csv`` with the standard-library ``csv`` module (no pandas).
The CSV columns are::

    Id, SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm, Species

The ``Id`` column is dropped; the four numeric columns form ``X`` and
``Species`` forms ``y``.
"""

import csv
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_IRIS_PATH = os.path.join(_HERE, "Iris.csv")

# Column layout of Iris.csv (0-based): Id, 4 features, Species.
_FEATURE_COLS = (1, 2, 3, 4)
_TARGET_COL = 5


def load_iris():
    """Return ``(X, y, feature_names)`` from ``tests/Iris.csv``.

    ``X`` is a list of 4-float rows, ``y`` a list of species strings, and
    ``feature_names`` the four feature column headers.
    """
    X, y = [], []
    with open(_IRIS_PATH, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if not row:
                continue
            X.append([float(row[i]) for i in _FEATURE_COLS])
            y.append(row[_TARGET_COL])
    feature_names = [header[i] for i in _FEATURE_COLS]
    return X, y, feature_names


def encode_labels(y):
    """Map string labels to stable integer codes (sorted class order)."""
    classes = sorted(set(y))
    mapping = {c: i for i, c in enumerate(classes)}
    return [mapping[v] for v in y]
