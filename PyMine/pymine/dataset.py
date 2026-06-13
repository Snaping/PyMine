"""
PyMine Dataset
--------------
A single, pure-Python container that unifies how every PyMine algorithm receives
data. It wraps a feature matrix (list of rows) and an optional target vector, and
adds the conveniences students expect:

- column access by name        ``ds["sepal_length"]``
- column subset                ``ds[["a", "b"]]`` -> sub-Dataset
- row access / slicing         ``ds[0]`` -> row, ``ds[10:20]`` -> sub-Dataset
- reproducible train/test split ``ds.train_test_split(random_state=0)``
- standardize / normalize      ``ds.standardize()`` / ``ds.normalize()``
- optional NumPy interop       ``ds.to_numpy()`` / ``Dataset.from_numpy(arr)``

NumPy is **not** required. It is imported lazily, only inside ``to_numpy`` /
``from_numpy``, so the rest of PyMine stays dependency-free.
"""

from . import utils
from .exceptions import (
    DataValidationError,
    DimensionMismatchError,
    InvalidParameterError,
    PyMineError,
)


class Dataset:
    """A feature matrix plus optional labels, with named columns.

    Args:
        data: a 2D structure (list/tuple of rows; each row a list/tuple).
        target: optional labels, one per row.
        feature_names: optional column names; auto-generated as
            ``feature_0 ... feature_{n-1}`` when omitted. Must be unique.
        target_name: name used to refer to the label column (default
            ``"target"``); enables ``ds[target_name]``.

    Note:
        Feature values are **not** required to be numeric (categorical features
        are valid for Naive Bayes / Apriori). Numeric content is only required
        by ``standardize`` / ``normalize``.
    """

    def __init__(self, data, target=None, feature_names=None, target_name="target"):
        utils.check_not_empty(data)
        utils.check_2d(data)
        utils.check_rectangular(data)

        self._X = [list(row) for row in data]
        n_features = len(self._X[0])

        if target is not None:
            target = list(target)
            utils.check_consistent_lengths(self._X, target)
        self._y = target

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        else:
            feature_names = list(feature_names)
            if len(feature_names) != n_features:
                raise DimensionMismatchError(
                    f"feature_names has {len(feature_names)} entries but the data "
                    f"has {n_features} columns."
                )
            if len(set(feature_names)) != len(feature_names):
                raise DataValidationError("feature_names must be unique.")
        self.feature_names = feature_names
        self.target_name = target_name

    # ------------------------------------------------------------------ basics
    @property
    def X(self):
        """The feature matrix as a list of rows."""
        return self._X

    @property
    def y(self):
        """The target vector (or ``None`` if the dataset is unlabeled)."""
        return self._y

    @property
    def n_samples(self):
        return len(self._X)

    @property
    def n_features(self):
        return len(self._X[0])

    @property
    def shape(self):
        """``(n_samples, n_features)``."""
        return (self.n_samples, self.n_features)

    @property
    def columns(self):
        return list(self.feature_names)

    def __len__(self):
        return self.n_samples

    def __repr__(self):
        return (
            f"Dataset(n_samples={self.n_samples}, n_features={self.n_features}, "
            f"features={self.feature_names}, has_target={self._y is not None})"
        )

    def head(self, n=5):
        """Return the first ``n`` feature rows (for quick inspection)."""
        return [list(row) for row in self._X[:n]]

    def to_list(self):
        """Return a copy of the feature matrix as a list of lists."""
        return [list(row) for row in self._X]

    # ----------------------------------------------------------------- indexing
    def __getitem__(self, key):
        if isinstance(key, str):
            return self._column(key)
        if isinstance(key, slice):
            return self._select_rows(range(*key.indices(self.n_samples)))
        if isinstance(key, int):
            if not -self.n_samples <= key < self.n_samples:
                raise IndexError(
                    f"Row index {key} out of range for {self.n_samples} samples."
                )
            return list(self._X[key])
        if isinstance(key, (list, tuple)):
            if len(key) == 0:
                raise DataValidationError("Index list is empty.")
            if all(isinstance(k, str) for k in key):
                return self._select_columns(key)
            if all(isinstance(k, int) for k in key):
                return self._select_rows(key)
            raise DataValidationError(
                "List index must be all strings (select columns) or all "
                "integers (select rows)."
            )
        raise TypeError(
            f"Invalid index type {type(key).__name__}; use str/list[str] for "
            "columns or int/slice/list[int] for rows."
        )

    def _column(self, name):
        if self._y is not None and name == self.target_name:
            return list(self._y)
        if name not in self.feature_names:
            raise DataValidationError(
                f"Unknown column {name!r}. Available columns: {self.feature_names}"
                + (f" (+ target {self.target_name!r})" if self._y is not None else "")
            )
        idx = self.feature_names.index(name)
        return [row[idx] for row in self._X]

    def _select_columns(self, names):
        idxs = []
        for n in names:
            if n not in self.feature_names:
                raise DataValidationError(
                    f"Unknown column {n!r}. Available columns: {self.feature_names}"
                )
            idxs.append(self.feature_names.index(n))
        new_X = [[row[i] for i in idxs] for row in self._X]
        return Dataset(
            new_X,
            target=self._y,
            feature_names=[self.feature_names[i] for i in idxs],
            target_name=self.target_name,
        )

    def _select_rows(self, indices):
        idxs = list(indices)
        new_X = [list(self._X[i]) for i in idxs]
        new_y = [self._y[i] for i in idxs] if self._y is not None else None
        return Dataset(
            new_X,
            target=new_y,
            feature_names=self.feature_names,
            target_name=self.target_name,
        )

    # --------------------------------------------------------------- splitting
    def train_test_split(self, test_size=0.2, shuffle=True, random_state=None,
                         stratify=False):
        """Split into ``(train_dataset, test_dataset)``.

        Args:
            test_size (float): fraction held out for the test set, in (0, 1).
            shuffle (bool): shuffle row order before splitting.
            random_state (int | None): seed for reproducible shuffling.
            stratify (bool): preserve the per-class label proportions
                (requires a target vector).
        """
        import random

        if not 0.0 < test_size < 1.0:
            raise InvalidParameterError(
                f"test_size must be in the open interval (0, 1), got {test_size!r}."
            )
        n = self.n_samples
        rng = random.Random(random_state)

        if stratify:
            if self._y is None:
                raise InvalidParameterError(
                    "stratify=True requires the dataset to have target labels."
                )
            from collections import defaultdict

            groups = defaultdict(list)
            for i in range(n):
                groups[self._y[i]].append(i)
            train_idx, test_idx = [], []
            for label in sorted(groups, key=lambda v: str(v)):
                idxs = groups[label]
                if shuffle:
                    rng.shuffle(idxs)
                cut = int(len(idxs) * (1 - test_size))
                train_idx.extend(idxs[:cut])
                test_idx.extend(idxs[cut:])
            if shuffle:
                rng.shuffle(train_idx)
                rng.shuffle(test_idx)
        else:
            indices = list(range(n))
            if shuffle:
                rng.shuffle(indices)
            cut = int(n * (1 - test_size))
            train_idx, test_idx = indices[:cut], indices[cut:]

        if not train_idx or not test_idx:
            raise InvalidParameterError(
                f"test_size={test_size} on {n} samples leaves an empty train or "
                "test set. Choose a different test_size or provide more data."
            )
        return self._select_rows(train_idx), self._select_rows(test_idx)

    # --------------------------------------------------------- preprocessing
    def standardize(self):
        """Return a new Dataset with z-score standardized features.

        Reuses :class:`pymine.preprocessing.ZScoreScaler`.
        """
        from .preprocessing import ZScoreScaler

        utils.check_numerical(self._X)
        scaler = ZScoreScaler()
        new_X = scaler.fit_transform(self._X)
        return Dataset(
            new_X, target=self._y,
            feature_names=self.feature_names, target_name=self.target_name,
        )

    def normalize(self):
        """Return a new Dataset with min-max [0, 1] normalized features.

        Reuses :class:`pymine.preprocessing.MinMaxScaler`.
        """
        from .preprocessing import MinMaxScaler

        utils.check_numerical(self._X)
        scaler = MinMaxScaler()
        new_X = scaler.fit_transform(self._X)
        return Dataset(
            new_X, target=self._y,
            feature_names=self.feature_names, target_name=self.target_name,
        )

    # -------------------------------------------------------------- interop
    def to_numpy(self, return_target=False):
        """Convert features to a NumPy array (NumPy imported lazily).

        Args:
            return_target (bool): if True, return ``(X_array, y_array)``.

        Raises:
            PyMineError: if NumPy is not installed.
        """
        np = _require_numpy()
        X = np.array(self._X)
        if return_target:
            y = np.array(self._y) if self._y is not None else None
            return X, y
        return X

    @classmethod
    def from_numpy(cls, array, target=None, feature_names=None,
                   target_name="target"):
        """Build a Dataset from a NumPy array (NumPy imported lazily).

        Raises:
            PyMineError: if NumPy is not installed.
        """
        np = _require_numpy()
        data = np.asarray(array).tolist()
        tgt = np.asarray(target).tolist() if target is not None else None
        return cls(data, target=tgt, feature_names=feature_names,
                   target_name=target_name)


def _require_numpy():
    try:
        import numpy as np
    except ImportError as e:  # pragma: no cover - depends on environment
        raise PyMineError(
            "NumPy is required for this operation. Install it with "
            "`pip install numpy`. PyMine's core algorithms run without NumPy."
        ) from e
    return np


__all__ = ["Dataset"]
