"""
PyMine Exception Hierarchy
--------------------------
A small, unified set of exceptions so callers can catch everything PyMine raises
with a single ``except PyMineError``. Each error type carries a clear, teaching-
oriented message describing what went wrong and how to fix it.

Hierarchy::

    PyMineError                 (base – catch this to handle any PyMine error)
    ├── DataValidationError     (malformed input data: empty, ragged, non-numeric)
    │   └── DimensionMismatchError  (shapes/lengths don't line up)
    ├── InvalidParameterError   (bad hyper-parameter, e.g. k <= 0)
    └── NotFittedError          (predict/explain called before fit)
"""


class PyMineError(Exception):
    """Base class for all errors raised by PyMine.

    Catch this to handle any error originating from the library::

        try:
            model.fit(X, y)
        except PyMineError as e:
            print("PyMine could not process the input:", e)
    """


class DataValidationError(PyMineError):
    """Raised when input data is malformed (empty, ragged, or non-numeric)."""


class DimensionMismatchError(DataValidationError):
    """Raised when array shapes or lengths are incompatible.

    For example, ``len(X) != len(y)`` or a sample whose feature count differs
    from what the model was trained on.
    """


class InvalidParameterError(PyMineError):
    """Raised when a hyper-parameter is outside its valid range.

    For example, ``KMeans(k=0)`` or ``DecisionTreeClassifier(max_depth=-1)``.
    """


class NotFittedError(PyMineError):
    """Raised when ``predict``/``explain`` is called before ``fit``."""


__all__ = [
    "PyMineError",
    "DataValidationError",
    "DimensionMismatchError",
    "InvalidParameterError",
    "NotFittedError",
]
