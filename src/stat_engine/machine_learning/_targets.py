"""Validate supervised learning targets."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from stat_engine.core.errors import ValidationError

FloatVector = NDArray[np.float64]


def validate_regression_target(
    y: object,
    *,
    n_samples: int,
) -> FloatVector:
    if y is None:
        raise ValidationError("y is required", field="y")
    if isinstance(y, np.ndarray):
        if y.ndim != 1:
            raise ValidationError("y must be one-dimensional", field="y")
        vector = np.asarray(y, dtype=np.float64)
    elif isinstance(y, Sequence) and not isinstance(y, (str, bytes)):
        vector = np.asarray(y, dtype=np.float64)
        if vector.ndim != 1:
            raise ValidationError("y must be one-dimensional", field="y")
    else:
        raise ValidationError(
            "y must be a one-dimensional sequence or array",
            field="y",
        )
    if len(vector) != n_samples:
        raise ValidationError(
            "X and y must have the same number of samples",
            field="y",
        )
    if len(vector) == 0:
        raise ValidationError("y must be non-empty", field="y")
    for index, value in enumerate(vector):
        if isinstance(value, (bool, np.bool_)):
            raise ValidationError(
                f"y[{index}] must be a real number",
                field=f"y[{index}]",
            )
        number = float(value)
        if not np.isfinite(number):
            raise ValidationError(
                f"y[{index}] must be finite",
                field=f"y[{index}]",
            )
    return vector


def validate_binary_classification_target(
    y: object,
    *,
    n_samples: int,
) -> np.ndarray:
    """Return integer labels in {0, 1}."""
    if y is None:
        raise ValidationError("y is required", field="y")
    if isinstance(y, np.ndarray):
        if y.ndim != 1:
            raise ValidationError("y must be one-dimensional", field="y")
        raw = y
    elif isinstance(y, Sequence) and not isinstance(y, (str, bytes)):
        raw = np.asarray(list(y))
        if raw.ndim != 1:
            raise ValidationError("y must be one-dimensional", field="y")
    else:
        raise ValidationError(
            "y must be a one-dimensional sequence or array",
            field="y",
        )
    if len(raw) != n_samples:
        raise ValidationError(
            "X and y must have the same number of samples",
            field="y",
        )
    if len(raw) == 0:
        raise ValidationError("y must be non-empty", field="y")
    labels = np.empty(len(raw), dtype=np.int64)
    classes: set[int] = set()
    for index, value in enumerate(raw):
        if value in (0, 1):
            label = int(value)
        elif value in (0.0, 1.0):
            label = int(value)
        else:
            raise ValidationError(
                f"y[{index}] must be 0 or 1",
                field=f"y[{index}]",
            )
        labels[index] = label
        classes.add(label)
    if len(classes) < 2:
        raise ValidationError(
            "y must contain both classes 0 and 1",
            field="y",
        )
    return labels