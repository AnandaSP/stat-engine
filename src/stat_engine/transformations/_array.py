"""Validate and copy numerical array inputs.

Supported inputs for :mod:`stat_engine.transformations`:

- ``numpy.ndarray`` with floating or integer dtype, shape ``(n_samples,)`` or
  ``(n_samples, n_features)``
- One-dimensional ``list`` or ``tuple`` of real numbers (promoted to a single
  column)
- Two-dimensional ``list`` or ``tuple`` of rows, each row a sequence of reals

Object dtypes, strings, and ragged nested sequences are rejected. Inputs are
always copied before any algorithm reads them, so callers' buffers are not
mutated.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from stat_engine.core.errors import ValidationError

FloatArray = NDArray[np.float64]


def validate_numerical_array(
    data: object,
    *,
    ensure_finite: bool = True,
    min_samples: int | None = None,
) -> tuple[FloatArray, bool]:
    """Return a float64 copy with shape ``(n_samples, n_features)``.

    The second return value is ``True`` when the caller passed a one-dimensional
    sequence or vector.
    """
    if data is None:
        raise ValidationError("data is required", field="data")
    was_one_dimensional = False
    if isinstance(data, np.ndarray):
        array = _from_ndarray(data)
        was_one_dimensional = array.ndim == 1
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        array, was_one_dimensional = _from_sequence(data)
    else:
        raise ValidationError(
            "data must be a numpy array or a nested sequence of real numbers",
            field="data",
        )
    if array.ndim == 1:
        array = array.reshape(-1, 1)
        was_one_dimensional = True
    if array.ndim != 2:
        raise ValidationError(
            "data must have at most two dimensions",
            field="data",
        )
    if array.shape[0] == 0:
        raise ValidationError("data must contain at least one row", field="data")
    if array.shape[1] == 0:
        raise ValidationError("data must contain at least one feature", field="data")
    if min_samples is not None and array.shape[0] < min_samples:
        raise ValidationError(
            f"data must contain at least {min_samples} rows",
            field="data",
        )
    if ensure_finite and not np.all(np.isfinite(array)):
        raise ValidationError(
            "data must contain only finite real numbers",
            field="data",
        )
    return array, was_one_dimensional


def restore_output_shape(
    values: FloatArray,
    *,
    was_one_dimensional: bool,
) -> FloatArray:
    """Return ``values`` as a vector when the input was one-dimensional."""
    if was_one_dimensional:
        return values.reshape(-1)
    return values


def _from_ndarray(data: np.ndarray) -> FloatArray:
    if data.dtype == np.dtype(object):
        raise ValidationError("object arrays are not supported", field="data")
    try:
        return np.array(data, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            "data could not be converted to float64",
            field="data",
        ) from exc


def _from_sequence(data: Sequence[object]) -> tuple[FloatArray, bool]:
    if len(data) == 0:
        raise ValidationError("data must contain at least one row", field="data")
    first = data[0]
    if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
        rows: list[list[float]] = []
        width: int | None = None
        for row_index, row in enumerate(data):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                raise ValidationError(
                    "each row must be a sequence of real numbers",
                    field=f"data[{row_index}]",
                )
            numbers = [_as_float(value, field=f"data[{row_index}]") for value in row]
            if width is None:
                width = len(numbers)
            elif len(numbers) != width:
                raise ValidationError(
                    "rows must have the same number of columns",
                    field="data",
                )
            rows.append(numbers)
        return np.array(rows, dtype=np.float64), False
    numbers = [
        _as_float(value, field=f"data[{index}]") for index, value in enumerate(data)
    ]
    return np.array(numbers, dtype=np.float64), True


def _as_float(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a real number", field=field)
    number = float(value)
    if not np.isfinite(number):
        raise ValidationError(f"{field} must be finite", field=field)
    return number


def require_positive(value: object, *, field: str, exclusive: bool = False) -> float:
    number = _as_float(value, field=field)
    if exclusive:
        if number <= 0.0:
            raise ValidationError(f"{field} must be greater than 0", field=field)
    elif number < 0.0:
        raise ValidationError(f"{field} must be non-negative", field=field)
    return number
