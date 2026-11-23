"""Algorithm interface.

Algorithms accept one input object and return one result object. The input
type is chosen by each algorithm, so this contract does not assume columns,
targets, fitted models, or predictions.

``run`` is the entry point. It validates the input, executes the algorithm,
and checks that the result identifies that algorithm. ``execute`` performs
the calculation and does not validate input again.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import ClassVar, Generic, TypeVar

from stat_engine.core.errors import StatEngineError
from stat_engine.core.results import AnalysisResult, StatisticalTestResult

InputT = TypeVar("InputT")
ResultT = TypeVar("ResultT", bound=AnalysisResult)


class Algorithm(ABC, Generic[InputT, ResultT]):
    """Base interface for every algorithm.

    Concrete subclasses define ``name``, ``validate``, and ``execute``.
    They do not inherit ``fit`` or ``predict``.
    """

    name: ClassVar[str]
    result_type: ClassVar[type[AnalysisResult]] = AnalysisResult

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if inspect.isabstract(cls):
            return
        if "name" not in cls.__dict__:
            raise TypeError(f"{cls.__name__} must define a name")
        name = cls.__dict__["name"]
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise TypeError(f"{cls.__name__}.name must be a non-empty string")

    @abstractmethod
    def validate(self, data: InputT) -> None:
        """Raise ``ValidationError`` when ``data`` cannot be analyzed."""

    @abstractmethod
    def execute(self, data: InputT) -> ResultT:
        """Return the analysis result for input that has already been validated."""

    def run(self, data: InputT) -> ResultT:
        """Validate ``data``, execute, and return the result."""
        self.validate(data)
        result = self.execute(data)
        expected = self.result_type
        if not isinstance(result, expected):
            got = type(result).__name__
            raise StatEngineError(
                f"{self.name} must return {expected.__name__}, got {got}"
            )
        if result.algorithm_name != self.name:
            raise StatEngineError(
                f"{self.name} returned a result named {result.algorithm_name!r}"
            )
        return result


class StatisticalAlgorithm(Algorithm[InputT, StatisticalTestResult], Generic[InputT]):
    """Algorithm whose result is a :class:`StatisticalTestResult`.

    Subclass it as ``StatisticalAlgorithm[InputT]``. Inferential fields on
    the result are optional. This class does not add a p-value, a confidence
    interval, or a target column to the interface.
    """

    result_type: ClassVar[type[AnalysisResult]] = StatisticalTestResult
