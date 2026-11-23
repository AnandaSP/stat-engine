"""Tests for the algorithm interface."""

import pytest

from stat_engine.core import (
    Algorithm,
    AnalysisResult,
    StatEngineError,
    StatisticalAlgorithm,
    StatisticalTestResult,
    ValidationError,
)


class _RecordCount(Algorithm[int, AnalysisResult]):
    name = "record_count"
    executed = False

    def validate(self, data: int) -> None:
        if isinstance(data, bool) or not isinstance(data, int) or data < 0:
            raise ValidationError(
                "record count must be a non-negative integer",
                field="data",
            )

    def execute(self, data: int) -> AnalysisResult:
        self.executed = True
        return AnalysisResult(algorithm_name=self.name, metadata={"count": data})


class _LabeledTest(StatisticalAlgorithm[int]):
    name = "labeled_test"

    def validate(self, data: int) -> None:
        if data < 2:
            raise ValidationError(
                "at least two observations are required",
                field="data",
            )

    def execute(self, data: int) -> StatisticalTestResult:
        return StatisticalTestResult(
            algorithm_name=self.name,
            statistic=float(data),
            sample_size=data,
        )


class _Mislabeled(Algorithm[int, AnalysisResult]):
    name = "mislabeled"

    def validate(self, data: int) -> None:
        return None

    def execute(self, data: int) -> AnalysisResult:
        return AnalysisResult(algorithm_name="other")


class _WrongResultType(StatisticalAlgorithm[int]):
    name = "wrong_result_type"

    def validate(self, data: int) -> None:
        return None

    def execute(self, data: int) -> StatisticalTestResult:
        result: AnalysisResult = AnalysisResult(algorithm_name=self.name)
        return result  # type: ignore[return-value]


def test_run_validates_then_executes() -> None:
    algorithm = _RecordCount()

    result = algorithm.run(3)

    assert algorithm.executed is True
    expected = AnalysisResult(algorithm_name="record_count", metadata={"count": 3})
    assert result == expected
    assert result.algorithm_name == algorithm.name


def test_run_does_not_execute_invalid_input() -> None:
    algorithm = _RecordCount()

    with pytest.raises(ValidationError, match="non-negative") as error:
        algorithm.run(-1)

    assert error.value.field == "data"
    assert algorithm.executed is False


def test_statistical_algorithm_returns_a_test_result() -> None:
    result = _LabeledTest().run(4)

    assert isinstance(result, StatisticalTestResult)
    assert result.statistic == 4.0
    assert result.p_value is None
    assert result.sample_size == 4


def test_run_rejects_a_result_with_another_algorithm_name() -> None:
    with pytest.raises(StatEngineError, match="returned a result named 'other'"):
        _Mislabeled().run(1)


def test_statistical_algorithm_rejects_a_generic_result() -> None:
    with pytest.raises(StatEngineError, match="StatisticalTestResult"):
        _WrongResultType().run(1)


def test_concrete_algorithm_must_define_its_own_name() -> None:
    with pytest.raises(TypeError, match="must define a name"):

        class _MissingName(Algorithm[int, AnalysisResult]):
            def validate(self, data: int) -> None:
                return None

            def execute(self, data: int) -> AnalysisResult:
                return AnalysisResult(algorithm_name="missing")

    with pytest.raises(TypeError, match="non-empty"):

        class _BlankName(Algorithm[int, AnalysisResult]):
            name = " "

            def validate(self, data: int) -> None:
                return None

            def execute(self, data: int) -> AnalysisResult:
                return AnalysisResult(algorithm_name="blank")


def test_base_classes_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        Algorithm()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        StatisticalAlgorithm()  # type: ignore[abstract]
