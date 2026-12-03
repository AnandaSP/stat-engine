"""Unified facade for meta-learners and forest-based CATE estimation."""

from __future__ import annotations

from enum import Enum

from stat_engine.causal.propensity._propensity import PropensityCausalData
from stat_engine.causal_ml._causal_ml import parse_propensity_causal_data
from stat_engine.causal_ml.causal_forest import CausalForest
from stat_engine.causal_ml.dr_learner import DRLearner
from stat_engine.causal_ml.s_learner import SLearner
from stat_engine.causal_ml.t_learner import TLearner
from stat_engine.causal_ml.uplift_model import UpliftModel
from stat_engine.causal_ml.x_learner import XLearner
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class CausalMlMethod(str, Enum):
    """Implemented causal ML estimators."""

    S_LEARNER = "s_learner"
    T_LEARNER = "t_learner"
    X_LEARNER = "x_learner"
    DR_LEARNER = "dr_learner"
    CAUSAL_FOREST = "causal_forest"
    UPLIFT = "uplift_model"


class TreatmentEffectEstimator(Algorithm[PropensityCausalData, AnalysisResult]):
    """Run a selected causal ML method and expose ATE, CATE, and ITE fields."""

    name = "treatment_effect_estimator"

    def __init__(
        self,
        method: CausalMlMethod = CausalMlMethod.T_LEARNER,
        **kwargs: object,
    ) -> None:
        self.method = method
        self._kwargs = kwargs
        self._delegate = self._build_delegate(method, kwargs)

    @staticmethod
    def _build_delegate(
        method: CausalMlMethod,
        kwargs: dict[str, object],
    ) -> Algorithm[PropensityCausalData, AnalysisResult]:
        delegate_type = type[Algorithm[PropensityCausalData, AnalysisResult]]
        mapping: dict[CausalMlMethod, delegate_type] = {
            CausalMlMethod.S_LEARNER: SLearner,
            CausalMlMethod.T_LEARNER: TLearner,
            CausalMlMethod.X_LEARNER: XLearner,
            CausalMlMethod.DR_LEARNER: DRLearner,
            CausalMlMethod.CAUSAL_FOREST: CausalForest,
            CausalMlMethod.UPLIFT: UpliftModel,
        }
        cls = mapping[method]
        return cls(**kwargs)  # type: ignore[arg-type, call-arg]

    def validate(self, data: PropensityCausalData) -> None:
        parse_propensity_causal_data(data)
        self._delegate.validate(data)

    def execute(self, data: PropensityCausalData) -> AnalysisResult:
        result = self._delegate.execute(data)
        evidence = dict(result.metadata.get("evidence", {}))
        evidence["selected_method"] = self.method.value
        return AnalysisResult(
            algorithm_name=self.name,
            interpretation=result.interpretation,
            warnings=result.warnings,
            metadata={
                **result.metadata,
                "evidence": evidence,
            },
        )