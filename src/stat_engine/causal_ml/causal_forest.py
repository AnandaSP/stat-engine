"""Honest-tree causal forest for heterogeneous treatment effects."""

from __future__ import annotations

from stat_engine.causal._causal import observed_mean_difference
from stat_engine.causal.propensity._propensity import (
    PropensityCausalData,
    collect_overlap_warnings,
)
from stat_engine.causal_ml._causal_ml import (
    BaseMlModel,
    CausalMlEstimand,
    CausalMlFitBundle,
    causal_ml_result,
    estimation_stages,
    fit_causal_forest_predictions,
    fit_treatment_assignment,
    parse_propensity_causal_data,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class CausalForest(Algorithm[PropensityCausalData, AnalysisResult]):
    """Ensemble of honest trees targeting treatment-effect heterogeneity."""

    name = "causal_forest"

    def __init__(
        self,
        *,
        include_intercept: bool = True,
        max_iter: int = 50,
        clip_lower: float = 1e-3,
        clip_upper: float = 1.0 - 1e-3,
        n_trees: int = 25,
        max_depth: int = 4,
        min_leaf: int = 8,
        max_features: int | None = None,
        seed: int | None = None,
    ) -> None:
        self.include_intercept = include_intercept
        self.max_iter = max_iter
        self.clip_bounds = (clip_lower, clip_upper)
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.max_features = max_features
        self.seed = seed

    def validate(self, data: PropensityCausalData) -> None:
        parse_propensity_causal_data(data)

    def execute(self, data: PropensityCausalData) -> AnalysisResult:
        sample = parse_propensity_causal_data(data)
        propensity = fit_treatment_assignment(
            sample,
            include_intercept=self.include_intercept,
            max_iter=self.max_iter,
            clip_bounds=self.clip_bounds,
        )
        cate, forest_meta = fit_causal_forest_predictions(
            sample,
            n_trees=self.n_trees,
            max_depth=self.max_depth,
            min_leaf=self.min_leaf,
            max_features=self.max_features,
            seed=self.seed,
        )
        ate = sum(cate) / len(cate)
        association = observed_mean_difference(sample.treatment, sample.outcome)
        warnings = collect_overlap_warnings(propensity.overlap)
        stages = estimation_stages(
            method=self.name,
            base_ml=BaseMlModel.TREE_ENSEMBLE,
            treatment_model="binomial_glm_propensity",
            outcome_stage="Leaf-wise factual means by treatment arm (honest trees).",
            effect_stage=(
                "Average honest leaf treatment contrast across sample-split trees "
                "(omitting single-arm leaves)."
            ),
        )
        bundle = CausalMlFitBundle(
            propensity=propensity,
            individual_effects=cate,
            ate=ate,
            extra=forest_meta,
        )
        return causal_ml_result(
            self.name,
            bundle=bundle,
            estimand=CausalMlEstimand.ATE,
            observed_association=association,
            method_description=(
                "Causal forest with honest sample-split partitioning; per-unit "
                "predictions estimate CATE (individual treatment effects are not "
                "identified from a single factual outcome)."
            ),
            stages=stages,
            warnings=warnings,
            extra_evidence={"also_supports": ("CATE",), "forest": forest_meta},
        )