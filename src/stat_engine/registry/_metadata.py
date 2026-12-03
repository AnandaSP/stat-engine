"""Machine-readable registry metadata (JSON-serializable)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from stat_engine.core._json import JSONValue


class AlgorithmCategory(str, Enum):
    DESCRIPTIVE = "descriptive"
    PROBABILITY = "probability"
    DISTRIBUTION = "distribution"
    DISTRIBUTION_ANALYSIS = "distribution_analysis"
    PROFILING = "profiling"
    DATA_QUALITY = "data_quality"
    TRANSFORMATION = "transformation"
    SAMPLING = "sampling"
    ESTIMATION = "estimation"
    HYPOTHESIS_TEST = "hypothesis_test"
    EFFECT_SIZE = "effect_size"
    CORRELATION = "correlation"
    REGRESSION = "regression"
    DIAGNOSTICS = "diagnostics"
    TIME_SERIES = "time_series"
    CAUSAL = "causal"
    CAUSAL_ML = "causal_ml"
    MACHINE_LEARNING = "machine_learning"


class ProblemType(str, Enum):
    INFERENCE = "inference"
    DESCRIPTION = "description"
    PREDICTION = "prediction"
    TRANSFORMATION = "transformation"
    DIAGNOSTICS = "diagnostics"
    SIMULATION = "simulation"
    CAUSAL_ESTIMATION = "causal_estimation"


class SemanticDataType(str, Enum):
    NUMERIC = "numeric"
    INTEGER = "integer"
    BINARY = "binary"
    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    COUNT = "count"
    PROPORTION = "proportion"
    DATETIME = "datetime"
    TEXT = "text"
    TABULAR = "tabular"
    SEQUENCE = "sequence"
    GRAPH = "graph"
    PANEL = "panel"


class GroupCountRequirement(str, Enum):
    ONE_SAMPLE = "one_sample"
    TWO_INDEPENDENT = "two_independent"
    TWO_PAIRED = "two_paired"
    K_INDEPENDENT = "k_independent"
    K_RELATED = "k_related"
    CONTINGENCY = "contingency"
    NOT_APPLICABLE = "not_applicable"


class SampleDesign(str, Enum):
    INDEPENDENT = "independent"
    PAIRED = "paired"
    REPEATED_MEASURES = "repeated_measures"
    OBSERVATIONAL = "observational"
    NOT_APPLICABLE = "not_applicable"


class CleaningRole(str, Enum):
    DETECTION = "detection"
    TRANSFORMATION = "transformation"
    DIAGNOSIS = "diagnosis"


class ModelInterface(str, Enum):
    ALGORITHM_RUN = "algorithm_run"
    FIT_PREDICT = "fit_predict"
    DISTRIBUTION_OBJECT = "distribution_object"


def _tuple_json(values: Sequence[object]) -> list[JSONValue]:
    out: list[JSONValue] = []
    for value in values:
        if isinstance(value, Enum):
            out.append(value.value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            out.append(value)
        else:
            out.append(str(value))
    return out


@dataclass(frozen=True)
class AlgorithmMetadata:
    """Catalog entry pointing at a concrete ``Algorithm`` implementation."""

    name: str
    category: AlgorithmCategory
    problem_type: ProblemType
    import_path: str
    supported_data_types: tuple[SemanticDataType, ...]
    required_inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    description: str = ""
    optional_inputs: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    interface: ModelInterface = ModelInterface.ALGORITHM_RUN

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "name": self.name,
            "category": self.category.value,
            "problem_type": self.problem_type.value,
            "import_path": self.import_path,
            "supported_data_types": _tuple_json(self.supported_data_types),
            "required_inputs": list(self.required_inputs),
            "optional_inputs": list(self.optional_inputs),
            "outputs": list(self.outputs),
            "description": self.description,
            "tags": list(self.tags),
            "interface": self.interface.value,
        }


@dataclass(frozen=True)
class StatisticalTestMetadata(AlgorithmMetadata):
    """Extended metadata for hypothesis tests."""

    number_of_groups: GroupCountRequirement = GroupCountRequirement.NOT_APPLICABLE
    sample_design: SampleDesign = SampleDesign.NOT_APPLICABLE
    assumptions: tuple[str, ...] = ()
    robustness_properties: tuple[str, ...] = ()
    parametric: bool | None = None
    estimates_effect: bool = False
    supports_confidence_interval: bool = False
    supports_p_value: bool = True

    def to_dict(self) -> dict[str, JSONValue]:
        base = super().to_dict()
        base.update(
            {
                "number_of_groups": self.number_of_groups.value,
                "sample_design": self.sample_design.value,
                "assumptions": list(self.assumptions),
                "robustness_properties": list(self.robustness_properties),
                "parametric": self.parametric,
                "estimates_effect": self.estimates_effect,
                "supports_confidence_interval": self.supports_confidence_interval,
                "supports_p_value": self.supports_p_value,
            }
        )
        return base


@dataclass(frozen=True)
class DistributionMetadata:
    name: str
    import_path: str
    kind: str
    parameter_names: tuple[str, ...]
    support_summary: str
    description: str = ""
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "name": self.name,
            "import_path": self.import_path,
            "kind": self.kind,
            "parameter_names": list(self.parameter_names),
            "support_summary": self.support_summary,
            "description": self.description,
            "tags": list(self.tags),
            "interface": ModelInterface.DISTRIBUTION_OBJECT.value,
        }


@dataclass(frozen=True)
class CleaningMetadata(AlgorithmMetadata):
    """Data-quality and missing-data algorithms."""

    role: CleaningRole = CleaningRole.DETECTION
    modifies_dataset: bool = False

    def to_dict(self) -> dict[str, JSONValue]:
        base = super().to_dict()
        base.update(
            {
                "role": self.role.value,
                "modifies_dataset": self.modifies_dataset,
            }
        )
        return base


@dataclass(frozen=True)
class ModelMetadata:
    """Machine-learning estimators (fit/predict, not :class:`Algorithm`)."""

    name: str
    import_path: str
    problem_type: ProblemType
    supported_data_types: tuple[SemanticDataType, ...]
    required_inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    supervised: bool
    supports_predict_proba: bool = False
    supports_transform: bool = False
    description: str = ""
    tags: tuple[str, ...] = ()
    interface: ModelInterface = ModelInterface.FIT_PREDICT

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "name": self.name,
            "import_path": self.import_path,
            "problem_type": self.problem_type.value,
            "supported_data_types": _tuple_json(self.supported_data_types),
            "required_inputs": list(self.required_inputs),
            "outputs": list(self.outputs),
            "supervised": self.supervised,
            "supports_predict_proba": self.supports_predict_proba,
            "supports_transform": self.supports_transform,
            "description": self.description,
            "tags": list(self.tags),
            "interface": self.interface.value,
            "category": AlgorithmCategory.MACHINE_LEARNING.value,
        }


RegistryItem = (
    AlgorithmMetadata
    | StatisticalTestMetadata
    | CleaningMetadata
    | ModelMetadata
    | DistributionMetadata
)