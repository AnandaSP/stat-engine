"""Helpers to define registry entries with less repetition."""

from __future__ import annotations

from stat_engine.registry._metadata import (
    AlgorithmCategory,
    AlgorithmMetadata,
    CleaningMetadata,
    CleaningRole,
    GroupCountRequirement,
    ProblemType,
    SampleDesign,
    SemanticDataType,
    StatisticalTestMetadata,
)


def algorithm(
    *,
    name: str,
    import_path: str,
    category: AlgorithmCategory,
    problem_type: ProblemType,
    supported_data_types: tuple[SemanticDataType, ...],
    required_inputs: tuple[str, ...],
    outputs: tuple[str, ...],
    description: str = "",
    optional_inputs: tuple[str, ...] = (),
    tags: tuple[str, ...] = (),
) -> AlgorithmMetadata:
    return AlgorithmMetadata(
        name=name,
        category=category,
        problem_type=problem_type,
        import_path=import_path,
        supported_data_types=supported_data_types,
        required_inputs=required_inputs,
        outputs=outputs,
        description=description,
        optional_inputs=optional_inputs,
        tags=tags,
    )


def statistical_test(
    *,
    name: str,
    import_path: str,
    supported_data_types: tuple[SemanticDataType, ...],
    required_inputs: tuple[str, ...],
    outputs: tuple[str, ...],
    number_of_groups: GroupCountRequirement,
    sample_design: SampleDesign,
    assumptions: tuple[str, ...],
    robustness_properties: tuple[str, ...] = (),
    parametric: bool | None = False,
    estimates_effect: bool = True,
    supports_confidence_interval: bool = False,
    supports_p_value: bool = True,
    description: str = "",
    optional_inputs: tuple[str, ...] = (),
    tags: tuple[str, ...] = (),
) -> StatisticalTestMetadata:
    return StatisticalTestMetadata(
        name=name,
        category=AlgorithmCategory.HYPOTHESIS_TEST,
        problem_type=ProblemType.INFERENCE,
        import_path=import_path,
        supported_data_types=supported_data_types,
        required_inputs=required_inputs,
        outputs=outputs,
        description=description,
        optional_inputs=optional_inputs,
        tags=tags,
        number_of_groups=number_of_groups,
        sample_design=sample_design,
        assumptions=assumptions,
        robustness_properties=robustness_properties,
        parametric=parametric,
        estimates_effect=estimates_effect,
        supports_confidence_interval=supports_confidence_interval,
        supports_p_value=supports_p_value,
    )


def cleaning(
    *,
    name: str,
    import_path: str,
    role: CleaningRole,
    modifies_dataset: bool,
    supported_data_types: tuple[SemanticDataType, ...],
    required_inputs: tuple[str, ...],
    outputs: tuple[str, ...],
    description: str = "",
    optional_inputs: tuple[str, ...] = (),
    tags: tuple[str, ...] = (),
) -> CleaningMetadata:
    return CleaningMetadata(
        name=name,
        category=AlgorithmCategory.DATA_QUALITY,
        problem_type=ProblemType.TRANSFORMATION
        if modifies_dataset
        else ProblemType.DESCRIPTION,
        import_path=import_path,
        supported_data_types=supported_data_types,
        required_inputs=required_inputs,
        outputs=outputs,
        description=description,
        optional_inputs=optional_inputs,
        tags=tags,
        role=role,
        modifies_dataset=modifies_dataset,
    )