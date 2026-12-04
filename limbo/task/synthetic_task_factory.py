from __future__ import annotations

from typing import Any

from limbo.task.synthetic_common import (
    SyntheticTaskConfig,
    VariableSpec,
    assert_in_bounds,
    build_bounds as build_generic_bounds,
    build_experiment_evaluator as build_generic_experiment_evaluator,
    build_holdout_evaluator as build_generic_holdout_evaluator,
    build_prompt_metadata as build_generic_prompt_metadata,
    build_space as build_generic_space,
    build_task_metadata as build_generic_task_metadata,
    build_variable_specs as build_generic_variable_specs,
    draw_feature_reference_design as draw_generic_feature_reference_design,
    draw_initial_design as draw_generic_initial_design,
    evaluate_points as evaluate_generic_points,
    normalization_diagnostics,
    raw_to_scaled,
    raw_variable_mapping as build_generic_raw_variable_mapping,
    scaled_to_raw,
)

def build_standard_synthetic_task_namespace(task_config: SyntheticTaskConfig) -> dict[str, Any]:
    def build_variable_specs(seed: int = 0) -> tuple[VariableSpec, ...]:
        return build_generic_variable_specs(task_config, seed)

    def build_feature_prompt_metadata(seed: int = 0) -> dict[str, Any]:
        del seed
        return build_generic_prompt_metadata(task_config)

    def build_task_metadata(seed: int = 0) -> dict[str, Any]:
        return build_generic_task_metadata(task_config, seed)

    def build_bounds(variable_specs: tuple[VariableSpec, ...] | None = None, **kwargs: Any):
        specs = variable_specs or build_variable_specs()
        return build_generic_bounds(specs, **kwargs)

    def build_space(variable_specs: tuple[VariableSpec, ...] | None = None):
        specs = variable_specs or build_variable_specs()
        return build_generic_space(specs)

    def draw_initial_design(*args: Any, **kwargs: Any):
        return draw_generic_initial_design(*args, **kwargs)

    def draw_feature_reference_design(*args: Any, **kwargs: Any):
        return draw_generic_feature_reference_design(*args, **kwargs)

    def build_experiment_evaluator(*, seed: int, config: Any, show_progress: bool, evaluator_device: str = "cpu") -> Any:
        return build_generic_experiment_evaluator(
            task_config,
            seed=seed,
            config=config,
            show_progress=show_progress,
            evaluator_device=evaluator_device,
        )

    def build_holdout_evaluator(*, seed: int, config: Any, show_progress: bool, evaluator_device: str = "cpu") -> Any:
        return build_generic_holdout_evaluator(
            task_config,
            seed=seed,
            config=config,
            show_progress=show_progress,
            evaluator_device=evaluator_device,
        )

    def evaluate_points(benchmark: Any, x_raw, *, variable_specs: tuple[VariableSpec, ...] | None = None, bounds=None):
        return evaluate_generic_points(task_config, benchmark, x_raw, variable_specs=variable_specs, bounds=bounds)

    def raw_variable_mapping(x_vector: list[float], variable_specs: tuple[VariableSpec, ...] | None = None) -> dict[str, float]:
        specs = variable_specs or build_variable_specs()
        return build_generic_raw_variable_mapping(x_vector, specs)

    return {
        "VariableSpec": VariableSpec,
        "TASK_CONFIG": task_config,
        "assert_in_bounds": assert_in_bounds,
        "build_bounds": build_bounds,
        "build_experiment_evaluator": build_experiment_evaluator,
        "build_feature_prompt_metadata": build_feature_prompt_metadata,
        "build_holdout_evaluator": build_holdout_evaluator,
        "build_space": build_space,
        "build_task_metadata": build_task_metadata,
        "build_variable_specs": build_variable_specs,
        "draw_feature_reference_design": draw_feature_reference_design,
        "draw_initial_design": draw_initial_design,
        "evaluate_points": evaluate_points,
        "normalization_diagnostics": normalization_diagnostics,
        "raw_to_scaled": raw_to_scaled,
        "raw_variable_mapping": raw_variable_mapping,
        "scaled_to_raw": scaled_to_raw,
    }
