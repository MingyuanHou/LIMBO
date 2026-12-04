from __future__ import annotations

from typing import Any

import torch

from limbo.task.olympus_common import (
    OlympusNeuralNetEvaluator,
    VariableSpec,
    assert_in_bounds,
    build_bounds as _build_bounds,
    build_space as _build_space,
    draw_design,
    get_olympus_emulator,
    normalization_diagnostics,
    raw_to_scaled,
    raw_variable_mapping as _raw_variable_mapping,
    scaled_to_raw,
)

Tensor = torch.Tensor


def build_variable_specs(seed: int = 0) -> tuple[VariableSpec, ...]:
    del seed
    return (
        VariableSpec("residence_time", 0, 0.50, 2.00, "residence time", "Time reactants spend in the flow reactor; too short limits conversion while too long increases side reactions and impurity.", "min"),
        VariableSpec("ratio", 1, 1.00, 5.00, "equivalents ratio", "Excess nucleophile equivalents controlling reaction driving force, selectivity, and impurity formation.", "eq"),
        VariableSpec("concentration", 2, 0.10, 0.50, "feed concentration", "Feed reactant concentration affecting reaction rate, mixing, and side-reaction propensity.", "M"),
        VariableSpec("temperature", 3, 60.0, 140.0, "reactor temperature", "Reactor temperature governing reaction kinetics and selectivity between desired product and impurity.", "degC"),
    )


def build_task_metadata(seed: int = 0) -> dict[str, Any]:
    specs = build_variable_specs(seed)
    return {
        "task_name": "snar",
        "objective_name": "impurity",
        "objective_direction": "minimize",
        "objective_description": "Minimize reaction impurity in continuous-flow SnAr",
        "problem_type": "continuous_flow_reaction_optimization",
        "model_family": "Olympus built-in SnAr NeuralNet benchmark",
        "variables": [
            {
                "key": s.key,
                "index": s.index,
                "description": s.description,
                "interpretation": s.interpretation,
                "lower_bound": s.lower_bound,
                "upper_bound": s.upper_bound,
                "unit": s.unit,
            }
            for s in specs
        ],
    }


def build_bounds(variable_specs: tuple[VariableSpec, ...] | None = None, *, device: torch.device | str | None = None, dtype: torch.dtype = torch.float64) -> Tensor:
    return _build_bounds(variable_specs or build_variable_specs(), device=device, dtype=dtype)


def build_space(variable_specs: tuple[VariableSpec, ...] | None = None):
    return _build_space(variable_specs or build_variable_specs())


def draw_initial_design(n: int, bounds: Tensor, *, seed: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    return draw_design(n, bounds, seed=seed, device=device, dtype=dtype)


def draw_feature_reference_design(n: int, bounds: Tensor, *, seed: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    return draw_design(n, bounds, seed=seed, device=device, dtype=dtype)


def build_evaluator(*, noise_level: float, show_progress: bool = False, evaluator_device: str = "cpu") -> OlympusNeuralNetEvaluator:
    if str(evaluator_device).strip().lower() != "cpu":
        raise ValueError("snar evaluator supports CPU only.")
    emulator = get_olympus_emulator("snar", "NeuralNet", show_progress=show_progress, force_cpu=True)
    return OlympusNeuralNetEvaluator(dataset="snar", objective_name="impurity", emulator=emulator, noise_level=noise_level, clip_nonnegative=True, rng_seed=1234)


def build_experiment_evaluator(*, seed: int, config: Any, show_progress: bool, evaluator_device: str = "cpu") -> Any:
    del seed
    return build_evaluator(noise_level=float(config.benchmark_noise_level), show_progress=show_progress, evaluator_device=evaluator_device)


def build_holdout_evaluator(*, seed: int, config: Any, show_progress: bool, evaluator_device: str = "cpu") -> Any:
    del seed, config
    return build_evaluator(noise_level=0.0, show_progress=show_progress, evaluator_device=evaluator_device)


def evaluate_points(benchmark: Any, x_raw: Tensor, *, variable_specs: tuple[VariableSpec, ...] | None = None, bounds: Tensor | None = None) -> Tensor:
    specs = variable_specs or build_variable_specs()
    if x_raw.ndim == 1:
        x_raw = x_raw.unsqueeze(0)
    if bounds is None:
        bounds = build_bounds(specs, device=x_raw.device, dtype=x_raw.dtype)
    assert_in_bounds(x_raw, bounds, label="snar_input")
    output = benchmark.evaluate(x_raw.detach().cpu().numpy())
    impurity_np = output[0] if isinstance(output, tuple) else output
    return torch.tensor(impurity_np, device=x_raw.device, dtype=x_raw.dtype)


def raw_variable_mapping(x_vector: list[float], variable_specs: tuple[VariableSpec, ...] | None = None) -> dict[str, float]:
    return _raw_variable_mapping(x_vector, variable_specs or build_variable_specs())
