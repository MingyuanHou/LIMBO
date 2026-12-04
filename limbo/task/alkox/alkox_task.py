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
        VariableSpec("factor_1", 0, 0.05, 1.0, "alkoxylation factor 1", "Continuous reaction factor 1 in the Olympus alkox domain.", "arb"),
        VariableSpec("factor_2", 1, 0.5, 10.0, "alkoxylation factor 2", "Continuous reaction factor 2 in the Olympus alkox domain.", "arb"),
        VariableSpec("factor_3", 2, 2.0, 8.0, "alkoxylation factor 3", "Continuous reaction factor 3 in the Olympus alkox domain.", "arb"),
        VariableSpec("factor_4", 3, 6.0, 8.0, "alkoxylation factor 4", "Continuous reaction factor 4 in the Olympus alkox domain.", "arb"),
    )


def build_task_metadata(seed: int = 0) -> dict[str, Any]:
    specs = build_variable_specs(seed)
    return {
        "task_name": "alkox",
        "objective_name": "reaction_rate",
        "objective_direction": "maximize",
        "objective_description": "Maximize alkoxylation reaction rate",
        "problem_type": "reaction_optimization",
        "model_family": "Olympus built-in alkox NeuralNet benchmark",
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
        raise ValueError("alkox evaluator supports CPU only.")
    emulator = get_olympus_emulator("alkox", "NeuralNet", show_progress=show_progress, force_cpu=True)
    return OlympusNeuralNetEvaluator(dataset="alkox", objective_name="reaction_rate", emulator=emulator, noise_level=noise_level, rng_seed=20260419)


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
    assert_in_bounds(x_raw, bounds, label="alkox_input")
    output = benchmark.evaluate(x_raw.detach().cpu().numpy())
    objective_np = output[0] if isinstance(output, tuple) else output
    return torch.tensor(objective_np, device=x_raw.device, dtype=x_raw.dtype)


def raw_variable_mapping(x_vector: list[float], variable_specs: tuple[VariableSpec, ...] | None = None) -> dict[str, float]:
    return _raw_variable_mapping(x_vector, variable_specs or build_variable_specs())
