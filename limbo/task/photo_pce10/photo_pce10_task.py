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
    normalization_diagnostics as _normalization_diagnostics,
    raw_to_scaled,
    raw_variable_mapping as _raw_variable_mapping,
    scaled_to_raw,
    softmax_composition,
)

Tensor = torch.Tensor


def build_variable_specs(seed: int = 0) -> tuple[VariableSpec, ...]:
    del seed
    return (
        VariableSpec("mat_1", 0, 0.0, 1.0, "PCE10 blend coordinate before simplex projection", "Unnormalized PCE10 blend coordinate projected via softmax onto the 4-component simplex before evaluation.", "ratio_raw"),
        VariableSpec("mat_2", 1, 0.0, 1.0, "P3HT blend coordinate before simplex projection", "Unnormalized P3HT blend coordinate projected via softmax onto the 4-component simplex before evaluation.", "ratio_raw"),
        VariableSpec("mat_3", 2, 0.0, 1.0, "PCBM blend coordinate before simplex projection", "Unnormalized PCBM blend coordinate projected via softmax onto the 4-component simplex before evaluation.", "ratio_raw"),
        VariableSpec("mat_4", 3, 0.0, 1.0, "oIDTBR blend coordinate before simplex projection", "Unnormalized oIDTBR blend coordinate projected via softmax onto the 4-component simplex before evaluation.", "ratio_raw"),
    )


def build_task_metadata(seed: int = 0) -> dict[str, Any]:
    specs = build_variable_specs(seed)
    return {
        "task_name": "photo_pce10",
        "objective_name": "degradation",
        "objective_direction": "minimize",
        "objective_description": "Minimize photobleaching degradation for the PCE10/P3HT/PCBM/oIDTBR blend",
        "problem_type": "photobleaching_blend_optimization",
        "model_family": "Olympus built-in photo_pce10 NeuralNet benchmark",
        "material_system": "PCE10 / P3HT / PCBM / oIDTBR",
        "constraints": {
            "official_domain": "simplex over 4 blend ratios",
            "parameterization": "x_raw in [0, 1]^4 projected by softmax before evaluation",
        },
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


def normalization_diagnostics(x_raw: Tensor, bounds: Tensor) -> dict[str, Any]:
    return _normalization_diagnostics(x_raw, bounds, include_softmax=True)


def draw_initial_design(n: int, bounds: Tensor, *, seed: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    return draw_design(n, bounds, seed=seed, device=device, dtype=dtype)


def draw_feature_reference_design(n: int, bounds: Tensor, *, seed: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    return draw_design(n, bounds, seed=seed, device=device, dtype=dtype)


def build_evaluator(*, noise_level: float, show_progress: bool = False, evaluator_device: str = "cpu") -> OlympusNeuralNetEvaluator:
    if str(evaluator_device).strip().lower() != "cpu":
        raise ValueError("photo_pce10 evaluator supports CPU only.")
    emulator = get_olympus_emulator("photo_pce10", "NeuralNet", show_progress=show_progress, force_cpu=True)
    return OlympusNeuralNetEvaluator(dataset="photo_pce10", objective_name="degradation", emulator=emulator, noise_level=noise_level, rng_seed=20260420)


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
    assert_in_bounds(x_raw, bounds, label="photo_pce10_input")
    x_ratio = softmax_composition(x_raw).detach().cpu().numpy()
    output = benchmark.evaluate(x_ratio)
    degradation_np = output[0] if isinstance(output, tuple) else output
    return torch.tensor(degradation_np, device=x_raw.device, dtype=x_raw.dtype)


def raw_variable_mapping(x_vector: list[float], variable_specs: tuple[VariableSpec, ...] | None = None) -> dict[str, float]:
    return _raw_variable_mapping(x_vector, variable_specs or build_variable_specs())
