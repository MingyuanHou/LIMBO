from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from botorch.test_functions import Ackley, Branin, Griewank, Hartmann, Levy, Rosenbrock
from ConfigSpace import ConfigurationSpace, UniformFloatHyperparameter

from limbo.utils import draw_sobol_points

Tensor = torch.Tensor

@dataclass(frozen=True)
class VariableSpec:
    key: str
    index: int
    lower_bound: float
    upper_bound: float
    description: str
    interpretation: str
    param_type: str = "float"
    log_scale: bool = False
    unit: str = ""

    def range_text(self) -> str:
        unit_text = f" {self.unit}" if self.unit else ""
        return f"[{self.lower_bound:.6g}, {self.upper_bound:.6g}]{unit_text}"

@dataclass(frozen=True)
class SyntheticTaskConfig:
    task_name: str
    input_dim: int
    bounds: tuple[tuple[float, float], ...]
    benchmark_builder: Callable[[float | None], Any]
    reference_points: tuple[tuple[float, ...], ...]
    reference_value: float
    objective_name: str = "objective"
    objective_direction: str = "maximize"
    objective_description: str = "Maximize the benchmark objective value."

    @property
    def task_label(self) -> str:
        return f"{self.input_dim}-D continuous box-constrained synthetic maximization task"

    @property
    def variable_keys(self) -> tuple[str, ...]:
        return tuple(f"x{index + 1}" for index in range(self.input_dim))

class Schwefel226:
    def __init__(
        self,
        *,
        dim: int,
        noise_std: float | None = None,
        negate: bool = True,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.dim = int(dim)
        self.noise_std = noise_std
        self.negate = bool(negate)
        self.dtype = dtype
        self.bounds = torch.tensor(
            [[-500.0] * self.dim, [500.0] * self.dim],
            dtype=self.dtype,
        )

    def evaluate_true(self, X: Tensor) -> Tensor:
        x = torch.as_tensor(X, dtype=self.dtype)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim != 2 or x.shape[-1] != self.dim:
            raise ValueError(
                f"Schwefel226 expects shape [n, {self.dim}], got {tuple(x.shape)}"
            )
        constant = 418.9828872724338 * self.dim
        return constant - torch.sum(x * torch.sin(torch.sqrt(torch.abs(x))), dim=-1)

    def __call__(self, X: Tensor, noise: bool = True) -> Tensor:
        y = self.evaluate_true(X)
        if self.negate:
            y = -y
        if noise and self.noise_std not in (None, 0.0):
            y = y + float(self.noise_std) * torch.randn_like(y)
        return y

def build_botorch_benchmark_builder(
    benchmark_cls: Callable[..., Any],
    negate: bool = True,
    **kwargs: Any,
) -> Callable[[float | None], Any]:
    def _builder(noise_std: float | None) -> Any:
        return benchmark_cls(
            **kwargs,
            noise_std=noise_std,
            negate=negate,
            dtype=torch.float64,
        )

    return _builder

def build_schwefel_benchmark_builder(dim: int) -> Callable[[float | None], Any]:
    def _builder(noise_std: float | None) -> Schwefel226:
        return Schwefel226(dim=dim, noise_std=noise_std, negate=True, dtype=torch.float64)

    return _builder

def make_synthetic_task_config(
    *,
    task_name: str,
    bounds: tuple[tuple[float, float], ...],
    benchmark_builder: Callable[[float | None], Any],
    reference_points: tuple[tuple[float, ...], ...],
    reference_value: float,
) -> SyntheticTaskConfig:
    return SyntheticTaskConfig(
        task_name=task_name,
        input_dim=len(bounds),
        bounds=bounds,
        benchmark_builder=benchmark_builder,
        reference_points=reference_points,
        reference_value=reference_value,
    )

def build_prompt_variable_meanings(task_config: SyntheticTaskConfig) -> dict[str, str]:
    return {
        key: f"Continuous input coordinate {index + 1}."
        for index, key in enumerate(task_config.variable_keys)
    }

def build_prompt_metadata(task_config: SyntheticTaskConfig) -> dict[str, Any]:
    return {
        "task_name": "anonymous_continuous_optimization_task",
        "task_label": task_config.task_label,
        "problem_type": "continuous_box_maximization",
        "objective_description": task_config.objective_description,
    }

def build_variable_specs(
    task_config: SyntheticTaskConfig,
    seed: int = 0,
) -> tuple[VariableSpec, ...]:
    del seed
    specs: list[VariableSpec] = []
    for index, (lower_bound, upper_bound) in enumerate(task_config.bounds):
        key = task_config.variable_keys[index]
        meaning = f"Continuous input coordinate {index + 1}."
        specs.append(
            VariableSpec(
                key=key,
                index=index,
                lower_bound=float(lower_bound),
                upper_bound=float(upper_bound),
                description=meaning,
                interpretation=meaning,
            )
        )
    return tuple(specs)

def build_task_metadata(task_config: SyntheticTaskConfig, seed: int = 0) -> dict[str, Any]:
    del seed
    return {
        "task_name": task_config.task_name,
        "task_label": task_config.task_label,
        "objective_name": task_config.objective_name,
        "objective_direction": task_config.objective_direction,
        "objective_description": task_config.objective_description,
        "problem_type": "continuous_box_maximization",
        "input_dim": task_config.input_dim,
        "variable_keys": list(task_config.variable_keys),
        "prompt_metadata": build_prompt_metadata(task_config),
    }

def build_bounds(
    variable_specs: tuple[VariableSpec, ...] | None = None,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    specs = variable_specs or ()
    if not specs:
        raise ValueError("build_bounds requires variable_specs")
    if device is None:
        device = "cpu"
    return torch.tensor(
        [
            [spec.lower_bound for spec in specs],
            [spec.upper_bound for spec in specs],
        ],
        device=device,
        dtype=dtype,
    )

def build_space(variable_specs: tuple[VariableSpec, ...] | None = None) -> ConfigurationSpace:
    specs = variable_specs or ()
    if not specs:
        raise ValueError("build_space requires variable_specs")
    space = ConfigurationSpace()
    for spec in specs:
        space.add_hyperparameter(
            UniformFloatHyperparameter(
                spec.key,
                lower=spec.lower_bound,
                upper=spec.upper_bound,
                default_value=0.5 * (spec.lower_bound + spec.upper_bound),
            )
        )
    return space

def raw_to_scaled(x_raw: Tensor, bounds: Tensor) -> Tensor:
    lower, upper = bounds
    return (x_raw - lower) / (upper - lower)

def scaled_to_raw(x_scaled: Tensor, bounds: Tensor) -> Tensor:
    lower, upper = bounds
    return lower + (upper - lower) * x_scaled

def normalization_diagnostics(x_raw: Tensor, bounds: Tensor) -> dict[str, Any]:
    if x_raw.ndim == 1:
        x_raw = x_raw.unsqueeze(0)
    scaled_unclamped = raw_to_scaled(x_raw, bounds)
    scaled_clamped = scaled_unclamped.clamp(0.0, 1.0)
    lower, upper = bounds
    lower_violation = (lower - x_raw).clamp_min(0.0)
    upper_violation = (x_raw - upper).clamp_min(0.0)
    max_violation = torch.maximum(lower_violation, upper_violation).max()
    return {
        "scaled_unclamped": scaled_unclamped.detach().cpu().tolist(),
        "scaled_clamped": scaled_clamped.detach().cpu().tolist(),
        "max_abs_bound_violation": float(max_violation.detach().cpu()),
        "within_bounds": bool(float(max_violation.detach().cpu()) <= 1e-10),
    }

def assert_in_bounds(x_raw: Tensor, bounds: Tensor, *, label: str, tol: float = 1e-10) -> None:
    diagnostics = normalization_diagnostics(x_raw, bounds)
    if diagnostics["max_abs_bound_violation"] > tol:
        raise ValueError(
            f"{label} is outside the task bounds, "
            f"max_abs_bound_violation={diagnostics['max_abs_bound_violation']:.6e}"
        )

def clamp_to_bounds(x_raw: Tensor, bounds: Tensor) -> Tensor:
    lower, upper = bounds
    return torch.maximum(torch.minimum(x_raw, upper), lower)

def draw_initial_design(
    n: int,
    bounds: Tensor,
    *,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    return draw_sobol_points(n=n, bounds=bounds, seed=seed, device=device, dtype=dtype)

def draw_feature_reference_design(
    n: int,
    bounds: Tensor,
    *,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    return draw_sobol_points(n=n, bounds=bounds, seed=seed, device=device, dtype=dtype)

def raw_variable_mapping(
    x_vector: list[float],
    variable_specs: tuple[VariableSpec, ...] | None = None,
) -> dict[str, float]:
    specs = variable_specs or ()
    if not specs:
        raise ValueError("raw_variable_mapping requires variable_specs")
    return {spec.key: float(x_vector[spec.index]) for spec in specs}

class SyntheticBenchmarkEvaluator:
    def __init__(self, *, task_config: SyntheticTaskConfig, seed: int, noise_level: float) -> None:
        self.name = task_config.task_name
        self._task_config = task_config
        self._seed = int(seed)
        self._call_index = 0
        self._noise_level = float(noise_level)
        noise_std = None if abs(self._noise_level) <= 0.0 else self._noise_level
        self._benchmark = task_config.benchmark_builder(noise_std)
        self._bounds = torch.tensor(
            [
                [lower for lower, _ in task_config.bounds],
                [upper for _, upper in task_config.bounds],
            ],
            dtype=torch.float64,
        )

    def _evaluate_tensor(self, x_raw: Any) -> Tensor:
        x_view = torch.as_tensor(x_raw, dtype=torch.float64).cpu()
        if x_view.ndim == 1:
            x_view = x_view.unsqueeze(0)
        if x_view.ndim != 2 or x_view.shape[1] != self._task_config.input_dim:
            raise ValueError(
                f"x_raw shape mismatch for task={self._task_config.task_name}. "
                f"Expected [n, {self._task_config.input_dim}], got {tuple(x_view.shape)}"
            )
        x_view = clamp_to_bounds(x_view, self._bounds)
        use_noise = abs(self._noise_level) > 0.0
        with torch.random.fork_rng(devices=[]):
            if use_noise:
                torch.manual_seed(self._seed + self._call_index)
            y_view = self._benchmark(x_view, noise=use_noise)
        self._call_index += 1
        return y_view.reshape(-1, 1)

    def evaluate(self, x_raw: Any) -> Any:
        output = self._evaluate_tensor(x_raw)
        return output.detach().cpu().numpy()

def build_evaluator(
    task_config: SyntheticTaskConfig,
    *,
    seed: int,
    show_progress: bool = False,
    evaluator_device: str = "cpu",
    noise_level: float = 0.0,
) -> Any:
    if str(evaluator_device).strip().lower() != "cpu":
        raise ValueError(f"{task_config.task_name} evaluator only supports CPU execution.")
    del show_progress
    return SyntheticBenchmarkEvaluator(
        task_config=task_config,
        seed=seed,
        noise_level=noise_level,
    )

def build_experiment_evaluator(
    task_config: SyntheticTaskConfig,
    *,
    seed: int,
    config: Any,
    show_progress: bool,
    evaluator_device: str = "cpu",
) -> Any:
    return build_evaluator(
        task_config,
        seed=seed,
        show_progress=show_progress,
        evaluator_device=evaluator_device,
        noise_level=float(getattr(config, "benchmark_noise_level", 0.0)),
    )

def build_holdout_evaluator(
    task_config: SyntheticTaskConfig,
    *,
    seed: int,
    config: Any,
    show_progress: bool,
    evaluator_device: str = "cpu",
) -> Any:
    return build_evaluator(
        task_config,
        seed=seed,
        show_progress=show_progress,
        evaluator_device=evaluator_device,
        noise_level=float(getattr(config, "benchmark_noise_level", 0.0)),
    )

def evaluate_points(
    task_config: SyntheticTaskConfig,
    benchmark: Any,
    x_raw: Tensor,
    *,
    variable_specs: tuple[VariableSpec, ...] | None = None,
    bounds: Tensor | None = None,
) -> Tensor:
    del task_config
    specs = variable_specs or ()
    if x_raw.ndim == 1:
        x_raw = x_raw.unsqueeze(0)
    if bounds is None:
        bounds = build_bounds(specs, device=x_raw.device, dtype=x_raw.dtype)
    x_eval = clamp_to_bounds(x_raw, bounds)
    output = benchmark.evaluate(x_eval.detach().cpu().numpy())
    return torch.tensor(output, device=x_raw.device, dtype=x_raw.dtype)

BOTORCH_BENCHMARKS = {
    "Ackley": Ackley,
    "Branin": Branin,
    "Griewank": Griewank,
    "Hartmann": Hartmann,
    "Levy": Levy,
    "Rosenbrock": Rosenbrock,
}
