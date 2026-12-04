from __future__ import annotations

from dataclasses import dataclass, field
import importlib
from pathlib import Path
from typing import Any

import torch
import yahpo_gym
from ConfigSpace import ConfigurationSpace, UniformFloatHyperparameter, UniformIntegerHyperparameter

import os
from limbo.utils import draw_sobol_points

Tensor = torch.Tensor
DEFAULT_YAHPO_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "yahpo_data"
_LOCAL_CONFIG_READY = False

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
        type_text = "integer " if self.param_type == "int" else ""
        return f"{type_text}[{self.lower_bound:.6g}, {self.upper_bound:.6g}]{unit_text}"

    def log10_range_text(self) -> str:
        if not self.log_scale:
            return "not_log_scaled"
        lower = torch.log10(torch.tensor(self.lower_bound, dtype=torch.float64)).item()
        upper = torch.log10(torch.tensor(self.upper_bound, dtype=torch.float64)).item()
        return f"[{lower:.4f}, {upper:.4f}]"

@dataclass(frozen=True)
class HpoTaskConfig:
    task_name: str
    task_label: str
    benchmark_name: str
    objective_name: str
    objective_direction: str
    objective_description: str
    variable_semantics: dict[str, dict[str, Any]]
    instance_index: int = 0
    fixed_fidelity: dict[str, Any] = field(default_factory=lambda: {"trainsize": 1.0, "repl": 10})
    fixed_param_overrides: dict[str, Any] = field(default_factory=dict)
    active_param_names: tuple[str, ...] | None = None
    active_continuous_param_names: tuple[str, ...] | None = None
    learner_param_groups: dict[str, tuple[str, ...]] | None = None
    learner_fixed_overrides: dict[str, dict[str, Any]] | None = None
    objective_scale: float = 1.0

@dataclass(frozen=True)
class HpoBenchmarkContext:
    bench: Any
    instance_name: str
    fixed_config: dict[str, Any]
    opt_names: tuple[str, ...]
    opt_bounds: dict[str, tuple[float, float]]
    opt_types: dict[str, str]

def _objective_mode(objective_direction: str | None) -> str:
    mode = str(objective_direction or "maximize").strip().lower()
    if mode not in {"maximize", "minimize"}:
        raise ValueError(f"Unsupported objective_direction: {objective_direction!r}")
    return mode

def _select_best_value(current: float, candidate: float, objective_direction: str) -> float:
    if _objective_mode(objective_direction) == "maximize":
        return max(current, candidate)
    return min(current, candidate)

def _is_float_hyperparameter(hp: Any) -> bool:
    return "Float" in hp.__class__.__name__

def _is_integer_hyperparameter(hp: Any) -> bool:
    return "Integer" in hp.__class__.__name__

def _is_numeric_hyperparameter(hp: Any) -> bool:
    return _is_float_hyperparameter(hp) or _is_integer_hyperparameter(hp)

def _hyperparameter_param_type(hp: Any) -> str:
    if _is_float_hyperparameter(hp):
        return "float"
    if _is_integer_hyperparameter(hp):
        return "int"
    raise RuntimeError(f"{getattr(hp, 'name', '<unknown>')} is not a numeric hyperparameter")

def get_active_param_names(task_config: HpoTaskConfig) -> tuple[str, ...]:
    if task_config.active_param_names is not None:
        return task_config.active_param_names
    if task_config.active_continuous_param_names is not None:
        return task_config.active_continuous_param_names
    return ()

def _clamp_hyperparameter_value(hp: Any, value: Any) -> Any:
    if _is_float_hyperparameter(hp):
        lower = float(hp.lower)
        upper = float(hp.upper)
        return float(min(max(float(value), lower), upper))
    if _is_integer_hyperparameter(hp):
        lower = int(hp.lower)
        upper = int(hp.upper)
        return int(min(max(int(round(float(value))), lower), upper))
    return value

def _get_hyperparameter_default(hp: Any) -> Any:
    if hasattr(hp, "default_value"):
        return hp.default_value
    if hasattr(hp, "value"):
        return hp.value
    raise AttributeError(f"Hyperparameter {getattr(hp, 'name', '<unknown>')} has no default value")

def _build_default_assignments(yahpo_space: Any) -> dict[str, Any]:
    assignments: dict[str, Any] = {}
    for hp in yahpo_space.get_hyperparameters():
        assignments[hp.name] = _get_hyperparameter_default(hp)
    return assignments

def _condition_holds(condition: Any, assignments: dict[str, Any]) -> bool:
    condition_type = condition.__class__.__name__
    if condition_type == "EqualsCondition":
        return assignments.get(condition.parent.name) == condition.value
    if condition_type == "InCondition":
        return assignments.get(condition.parent.name) in set(condition.values)
    if condition_type == "AndConjunction":
        return all(_condition_holds(comp, assignments) for comp in condition.components)
    if condition_type == "OrConjunction":
        return any(_condition_holds(comp, assignments) for comp in condition.components)
    raise NotImplementedError(f"Unsupported ConfigSpace condition type: {condition_type}")

def _build_conditions_by_child(yahpo_space: Any) -> dict[str, list[Any]]:
    def _get_child_names(condition: Any) -> list[str]:
        if hasattr(condition, "child"):
            return [condition.child.name]
        if hasattr(condition, "components"):
            names: list[str] = []
            for comp in condition.components:
                names.extend(_get_child_names(comp))
            return names
        return []

    conditions_by_child: dict[str, list[Any]] = {}
    for condition in yahpo_space.get_conditions():
        for child_name in _get_child_names(condition):
            conditions_by_child.setdefault(child_name, []).append(condition)
    return conditions_by_child

def _is_active_under_assignments(
    hp_name: str,
    conditions_by_child: dict[str, list[Any]],
    assignments: dict[str, Any],
) -> bool:
    conditions = conditions_by_child.get(hp_name, [])
    if not conditions:
        return True
    return all(_condition_holds(condition, assignments) for condition in conditions)

def resolve_yahpo_data_dir() -> Path:
    env_dir = os.environ.get("LIMBO_YAHPO_DATA_DIR", "").strip()
    return Path(env_dir).expanduser().resolve() if env_dir else DEFAULT_YAHPO_DATA_DIR

def _ensure_local_config() -> None:
    global _LOCAL_CONFIG_READY
    if _LOCAL_CONFIG_READY:
        return
    data_dir = resolve_yahpo_data_dir()
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"YAHPO data directory not found: {data_dir}. "
            "Run scripts/download_yahpo_data.sh or set LIMBO_YAHPO_DATA_DIR / --yahpo-data-dir."
        )

    import yahpo_gym.configuration as yahpo_configuration

    yahpo_local_config = importlib.import_module("yahpo_gym.local_config")

    config = {"data_path": str(data_dir)}
    yahpo_local_config.local_config._config = dict(config)
    yahpo_configuration.local_config._config = dict(config)
    _LOCAL_CONFIG_READY = True

def _sanitize_config_for_objective(bench: Any, config: dict[str, Any]) -> dict[str, Any]:
    yahpo_space = bench.get_opt_space(drop_fidelity_params=False)
    defaults = _build_default_assignments(yahpo_space)
    assignments = dict(defaults)
    assignments.update(config)
    hp_objects_by_name = {hp.name: hp for hp in yahpo_space.get_hyperparameters()}
    conditions_by_child = _build_conditions_by_child(yahpo_space)

    sanitized: dict[str, Any] = {}
    for name, value in assignments.items():
        hp = hp_objects_by_name.get(name)
        if hp is None:
            continue
        if _is_active_under_assignments(name, conditions_by_child, assignments):
            sanitized[name] = _clamp_hyperparameter_value(hp, value)
    return sanitized

def build_benchmark_context(task_config: HpoTaskConfig, seed: int) -> HpoBenchmarkContext:
    _ensure_local_config()
    bench = yahpo_gym.BenchmarkSet(task_config.benchmark_name)
    all_instances = list(bench.instances)
    if task_config.instance_index >= len(all_instances):
        raise RuntimeError(
            f"{task_config.benchmark_name} has only {len(all_instances)} instances;"
            f"cannot select index={task_config.instance_index}"
        )
    instance_name = all_instances[task_config.instance_index]
    bench.set_instance(instance_name)
    yahpo_space = bench.get_opt_space(drop_fidelity_params=True, seed=seed)
    assignments = _build_default_assignments(yahpo_space)
    assignments.update(task_config.fixed_param_overrides)
    conditions_by_child = _build_conditions_by_child(yahpo_space)
    hp_objects_by_name = {hp.name: hp for hp in yahpo_space.get_hyperparameters()}

    explicit_opt_names = get_active_param_names(task_config)
    if not explicit_opt_names:
        opt_names = tuple(
            hp.name
            for hp in yahpo_space.get_hyperparameters()
            if _is_active_under_assignments(hp.name, conditions_by_child, assignments)
            and hp.name not in task_config.fixed_param_overrides
            and _is_float_hyperparameter(hp)
        )
    else:
        missing_names = [name for name in explicit_opt_names if name not in hp_objects_by_name]
        if missing_names:
            raise RuntimeError(f"{task_config.task_name} is missing expected variables: {missing_names}")
        opt_names = tuple(explicit_opt_names)

    fixed_config: dict[str, Any] = {}
    opt_bounds: dict[str, tuple[float, float]] = {}
    opt_types: dict[str, str] = {}
    for hp_name, hp in hp_objects_by_name.items():
        if hp_name in opt_names:
            if task_config.active_param_names is None and task_config.active_continuous_param_names is not None:
                if not _is_float_hyperparameter(hp):
                    raise RuntimeError(f"{task_config.task_name} expects {hp_name} to be a continuous float hyperparameter")
            elif not _is_numeric_hyperparameter(hp):
                raise RuntimeError(f"{task_config.task_name} expects {hp_name} to be a numeric hyperparameter")
            opt_bounds[hp_name] = (float(hp.lower), float(hp.upper))
            opt_types[hp_name] = _hyperparameter_param_type(hp)
            continue
        fixed_config[hp_name] = assignments.get(hp_name, _get_hyperparameter_default(hp))

    for hp_name, hp_value in task_config.fixed_param_overrides.items():
        fixed_config[hp_name] = hp_value

    return HpoBenchmarkContext(
        bench=bench,
        instance_name=str(instance_name),
        fixed_config=fixed_config,
        opt_names=opt_names,
        opt_bounds=opt_bounds,
        opt_types=opt_types,
    )

def build_variable_specs(task_config: HpoTaskConfig, seed: int = 0) -> tuple[VariableSpec, ...]:
    context = build_benchmark_context(task_config, seed)
    specs: list[VariableSpec] = []
    for index, name in enumerate(context.opt_names):
        lower_bound, upper_bound = context.opt_bounds[name]
        semantics = task_config.variable_semantics.get(name, {})
        specs.append(
            VariableSpec(
                key=name,
                index=index,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                description=str(semantics.get("description", name)),
                interpretation=str(semantics.get("interpretation", name)),
                param_type=context.opt_types.get(name, "float"),
                log_scale=bool(semantics.get("log_scale", False)),
                unit=str(semantics.get("unit", "")),
            )
        )
    return tuple(specs)

def build_task_metadata(task_config: HpoTaskConfig, seed: int = 0) -> dict[str, Any]:
    specs = build_variable_specs(task_config, seed)
    context = build_benchmark_context(task_config, seed)
    return {
        "task_name": task_config.task_name,
        "task_label": task_config.task_label,
        "benchmark_name": task_config.benchmark_name,
        "benchmark_instance": context.instance_name,
        "objective_name": task_config.objective_name,
        "objective_direction": task_config.objective_direction,
        "objective_description": task_config.objective_description,
        "input_dim": len(specs),
        "variable_keys": [spec.key for spec in specs],
        "variable_param_types": {spec.key: spec.param_type for spec in specs},
        "fixed_fidelity": dict(task_config.fixed_fidelity),
        "fixed_param_overrides": dict(task_config.fixed_param_overrides),
        "fixed_instance_policy": f"bench.instances[{task_config.instance_index}]",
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
        if spec.param_type == "int":
            lower = int(round(spec.lower_bound))
            upper = int(round(spec.upper_bound))
            space.add_hyperparameter(
                UniformIntegerHyperparameter(
                    spec.key,
                    lower=lower,
                    upper=upper,
                    default_value=int(round(0.5 * (lower + upper))),
                )
            )
            continue
        space.add_hyperparameter(
            UniformFloatHyperparameter(
                spec.key,
                lower=spec.lower_bound,
                upper=spec.upper_bound,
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
            f"{label} exceeds bounds, max_abs_bound_violation={diagnostics['max_abs_bound_violation']:.6e}"
        )

def snap_integer_variables(
    x_raw: Tensor,
    variable_specs: tuple[VariableSpec, ...] | None = None,
    bounds: Tensor | None = None,
) -> Tensor:
    specs = variable_specs or ()
    if not specs:
        return x_raw
    x_view = x_raw.unsqueeze(0) if x_raw.ndim == 1 else x_raw
    if x_view.ndim != 2:
        raise ValueError(f"x_raw must be 1D or 2D, got shape={tuple(x_raw.shape)}")
    for spec in specs:
        if spec.param_type != "int":
            continue
        lower = float(spec.lower_bound)
        upper = float(spec.upper_bound)
        if bounds is not None:
            lower = float(bounds[0, spec.index].detach().cpu())
            upper = float(bounds[1, spec.index].detach().cpu())
        snapped = x_view[:, spec.index].round().clamp(lower, upper)
        x_view[:, spec.index] = snapped.to(device=x_view.device, dtype=x_view.dtype)
    return x_raw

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

def _single_objective_value(
    *,
    task_config: HpoTaskConfig,
    context: HpoBenchmarkContext,
    continuous_config: dict[str, Any],
    seed: int,
) -> float:
    context.bench.set_instance(context.instance_name)
    full_config = dict(context.fixed_config)
    full_config.update(task_config.fixed_param_overrides)
    full_config.update({name: float(continuous_config[name]) for name in context.opt_names})
    full_config.update(task_config.fixed_fidelity)
    sanitized_config = _sanitize_config_for_objective(context.bench, full_config)
    result = context.bench.objective_function(sanitized_config, seed=seed)
    return float(result[0][task_config.objective_name]) * float(task_config.objective_scale)

def _branched_objective_value(
    *,
    task_config: HpoTaskConfig,
    context: HpoBenchmarkContext,
    continuous_config: dict[str, Any],
    seed: int,
) -> float:
    if not task_config.learner_param_groups or not task_config.learner_fixed_overrides:
        raise RuntimeError(f"{task_config.task_name} is missing learner branch configuration")
    context.bench.set_instance(context.instance_name)
    branch_best: float | None = None
    for learner_name, group_names in task_config.learner_param_groups.items():
        full_config = dict(context.fixed_config)
        full_config.update(task_config.fixed_param_overrides)
        full_config.update(task_config.learner_fixed_overrides.get(learner_name, {}))
        full_config.update({name: float(continuous_config[name]) for name in group_names})
        full_config.update(task_config.fixed_fidelity)
        sanitized_config = _sanitize_config_for_objective(context.bench, full_config)
        result = context.bench.objective_function(sanitized_config, seed=seed)
        candidate = float(result[0][task_config.objective_name]) * float(task_config.objective_scale)
        branch_best = candidate if branch_best is None else _select_best_value(
            branch_best,
            candidate,
            task_config.objective_direction,
        )
    if branch_best is None:
        raise RuntimeError(f"{task_config.task_name} has no available learner branch")
    return branch_best

def _evaluate_rows(
    *,
    task_config: HpoTaskConfig,
    context: HpoBenchmarkContext,
    x_raw: Tensor,
    seed: int,
) -> Tensor:
    x_raw = torch.as_tensor(x_raw, dtype=torch.float32).cpu()
    if x_raw.ndim == 1:
        x_raw = x_raw.unsqueeze(0)
    if x_raw.ndim != 2 or x_raw.shape[1] != len(context.opt_names):
        raise ValueError(
            f"x_raw shape mismatch for task={task_config.task_name}. "
            f"Expected [n, {len(context.opt_names)}], got {tuple(x_raw.shape)}"
        )

    x_numpy = x_raw.numpy().astype("float64", copy=True)
    for idx, name in enumerate(context.opt_names):
        lower, upper = context.opt_bounds[name]
        x_numpy[:, idx] = x_numpy[:, idx].clip(lower, upper)
        if context.opt_types.get(name) == "int":
            x_numpy[:, idx] = x_numpy[:, idx].round().clip(lower, upper)

    values: list[list[float]] = []
    for row in x_numpy:
        continuous_config = {name: float(row[idx]) for idx, name in enumerate(context.opt_names)}
        if task_config.learner_param_groups:
            objective_value = _branched_objective_value(
                task_config=task_config,
                context=context,
                continuous_config=continuous_config,
                seed=seed,
            )
        else:
            objective_value = _single_objective_value(
                task_config=task_config,
                context=context,
                continuous_config=continuous_config,
                seed=seed,
            )
        values.append([objective_value])
    return torch.tensor(values, dtype=torch.float32)

class HpoBenchmarkEvaluator:
    def __init__(self, *, task_config: HpoTaskConfig, seed: int) -> None:
        self.name = task_config.task_name
        self._task_config = task_config
        self._seed = seed
        self._context = build_benchmark_context(task_config, seed)

    def evaluate(self, x_raw: Any) -> Any:
        output = _evaluate_rows(
            task_config=self._task_config,
            context=self._context,
            x_raw=torch.as_tensor(x_raw, dtype=torch.float32),
            seed=self._seed,
        )
        return output.detach().cpu().numpy()

def build_evaluator(
    task_config: HpoTaskConfig,
    *,
    seed: int,
    show_progress: bool = False,
    evaluator_device: str = "cpu",
) -> Any:
    if str(evaluator_device).strip().lower() != "cpu":
        raise ValueError(f"{task_config.task_name} evaluator supports CPU only.")
    del show_progress
    return HpoBenchmarkEvaluator(task_config=task_config, seed=seed)

def build_experiment_evaluator(
    task_config: HpoTaskConfig,
    *,
    seed: int,
    config: Any,
    show_progress: bool,
    evaluator_device: str = "cpu",
) -> Any:
    del config
    return build_evaluator(
        task_config,
        seed=seed,
        show_progress=show_progress,
        evaluator_device=evaluator_device,
    )

def build_holdout_evaluator(
    task_config: HpoTaskConfig,
    *,
    seed: int,
    config: Any,
    show_progress: bool,
    evaluator_device: str = "cpu",
) -> Any:
    del config
    return build_evaluator(
        task_config,
        seed=seed,
        show_progress=show_progress,
        evaluator_device=evaluator_device,
    )

def evaluate_points(
    task_config: HpoTaskConfig,
    benchmark: Any,
    x_raw: Tensor,
    *,
    variable_specs: tuple[VariableSpec, ...] | None = None,
    bounds: Tensor | None = None,
) -> Tensor:
    specs = variable_specs or build_variable_specs(task_config)
    if x_raw.ndim == 1:
        x_raw = x_raw.unsqueeze(0)
    if bounds is None:
        bounds = build_bounds(specs, device=x_raw.device, dtype=x_raw.dtype)
    snap_integer_variables(x_raw, specs, bounds)
    assert_in_bounds(x_raw, bounds, label=f"{task_config.task_name}_input")
    output = benchmark.evaluate(x_raw.detach().cpu().numpy())
    return torch.tensor(output, device=x_raw.device, dtype=x_raw.dtype)

def build_prompt_variable_meanings(task_config: HpoTaskConfig) -> dict[str, str]:
    return {
        key: str(task_config.variable_semantics.get(key, {}).get("description", key))
        for key in task_config.variable_semantics
    }
