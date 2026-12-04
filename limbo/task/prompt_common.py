from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class PromptTaskConfig:
    task_label: str
    objective_name: str
    objective_direction: str
    objective_description: str
    input_dim: int
    variable_keys: tuple[str, ...]
    variable_meanings: dict[str, str]
    domain_hint: str = ""
    min_features: int | None = None
    max_features: int | None = None

def _feature_count_bounds(config: PromptTaskConfig) -> tuple[int, int]:
    low = config.min_features if config.min_features is not None else config.input_dim
    high = config.max_features if config.max_features is not None else 2 * config.input_dim
    return low, high

def _pretty_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)

def _objective_mode(objective_direction: str | None) -> str:
    mode = str(objective_direction or "maximize").strip().lower()
    if mode not in {"maximize", "minimize"}:
        raise ValueError(f"Unsupported objective_direction: {objective_direction!r}")
    return mode

def _select_best(current: float, candidate: float, objective_direction: str) -> float:
    return max(current, candidate) if _objective_mode(objective_direction) == "maximize" else min(current, candidate)

def _sorted_eval_indices(values: list[float], objective_direction: str) -> list[int]:
    if _objective_mode(objective_direction) == "maximize":
        return sorted(range(len(values)), key=lambda index: (-values[index], index))
    return sorted(range(len(values)), key=lambda index: (values[index], index))

def _objective_ranks(values: list[float], objective_direction: str) -> list[int]:
    ranks = [0 for _ in values]
    for rank, index in enumerate(_sorted_eval_indices(values, objective_direction), start=1):
        ranks[index] = rank
    return ranks

def _history_pairs_from_dataset_summary(
    dataset_summary: dict[str, Any],
    objective_name: str,
    objective_direction: str,
) -> list[dict[str, Any]]:
    observations = dataset_summary.get("observations", []) if isinstance(dataset_summary, dict) else []
    values = [
        float(observation.get("objectives", {}).get(objective_name))
        for observation in observations
        if isinstance(observation, dict) and observation.get("objectives", {}).get(objective_name) is not None
    ]
    ranks = _objective_ranks(values, objective_direction) if values else []
    history_pairs: list[dict[str, Any]] = []
    best_so_far: float | None = None
    for row_index, observation in enumerate(observations):
        if not isinstance(observation, dict):
            continue
        objective_value = observation.get("objectives", {}).get(objective_name)
        if objective_value is None:
            continue
        objective_value = float(objective_value)
        best_so_far = objective_value if best_so_far is None else _select_best(
            best_so_far,
            objective_value,
            objective_direction,
        )
        history_pairs.append(
            {
                "eval_index": int(observation.get("index", row_index)),
                "x_raw": observation.get("decision_variables", {}),
                "y_raw": objective_value,
                "best_so_far_raw": best_so_far,
                "objective_rank": ranks[len(history_pairs)] if len(ranks) > len(history_pairs) else None,
            }
        )
    return history_pairs

def _ensure_history_pairs(
    history_pairs_full: list[dict[str, Any]] | None,
    dataset_summary: dict[str, Any],
    objective_name: str,
    objective_direction: str,
) -> list[dict[str, Any]]:
    if history_pairs_full:
        return history_pairs_full
    return _history_pairs_from_dataset_summary(dataset_summary, objective_name, objective_direction)

def _top_group_size(num_rows: int) -> int:
    if num_rows <= 0:
        return 0
    return min(num_rows, max(3, int(math.ceil(0.3 * num_rows))))

def _fallback_focus_summary(
    history_pairs_full: list[dict[str, Any]],
    objective_direction: str,
) -> dict[str, Any]:
    values = [float(item["y_raw"]) for item in history_pairs_full]
    sorted_indices = _sorted_eval_indices(values, objective_direction)
    top_size = _top_group_size(len(history_pairs_full))
    top_group_eval_indices = [int(history_pairs_full[index]["eval_index"]) for index in sorted_indices[:top_size]]
    return {
        "top_group_size": top_size,
        "top_group_indices": top_group_eval_indices,
        "mean_abs_residual_full_top": None,
        "mean_abs_residual_full_rest": None,
        "mean_kl_top": None,
        "mean_kl_rest": None,
    }

def _ensure_focus_summary(
    history_focus_summary: dict[str, Any] | None,
    history_pairs_full: list[dict[str, Any]],
    objective_direction: str,
) -> dict[str, Any]:
    if history_focus_summary:
        return history_focus_summary
    return _fallback_focus_summary(history_pairs_full, objective_direction)

def _combine_history_records(
    history_pairs_full: list[dict[str, Any]],
    history_model_diagnostics: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    diagnostics_by_index = {
        int(record["eval_index"]): record
        for record in (history_model_diagnostics or {}).get("records", [])
        if isinstance(record, dict) and record.get("eval_index") is not None
    }
    rows: list[dict[str, Any]] = []
    for pair in history_pairs_full:
        eval_index = int(pair["eval_index"])
        diagnostics = diagnostics_by_index.get(eval_index, {})
        rows.append(
            {
                "eval_index": eval_index,
                "x_raw": pair.get("x_raw"),
                "y_raw": pair.get("y_raw"),
                "best_so_far_raw": pair.get("best_so_far_raw"),
                "objective_rank": pair.get("objective_rank"),
                "pred_full_raw": diagnostics.get("pred_full_raw"),
                "pred_mechanism_raw": diagnostics.get("pred_mechanism_raw"),
                "residual_full_raw": diagnostics.get("residual_full_raw"),
                "residual_mechanism_raw": diagnostics.get("residual_mechanism_raw"),
                "kl_divergence": diagnostics.get("kl_divergence"),
            }
        )
    return rows

def _sorted_combined_history_records(
    history_pairs_full: list[dict[str, Any]],
    history_model_diagnostics: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    rows = _combine_history_records(history_pairs_full, history_model_diagnostics)
    return sorted(rows, key=lambda item: (item.get("objective_rank") is None, item.get("objective_rank"), item["eval_index"]))

def _variable_lines(variable_specs: tuple[Any, ...], config: PromptTaskConfig) -> str:
    rows: list[str] = []
    for spec in variable_specs:
        meaning = config.variable_meanings.get(spec.key, getattr(spec, "description", spec.key))
        unit = getattr(spec, "unit", "")
        unit_text = unit if unit else "none"
        rows.append(
            f"- x_raw[:, {spec.index}] -> {spec.key}; meaning: {meaning}; range: {spec.range_text()}; unit: {unit_text}"
        )
    return "\n".join(rows)

def _stability_probe_lines(variable_specs: tuple[Any, ...]) -> str:
    lower = [float(spec.lower_bound) for spec in variable_specs]
    upper = [float(spec.upper_bound) for spec in variable_specs]
    mid = [0.5 * (low + high) for low, high in zip(lower, upper)]
    lowish = [low + 0.2 * (high - low) for low, high in zip(lower, upper)]
    highish = [low + 0.8 * (high - low) for low, high in zip(lower, upper)]
    rows = [
        {"name": "low_range", **{spec.key: lowish[spec.index] for spec in variable_specs}},
        {"name": "mid_range", **{spec.key: mid[spec.index] for spec in variable_specs}},
        {"name": "high_range", **{spec.key: highish[spec.index] for spec in variable_specs}},
        {"name": "corner_all_lower", **{spec.key: lower[spec.index] for spec in variable_specs}},
        {"name": "corner_all_upper", **{spec.key: upper[spec.index] for spec in variable_specs}},
    ]
    return _pretty_json(rows)

def _python_contract_lines(variable_specs: tuple[Any, ...], input_dim: int) -> str:
    access_examples = "\n".join(
        f"  - `{spec.key} = x_raw[:, {spec.index}]` or `{spec.key} = x_raw[:, {spec.index}:{spec.index + 1}]`"
        for spec in variable_specs
    )
    return f"""
1. The generated code must define `_check_input(x_raw: Tensor) -> Tensor`.
2. The generated code must define `build_raw_feature_functions() -> tuple[list[RawFeatureFn], list[str]]`.
3. `x_raw` is the original raw-space input tensor with shape `[n, {input_dim}]`.
4. `_check_input` must accept a single point of shape `[{input_dim}]` by unsqueezing it to `[1, {input_dim}]`, and reject invalid shapes.
5. Every feature function must start with `x_raw = _check_input(x_raw)`.
6. Access variables only as:
{access_examples}
7. Do not use normalized, standardized, z-scored, or latent coordinates. LIMBO standardizes accepted features externally.
8. Each feature must return a finite Tensor with shape `[n]` or `[n, 1]`.
9. `build_raw_feature_functions()` must not read, assign, slice, or operate on `x_raw` at builder scope.
10. `build_raw_feature_functions()` should only define feature functions, assemble `feature_functions` and `feature_names`, and return them.
11. Do not use imports, comments, docstrings, file I/O, network access, random sampling, global state, or objective-function calls.
12. Protect all denominators that can approach zero, for example with `denom.abs().clamp_min(1e-8)`.
13. Ensure every log/sqrt argument is valid on the full search box.
14. Do not use argument-free `squeeze()`.
""".strip()

def _code_output_requirements(variable_specs: tuple[Any, ...], input_dim: int) -> str:
    return f"""
<Code Output Requirements>
Return exactly one fenced `python` code block and nothing else.
The first characters of the response must be ```python and the final characters must be ```.
The code must be executable with `exec`.
It must define exactly the LIMBO Torch feature-bundle interface below:

```python
def _check_input(x_raw: Tensor) -> Tensor:
    if x_raw.ndim == 1:
        x_raw = x_raw.unsqueeze(0)
    if x_raw.ndim != 2 or x_raw.shape[1] != {input_dim}:
        raise ValueError(...)
    return x_raw

def build_raw_feature_functions() -> tuple[list[RawFeatureFn], list[str]]:
    def feature_1(x_raw: Tensor) -> Tensor:
        x_raw = _check_input(x_raw)
        v0 = x_raw[:, 0]
        return v0

    feature_functions = [feature_1]
    feature_names = ["feature_1"]
    return feature_functions, feature_names
```

{_python_contract_lines(variable_specs, input_dim)}
</Code Output Requirements>
""".strip()

def build_system_prompt(config: PromptTaskConfig) -> str:
    variable_names = ", ".join(config.variable_keys)
    return f"""
You are the mechanism-feature generator used by LIMBO.

Your only job is to generate executable raw-space mechanistic basis functions for a Bayesian optimization surrogate.
LIMBO will validate, standardize, and fit these features inside a mechanism-residual Gaussian process.

Task context:
- Task type: {config.task_label}
- Input dimension: d={config.input_dim}
- Variables in order: {variable_names}

Hard rules:
- Do not propose the next Bayesian optimization query point.
- Do not call, approximate by lookup, or otherwise evaluate the black-box objective.
- Do not hard-code training examples, observation indices, current best points, or observed objective values into the feature code.
- Use historical observations and posterior diagnostics only to design or revise smooth symbolic feature expressions.
- Generate deterministic, vectorized, numerically stable PyTorch code.
- Return only the required Python code block.
""".strip()

def build_initial_prompt(
    *,
    config: PromptTaskConfig,
    variable_specs: tuple[Any, ...],
    metadata: dict[str, Any],
    dataset_summary: dict[str, Any],
    history_pairs_full: list[dict[str, Any]] | None,
    history_focus_summary: dict[str, Any] | None,
) -> str:
    history_rows = _ensure_history_pairs(
        history_pairs_full,
        dataset_summary,
        config.objective_name,
        config.objective_direction,
    )
    focus_summary = _ensure_focus_summary(history_focus_summary, history_rows, config.objective_direction)
    low_feat, high_feat = _feature_count_bounds(config)
    domain_line = (
        config.domain_hint.strip()
        if config.domain_hint.strip()
        else "Prefer smooth domain-relevant interactions, ratios, log transforms, saturation terms, threshold effects, or curvature terms."
    )
    cap_line = (
        f"\nHigh-dimensional cap: return at most {high_feat} features in total."
        if config.max_features is not None
        else ""
    )
    return f"""
<Task Card>
Task: {metadata.get("task_name")}
Task label: {config.task_label}
Objective name: {config.objective_name}
Objective direction: {config.objective_direction}
Objective description: {config.objective_description}

Variables:
{_variable_lines(variable_specs, config)}
</Task Card>

<Data Card>
Initial observations:
{_pretty_json(history_rows)}

Current high-value focus summary:
{_pretty_json(focus_summary)}
</Data Card>

<Instructions>
Design {low_feat} to {high_feat} raw-space mechanistic basis functions for LIMBO.{cap_line}
Use the initial observations to calibrate numerical scales and avoid unsupported structures, without memorizing individual points.
{domain_line}
Before finalizing, mentally test every feature on these representative raw-space points:
{_stability_probe_lines(variable_specs)}
Remove any feature that can produce NaN, Inf, invalid division, invalid log/sqrt, unstable shape, or extreme avoidable magnitude.
</Instructions>

{_code_output_requirements(variable_specs, config.input_dim)}
""".strip()

def build_iteration_prompt(
    *,
    config: PromptTaskConfig,
    variable_specs: tuple[Any, ...],
    metadata: dict[str, Any],
    dataset_summary: dict[str, Any],
    previous_feature_bundle: dict[str, Any],
    history_pairs_full: list[dict[str, Any]] | None,
    history_model_diagnostics: dict[str, Any] | None,
    history_focus_summary: dict[str, Any] | None,
) -> str:
    del metadata
    history_rows = _ensure_history_pairs(
        history_pairs_full,
        dataset_summary,
        config.objective_name,
        config.objective_direction,
    )
    focus_summary = _ensure_focus_summary(history_focus_summary, history_rows, config.objective_direction)
    diagnostics_error = (history_model_diagnostics or {}).get("error")
    diagnostics_eval_order = _combine_history_records(history_rows, history_model_diagnostics)
    diagnostics_ranked = _sorted_combined_history_records(history_rows, history_model_diagnostics)
    diagnostics_section = (
        f"The diagnostic refit failed. Prefer simpler and more stable features.\nError: {diagnostics_error}"
        if diagnostics_error
        else _pretty_json(diagnostics_eval_order)
    )
    ranked_section = (
        _pretty_json(
            {
                "history_focus_summary": focus_summary,
                "records_sorted_by_objective": diagnostics_ranked,
            }
        )
        if not diagnostics_error
        else _pretty_json(focus_summary)
    )
    low_feat, high_feat = _feature_count_bounds(config)
    cap_line = (
        f"\nHigh-dimensional cap: return at most {high_feat} features in total."
        if config.max_features is not None
        else ""
    )
    return f"""
<Task Card>
Task label: {config.task_label}
Objective name: {config.objective_name}
Objective direction: {config.objective_direction}
Objective description: {config.objective_description}

Variables:
{_variable_lines(variable_specs, config)}
</Task Card>

<History Card>
Full observation history:
{_pretty_json(history_rows)}

Current high-value focus summary:
{_pretty_json(focus_summary)}
</History Card>

<Previous Feature Bundle>
{_pretty_json(previous_feature_bundle)}
</Previous Feature Bundle>

<Diagnostic Card>
Per-evaluation full posterior prediction, mechanism-only prediction, residual, and KL discrepancy:
{diagnostics_section}

Records sorted by objective quality with focus diagnostics:
{ranked_section}
</Diagnostic Card>

<Instructions>
Revise the mechanistic basis functions using the observation history and posterior diagnostics.
Prefer local edits when existing features are stable and supported by posterior evidence.
Remove or simplify unstable, redundant, weakly supported, or high-residual features.
If high-value regions show large KL discrepancy between the full posterior and mechanism-only posterior, revise the basis functions to represent missing interactions, curvature, or scale effects in those regions.
Do not optimize the next point and do not encode observed samples as lookup rules.
Keep {low_feat} to {high_feat} features unless a smaller stable set is clearly better.{cap_line}
Before finalizing, mentally test every feature on these representative raw-space points:
{_stability_probe_lines(variable_specs)}
</Instructions>

{_code_output_requirements(variable_specs, config.input_dim)}
""".strip()

def build_final_summary_prompt(
    *,
    config: PromptTaskConfig,
    variable_specs: tuple[Any, ...],
    dataset_summary: dict[str, Any],
    history_pairs_full: list[dict[str, Any]] | None,
    history_model_diagnostics: dict[str, Any] | None,
    history_focus_summary: dict[str, Any] | None,
    feature_evolution_summary: dict[str, Any],
) -> str:
    history_rows = _ensure_history_pairs(
        history_pairs_full,
        dataset_summary,
        config.objective_name,
        config.objective_direction,
    )
    focus_summary = _ensure_focus_summary(history_focus_summary, history_rows, config.objective_direction)
    diagnostics_error = (history_model_diagnostics or {}).get("error")
    diagnostics_section = (
        f"The final diagnostic refit failed. Use history and feature evolution to produce a stable final bundle.\nError: {diagnostics_error}"
        if diagnostics_error
        else _pretty_json(
            {
                "history_focus_summary": focus_summary,
                "records_sorted_by_objective": _sorted_combined_history_records(
                    history_rows,
                    history_model_diagnostics,
                ),
            }
        )
    )
    return f"""
<Task Card>
Task label: {config.task_label}
Objective name: {config.objective_name}
Objective direction: {config.objective_direction}
Objective description: {config.objective_description}

Variables:
{_variable_lines(variable_specs, config)}
</Task Card>

<History Card>
Full observation history:
{_pretty_json(history_rows)}

High-value focus summary:
{_pretty_json(focus_summary)}
</History Card>

<Diagnostic Card>
Final posterior diagnostics:
{diagnostics_section}
</Diagnostic Card>

<Previous Feature Bundle>
Feature evolution across rounds:
{_pretty_json(feature_evolution_summary or {})}
</Previous Feature Bundle>

<Instructions>
Select the final LIMBO mechanistic basis function bundle supported by the history and diagnostics.
Retain stable and useful structures, remove brittle or redundant structures, and keep the code compact.
Do not output prose, candidate points, or objective calls.
</Instructions>

{_code_output_requirements(variable_specs, config.input_dim)}
""".strip()
