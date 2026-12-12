from __future__ import annotations

"""Main entry point for LIMBO."""

import argparse
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

from limbo.acf import MechanismFailureAwareUCB, attach_observation, suggest_next_point
from limbo.code_gen import generate_feature_code, load_feature_bundle, load_feature_bundle_from_code
from limbo.result_io import (
    DualLogger,
    build_final_stage_paths,
    build_round_paths,
    mask_api_key,
    prepare_run_directories,
    save_json,
    save_run_config_snapshot,
    save_text,
)
from limbo.schemas import ObservationRecord, RoundManifest, RunConfig
from limbo.s_model import build_fit_summary_payload, fit_three_stage_model, save_model_package, zscore_denormalize_mean
from limbo.task import AVAILABLE_TASKS, load_prompt_module, load_task_module

Tensor = torch.Tensor

def _parse_seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(part.strip()) for part in str(text).split(",") if part.strip())
    if not seeds:
        raise argparse.ArgumentTypeError("At least one seed is required.")
    return seeds

def _env(name: str) -> str:
    return os.environ.get(name, "").strip()

def _load_dotenv_file(path: Path) -> None:
    if not path.is_file():
        return
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        if not os.environ.get(key):
            os.environ[key] = value

def _load_default_dotenv() -> None:
    candidates: list[Path] = [Path.cwd() / ".env", PROJECT_ROOT / ".env"]
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        _load_dotenv_file(candidate)

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run LIMBO Bayesian optimization.")
    parser.add_argument("--list-tasks", action="store_true", help="List available benchmark tasks and exit.")
    # Sampling, budgets, decoding and acquisition options can be combined independently.
    parser.add_argument("--initial-design", choices=("sobol", "lhs"), default="sobol")
    parser.add_argument("--dimension-budget", action="store_true", help="Use dimension-based budgets unless explicitly overridden.")
    parser.add_argument("--provider-defaults", action="store_true", help="Let the provider choose decoding parameters.")
    parser.add_argument("--sqrt-beta", action="store_true", help="Use sqrt(beta) as the fixed UCB multiplier.")
    parser.add_argument("--raw-kl", action="store_true", help="Use KL directly instead of log1p(KL).")
    parser.add_argument("--adam-only", action="store_true", help="Skip restart expansion and evolutionary refinement.")
    parser.add_argument("--task", default="rosenbrock_dim2", help="Benchmark task name.")
    parser.add_argument("--seeds", type=_parse_seeds, default=(0,), help="Comma-separated seeds, e.g. 0,1,2.")
    parser.add_argument("--initial-points", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=None, help="BO iterations before the final summary stage.")
    parser.add_argument("--initial-seed", type=int, default=42)
    parser.add_argument("--feature-ref-points", type=int, default=5000)
    parser.add_argument("--feature-ref-seed", type=int, default=2026)
    parser.add_argument("--noise-level", type=float, default=0.0)
    parser.add_argument("--fit-steps", type=int, default=1000)
    parser.add_argument("--fit-lr", type=float, default=0.05)
    parser.add_argument("--beta-ucb", type=float, default=2.0)
    parser.add_argument("--lambda-kl", type=float, default=0.05)
    parser.add_argument("--lambda-end", type=float, default=0.0)
    parser.add_argument("--lambda-decay", choices=("none", "cosine", "linear", "harmonic"), default="cosine")
    parser.add_argument("--acq-restarts", type=int, default=12)
    parser.add_argument("--acq-init-candidates", type=int, default=96)
    parser.add_argument("--acq-steps", type=int, default=1000)
    parser.add_argument("--acq-lr", type=float, default=0.05)
    parser.add_argument("--result-root", default="results")
    parser.add_argument("--result-group", default="limbo")
    parser.add_argument("--yahpo-data-dir", default=None, help="Path to yahpo_data directory for HPO benchmarks.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--llm-base-url",
        default=None,
        help="OpenAI-compatible base URL (overrides LIMBO_LLM_BASE_URL).",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="LLM model name (overrides LIMBO_LLM_MODEL).",
    )
    parser.add_argument("--llm-temperature", type=float, default=0.4)
    parser.add_argument("--llm-top-p", type=float, default=0.8)
    parser.add_argument("--llm-top-k", type=int, default=20)
    parser.add_argument("--llm-min-p", type=float, default=0.0)
    parser.add_argument("--llm-presence-penalty", type=float, default=0.0)
    parser.add_argument("--llm-repetition-penalty", type=float, default=1.0)
    parser.add_argument("--llm-seed", type=int, default=3407)
    parser.add_argument("--llm-timeout-s", type=float, default=600.0)
    parser.add_argument("--llm-max-attempts", type=int, default=3)
    parser.add_argument("--llm-enable-thinking", action="store_true")
    parser.add_argument("--llm-thinking-budget", type=int, default=0)
    parser.add_argument("--disable-codegen-validation", action="store_true")
    return parser

def build_config_from_args(args: argparse.Namespace) -> RunConfig:
    _load_default_dotenv()
    api_key = _env("LIMBO_LLM_API_KEY")
    cli_base_url = str(getattr(args, "llm_base_url", None) or "").strip()
    cli_model = str(getattr(args, "llm_model", None) or "").strip()
    base_url = cli_base_url or _env("LIMBO_LLM_BASE_URL")
    model = cli_model or _env("LIMBO_LLM_MODEL")
    missing = [
        name
        for name, value in (
            ("LIMBO_LLM_API_KEY", api_key),
            ("LIMBO_LLM_BASE_URL", base_url),
            ("LIMBO_LLM_MODEL", model),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Missing required LLM configuration: "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill in your credentials, or set "
            "LIMBO_LLM_API_KEY, LIMBO_LLM_BASE_URL, and LIMBO_LLM_MODEL "
            "(you can also override base URL/model via --llm-base-url and --llm-model; "
            "see README.md -> LLM Configuration)."
        )

    initial_points, rounds = 6, 10
    if args.dimension_budget and (args.initial_points is None or args.rounds is None):
        task = load_task_module(args.task)
        dim = len(task.build_variable_specs(seed=args.seeds[0]))
        initial_points, rounds = {2: (6, 10), 3: (8, 12), 4: (10, 20), 6: (15, 25), 30: (50, 70)}[dim]

    return RunConfig(
        task_name=str(args.task),
        initial_design=args.initial_design,
        dimension_budget=args.dimension_budget,
        provider_defaults=args.provider_defaults,
        sqrt_beta=args.sqrt_beta,
        raw_kl=args.raw_kl,
        adam_only=args.adam_only,
        seeds=tuple(args.seeds),
        initial_points=initial_points if args.initial_points is None else args.initial_points,
        optimization_rounds=rounds if args.rounds is None else args.rounds,
        initial_seed=int(args.initial_seed),
        feature_ref_points=int(args.feature_ref_points),
        feature_ref_seed=int(args.feature_ref_seed),
        benchmark_noise_level=float(args.noise_level),
        fit_steps_stage1=int(args.fit_steps),
        fit_steps_stage2=int(args.fit_steps),
        fit_steps_stage3=int(args.fit_steps),
        fit_lr_stage1=float(args.fit_lr),
        fit_lr_stage2=float(args.fit_lr),
        fit_lr_stage3=float(args.fit_lr),
        acquisition_beta_ucb=float(args.beta_ucb),
        acquisition_lambda_kl=float(args.lambda_kl),
        acquisition_lambda_end=float(args.lambda_end),
        acquisition_lambda_decay_type=args.lambda_decay,
        acquisition_num_restarts=int(args.acq_restarts),
        acquisition_num_init_candidates=int(args.acq_init_candidates),
        acquisition_num_steps=int(args.acq_steps),
        acquisition_lr=float(args.acq_lr),
        llm_base_url=base_url,
        llm_api_key=api_key,
        llm_model=model,
        llm_temperature=float(args.llm_temperature),
        llm_top_p=float(args.llm_top_p),
        llm_top_k=int(args.llm_top_k),
        llm_min_p=float(args.llm_min_p),
        llm_presence_penalty=float(args.llm_presence_penalty),
        llm_repetition_penalty=float(args.llm_repetition_penalty),
        llm_seed=int(args.llm_seed),
        llm_enable_thinking=bool(args.llm_enable_thinking),
        llm_thinking_budget=int(args.llm_thinking_budget),
        llm_timeout_s=float(args.llm_timeout_s),
        llm_max_attempts=int(args.llm_max_attempts),
        codegen_enable_validation=not bool(args.disable_codegen_validation),
        covariance_initial_jitter=1e-5,
        covariance_max_jitter_steps=12,
        theta_cov_jitter=1e-5,
        posterior_var_floor=1e-8,
        result_root=str(args.result_root),
        result_group=str(args.result_group),
        device=str(args.device),
    )

def _scalar(value: Tensor | float | int) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().reshape(-1)[0].item())
    return float(value)

def _to_float_list(x: Tensor) -> list[float]:
    return [float(v) for v in x.detach().cpu().reshape(-1).tolist()]

def _objective_mode(objective_direction: str | None) -> str:
    mode = str(objective_direction or "maximize").strip().lower()
    if mode not in {"maximize", "minimize"}:
        raise ValueError(f"Unsupported objective_direction: {objective_direction!r}")
    return mode

def _internal_loss_from_objective(objective_value: float, objective_direction: str) -> float:
    mode = _objective_mode(objective_direction)
    return -float(objective_value) if mode == "maximize" else float(objective_value)

def _select_best_objective_value(values: list[float], objective_direction: str) -> float:
    mode = _objective_mode(objective_direction)
    if not values:
        raise ValueError("values must not be empty")
    return max(values) if mode == "maximize" else min(values)

def _resolve_compute_device(config_value: RunConfig) -> torch.device:
    requested = str(config_value.device).strip().lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("config.device='cuda' but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _observation_record(
    *,
    index: int,
    stage: str,
    round_index: int | None,
    x_raw: Tensor,
    y_raw: Tensor | float,
    bounds: Tensor,
    variable_specs: tuple[Any, ...],
    objective_name: str,
    objective_direction: str,
    raw_to_scaled_fn: Any,
    normalization_diagnostics_fn: Any,
    raw_variable_mapping_fn: Any,
) -> ObservationRecord:
    x_raw_row = x_raw.reshape(1, -1)
    x_scaled_row = raw_to_scaled_fn(x_raw_row, bounds)
    diagnostics = normalization_diagnostics_fn(x_raw_row, bounds)
    objective_value = _scalar(y_raw)
    return ObservationRecord(
        index=index,
        stage=stage,
        round_index=round_index,
        decision_variables=raw_variable_mapping_fn(_to_float_list(x_raw_row.squeeze(0)), variable_specs),
        scaled_variables=raw_variable_mapping_fn(_to_float_list(x_scaled_row.squeeze(0)), variable_specs),
        normalization={
            "scaled_unclamped": diagnostics["scaled_unclamped"][0],
            "scaled_clamped": diagnostics["scaled_clamped"][0],
            "max_abs_bound_violation": diagnostics["max_abs_bound_violation"],
            "within_bounds": diagnostics["within_bounds"],
        },
        objectives={
            objective_name: objective_value,
            "loss": _internal_loss_from_objective(objective_value, objective_direction),
        },
    )

def _append_observations(
    *,
    observations: list[ObservationRecord],
    x_raw: Tensor,
    y_raw: Tensor,
    bounds: Tensor,
    variable_specs: tuple[Any, ...],
    stage: str,
    round_index: int | None,
    objective_name: str,
    objective_direction: str,
    raw_to_scaled_fn: Any,
    normalization_diagnostics_fn: Any,
    raw_variable_mapping_fn: Any,
) -> None:
    for row_index in range(x_raw.shape[0]):
        observations.append(
            _observation_record(
                index=len(observations),
                stage=stage,
                round_index=round_index,
                x_raw=x_raw[row_index],
                y_raw=y_raw[row_index],
                bounds=bounds,
                variable_specs=variable_specs,
                objective_name=objective_name,
                objective_direction=objective_direction,
                raw_to_scaled_fn=raw_to_scaled_fn,
                normalization_diagnostics_fn=normalization_diagnostics_fn,
                raw_variable_mapping_fn=raw_variable_mapping_fn,
            )
        )

def _dataset_summary(
    observations: list[ObservationRecord],
    objective_name: str,
    objective_direction: str,
) -> dict[str, Any]:
    if not observations:
        return {
            "num_observations": 0,
            "objective_name": objective_name,
            "objective_direction": _objective_mode(objective_direction),
            "best_by_objective": None,
            "latest_observation": None,
            "observations": [],
        }
    reverse = _objective_mode(objective_direction) == "maximize"
    best = sorted(observations, key=lambda item: item.objectives[objective_name], reverse=reverse)[0]
    top3 = sorted(observations, key=lambda item: item.objectives[objective_name], reverse=reverse)[:3]
    return {
        "num_observations": len(observations),
        "objective_name": objective_name,
        "objective_direction": _objective_mode(objective_direction),
        "best_by_objective": best.to_dict(),
        "top_3_by_objective": [item.to_dict() for item in top3],
        "latest_observation": observations[-1].to_dict(),
        "observations": [item.to_dict() for item in observations],
    }

def _objective_sorted_indices(values: list[float], objective_direction: str) -> list[int]:
    if _objective_mode(objective_direction) == "maximize":
        return sorted(range(len(values)), key=lambda index: (-values[index], index))
    return sorted(range(len(values)), key=lambda index: (values[index], index))

def _objective_ranks(values: list[float], objective_direction: str) -> list[int]:
    ranks = [0 for _ in values]
    for rank, index in enumerate(_objective_sorted_indices(values, objective_direction), start=1):
        ranks[index] = rank
    return ranks

def _history_pairs_full(
    observations: list[ObservationRecord],
    objective_name: str,
    objective_direction: str,
) -> list[dict[str, Any]]:
    if not observations:
        return []
    objective_values = [float(item.objectives[objective_name]) for item in observations]
    objective_ranks = _objective_ranks(objective_values, objective_direction)
    history_rows: list[dict[str, Any]] = []
    best_so_far: float | None = None
    for row_index, observation in enumerate(observations):
        objective_value = float(observation.objectives[objective_name])
        best_so_far = objective_value if best_so_far is None else _select_best_objective_value(
            [best_so_far, objective_value],
            objective_direction,
        )
        history_rows.append(
            {
                "eval_index": int(observation.index),
                "x_raw": observation.decision_variables,
                "y_raw": objective_value,
                "best_so_far_raw": best_so_far,
                "objective_rank": objective_ranks[row_index],
            }
        )
    return history_rows

def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))

def _history_focus_summary(
    history_pairs_full: list[dict[str, Any]],
    history_model_diagnostics: dict[str, Any] | None,
) -> dict[str, Any]:
    num_rows = len(history_pairs_full)
    top_group_size = min(num_rows, max(3, int(math.ceil(0.3 * num_rows)))) if num_rows > 0 else 0
    ranked_rows = sorted(history_pairs_full, key=lambda item: (item["objective_rank"], item["eval_index"]))
    top_group_indices = [int(item["eval_index"]) for item in ranked_rows[:top_group_size]]
    top_group_set = set(top_group_indices)
    diagnostics_by_index = {
        int(record["eval_index"]): record
        for record in (history_model_diagnostics or {}).get("records", [])
        if isinstance(record, dict) and record.get("eval_index") is not None
    }
    residual_top: list[float] = []
    residual_rest: list[float] = []
    kl_top: list[float] = []
    kl_rest: list[float] = []
    for eval_index, record in diagnostics_by_index.items():
        residual = record.get("residual_full_raw")
        kl_value = record.get("kl_divergence")
        if eval_index in top_group_set:
            if residual is not None:
                residual_top.append(abs(float(residual)))
            if kl_value is not None:
                kl_top.append(float(kl_value))
        else:
            if residual is not None:
                residual_rest.append(abs(float(residual)))
            if kl_value is not None:
                kl_rest.append(float(kl_value))
    return {
        "top_group_size": top_group_size,
        "top_group_indices": top_group_indices,
        "mean_abs_residual_full_top": _mean_or_none(residual_top),
        "mean_abs_residual_full_rest": _mean_or_none(residual_rest),
        "mean_kl_top": _mean_or_none(kl_top),
        "mean_kl_rest": _mean_or_none(kl_rest),
    }

def _simple_rows(
    x_raw: Tensor,
    y_raw: Tensor,
    variable_specs: tuple[Any, ...],
    raw_variable_mapping_fn: Any,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row_index in range(x_raw.shape[0]):
        rows.append(
            {
                "index": row_index,
                "x_raw": raw_variable_mapping_fn(_to_float_list(x_raw[row_index]), variable_specs),
                "y": _scalar(y_raw[row_index]),
            }
        )
    return rows

def _compute_lambda_kl(config_value: RunConfig, round_index: int) -> float:
    if config_value.acquisition_lambda_decay_type == "harmonic":
        return config_value.acquisition_lambda_kl / (round_index + 1)
    if config_value.optimization_rounds <= 1:
        return float(config_value.acquisition_lambda_kl)
    total_rounds = max(1, config_value.optimization_rounds - 1)
    progress = round_index / total_rounds
    if config_value.acquisition_lambda_decay_type == "cosine":
        return float(
            config_value.acquisition_lambda_end
            + 0.5
            * (config_value.acquisition_lambda_kl - config_value.acquisition_lambda_end)
            * (1.0 + math.cos(math.pi * progress))
        )
    if config_value.acquisition_lambda_decay_type == "linear":
        return float(
            config_value.acquisition_lambda_kl
            - progress * (config_value.acquisition_lambda_kl - config_value.acquisition_lambda_end)
        )
    return float(config_value.acquisition_lambda_kl)

def _previous_feature_bundle(codegen_result: Any | None) -> dict[str, Any] | None:
    if codegen_result is None:
        return None
    validation_details = codegen_result.validation.get("details", {}) if isinstance(codegen_result.validation, dict) else {}
    return {
        "feature_names": codegen_result.feature_names,
        "overall_rationale": codegen_result.overall_rationale,
        "feature_rationales": codegen_result.feature_rationales,
        "numerical_stability_notes": codegen_result.numerical_stability_notes,
        "boundary_diagnostics": {
            "raw_corner_max_abs": validation_details.get("raw_corner_max_abs", []),
            "standardized_corner_max_abs": validation_details.get("standardized_corner_max_abs", []),
            "has_nonfinite_on_boundary": bool(validation_details.get("has_nonfinite_on_boundary", False)),
            "warning_messages": validation_details.get("warning_messages", []),
        },
    }

def _latest_point_feedback(latest_suggestion: Any | None) -> dict[str, Any] | None:
    if latest_suggestion is None:
        return None
    return latest_suggestion.to_dict()

def _feature_evolution_summary(history: list[Any]) -> dict[str, Any]:
    return {
        "num_feature_generations": len(history),
        "rounds": [
            {
                "stage": item.stage,
                "feature_names": item.feature_names,
                "overall_rationale": item.overall_rationale,
                "feature_rationales": item.feature_rationales,
            }
            for item in history
        ],
    }

def _history_model_diagnostics(
    *,
    previous_codegen_result: Any | None,
    bounds: Tensor,
    train_x_raw: Tensor,
    train_y_raw: Tensor,
    feature_ref_x_raw: Tensor,
    config_value: RunConfig,
    objective_direction: str,
    logger: Any | None,
) -> dict[str, Any] | None:
    if previous_codegen_result is None:
        return None
    if logger is not None:
        logger.section("Diagnostic Refit")
    try:
        raw_feature_functions, feature_names = load_feature_bundle_from_code(previous_codegen_result.code)
        diagnostic_fit = fit_three_stage_model(
            bounds=bounds,
            raw_feature_functions=raw_feature_functions,
            feature_names=feature_names,
            train_x_raw=train_x_raw,
            train_y_raw=train_y_raw,
            feature_ref_x_raw=feature_ref_x_raw,
            config=config_value,
            logger=None,
        )
        diagnostic_model = diagnostic_fit.final_model
        if diagnostic_model is None:
            raise RuntimeError("diagnostic_fit.final_model is empty")
        with torch.no_grad():
            full_prediction = diagnostic_model.predict(train_x_raw)
            mechanism_prediction = diagnostic_model.mechanism_predict(train_x_raw)
            full_prediction_raw = zscore_denormalize_mean(
                full_prediction.mean.reshape(-1),
                diagnostic_fit.target_normalization,
            ).reshape(-1)
            mechanism_prediction_raw = zscore_denormalize_mean(
                mechanism_prediction.mean.reshape(-1),
                diagnostic_fit.target_normalization,
            ).reshape(-1)
        acquisition = MechanismFailureAwareUCB(
            model=diagnostic_model,
            objective_direction=objective_direction,
            beta_ucb=config_value.acquisition_beta_ucb,
            lambda_kl=config_value.acquisition_lambda_kl,
            var_floor=1e-8,
            smooth_floor_tau=1e-6,
            num_restarts=config_value.acquisition_num_restarts,
            num_init_candidates=config_value.acquisition_num_init_candidates,
            num_steps=config_value.acquisition_num_steps,
            lr=config_value.acquisition_lr,
            seed=0,
            verbose=False,
            log_interval=max(10, config_value.acquisition_num_steps // 40) if config_value.acquisition_num_steps > 0 else 10,
        )
        components = acquisition.evaluate_from_raw(train_x_raw)
        observed_values = [float(item) for item in train_y_raw.detach().cpu().reshape(-1).tolist()]
        objective_ranks = _objective_ranks(observed_values, objective_direction)
        full_raw_values = [float(item) for item in full_prediction_raw.detach().cpu().reshape(-1).tolist()]
        mechanism_raw_values = [float(item) for item in mechanism_prediction_raw.detach().cpu().reshape(-1).tolist()]
        kl_values = [float(item) for item in components.kl.detach().cpu().reshape(-1).tolist()]
        records: list[dict[str, Any]] = []
        for row_index, observed_value in enumerate(observed_values):
            records.append(
                {
                    "eval_index": row_index,
                    "pred_full_raw": full_raw_values[row_index],
                    "pred_mechanism_raw": mechanism_raw_values[row_index],
                    "residual_full_raw": full_raw_values[row_index] - observed_value,
                    "residual_mechanism_raw": mechanism_raw_values[row_index] - observed_value,
                    "kl_divergence": kl_values[row_index],
                    "objective_rank": objective_ranks[row_index],
                }
            )
        summary = {
            "error": None,
            "records": records,
            "feature_names": list(feature_names),
        }
        if logger is not None:
            logger.log(
                f"diagnostic_refit_success feature_names={list(feature_names)} "
                f"history_count={len(records)}"
            )
        return summary
    except Exception as error:
        message = repr(error)
        if logger is not None:
            logger.log(f"diagnostic_refit_failed error={message}")
        return {"error": message, "records": []}

def run_task_seed(seed: int, config_value: RunConfig) -> dict[str, Any]:
    config_value.validate()
    device = _resolve_compute_device(config_value)
    evaluator_device = "cpu"
    dtype = torch.float64
    task_module = load_task_module(config_value.task_name)
    prompt_module = load_prompt_module(config_value.task_name)
    task_metadata = task_module.build_task_metadata(seed=seed)
    objective_name = str(task_metadata.get("objective_name", "objective"))
    objective_direction = _objective_mode(task_metadata.get("objective_direction", "maximize"))
    variable_specs = task_module.build_variable_specs(seed=seed)
    bounds = task_module.build_bounds(variable_specs, device=device, dtype=dtype)

    snapshot = prepare_run_directories(config_value.result_root, config_value.task_name, config_value.result_group, seed)
    save_run_config_snapshot(snapshot, config_value, seed)
    run_logger = DualLogger(snapshot.logs_dir / "run.log", prefix=f"[LIMBO][seed={seed}]")
    run_logger.section("Run Start")
    run_logger.log(f"output_dir={snapshot.seed_root}")
    run_logger.log(f"llm_model={config_value.llm_model}")
    run_logger.log(
        "llm_sampling=provider defaults" if config_value.provider_defaults else "llm_sampling="
        f"temperature={config_value.llm_temperature}, "
        f"top_p={config_value.llm_top_p}, "
        f"top_k={config_value.llm_top_k}, "
        f"min_p={config_value.llm_min_p}, "
        f"presence_penalty={config_value.llm_presence_penalty}, "
        f"repetition_penalty={config_value.llm_repetition_penalty}, "
        f"seed={config_value.llm_seed}, "
        f"enable_thinking={config_value.llm_enable_thinking}, "
        f"thinking_budget={config_value.llm_thinking_budget}"
    )
    run_logger.log(f"llm_base_url={config_value.llm_base_url}")
    run_logger.log(f"llm_max_attempts={config_value.llm_max_attempts}")
    run_logger.log(f"codegen_enable_validation={config_value.codegen_enable_validation}")
    run_logger.log(f"requested_device={config_value.device}")
    run_logger.log(f"compute_device={device}")
    run_logger.log(f"evaluator_device={evaluator_device}")

    experiment_benchmark = task_module.build_experiment_evaluator(
        seed=seed,
        config=config_value,
        show_progress=True,
        evaluator_device=evaluator_device,
    )

    feature_ref_x_raw = task_module.draw_feature_reference_design(
        config_value.feature_ref_points,
        bounds,
        seed=config_value.feature_ref_seed + seed * 1000,
        device=device,
        dtype=dtype,
    )

    if config_value.initial_design == "lhs":
        from scipy.stats import qmc

        design = qmc.LatinHypercube(d=len(variable_specs), seed=config_value.initial_seed + seed * 1000)
        unit = torch.as_tensor(design.random(config_value.initial_points), device=device, dtype=dtype)
        initial_x_raw = bounds[0] + (bounds[1] - bounds[0]) * unit
        if config_value.task_name in AVAILABLE_TASKS["hpo"]:
            from limbo.task.hpo_common import snap_integer_variables

            initial_x_raw = snap_integer_variables(initial_x_raw, variable_specs)
    else:
        initial_x_raw = task_module.draw_initial_design(
            config_value.initial_points,
            bounds,
            seed=config_value.initial_seed + seed * 1000,
            device=device,
            dtype=dtype,
        )
    train_x_raw = initial_x_raw.clone()
    train_y_raw = task_module.evaluate_points(
        experiment_benchmark,
        train_x_raw,
        variable_specs=variable_specs,
        bounds=bounds,
    )

    observations: list[ObservationRecord] = []
    _append_observations(
        observations=observations,
        x_raw=train_x_raw,
        y_raw=train_y_raw,
        bounds=bounds,
        variable_specs=variable_specs,
        stage="initial_design",
        round_index=None,
        objective_name=objective_name,
        objective_direction=objective_direction,
        raw_to_scaled_fn=task_module.raw_to_scaled,
        normalization_diagnostics_fn=task_module.normalization_diagnostics,
        raw_variable_mapping_fn=task_module.raw_variable_mapping,
    )
    initial_dataset_payload = {
        "artifact_type": f"limbo_{config_value.task_name}_initial_dataset",
        "format_version": 1,
        "dataset": _dataset_summary(observations, objective_name, objective_direction),
    }
    save_json(snapshot.data_dir / "initial_dataset.json", initial_dataset_payload)
    save_json(snapshot.data_dir / "history_dataset.json", initial_dataset_payload)
    save_json(
        snapshot.simple_data_dir / "initial_design_simple.json",
        {
            "artifact_type": f"limbo_{config_value.task_name}_initial_design_simple",
            "format_version": 1,
            "seed": seed,
            "records": _simple_rows(train_x_raw, train_y_raw, variable_specs, task_module.raw_variable_mapping),
        },
    )
    save_json(
        snapshot.simple_data_dir / "optimization_trace_simple.json",
        {
            "artifact_type": f"limbo_{config_value.task_name}_optimization_trace_simple",
            "format_version": 1,
            "seed": seed,
            "last_completed_round": None,
            "records": _simple_rows(train_x_raw, train_y_raw, variable_specs, task_module.raw_variable_mapping),
        },
    )

    previous_codegen_result = None
    latest_suggestion = None
    codegen_history: list[Any] = []
    manifests: list[RoundManifest] = []

    for round_index in range(config_value.optimization_rounds):
        round_paths = build_round_paths(snapshot, round_index)
        round_logger = DualLogger(
            round_paths["fit_log"],
            prefix=f"[LIMBO][seed={seed}][round={round_index:02d}]",
        )
        current_lambda_kl = _compute_lambda_kl(config_value, round_index)
        round_logger.section(f"Round {round_index:02d}")
        round_logger.log(f"current_dataset_size={len(observations)}")
        round_logger.log(
            f"current_best_observed={_dataset_summary(observations, objective_name, objective_direction)['best_by_objective']['objectives'][objective_name]:.6f}"
        )
        round_logger.log(f"current_lambda_kl={current_lambda_kl:.6f}")
        round_logger.log(f"llm_base_url={config_value.llm_base_url}")
        round_logger.log(f"llm_model={config_value.llm_model}")
        round_logger.log(
            "llm_sampling=provider defaults" if config_value.provider_defaults else "llm_sampling="
            f"temperature={config_value.llm_temperature}, "
            f"top_p={config_value.llm_top_p}, "
            f"top_k={config_value.llm_top_k}, "
            f"min_p={config_value.llm_min_p}, "
            f"presence_penalty={config_value.llm_presence_penalty}, "
            f"repetition_penalty={config_value.llm_repetition_penalty}, "
            f"seed={config_value.llm_seed}, "
            f"enable_thinking={config_value.llm_enable_thinking}, "
            f"thinking_budget={config_value.llm_thinking_budget}"
        )
        round_logger.log(f"api_key_masked={mask_api_key(config_value.llm_api_key)}")
        round_logger.log(f"llm_max_attempts={config_value.llm_max_attempts}")
        round_logger.log(f"codegen_enable_validation={config_value.codegen_enable_validation}")
        round_logger.log(f"compute_device={device}")

        llm_stage = "initialization" if round_index == 0 else "iteration"
        history_pairs_full = _history_pairs_full(observations, objective_name, objective_direction)
        history_model_diagnostics = _history_model_diagnostics(
            previous_codegen_result=previous_codegen_result if round_index > 0 else None,
            bounds=bounds,
            train_x_raw=train_x_raw,
            train_y_raw=train_y_raw,
            feature_ref_x_raw=feature_ref_x_raw,
            config_value=config_value,
            objective_direction=objective_direction,
            logger=round_logger,
        )
        history_focus_summary = _history_focus_summary(history_pairs_full, history_model_diagnostics)
        llm_context = {
            "stage": llm_stage,
            "dataset_summary": _dataset_summary(observations, objective_name, objective_direction),
            "history_pairs_full": history_pairs_full,
            "history_model_diagnostics": history_model_diagnostics,
            "history_focus_summary": history_focus_summary,
        }
        if round_index > 0:
            llm_context["previous_feature_bundle"] = _previous_feature_bundle(previous_codegen_result)
            llm_context["latest_point_feedback"] = _latest_point_feedback(latest_suggestion)
        save_json(round_paths["llm_context"], llm_context)

        codegen_result = generate_feature_code(
            stage=llm_stage,
            variable_specs=variable_specs,
            llm_context=llm_context,
            llm_config=config_value.to_dict(mask_secrets=False),
            previous_result=previous_codegen_result,
            allow_fallback=round_index > 0,
            build_messages_fn=prompt_module.build_messages,
            logger=round_logger,
            show_progress=True,
            attempt_dir=round_paths["artifact"].parent / "attempts",
        )
        round_logger.log(
            f"artifact_source={codegen_result.source} validation_passed={codegen_result.validation.get('passed')} "
            f"actual_attempt_count={codegen_result.actual_attempt_count} feature_names={codegen_result.feature_names}"
        )
        save_json(round_paths["artifact"], codegen_result.to_dict())
        save_json(round_paths["llm_context"], llm_context)
        save_text(round_paths["code"], codegen_result.code)
        save_text(round_paths["llm_response"], codegen_result.raw_response)
        save_text(round_paths["llm_reasoning"], codegen_result.reasoning_content)

        raw_feature_functions, feature_names = load_feature_bundle(round_paths["code"])
        fit_result = fit_three_stage_model(
            bounds=bounds,
            raw_feature_functions=raw_feature_functions,
            feature_names=feature_names,
            train_x_raw=train_x_raw,
            train_y_raw=train_y_raw,
            feature_ref_x_raw=feature_ref_x_raw,
            config=config_value,
            logger=round_logger,
        )
        save_json(
            round_paths["fit_summary"],
            build_fit_summary_payload(
                stage="optimization",
                round_index=round_index,
                fit_result=fit_result,
                dataset_summary=_dataset_summary(observations, objective_name, objective_direction),
                task_name=config_value.task_name,
            ),
        )
        save_model_package(
            path=round_paths["model_package"],
            fit_result=fit_result,
            feature_code=codegen_result.code,
            config=config_value,
            seed=seed,
            round_index=round_index,
        )

        suggestion, acquisition_trace = suggest_next_point(
            model=fit_result.final_model,
            variable_specs=variable_specs,
            bounds=bounds,
            target_normalization=fit_result.target_normalization,
            objective_name=objective_name,
            objective_direction=objective_direction,
            raw_to_scaled_fn=task_module.raw_to_scaled,
            raw_variable_mapping_fn=task_module.raw_variable_mapping,
            beta_ucb=config_value.acquisition_beta_ucb,
            sqrt_beta=config_value.sqrt_beta,
            raw_kl=config_value.raw_kl,
            adam_only=config_value.adam_only,
            lambda_kl=current_lambda_kl,
            num_restarts=config_value.acquisition_num_restarts,
            num_init_candidates=config_value.acquisition_num_init_candidates,
            num_steps=config_value.acquisition_num_steps,
            lr=config_value.acquisition_lr,
            seed=round_index + 11,
            round_index=round_index,
            logger=round_logger,
        )
        save_json(round_paths["acquisition_trace"], acquisition_trace.to_dict())

        new_x_raw = torch.tensor(
            [list(suggestion.x_raw.values())],
            device=device,
            dtype=dtype,
        )
        task_module.assert_in_bounds(new_x_raw, bounds, label=f"round_{round_index:02d}_suggestion")
        new_y_raw = task_module.evaluate_points(
            experiment_benchmark,
            new_x_raw,
            variable_specs=variable_specs,
            bounds=bounds,
        )
        suggestion = attach_observation(suggestion, _scalar(new_y_raw), round_logger)
        current_best_after_round = _select_best_objective_value(
            [
                float(obs.objectives[objective_name])
                for obs in observations
            ]
            + [float(_scalar(new_y_raw))],
            objective_direction,
        )
        round_logger.log(f"new_best_after_round={current_best_after_round:.6f}")

        train_x_raw = torch.cat([train_x_raw, new_x_raw], dim=0)
        train_y_raw = torch.cat([train_y_raw, new_y_raw], dim=0)
        _append_observations(
            observations=observations,
            x_raw=new_x_raw,
            y_raw=new_y_raw,
            bounds=bounds,
            variable_specs=variable_specs,
            stage="optimization",
            round_index=round_index,
            objective_name=objective_name,
            objective_direction=objective_direction,
            raw_to_scaled_fn=task_module.raw_to_scaled,
            normalization_diagnostics_fn=task_module.normalization_diagnostics,
            raw_variable_mapping_fn=task_module.raw_variable_mapping,
        )
        round_logger.log(f"dataset_size_after_round={len(observations)}")
        round_logger.section(f"Iteration {round_index:02d} Result")
        round_logger.log(f"iter={round_index:02d}")
        round_logger.log(f"sampled_x_raw={suggestion.x_raw}")
        round_logger.log(f"sampled_{objective_name}={_scalar(new_y_raw):.6f}")
        round_logger.log(f"current_best_{objective_name}={current_best_after_round:.6f}")

        save_json(round_paths["suggested_experiment"], suggestion.to_dict())
        save_json(
            round_paths["dataset_after"],
            {
                "artifact_type": f"limbo_{config_value.task_name}_round_dataset_after",
                "format_version": 1,
                "round_index": round_index,
                "dataset": _dataset_summary(observations, objective_name, objective_direction),
            },
        )
        save_json(
            snapshot.data_dir / "history_dataset.json",
            {
                "artifact_type": f"limbo_{config_value.task_name}_history_dataset",
                "format_version": 1,
                "dataset": _dataset_summary(observations, objective_name, objective_direction),
            },
        )
        save_json(
            snapshot.simple_data_dir / "optimization_trace_simple.json",
            {
                "artifact_type": f"limbo_{config_value.task_name}_optimization_trace_simple",
                "format_version": 1,
                "seed": seed,
                "last_completed_round": round_index,
                "records": _simple_rows(train_x_raw, train_y_raw, variable_specs, task_module.raw_variable_mapping),
            },
        )

        manifests.append(
            RoundManifest(
                round_index=round_index,
                stage_name="optimization",
                llm_context_path=str(round_paths["llm_context"]),
                artifact_path=str(round_paths["artifact"]),
                code_path=str(round_paths["code"]),
                llm_response_path=str(round_paths["llm_response"]),
                llm_reasoning_path=str(round_paths["llm_reasoning"]),
                fit_summary_path=str(round_paths["fit_summary"]),
                model_package_path=str(round_paths["model_package"]),
                acquisition_trace_path=str(round_paths["acquisition_trace"]),
                suggested_experiment_path=str(round_paths["suggested_experiment"]),
                dataset_after_path=str(round_paths["dataset_after"]),
                artifact_source=codegen_result.source,
                actual_attempt_count=codegen_result.actual_attempt_count,
            )
        )
        previous_codegen_result = codegen_result
        latest_suggestion = suggestion
        codegen_history.append(codegen_result)

    save_json(
        snapshot.data_dir / "final_dataset.json",
        {
            "artifact_type": f"limbo_{config_value.task_name}_final_dataset",
            "format_version": 1,
            "dataset": _dataset_summary(observations, objective_name, objective_direction),
        },
    )
    final_paths = build_final_stage_paths(snapshot)
    final_logger = DualLogger(final_paths["fit_log"], prefix=f"[LIMBO][seed={seed}][final]")
    final_history_pairs = _history_pairs_full(observations, objective_name, objective_direction)
    final_history_diagnostics = _history_model_diagnostics(
        previous_codegen_result=previous_codegen_result,
        bounds=bounds,
        train_x_raw=train_x_raw,
        train_y_raw=train_y_raw,
        feature_ref_x_raw=feature_ref_x_raw,
        config_value=config_value,
        objective_direction=objective_direction,
        logger=final_logger,
    )
    final_history_focus = _history_focus_summary(final_history_pairs, final_history_diagnostics)
    final_context = {
        "stage": "final_summary",
        "dataset_summary": _dataset_summary(observations, objective_name, objective_direction),
        "history_pairs_full": final_history_pairs,
        "history_model_diagnostics": final_history_diagnostics,
        "history_focus_summary": final_history_focus,
        "feature_evolution_summary": _feature_evolution_summary(codegen_history),
    }
    save_json(final_paths["llm_context"], final_context)
    final_logger.section("Final Stage")
    final_logger.log(f"llm_base_url={config_value.llm_base_url}")
    final_logger.log(f"llm_model={config_value.llm_model}")
    final_logger.log(
        "llm_sampling=provider defaults" if config_value.provider_defaults else "llm_sampling="
        f"temperature={config_value.llm_temperature}, "
        f"top_p={config_value.llm_top_p}, "
        f"top_k={config_value.llm_top_k}, "
        f"min_p={config_value.llm_min_p}, "
        f"presence_penalty={config_value.llm_presence_penalty}, "
        f"repetition_penalty={config_value.llm_repetition_penalty}, "
        f"seed={config_value.llm_seed}, "
        f"enable_thinking={config_value.llm_enable_thinking}, "
        f"thinking_budget={config_value.llm_thinking_budget}"
    )
    final_logger.log(f"api_key_masked={mask_api_key(config_value.llm_api_key)}")
    final_logger.log(f"llm_max_attempts={config_value.llm_max_attempts}")
    final_logger.log(f"codegen_enable_validation={config_value.codegen_enable_validation}")
    final_logger.log(f"compute_device={device}")
    final_codegen = generate_feature_code(
        stage="final_summary",
        variable_specs=variable_specs,
        llm_context=final_context,
        llm_config=config_value.to_dict(mask_secrets=False),
        previous_result=previous_codegen_result,
        allow_fallback=previous_codegen_result is not None,
        build_messages_fn=prompt_module.build_messages,
        logger=final_logger,
        show_progress=True,
        attempt_dir=final_paths["artifact"].parent / "attempts",
    )
    final_logger.log(
        f"artifact_source={final_codegen.source} validation_passed={final_codegen.validation.get('passed')} "
        f"actual_attempt_count={final_codegen.actual_attempt_count} feature_names={final_codegen.feature_names}"
    )
    save_json(final_paths["artifact"], final_codegen.to_dict())
    save_text(final_paths["code"], final_codegen.code)
    save_text(final_paths["llm_response"], final_codegen.raw_response)
    save_text(final_paths["llm_reasoning"], final_codegen.reasoning_content)
    final_raw_feature_functions, final_feature_names = load_feature_bundle(final_paths["code"])
    final_fit_result = fit_three_stage_model(
        bounds=bounds,
        raw_feature_functions=final_raw_feature_functions,
        feature_names=final_feature_names,
        train_x_raw=train_x_raw,
        train_y_raw=train_y_raw,
        feature_ref_x_raw=feature_ref_x_raw,
        config=config_value,
        logger=final_logger,
    )
    save_json(
        final_paths["fit_summary"],
        build_fit_summary_payload(
            stage="final_summary",
            round_index=None,
            fit_result=final_fit_result,
            dataset_summary=_dataset_summary(observations, objective_name, objective_direction),
            task_name=config_value.task_name,
        ),
    )
    save_model_package(
        path=final_paths["model_package"],
        fit_result=final_fit_result,
        feature_code=final_codegen.code,
        config=config_value,
        seed=seed,
        round_index=None,
    )
    final_suggestion, final_trace = suggest_next_point(
        model=final_fit_result.final_model,
        variable_specs=variable_specs,
        bounds=bounds,
        target_normalization=final_fit_result.target_normalization,
        objective_name=objective_name,
        objective_direction=objective_direction,
        raw_to_scaled_fn=task_module.raw_to_scaled,
        raw_variable_mapping_fn=task_module.raw_variable_mapping,
        beta_ucb=config_value.acquisition_beta_ucb,
        sqrt_beta=config_value.sqrt_beta,
        raw_kl=config_value.raw_kl,
        adam_only=config_value.adam_only,
        lambda_kl=config_value.acquisition_lambda_end,
        num_restarts=config_value.acquisition_num_restarts,
        num_init_candidates=config_value.acquisition_num_init_candidates,
        num_steps=config_value.acquisition_num_steps,
        lr=config_value.acquisition_lr,
        seed=2026,
        round_index=None,
        logger=final_logger,
    )
    save_json(final_paths["final_recommendation"], final_suggestion.to_dict())
    save_json(
        snapshot.optimization_dir / "final_recommendation_trace.json",
        final_trace.to_dict(),
    )
    final_logger.log(f"final_recommendation_x_raw={final_suggestion.x_raw}")
    final_logger.log(f"final_recommendation_x_scaled={final_suggestion.x_scaled}")
    final_logger.log(f"final_predicted_{objective_name}={final_suggestion.full_model_prediction_raw:.6f}")
    final_logger.log(
        f"final_best_observed_{objective_name}="
        f"{_dataset_summary(observations, objective_name, objective_direction)['best_by_objective']['objectives'][objective_name]:.6f}"
    )
    save_json(
        final_paths["model_summary"],
        {
            "artifact_type": f"limbo_{config_value.task_name}_final_model_summary",
            "format_version": 1,
            "best_observed": _dataset_summary(observations, objective_name, objective_direction)["best_by_objective"],
            "final_recommendation": final_suggestion.to_dict(),
            "feature_evolution_summary": _feature_evolution_summary(codegen_history),
        },
    )
    seed_manifest = {
        "artifact_type": f"limbo_{config_value.task_name}_seed_manifest",
        "format_version": 1,
        "seed": seed,
        "result_group": config_value.result_group,
        "output_dir": str(snapshot.seed_root),
        "paths": {
            "initial_dataset": str(snapshot.data_dir / "initial_dataset.json"),
            "history_dataset": str(snapshot.data_dir / "history_dataset.json"),
            "final_dataset": str(snapshot.data_dir / "final_dataset.json"),
            "run_log": str(snapshot.logs_dir / "run.log"),
        },
        "rounds": [item.to_dict() for item in manifests],
        "final_stage": {
            "artifact_path": str(final_paths["artifact"]),
            "code_path": str(final_paths["code"]),
            "fit_summary_path": str(final_paths["fit_summary"]),
            "model_package_path": str(final_paths["model_package"]),
            "model_summary_path": str(final_paths["model_summary"]),
            "final_recommendation_path": str(final_paths["final_recommendation"]),
            "artifact_source": final_codegen.source,
            "actual_attempt_count": final_codegen.actual_attempt_count,
        },
    }
    save_json(snapshot.data_dir / "seed_manifest.json", seed_manifest)
    run_logger.section("Run Complete")
    return seed_manifest

def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.list_tasks:
        for group, tasks in AVAILABLE_TASKS.items():
            print(f"{group}: {', '.join(tasks)}")
        return
    if args.yahpo_data_dir:
        os.environ["LIMBO_YAHPO_DATA_DIR"] = str(args.yahpo_data_dir)
    config = build_config_from_args(args)
    manifests = [run_task_seed(seed, config) for seed in config.seeds]
    print({"manifests": manifests}, flush=True)

if __name__ == "__main__":
    main()
