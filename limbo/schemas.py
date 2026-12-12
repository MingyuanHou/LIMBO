from __future__ import annotations

"""Structured dataclasses for LIMBO runs and saved artifacts."""

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

def _mask_secret(value: str) -> str:
    if not value:
        return ""
    return "<redacted>"

@dataclass(frozen=True)
class RunConfig:

    task_name: str
    seeds: tuple[int, ...]
    initial_points: int
    optimization_rounds: int
    initial_seed: int
    feature_ref_points: int
    feature_ref_seed: int
    benchmark_noise_level: float
    fit_steps_stage1: int
    fit_steps_stage2: int
    fit_steps_stage3: int
    fit_lr_stage1: float
    fit_lr_stage2: float
    fit_lr_stage3: float
    acquisition_beta_ucb: float
    acquisition_lambda_kl: float
    acquisition_lambda_end: float
    acquisition_lambda_decay_type: str
    acquisition_num_restarts: int
    acquisition_num_init_candidates: int
    acquisition_num_steps: int
    acquisition_lr: float
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_temperature: float
    llm_top_p: float
    llm_top_k: int
    llm_min_p: float
    llm_presence_penalty: float
    llm_repetition_penalty: float
    llm_seed: int
    llm_enable_thinking: bool
    llm_thinking_budget: int
    llm_timeout_s: float
    llm_max_attempts: int
    covariance_initial_jitter: float
    covariance_max_jitter_steps: int
    theta_cov_jitter: float
    posterior_var_floor: float
    result_root: str
    result_group: str
    codegen_enable_validation: bool = True
    device: str = "auto"
    initial_design: str = "sobol"
    dimension_budget: bool = False
    provider_defaults: bool = False
    sqrt_beta: bool = False
    raw_kl: bool = False
    adam_only: bool = False

    def validate(self) -> None:
        errors: list[str] = []
        if not self.task_name:
            errors.append("task_name must not be empty")
        else:
            task_spec = importlib.util.find_spec(f"limbo.task.{self.task_name}.{self.task_name}_task")
            prompt_spec = importlib.util.find_spec(f"limbo.task.{self.task_name}.{self.task_name}_prompt")
            if task_spec is None or prompt_spec is None:
                errors.append(
                    f"Could not find task modules. Check limbo/task/{self.task_name}/"
                    f"{self.task_name}_task.py and {self.task_name}_prompt.py."
                )
        if not self.seeds:
            errors.append("seeds must not be empty")
        if self.initial_points <= 0:
            errors.append("initial_points must be > 0")
        if self.optimization_rounds < 0:
            errors.append("optimization_rounds must be >= 0")
        if self.feature_ref_points <= 0:
            errors.append("feature_ref_points must be > 0")
        if self.fit_steps_stage1 <= 0 or self.fit_steps_stage2 <= 0 or self.fit_steps_stage3 <= 0:
            errors.append("all stage fit_steps must be > 0")
        if self.fit_lr_stage1 <= 0 or self.fit_lr_stage2 <= 0 or self.fit_lr_stage3 <= 0:
            errors.append("all stage learning rates must be > 0")
        if self.acquisition_beta_ucb < 0:
            errors.append("acquisition_beta_ucb must be >= 0")
        if self.acquisition_lambda_kl < 0 or self.acquisition_lambda_end < 0:
            errors.append("acquisition lambda parameters must be >= 0")
        if self.acquisition_num_restarts <= 0:
            errors.append("acquisition_num_restarts must be > 0")
        if self.acquisition_num_init_candidates < self.acquisition_num_restarts:
            errors.append("acquisition_num_init_candidates must be >= acquisition_num_restarts")
        if self.acquisition_num_steps < 0:
            errors.append("acquisition_num_steps must be >= 0")
        if self.acquisition_lr <= 0:
            errors.append("acquisition_lr must be > 0")
        if not (0.0 <= self.llm_temperature <= 2.0):
            errors.append("llm_temperature must be in [0, 2]")
        if not (0.0 <= self.llm_top_p <= 1.0):
            errors.append("llm_top_p must be in [0, 1]")
        if self.llm_top_k < 0:
            errors.append("llm_top_k must be >= 0")
        if not (0.0 <= self.llm_min_p <= 1.0):
            errors.append("llm_min_p must be in [0, 1]")
        if not (-2.0 <= self.llm_presence_penalty <= 2.0):
            errors.append("llm_presence_penalty must be in [-2, 2]")
        if self.llm_repetition_penalty <= 0.0:
            errors.append("llm_repetition_penalty must be > 0")
        if self.llm_seed < 0:
            errors.append("llm_seed must be >= 0")
        if self.llm_thinking_budget < 0:
            errors.append("llm_thinking_budget must be >= 0")
        if self.llm_timeout_s <= 0:
            errors.append("llm_timeout_s must be > 0")
        if self.llm_max_attempts <= 0:
            errors.append("llm_max_attempts must be > 0")
        if not isinstance(self.codegen_enable_validation, bool):
            errors.append("codegen_enable_validation must be bool")
        if self.device not in {"auto", "cpu", "cuda"}:
            errors.append("device must be one of auto/cpu/cuda")
        if not str(self.result_group).strip():
            errors.append("result_group must not be empty")
        if any(token in str(self.result_group) for token in ("/", "\\")):
            errors.append("result_group must not contain path separators")
        if self.covariance_initial_jitter <= 0:
            errors.append("covariance_initial_jitter must be > 0")
        if self.covariance_max_jitter_steps <= 0:
            errors.append("covariance_max_jitter_steps must be > 0")
        if self.theta_cov_jitter <= 0:
            errors.append("theta_cov_jitter must be > 0")
        if self.posterior_var_floor <= 0:
            errors.append("posterior_var_floor must be > 0")
        if self.initial_design not in {"sobol", "lhs"}:
            errors.append("initial_design must be sobol or lhs")
        if self.acquisition_lambda_decay_type not in {"none", "cosine", "linear", "harmonic"}:
            errors.append("acquisition_lambda_decay_type must be one of none/cosine/linear/harmonic")
        if errors:
            raise ValueError("Invalid RunConfig: " + "; ".join(errors))

    def to_dict(self, *, mask_secrets: bool = False) -> dict[str, Any]:
        api_key = _mask_secret(self.llm_api_key) if mask_secrets else self.llm_api_key
        return {
            "task_name": self.task_name,
            "seeds": list(self.seeds),
            "initial_points": self.initial_points,
            "optimization_rounds": self.optimization_rounds,
            "initial_seed": self.initial_seed,
            "feature_ref_points": self.feature_ref_points,
            "feature_ref_seed": self.feature_ref_seed,
            "benchmark_noise_level": self.benchmark_noise_level,
            "fit_steps_stage1": self.fit_steps_stage1,
            "fit_steps_stage2": self.fit_steps_stage2,
            "fit_steps_stage3": self.fit_steps_stage3,
            "fit_lr_stage1": self.fit_lr_stage1,
            "fit_lr_stage2": self.fit_lr_stage2,
            "fit_lr_stage3": self.fit_lr_stage3,
            "acquisition_beta_ucb": self.acquisition_beta_ucb,
            "acquisition_lambda_kl": self.acquisition_lambda_kl,
            "acquisition_lambda_end": self.acquisition_lambda_end,
            "acquisition_lambda_decay_type": self.acquisition_lambda_decay_type,
            "acquisition_num_restarts": self.acquisition_num_restarts,
            "acquisition_num_init_candidates": self.acquisition_num_init_candidates,
            "acquisition_num_steps": self.acquisition_num_steps,
            "acquisition_lr": self.acquisition_lr,
            "llm_base_url": self.llm_base_url,
            "llm_api_key": api_key,
            "llm_model": self.llm_model,
            "llm_temperature": self.llm_temperature,
            "llm_top_p": self.llm_top_p,
            "llm_top_k": self.llm_top_k,
            "llm_min_p": self.llm_min_p,
            "llm_presence_penalty": self.llm_presence_penalty,
            "llm_repetition_penalty": self.llm_repetition_penalty,
            "llm_seed": self.llm_seed,
            "initial_design": self.initial_design,
            "dimension_budget": self.dimension_budget,
            "provider_defaults": self.provider_defaults,
            "sqrt_beta": self.sqrt_beta,
            "raw_kl": self.raw_kl,
            "adam_only": self.adam_only,
            "llm_enable_thinking": self.llm_enable_thinking,
            "llm_thinking_budget": self.llm_thinking_budget,
            "llm_timeout_s": self.llm_timeout_s,
            "llm_max_attempts": self.llm_max_attempts,
            "codegen_enable_validation": self.codegen_enable_validation,
            "device": self.device,
            "covariance_initial_jitter": self.covariance_initial_jitter,
            "covariance_max_jitter_steps": self.covariance_max_jitter_steps,
            "theta_cov_jitter": self.theta_cov_jitter,
            "posterior_var_floor": self.posterior_var_floor,
            "result_root": self.result_root,
            "result_group": self.result_group,
        }

@dataclass
class ObservationRecord:

    index: int
    stage: str
    round_index: int | None
    decision_variables: dict[str, float]
    scaled_variables: dict[str, float]
    normalization: dict[str, Any]
    objectives: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "stage": self.stage,
            "round_index": self.round_index,
            "decision_variables": self.decision_variables,
            "scaled_variables": self.scaled_variables,
            "normalization": self.normalization,
            "objectives": self.objectives,
        }

@dataclass
class CodegenResult:

    stage: str
    messages: list[dict[str, Any]]
    raw_response: str
    reasoning_content: str
    code: str
    overall_rationale: str
    feature_rationales: list[dict[str, str]]
    numerical_stability_notes: list[str]
    feature_names: list[str]
    validation: dict[str, Any]
    source: str
    actual_attempt_count: int
    llm_context: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "messages": self.messages,
            "raw_response": self.raw_response,
            "reasoning_content": self.reasoning_content,
            "code": self.code,
            "overall_rationale": self.overall_rationale,
            "feature_rationales": self.feature_rationales,
            "numerical_stability_notes": self.numerical_stability_notes,
            "feature_names": self.feature_names,
            "validation": self.validation,
            "source": self.source,
            "actual_attempt_count": self.actual_attempt_count,
            "llm_context": self.llm_context,
        }

@dataclass
class Stage1FitResult:

    mu0_stage1: float
    theta_prior_mean_init: list[float]
    theta_prior_cov_init: list[list[float]]
    theta_posterior_mean_stage1: list[float]
    theta_posterior_cov_stage1: list[list[float]]
    stage1_best_loss: float
    stage1_loss_history: list[float]
    theta_prior_cov_conditioning: dict[str, Any]
    theta_posterior_cov_conditioning: dict[str, Any]
    ky_conditioning: dict[str, Any]
    jitter_applied: dict[str, Any]
    posterior_var_floor: float
    model: Any = field(repr=False, default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mu0_stage1": self.mu0_stage1,
            "theta_prior_mean_init": self.theta_prior_mean_init,
            "theta_prior_cov_init": self.theta_prior_cov_init,
            "theta_posterior_mean_stage1": self.theta_posterior_mean_stage1,
            "theta_posterior_cov_stage1": self.theta_posterior_cov_stage1,
            "stage1_best_loss": self.stage1_best_loss,
            "stage1_loss_history": self.stage1_loss_history,
            "theta_prior_cov_conditioning": self.theta_prior_cov_conditioning,
            "theta_posterior_cov_conditioning": self.theta_posterior_cov_conditioning,
            "ky_conditioning": self.ky_conditioning,
            "jitter_applied": self.jitter_applied,
            "posterior_var_floor": self.posterior_var_floor,
        }

@dataclass
class Stage2FitResult:

    residual_train_mean: float
    residual_train_std: float
    residual_train_min: float
    residual_train_max: float
    lengthscale_stage2: list[float]
    outputscale_stage2: float
    noise_stage2: float
    stage2_best_loss: float
    stage2_loss_history: list[float]
    ky_conditioning: dict[str, Any]
    jitter_applied: dict[str, Any]
    posterior_var_floor: float
    model: Any = field(repr=False, default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "residual_train_mean": self.residual_train_mean,
            "residual_train_std": self.residual_train_std,
            "residual_train_min": self.residual_train_min,
            "residual_train_max": self.residual_train_max,
            "lengthscale_stage2": self.lengthscale_stage2,
            "outputscale_stage2": self.outputscale_stage2,
            "noise_stage2": self.noise_stage2,
            "stage2_best_loss": self.stage2_best_loss,
            "stage2_loss_history": self.stage2_loss_history,
            "ky_conditioning": self.ky_conditioning,
            "jitter_applied": self.jitter_applied,
            "posterior_var_floor": self.posterior_var_floor,
        }

@dataclass
class Stage3FitResult:

    mu0_stage3: float
    theta_prior_mean_stage3: list[float]
    theta_prior_cov_stage3: list[list[float]]
    theta_posterior_mean_stage3: list[float]
    theta_posterior_cov_stage3: list[list[float]]
    stage3_best_loss: float
    stage3_loss_history: list[float]
    lengthscale_stage3: list[float]
    outputscale_stage3: float
    noise_stage3: float
    theta_prior_cov_conditioning: dict[str, Any]
    theta_posterior_cov_conditioning: dict[str, Any]
    ky_conditioning: dict[str, Any]
    jitter_applied: dict[str, Any]
    posterior_var_floor: float
    model: Any = field(repr=False, default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mu0_stage3": self.mu0_stage3,
            "theta_prior_mean_stage3": self.theta_prior_mean_stage3,
            "theta_prior_cov_stage3": self.theta_prior_cov_stage3,
            "theta_posterior_mean_stage3": self.theta_posterior_mean_stage3,
            "theta_posterior_cov_stage3": self.theta_posterior_cov_stage3,
            "stage3_best_loss": self.stage3_best_loss,
            "stage3_loss_history": self.stage3_loss_history,
            "lengthscale_stage3": self.lengthscale_stage3,
            "outputscale_stage3": self.outputscale_stage3,
            "noise_stage3": self.noise_stage3,
            "theta_prior_cov_conditioning": self.theta_prior_cov_conditioning,
            "theta_posterior_cov_conditioning": self.theta_posterior_cov_conditioning,
            "ky_conditioning": self.ky_conditioning,
            "jitter_applied": self.jitter_applied,
            "posterior_var_floor": self.posterior_var_floor,
        }

@dataclass
class ThreeStageFitResult:

    feature_names: list[str]
    target_normalization: dict[str, float]
    feature_mean: list[float]
    feature_scale: list[float]
    stage1_result: Stage1FitResult
    stage2_result: Stage2FitResult
    stage3_result: Stage3FitResult
    final_model: Any = field(repr=False, default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "target_normalization": self.target_normalization,
            "feature_mean": self.feature_mean,
            "feature_scale": self.feature_scale,
            "stage1_result": self.stage1_result.to_dict(),
            "stage2_result": self.stage2_result.to_dict(),
            "stage3_result": self.stage3_result.to_dict(),
        }

@dataclass
class AcquisitionTraceRecord:

    round_index: int | None
    best_x_raw: list[float]
    best_x_scaled: list[float]
    best_value: float
    best_kl: float
    best_kl_log1p: float
    best_ucb_term: float
    beta_ucb_base: float
    beta_ucb_effective: float
    ucb_decay_factor: float
    best_mu_f: float
    best_sigma_f: float
    best_mu_int: float
    best_sigma_int: float
    history_best_values: list[float]
    all_restart_final_values: list[float]
    roundtrip_scaled_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "best_x_raw": self.best_x_raw,
            "best_x_scaled": self.best_x_scaled,
            "best_value": self.best_value,
            "best_kl": self.best_kl,
            "best_kl_log1p": self.best_kl_log1p,
            "best_ucb_term": self.best_ucb_term,
            "beta_ucb_base": self.beta_ucb_base,
            "beta_ucb_effective": self.beta_ucb_effective,
            "ucb_decay_factor": self.ucb_decay_factor,
            "best_mu_f": self.best_mu_f,
            "best_sigma_f": self.best_sigma_f,
            "best_mu_int": self.best_mu_int,
            "best_sigma_int": self.best_sigma_int,
            "history_best_values": self.history_best_values,
            "all_restart_final_values": self.all_restart_final_values,
            "roundtrip_scaled_error": self.roundtrip_scaled_error,
        }

@dataclass
class SuggestedExperimentRecord:

    stage: str
    round_index: int | None
    x_raw: dict[str, float]
    x_scaled: dict[str, float]
    mechanism_only_prediction_raw: float
    full_model_prediction_raw: float
    observed_objective_raw: float | None
    kl_divergence: float
    acquisition_value_raw: float
    objective_name: str = "objective"

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "round_index": self.round_index,
            "x_raw": self.x_raw,
            "x_scaled": self.x_scaled,
            "mechanism_only_prediction_raw": self.mechanism_only_prediction_raw,
            "full_model_prediction_raw": self.full_model_prediction_raw,
            "observed_objective_raw": self.observed_objective_raw,
            "kl_divergence": self.kl_divergence,
            "acquisition_value_raw": self.acquisition_value_raw,
            "objective_name": self.objective_name,
        }

@dataclass
class RoundManifest:

    round_index: int | None
    stage_name: str
    llm_context_path: str
    artifact_path: str
    code_path: str
    llm_response_path: str
    llm_reasoning_path: str
    fit_summary_path: str
    model_package_path: str
    acquisition_trace_path: str
    suggested_experiment_path: str
    dataset_after_path: str | None
    artifact_source: str
    actual_attempt_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "stage_name": self.stage_name,
            "llm_context_path": self.llm_context_path,
            "artifact_path": self.artifact_path,
            "code_path": self.code_path,
            "llm_response_path": self.llm_response_path,
            "llm_reasoning_path": self.llm_reasoning_path,
            "fit_summary_path": self.fit_summary_path,
            "model_package_path": self.model_package_path,
            "acquisition_trace_path": self.acquisition_trace_path,
            "suggested_experiment_path": self.suggested_experiment_path,
            "dataset_after_path": self.dataset_after_path,
            "artifact_source": self.artifact_source,
            "actual_attempt_count": self.actual_attempt_count,
        }

@dataclass
class RunSnapshot:

    seed_root: Path
    config_dir: Path
    data_dir: Path
    simple_data_dir: Path
    llm_dir: Path
    model_dir: Path
    optimization_dir: Path
    logs_dir: Path
