from __future__ import annotations

"""Mechanism-residual Gaussian process models for LIMBO."""

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from limbo.schemas import RunConfig, Stage1FitResult, Stage2FitResult, Stage3FitResult, ThreeStageFitResult
from limbo.utils import PredictionResult, ThetaPosterior, inverse_softplus, normalize_inputs

Tensor = torch.Tensor
RawFeatureFn = Callable[[Tensor], Tensor]

def _scalar(value: Tensor | float | int) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().reshape(-1)[0].item())
    return float(value)

def _to_float_list(x: Tensor) -> list[float]:
    return [float(v) for v in x.detach().cpu().reshape(-1).tolist()]

def _to_nested_float_list(x: Tensor) -> list[Any]:
    return x.detach().cpu().tolist()

def _r2_score(y_true: Tensor, y_pred: Tensor) -> float:
    true_flat = y_true.reshape(-1)
    pred_flat = y_pred.reshape(-1)
    ss_res = torch.sum((true_flat - pred_flat) ** 2)
    ss_tot = torch.sum((true_flat - torch.mean(true_flat)) ** 2)
    if float(ss_tot.detach().cpu()) <= 1e-16:
        return float("nan")
    return float((1.0 - ss_res / ss_tot).detach().cpu())

def _rmse_score(y_true: Tensor, y_pred: Tensor) -> float:
    return float(torch.sqrt(torch.mean((y_true.reshape(-1) - y_pred.reshape(-1)) ** 2)).detach().cpu())

def _progress_log_interval(steps: int) -> int:
    if steps <= 100:
        return 10
    if steps <= 500:
        return 25
    if steps <= 2000:
        return 50
    return 100

def fit_target_zscore(y: Tensor, *, min_std: float = 1e-12) -> dict[str, float]:
    y_flat = y.reshape(-1)
    mean = y_flat.mean()
    std = y_flat.std(unbiased=False).clamp_min(min_std)
    return {
        "method": "z_score",
        "mean": float(mean.detach().cpu()),
        "std": float(std.detach().cpu()),
        "min_std": float(min_std),
    }

def zscore_normalize(y: Tensor, stats: dict[str, float]) -> Tensor:
    mean = torch.tensor(stats["mean"], device=y.device, dtype=y.dtype)
    std = torch.tensor(stats["std"], device=y.device, dtype=y.dtype)
    return (y - mean) / std

def zscore_denormalize_mean(y_normalized: Tensor, stats: dict[str, float]) -> Tensor:
    mean = torch.tensor(stats["mean"], device=y_normalized.device, dtype=y_normalized.dtype)
    std = torch.tensor(stats["std"], device=y_normalized.device, dtype=y_normalized.dtype)
    return y_normalized * std + mean

def zscore_denormalize_sigma(sigma_normalized: Tensor, stats: dict[str, float]) -> Tensor:
    std = torch.tensor(stats["std"], device=sigma_normalized.device, dtype=sigma_normalized.dtype)
    return sigma_normalized * std

def zscore_denormalize_variance(variance_normalized: Tensor, stats: dict[str, float]) -> Tensor:
    std = torch.tensor(stats["std"], device=variance_normalized.device, dtype=variance_normalized.dtype)
    return variance_normalized * std.pow(2)

@dataclass
class ConditioningReport:

    label: str
    min_eig_before: float
    min_eig_after: float
    jitter_applied: float
    attempts: int
    was_adjusted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "min_eig_before": self.min_eig_before,
            "min_eig_after": self.min_eig_after,
            "jitter_applied": self.jitter_applied,
            "attempts": self.attempts,
            "was_adjusted": self.was_adjusted,
        }

def _symmetrize(matrix: Tensor) -> Tensor:
    return 0.5 * (matrix + matrix.transpose(-1, -2))

def _min_eig(matrix: Tensor) -> float:
    sym = _symmetrize(matrix).detach()
    eig = torch.linalg.eigvalsh(sym)
    return float(torch.min(eig).detach().cpu())

def _identity_like(matrix: Tensor) -> Tensor:
    return torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)

def _condition_covariance(
    matrix: Tensor,
    *,
    initial_jitter: float,
    max_steps: int,
    label: str,
) -> tuple[Tensor, ConditioningReport]:
    sym = _symmetrize(matrix)
    sym = torch.nan_to_num(sym, nan=0.0, posinf=1e8, neginf=-1e8)
    sym = torch.clamp(sym, min=-1e12, max=1e12)

    try:
        min_before = _min_eig(sym)
    except RuntimeError:
        min_before = float("nan")

    eye = _identity_like(sym)
    diag = torch.diagonal(sym)
    if diag.numel() > 0:
        scale_ref = float(torch.mean(diag.abs()).detach().cpu())
    else:
        scale_ref = 1.0
    if (not math.isfinite(scale_ref)) or scale_ref <= 0.0:
        scale_ref = 1.0

    jitter = max(float(initial_jitter), 1e-12) * scale_ref
    jitter_cap = 1e12

    for attempt in range(1, max_steps + 1):
        try:
            conditioned = _symmetrize(sym + jitter * eye)
            torch.linalg.cholesky(conditioned)
            report = ConditioningReport(
                label=label,
                min_eig_before=min_before,
                min_eig_after=_min_eig(conditioned),
                jitter_applied=jitter,
                attempts=attempt,
                was_adjusted=(jitter > 0.0) or (not math.isnan(min_before) and min_before <= 0.0),
            )
            return conditioned, report
        except RuntimeError:
            jitter = min(jitter * 10.0, jitter_cap)

    eig_floor = max(float(initial_jitter), 1e-12) * scale_ref
    try:
        sym_for_eigh = sym.detach()
        eigvals, eigvecs = torch.linalg.eigh(sym_for_eigh)
        eigvals = torch.nan_to_num(eigvals, nan=eig_floor, posinf=1e12, neginf=eig_floor)
        eigvals = torch.clamp(eigvals, min=eig_floor)
        conditioned = eigvecs @ torch.diag(eigvals) @ eigvecs.transpose(-1, -2)
        conditioned = _symmetrize(conditioned)
        torch.linalg.cholesky(conditioned)
        report = ConditioningReport(
            label=label,
            min_eig_before=min_before,
            min_eig_after=_min_eig(conditioned),
            jitter_applied=eig_floor,
            attempts=max_steps + 1,
            was_adjusted=True,
        )
        return conditioned, report
    except RuntimeError:
        pass

    identity_scale = max(jitter, eig_floor, 1.0)
    identity_scale = min(identity_scale, jitter_cap)
    if (not math.isfinite(identity_scale)) or identity_scale <= 0.0:
        identity_scale = 1.0
    conditioned = identity_scale * eye
    report = ConditioningReport(
        label=label,
        min_eig_before=min_before,
        min_eig_after=float(identity_scale),
        jitter_applied=identity_scale,
        attempts=max_steps + 2,
        was_adjusted=True,
    )
    return conditioned, report

def _stable_cholesky_with_report(
    matrix: Tensor,
    *,
    initial_jitter: float,
    max_steps: int,
    label: str,
) -> tuple[Tensor, ConditioningReport]:
    conditioned, report = _condition_covariance(
        matrix,
        initial_jitter=initial_jitter,
        max_steps=max_steps,
        label=label,
    )
    try:
        return torch.linalg.cholesky(conditioned), report
    except RuntimeError:
        eye = _identity_like(conditioned)
        safe_scale = float(report.jitter_applied)
        if (not math.isfinite(safe_scale)) or safe_scale <= 0.0:
            safe_scale = 1.0
        safe_conditioned = safe_scale * eye
        safe_report = ConditioningReport(
            label=label,
            min_eig_before=report.min_eig_before,
            min_eig_after=safe_scale,
            jitter_applied=safe_scale,
            attempts=report.attempts + 1,
            was_adjusted=True,
        )
        return torch.linalg.cholesky(safe_conditioned), safe_report

class RawFeatureLibrary:

    def __init__(self, feature_functions: Sequence[RawFeatureFn], feature_names: Sequence[str]) -> None:
        if len(feature_functions) == 0:
            raise ValueError("feature_functions must not be empty")
        if len(feature_functions) != len(feature_names):
            raise ValueError("feature_names length must match feature_functions")
        self.feature_functions = list(feature_functions)
        self.feature_names = list(feature_names)

    @property
    def num_features(self) -> int:
        return len(self.feature_functions)

    def __call__(self, x_raw: Tensor) -> Tensor:
        cols: list[Tensor] = []
        batch_size = x_raw.shape[0]
        for index, feature_fn in enumerate(self.feature_functions):
            out = feature_fn(x_raw)
            if out.ndim == 0:
                if batch_size == 1:
                    out = out.reshape(1, 1)
                else:
                    raise ValueError(
                        f"feature {index + 1} has invalid output shape {tuple(out.shape)}; "
                        "bare squeeze() may have collapsed the batch dimension"
                    )
            elif out.ndim == 1:
                out = out.unsqueeze(-1)
            elif out.ndim == 2 and out.shape[-1] == 1:
                pass
            else:
                raise ValueError(f"feature {index + 1} has invalid output shape {tuple(out.shape)}")
            if out.shape[0] != batch_size:
                raise ValueError(f"feature {index + 1} has mismatched batch dimension")
            out = torch.nan_to_num(out, nan=0.0, posinf=1e8, neginf=-1e8)
            out = torch.clamp(out, min=-1e8, max=1e8)
            cols.append(out)
        return torch.cat(cols, dim=-1)

class PriorAwareMechanismGP(nn.Module):

    def __init__(
        self,
        *,
        bounds: Tensor | list[list[float]],
        raw_feature_functions: Sequence[RawFeatureFn],
        feature_names: Sequence[str],
        theta_prior_mean: Tensor,
        theta_prior_cov: Tensor,
        residual_enabled: bool,
        covariance_initial_jitter: float,
        covariance_max_jitter_steps: int,
        theta_cov_jitter: float,
        posterior_var_floor: float,
        matern_nu: float = 2.5,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float64,
        feature_eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if device is None:
            device = torch.device("cpu")
        else:
            device = torch.device(device)
        bounds_tensor = torch.as_tensor(bounds, device=device, dtype=dtype)
        if bounds_tensor.ndim != 2 or bounds_tensor.shape[0] != 2:
            raise ValueError("bounds must be a tensor with shape [2, d]")

        self.register_buffer("bounds", bounds_tensor)
        self.input_dim = int(bounds_tensor.shape[-1])

        self.feature_library = RawFeatureLibrary(raw_feature_functions, feature_names)
        self.num_features = self.feature_library.num_features
        self.feature_eps = float(feature_eps)
        self.residual_enabled = bool(residual_enabled)
        self.matern_nu = float(matern_nu)
        self.covariance_initial_jitter = float(covariance_initial_jitter)
        self.covariance_max_jitter_steps = int(covariance_max_jitter_steps)
        self.theta_cov_jitter = float(theta_cov_jitter)
        self.posterior_var_floor = float(posterior_var_floor)

        theta_prior_mean_tensor = torch.as_tensor(theta_prior_mean, device=device, dtype=dtype).reshape(-1, 1)
        theta_prior_cov_tensor = torch.as_tensor(theta_prior_cov, device=device, dtype=dtype)
        if theta_prior_mean_tensor.shape != (self.num_features, 1):
            raise ValueError("theta_prior_mean must have shape [p, 1]")
        if theta_prior_cov_tensor.shape != (self.num_features, self.num_features):
            raise ValueError("theta_prior_cov must have shape [p, p]")

        conditioned_prior_cov, prior_report = _condition_covariance(
            theta_prior_cov_tensor,
            initial_jitter=self.theta_cov_jitter,
            max_steps=self.covariance_max_jitter_steps,
            label="theta_prior_cov",
        )
        self.register_buffer("theta_prior_mean", theta_prior_mean_tensor)
        self.register_buffer("theta_prior_cov", conditioned_prior_cov)
        self.last_theta_prior_cov_conditioning = prior_report.to_dict()
        self.last_theta_posterior_cov_conditioning: dict[str, Any] = {}
        self.last_ky_conditioning: dict[str, Any] = {}

        self.register_buffer("feature_mean", torch.zeros(self.num_features, device=device, dtype=dtype))
        self.register_buffer("feature_scale", torch.ones(self.num_features, device=device, dtype=dtype))
        self.register_buffer("feature_stats_ready", torch.tensor(False, device=device, dtype=torch.bool))

        self.mu_0 = nn.Parameter(torch.tensor(0.0, device=device, dtype=dtype))
        self.raw_lengthscale = nn.Parameter(
            inverse_softplus(torch.full((self.input_dim,), 0.35, device=device, dtype=dtype))
        )
        self.raw_outputscale = nn.Parameter(
            inverse_softplus(torch.tensor(0.70, device=device, dtype=dtype))
        )
        self.raw_noise = nn.Parameter(
            inverse_softplus(torch.tensor(0.08, device=device, dtype=dtype))
        )

        self.train_x: Tensor | None = None
        self.train_y: Tensor | None = None
        self.loss_history: list[float] = []

    @property
    def device(self) -> torch.device:
        return self.bounds.device

    @property
    def dtype(self) -> torch.dtype:
        return self.bounds.dtype

    @property
    def lengthscale(self) -> Tensor:
        return F.softplus(self.raw_lengthscale) + 1e-4

    @property
    def outputscale(self) -> Tensor:
        return F.softplus(self.raw_outputscale) + 1e-4

    @property
    def noise(self) -> Tensor:
        return F.softplus(self.raw_noise) + 1e-5

    def _prepare_x(self, x: Tensor | list[list[float]] | list[float]) -> Tensor:
        if isinstance(x, torch.Tensor):
            x_tensor = x.to(device=self.device, dtype=self.dtype)
        else:
            x_tensor = torch.as_tensor(x, device=self.device, dtype=self.dtype)
        if x_tensor.ndim == 1:
            x_tensor = x_tensor.unsqueeze(0)
        if x_tensor.ndim != 2 or x_tensor.shape[-1] != self.input_dim:
            raise ValueError(f"x must have shape [n, {self.input_dim}]")
        return x_tensor

    def _prepare_y(self, y: Tensor | list[float] | list[list[float]], n: int) -> Tensor:
        if isinstance(y, torch.Tensor):
            y_tensor = y.to(device=self.device, dtype=self.dtype)
        else:
            y_tensor = torch.as_tensor(y, device=self.device, dtype=self.dtype)
        if y_tensor.ndim == 1:
            y_tensor = y_tensor.unsqueeze(-1)
        if y_tensor.ndim != 2 or y_tensor.shape != (n, 1):
            raise ValueError(f"y must have shape [{n}, 1] or [{n}]")
        return y_tensor

    def _check_is_fitted(self) -> None:
        if self.train_x is None or self.train_y is None:
            raise RuntimeError("model is not fitted")

    def _check_feature_stats_ready(self) -> None:
        if not bool(self.feature_stats_ready.item()):
            raise RuntimeError("feature statistics are not initialized")

    def _normalized_x(self, x: Tensor) -> Tensor:
        return normalize_inputs(x, self.bounds).clamp(0.0, 1.0)

    def raw_phi(self, x: Tensor | list[list[float]] | list[float]) -> Tensor:
        x_tensor = self._prepare_x(x)
        return self.feature_library(x_tensor)

    def _compute_feature_stats(self, reference_x: Tensor | list[list[float]] | list[float]) -> None:
        reference_x_tensor = self._prepare_x(reference_x)
        raw_features = self.raw_phi(reference_x_tensor)
        feature_mean = raw_features.mean(dim=0)
        if raw_features.shape[0] > 1:
            centered = raw_features - feature_mean
            sample_var = centered.pow(2).sum(dim=0) / (raw_features.shape[0] - 1)
        else:
            sample_var = torch.zeros_like(feature_mean)
        feature_scale = torch.sqrt(sample_var + self.feature_eps)
        with torch.no_grad():
            self.feature_mean.copy_(feature_mean.detach())
            self.feature_scale.copy_(feature_scale.detach())
            self.feature_stats_ready.fill_(True)

    def initialize_feature_stats(self, reference_x: Tensor | list[list[float]] | list[float]) -> "PriorAwareMechanismGP":
        self._compute_feature_stats(reference_x)
        return self

    def phi(self, x: Tensor | list[list[float]] | list[float]) -> Tensor:
        self._check_feature_stats_ready()
        raw_features = self.raw_phi(x)
        return (raw_features - self.feature_mean) / self.feature_scale

    def feature_debug_view(self, x: Tensor | list[list[float]] | list[float]) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_library.feature_names),
            "raw_phi": self.raw_phi(x),
            "phi": self.phi(x),
            "feature_mean": self.feature_mean.clone(),
            "feature_scale": self.feature_scale.clone(),
        }

    def mechanism_kernel(self, x1: Tensor, x2: Tensor) -> Tensor:
        phi1 = self.phi(x1)
        phi2 = self.phi(x2)
        return phi1 @ self.theta_prior_cov @ phi2.transpose(-1, -2)

    def residual_kernel(self, x1: Tensor, x2: Tensor) -> Tensor:
        if not self.residual_enabled:
            x1_tensor = self._prepare_x(x1)
            x2_tensor = self._prepare_x(x2)
            return torch.zeros((x1_tensor.shape[0], x2_tensor.shape[0]), device=self.device, dtype=self.dtype)
        x1_scaled = self._normalized_x(self._prepare_x(x1))
        x2_scaled = self._normalized_x(self._prepare_x(x2))
        diff = (x1_scaled[:, None, :] - x2_scaled[None, :, :]) / self.lengthscale
        r = torch.sqrt(diff.pow(2).sum(dim=-1).clamp_min(1e-12))
        if self.matern_nu == 0.5:
            base = torch.exp(-r)
        elif self.matern_nu == 1.5:
            sqrt3_r = math.sqrt(3.0) * r
            base = (1.0 + sqrt3_r) * torch.exp(-sqrt3_r)
        else:
            sqrt5_r = math.sqrt(5.0) * r
            base = (1.0 + sqrt5_r + (5.0 / 3.0) * r.pow(2)) * torch.exp(-sqrt5_r)
        return self.outputscale.pow(2) * base

    def latent_covariance(self, x1: Tensor, x2: Tensor) -> Tensor:
        return self.mechanism_kernel(x1, x2) + self.residual_kernel(x1, x2)

    def mean_function(self, x: Tensor | list[list[float]] | list[float]) -> Tensor:
        phi_x = self.phi(x)
        return self.mu_0 + (phi_x @ self.theta_prior_mean).squeeze(-1)

    def training_covariance(self, x: Tensor) -> Tensor:
        x_tensor = self._prepare_x(x)
        eye = torch.eye(x_tensor.shape[0], device=self.device, dtype=self.dtype)
        return self.latent_covariance(x_tensor, x_tensor) + self.noise.pow(2) * eye

    def negative_log_marginal_likelihood(self, x: Tensor, y: Tensor) -> Tensor:
        x_tensor = self._prepare_x(x)
        y_tensor = self._prepare_y(y, x_tensor.shape[0])
        centered_y = y_tensor.squeeze(-1) - self.mean_function(x_tensor)
        ky = self.training_covariance(x_tensor)
        chol, report = _stable_cholesky_with_report(
            ky,
            initial_jitter=self.covariance_initial_jitter,
            max_steps=self.covariance_max_jitter_steps,
            label="K_y",
        )
        self.last_ky_conditioning = report.to_dict()
        alpha = torch.cholesky_solve(centered_y.unsqueeze(-1), chol)
        data_fit = 0.5 * (centered_y.unsqueeze(0) @ alpha).squeeze()
        logdet = 2.0 * torch.log(torch.diagonal(chol)).sum()
        const = 0.5 * x_tensor.shape[0] * math.log(2.0 * math.pi)
        return data_fit + 0.5 * logdet + const

    def fit(
        self,
        train_x: Tensor | list[list[float]],
        train_y: Tensor | list[float] | list[list[float]],
        *,
        steps: int,
        lr: float,
        feature_reference_x: Tensor | list[list[float]],
        logger: Any | None = None,
        stage_label: str = "model",
    ) -> "PriorAwareMechanismGP":
        x_tensor = self._prepare_x(train_x)
        y_tensor = self._prepare_y(train_y, x_tensor.shape[0])
        self._compute_feature_stats(feature_reference_x)
        self.train_x = x_tensor
        self.train_y = y_tensor

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.loss_history = []
        best_loss = float("inf")
        best_state = None
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = self.negative_log_marginal_likelihood(self.train_x, self.train_y)
            loss.backward()
            optimizer.step()
            loss_value = float(loss.detach().cpu())
            self.loss_history.append(loss_value)
            if loss_value < best_loss:
                best_loss = loss_value
                best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
            if logger is not None and (step == 1 or step == steps or step % _progress_log_interval(steps) == 0):
                logger.log(f"{stage_label}_step={step}/{steps} nlml={loss_value:.6f} mu0={_scalar(self.mu_0):.6f}")
        if best_state is not None:
            self.load_state_dict(best_state)
        return self

    def set_residual_hyperparameters(self, *, lengthscale: Sequence[float], outputscale: float, noise: float) -> None:
        with torch.no_grad():
            self.raw_lengthscale.copy_(
                inverse_softplus(torch.as_tensor(lengthscale, device=self.device, dtype=self.dtype))
            )
            self.raw_outputscale.copy_(
                inverse_softplus(torch.tensor(outputscale, device=self.device, dtype=self.dtype))
            )
            self.raw_noise.copy_(
                inverse_softplus(torch.tensor(noise, device=self.device, dtype=self.dtype))
            )

    def _posterior_cache(self) -> tuple[Tensor, Tensor]:
        self._check_is_fitted()
        assert self.train_x is not None
        assert self.train_y is not None
        centered_y = self.train_y.squeeze(-1) - self.mean_function(self.train_x)
        ky = self.training_covariance(self.train_x)
        chol, report = _stable_cholesky_with_report(
            ky,
            initial_jitter=self.covariance_initial_jitter,
            max_steps=self.covariance_max_jitter_steps,
            label="K_y",
        )
        self.last_ky_conditioning = report.to_dict()
        alpha = torch.cholesky_solve(centered_y.unsqueeze(-1), chol)
        return chol, alpha

    def theta_posterior(self) -> ThetaPosterior:
        self._check_is_fitted()
        assert self.train_x is not None
        phi_x = self.phi(self.train_x)
        chol, alpha = self._posterior_cache()
        phi_s = phi_x @ self.theta_prior_cov
        mean = self.theta_prior_mean + phi_s.transpose(-1, -2) @ alpha
        solve_term = torch.cholesky_solve(phi_s, chol)
        cov = self.theta_prior_cov - phi_s.transpose(-1, -2) @ solve_term
        conditioned_cov, report = _condition_covariance(
            cov,
            initial_jitter=self.theta_cov_jitter,
            max_steps=self.covariance_max_jitter_steps,
            label="theta_posterior_cov",
        )
        self.last_theta_posterior_cov_conditioning = report.to_dict()
        return ThetaPosterior(mean=mean, cov=conditioned_cov)

    def predict(self, x: Tensor | list[list[float]] | list[float]) -> PredictionResult:
        self._check_is_fitted()
        assert self.train_x is not None
        test_x = self._prepare_x(x)
        chol, alpha = self._posterior_cache()
        k_star = self.latent_covariance(self.train_x, test_x)
        mean = self.mean_function(test_x) + (k_star.transpose(-1, -2) @ alpha).squeeze(-1)
        v = torch.linalg.solve_triangular(chol, k_star, upper=False)
        prior_var = torch.diagonal(self.latent_covariance(test_x, test_x), dim1=-2, dim2=-1)
        var = torch.clamp(prior_var - v.pow(2).sum(dim=0), min=self.posterior_var_floor)
        return PredictionResult(mean=mean, var=var)

    def prior_predict(self, x: Tensor | list[list[float]] | list[float], mechanism_only: bool = False) -> PredictionResult:
        test_x = self._prepare_x(x)
        mean = self.mean_function(test_x)
        if mechanism_only:
            cov = self.mechanism_kernel(test_x, test_x)
        else:
            cov = self.latent_covariance(test_x, test_x)
        var = torch.clamp(torch.diagonal(cov, dim1=-2, dim2=-1), min=self.posterior_var_floor)
        return PredictionResult(mean=mean, var=var)

    def mechanism_predict(self, x: Tensor | list[list[float]] | list[float]) -> PredictionResult:
        theta_post = self.theta_posterior()
        test_x = self._prepare_x(x)
        phi_x = self.phi(test_x)
        mean = self.mu_0 + (phi_x @ theta_post.mean).squeeze(-1)
        var = torch.clamp(torch.sum((phi_x @ theta_post.cov) * phi_x, dim=-1), min=self.posterior_var_floor)
        return PredictionResult(mean=mean, var=var)

    def intrinsic_mechanism_predict(
        self,
        x: Tensor | list[list[float]] | list[float],
        var_floor: float | None = None,
    ) -> PredictionResult:
        prediction = self.mechanism_predict(x)
        if var_floor is None:
            return prediction
        return PredictionResult(mean=prediction.mean, var=torch.clamp(prediction.var, min=var_floor))

    def hyperparameter_summary(self) -> dict[str, Any]:
        return {
            "mu_0": _scalar(self.mu_0),
            "lengthscale": _to_float_list(self.lengthscale),
            "outputscale": _scalar(self.outputscale),
            "noise": _scalar(self.noise),
            "residual_enabled": self.residual_enabled,
            "num_features": self.num_features,
            "matern_nu": self.matern_nu,
        }

class ResidualGPRegressor(nn.Module):

    def __init__(
        self,
        *,
        bounds: Tensor,
        covariance_initial_jitter: float,
        covariance_max_jitter_steps: int,
        posterior_var_floor: float,
        matern_nu: float = 2.5,
    ) -> None:
        super().__init__()
        self.register_buffer("bounds", torch.as_tensor(bounds, dtype=bounds.dtype, device=bounds.device))
        self.input_dim = int(self.bounds.shape[-1])
        self.covariance_initial_jitter = float(covariance_initial_jitter)
        self.covariance_max_jitter_steps = int(covariance_max_jitter_steps)
        self.posterior_var_floor = float(posterior_var_floor)
        self.matern_nu = float(matern_nu)
        self.raw_lengthscale = nn.Parameter(
            inverse_softplus(torch.full((self.input_dim,), 0.35, device=bounds.device, dtype=bounds.dtype))
        )
        self.raw_outputscale = nn.Parameter(
            inverse_softplus(torch.tensor(0.70, device=bounds.device, dtype=bounds.dtype))
        )
        self.raw_noise = nn.Parameter(
            inverse_softplus(torch.tensor(0.08, device=bounds.device, dtype=bounds.dtype))
        )
        self.train_x: Tensor | None = None
        self.train_y: Tensor | None = None
        self.loss_history: list[float] = []
        self.last_ky_conditioning: dict[str, Any] = {}

    @property
    def lengthscale(self) -> Tensor:
        return F.softplus(self.raw_lengthscale) + 1e-4

    @property
    def outputscale(self) -> Tensor:
        return F.softplus(self.raw_outputscale) + 1e-4

    @property
    def noise(self) -> Tensor:
        return F.softplus(self.raw_noise) + 1e-5

    def _prepare_x(self, x: Tensor) -> Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return x.to(device=self.bounds.device, dtype=self.bounds.dtype)

    def _prepare_y(self, y: Tensor, n: int) -> Tensor:
        if y.ndim == 1:
            y = y.unsqueeze(-1)
        if y.shape != (n, 1):
            raise ValueError("ResidualGP y has an invalid shape")
        return y.to(device=self.bounds.device, dtype=self.bounds.dtype)

    def _normalized_x(self, x: Tensor) -> Tensor:
        return normalize_inputs(x, self.bounds).clamp(0.0, 1.0)

    def kernel(self, x1: Tensor, x2: Tensor) -> Tensor:
        x1_scaled = self._normalized_x(self._prepare_x(x1))
        x2_scaled = self._normalized_x(self._prepare_x(x2))
        diff = (x1_scaled[:, None, :] - x2_scaled[None, :, :]) / self.lengthscale
        r = torch.sqrt(diff.pow(2).sum(dim=-1).clamp_min(1e-12))
        if self.matern_nu == 0.5:
            base = torch.exp(-r)
        elif self.matern_nu == 1.5:
            sqrt3_r = math.sqrt(3.0) * r
            base = (1.0 + sqrt3_r) * torch.exp(-sqrt3_r)
        else:
            sqrt5_r = math.sqrt(5.0) * r
            base = (1.0 + sqrt5_r + (5.0 / 3.0) * r.pow(2)) * torch.exp(-sqrt5_r)
        return self.outputscale.pow(2) * base

    def training_covariance(self, x: Tensor) -> Tensor:
        eye = torch.eye(x.shape[0], device=x.device, dtype=x.dtype)
        return self.kernel(x, x) + self.noise.pow(2) * eye

    def negative_log_marginal_likelihood(self, x: Tensor, y: Tensor) -> Tensor:
        x_tensor = self._prepare_x(x)
        y_tensor = self._prepare_y(y, x_tensor.shape[0]).squeeze(-1)
        ky = self.training_covariance(x_tensor)
        chol, report = _stable_cholesky_with_report(
            ky,
            initial_jitter=self.covariance_initial_jitter,
            max_steps=self.covariance_max_jitter_steps,
            label="stage2_K_y",
        )
        self.last_ky_conditioning = report.to_dict()
        alpha = torch.cholesky_solve(y_tensor.unsqueeze(-1), chol)
        data_fit = 0.5 * (y_tensor.unsqueeze(0) @ alpha).squeeze()
        logdet = 2.0 * torch.log(torch.diagonal(chol)).sum()
        const = 0.5 * x_tensor.shape[0] * math.log(2.0 * math.pi)
        return data_fit + 0.5 * logdet + const

    def fit(self, train_x: Tensor, train_y: Tensor, *, steps: int, lr: float, logger: Any | None = None) -> "ResidualGPRegressor":
        self.train_x = self._prepare_x(train_x)
        self.train_y = self._prepare_y(train_y, self.train_x.shape[0])
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.loss_history = []
        best_loss = float("inf")
        best_state = None
        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = self.negative_log_marginal_likelihood(self.train_x, self.train_y)
            loss.backward()
            optimizer.step()
            loss_value = float(loss.detach().cpu())
            self.loss_history.append(loss_value)
            if loss_value < best_loss:
                best_loss = loss_value
                best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
            if logger is not None and (step == 1 or step == steps or step % _progress_log_interval(steps) == 0):
                logger.log(f"stage2_step={step}/{steps} nlml={loss_value:.6f}")
        if best_state is not None:
            self.load_state_dict(best_state)
        return self

    def _posterior_cache(self) -> tuple[Tensor, Tensor]:
        if self.train_x is None or self.train_y is None:
            raise RuntimeError("ResidualGP is not fitted")
        ky = self.training_covariance(self.train_x)
        chol, report = _stable_cholesky_with_report(
            ky,
            initial_jitter=self.covariance_initial_jitter,
            max_steps=self.covariance_max_jitter_steps,
            label="stage2_K_y",
        )
        self.last_ky_conditioning = report.to_dict()
        alpha = torch.cholesky_solve(self.train_y, chol)
        return chol, alpha

    def predict(self, x: Tensor) -> PredictionResult:
        if self.train_x is None or self.train_y is None:
            raise RuntimeError("ResidualGP is not fitted")
        test_x = self._prepare_x(x)
        chol, alpha = self._posterior_cache()
        k_star = self.kernel(self.train_x, test_x)
        mean = (k_star.transpose(-1, -2) @ alpha).squeeze(-1)
        v = torch.linalg.solve_triangular(chol, k_star, upper=False)
        prior_var = torch.diagonal(self.kernel(test_x, test_x), dim1=-2, dim2=-1)
        var = torch.clamp(prior_var - v.pow(2).sum(dim=0), min=self.posterior_var_floor)
        return PredictionResult(mean=mean, var=var)

def _log_tensor(logger: Any | None, name: str, tensor_like: Tensor | list[Any]) -> None:
    if logger is None:
        return
    if isinstance(tensor_like, torch.Tensor):
        logger.log(f"{name}={json_safe(_to_nested_float_list(tensor_like))}")
    else:
        logger.log(f"{name}={json_safe(tensor_like)}")

def json_safe(value: Any) -> str:
    import json
    return json.dumps(value, ensure_ascii=False)

def fit_stage1_mechanism_only(
    *,
    bounds: Tensor,
    raw_feature_functions: Sequence[RawFeatureFn],
    feature_names: Sequence[str],
    train_x_raw: Tensor,
    train_y_norm: Tensor,
    feature_ref_x_raw: Tensor,
    config: RunConfig,
    logger: Any | None,
) -> Stage1FitResult:
    theta_prior_mean = torch.zeros((len(feature_names), 1), device=bounds.device, dtype=bounds.dtype)
    theta_prior_cov = torch.eye(len(feature_names), device=bounds.device, dtype=bounds.dtype)
    model = PriorAwareMechanismGP(
        bounds=bounds,
        raw_feature_functions=raw_feature_functions,
        feature_names=feature_names,
        theta_prior_mean=theta_prior_mean,
        theta_prior_cov=theta_prior_cov,
        residual_enabled=False,
        covariance_initial_jitter=config.covariance_initial_jitter,
        covariance_max_jitter_steps=config.covariance_max_jitter_steps,
        theta_cov_jitter=config.theta_cov_jitter,
        posterior_var_floor=config.posterior_var_floor,
        device=bounds.device,
        dtype=bounds.dtype,
    )
    model.fit(
        train_x_raw,
        train_y_norm,
        steps=config.fit_steps_stage1,
        lr=config.fit_lr_stage1,
        feature_reference_x=feature_ref_x_raw,
        logger=logger,
        stage_label="stage1",
    )
    theta_post = model.theta_posterior()
    if logger is not None:
        logger.section("Stage1 Mechanism Only")
        logger.log(f"mu0_stage1={_scalar(model.mu_0):.6f}")
        logger.log(f"theta_prior_mean_init={json_safe(_to_float_list(theta_prior_mean.squeeze(-1)))}")
        logger.log(f"theta_prior_cov_init={json_safe(_to_nested_float_list(theta_prior_cov))}")
        logger.log(f"theta_posterior_mean_stage1={json_safe(_to_float_list(theta_post.mean.squeeze(-1)))}")
        logger.log(f"theta_posterior_cov_stage1={json_safe(_to_nested_float_list(theta_post.cov))}")
        logger.log(f"theta_prior_cov_conditioning={json_safe(model.last_theta_prior_cov_conditioning)}")
        logger.log(f"theta_posterior_cov_conditioning={json_safe(model.last_theta_posterior_cov_conditioning)}")
        logger.log(f"ky_conditioning={json_safe(model.last_ky_conditioning)}")
        logger.log(
            "jitter_applied="
            + json_safe(
                {
                    "theta_prior_cov": model.last_theta_prior_cov_conditioning.get("jitter_applied"),
                    "theta_posterior_cov": model.last_theta_posterior_cov_conditioning.get("jitter_applied"),
                    "K_y": model.last_ky_conditioning.get("jitter_applied"),
                }
            )
        )
        logger.log(f"stage1_best_loss={min(model.loss_history):.6f}")
    return Stage1FitResult(
        mu0_stage1=_scalar(model.mu_0),
        theta_prior_mean_init=_to_float_list(theta_prior_mean.squeeze(-1)),
        theta_prior_cov_init=_to_nested_float_list(theta_prior_cov),
        theta_posterior_mean_stage1=_to_float_list(theta_post.mean.squeeze(-1)),
        theta_posterior_cov_stage1=_to_nested_float_list(theta_post.cov),
        stage1_best_loss=min(model.loss_history),
        stage1_loss_history=[float(item) for item in model.loss_history],
        theta_prior_cov_conditioning=model.last_theta_prior_cov_conditioning,
        theta_posterior_cov_conditioning=model.last_theta_posterior_cov_conditioning,
        ky_conditioning=model.last_ky_conditioning,
        jitter_applied={
            "theta_prior_cov": model.last_theta_prior_cov_conditioning.get("jitter_applied"),
            "theta_posterior_cov": model.last_theta_posterior_cov_conditioning.get("jitter_applied"),
            "K_y": model.last_ky_conditioning.get("jitter_applied"),
        },
        posterior_var_floor=config.posterior_var_floor,
        model=model,
    )

def fit_stage2_residual_gp(
    *,
    bounds: Tensor,
    train_x_raw: Tensor,
    residual_train_norm: Tensor,
    config: RunConfig,
    logger: Any | None,
) -> Stage2FitResult:
    model = ResidualGPRegressor(
        bounds=bounds,
        covariance_initial_jitter=config.covariance_initial_jitter,
        covariance_max_jitter_steps=config.covariance_max_jitter_steps,
        posterior_var_floor=config.posterior_var_floor,
    )
    model.fit(train_x_raw, residual_train_norm, steps=config.fit_steps_stage2, lr=config.fit_lr_stage2, logger=logger)
    if logger is not None:
        logger.section("Stage2 Residual GP")
        logger.log(f"residual_train_mean={_scalar(residual_train_norm.mean()):.6f}")
        logger.log(f"residual_train_std={_scalar(residual_train_norm.std(unbiased=False)):.6f}")
        logger.log(f"residual_train_min={_scalar(residual_train_norm.min()):.6f}")
        logger.log(f"residual_train_max={_scalar(residual_train_norm.max()):.6f}")
        logger.log(f"lengthscale_stage2={json_safe(_to_float_list(model.lengthscale))}")
        logger.log(f"outputscale_stage2={_scalar(model.outputscale):.6f}")
        logger.log(f"noise_stage2={_scalar(model.noise):.6f}")
        logger.log(f"ky_conditioning={json_safe(model.last_ky_conditioning)}")
        logger.log(f"jitter_applied={json_safe({'K_y': model.last_ky_conditioning.get('jitter_applied')})}")
        logger.log(f"stage2_best_loss={min(model.loss_history):.6f}")
    return Stage2FitResult(
        residual_train_mean=_scalar(residual_train_norm.mean()),
        residual_train_std=_scalar(residual_train_norm.std(unbiased=False)),
        residual_train_min=_scalar(residual_train_norm.min()),
        residual_train_max=_scalar(residual_train_norm.max()),
        lengthscale_stage2=_to_float_list(model.lengthscale),
        outputscale_stage2=_scalar(model.outputscale),
        noise_stage2=_scalar(model.noise),
        stage2_best_loss=min(model.loss_history),
        stage2_loss_history=[float(item) for item in model.loss_history],
        ky_conditioning=model.last_ky_conditioning,
        jitter_applied={"K_y": model.last_ky_conditioning.get("jitter_applied")},
        posterior_var_floor=config.posterior_var_floor,
        model=model,
    )

def fit_stage3_joint_model(
    *,
    bounds: Tensor,
    raw_feature_functions: Sequence[RawFeatureFn],
    feature_names: Sequence[str],
    train_x_raw: Tensor,
    train_y_norm: Tensor,
    feature_ref_x_raw: Tensor,
    stage1_result: Stage1FitResult,
    stage2_result: Stage2FitResult,
    config: RunConfig,
    logger: Any | None,
) -> Stage3FitResult:
    theta_prior_mean = torch.tensor(stage1_result.theta_posterior_mean_stage1, device=bounds.device, dtype=bounds.dtype).unsqueeze(-1)
    theta_prior_cov = torch.tensor(stage1_result.theta_posterior_cov_stage1, device=bounds.device, dtype=bounds.dtype)
    model = PriorAwareMechanismGP(
        bounds=bounds,
        raw_feature_functions=raw_feature_functions,
        feature_names=feature_names,
        theta_prior_mean=theta_prior_mean,
        theta_prior_cov=theta_prior_cov,
        residual_enabled=True,
        covariance_initial_jitter=config.covariance_initial_jitter,
        covariance_max_jitter_steps=config.covariance_max_jitter_steps,
        theta_cov_jitter=config.theta_cov_jitter,
        posterior_var_floor=config.posterior_var_floor,
        device=bounds.device,
        dtype=bounds.dtype,
    )
    model.mu_0.data.fill_(stage1_result.mu0_stage1)
    model.set_residual_hyperparameters(
        lengthscale=stage2_result.lengthscale_stage2,
        outputscale=stage2_result.outputscale_stage2,
        noise=stage2_result.noise_stage2,
    )
    model.fit(
        train_x_raw,
        train_y_norm,
        steps=config.fit_steps_stage3,
        lr=config.fit_lr_stage3,
        feature_reference_x=feature_ref_x_raw,
        logger=logger,
        stage_label="stage3",
    )
    theta_post = model.theta_posterior()
    if logger is not None:
        logger.section("Stage3 Joint Model")
        logger.log(f"theta_prior_mean_stage3={json_safe(stage1_result.theta_posterior_mean_stage1)}")
        logger.log(f"theta_prior_cov_stage3={json_safe(stage1_result.theta_posterior_cov_stage1)}")
        logger.log(f"mu0_stage3={_scalar(model.mu_0):.6f}")
        logger.log(f"lengthscale_stage3={json_safe(_to_float_list(model.lengthscale))}")
        logger.log(f"outputscale_stage3={_scalar(model.outputscale):.6f}")
        logger.log(f"noise_stage3={_scalar(model.noise):.6f}")
        logger.log(f"theta_posterior_mean_stage3={json_safe(_to_float_list(theta_post.mean.squeeze(-1)))}")
        logger.log(f"theta_posterior_cov_stage3={json_safe(_to_nested_float_list(theta_post.cov))}")
        logger.log(f"theta_prior_cov_conditioning={json_safe(model.last_theta_prior_cov_conditioning)}")
        logger.log(f"theta_posterior_cov_conditioning={json_safe(model.last_theta_posterior_cov_conditioning)}")
        logger.log(f"ky_conditioning={json_safe(model.last_ky_conditioning)}")
        logger.log(
            "jitter_applied="
            + json_safe(
                {
                    "theta_prior_cov": model.last_theta_prior_cov_conditioning.get("jitter_applied"),
                    "theta_posterior_cov": model.last_theta_posterior_cov_conditioning.get("jitter_applied"),
                    "K_y": model.last_ky_conditioning.get("jitter_applied"),
                }
            )
        )
        logger.log("intrinsic_equals_mechanism=True")
        logger.log(f"stage3_best_loss={min(model.loss_history):.6f}")
    return Stage3FitResult(
        mu0_stage3=_scalar(model.mu_0),
        theta_prior_mean_stage3=stage1_result.theta_posterior_mean_stage1,
        theta_prior_cov_stage3=stage1_result.theta_posterior_cov_stage1,
        theta_posterior_mean_stage3=_to_float_list(theta_post.mean.squeeze(-1)),
        theta_posterior_cov_stage3=_to_nested_float_list(theta_post.cov),
        stage3_best_loss=min(model.loss_history),
        stage3_loss_history=[float(item) for item in model.loss_history],
        lengthscale_stage3=_to_float_list(model.lengthscale),
        outputscale_stage3=_scalar(model.outputscale),
        noise_stage3=_scalar(model.noise),
        theta_prior_cov_conditioning=model.last_theta_prior_cov_conditioning,
        theta_posterior_cov_conditioning=model.last_theta_posterior_cov_conditioning,
        ky_conditioning=model.last_ky_conditioning,
        jitter_applied={
            "theta_prior_cov": model.last_theta_prior_cov_conditioning.get("jitter_applied"),
            "theta_posterior_cov": model.last_theta_posterior_cov_conditioning.get("jitter_applied"),
            "K_y": model.last_ky_conditioning.get("jitter_applied"),
        },
        posterior_var_floor=config.posterior_var_floor,
        model=model,
    )

def fit_three_stage_model(
    *,
    bounds: Tensor,
    raw_feature_functions: Sequence[RawFeatureFn],
    feature_names: Sequence[str],
    train_x_raw: Tensor,
    train_y_raw: Tensor,
    feature_ref_x_raw: Tensor,
    config: RunConfig,
    logger: Any | None,
) -> ThreeStageFitResult:
    target_normalization = fit_target_zscore(train_y_raw)
    train_y_norm = zscore_normalize(train_y_raw, target_normalization)

    stage1_result = fit_stage1_mechanism_only(
        bounds=bounds,
        raw_feature_functions=raw_feature_functions,
        feature_names=feature_names,
        train_x_raw=train_x_raw,
        train_y_norm=train_y_norm,
        feature_ref_x_raw=feature_ref_x_raw,
        config=config,
        logger=logger,
    )

    stage1_model = stage1_result.model
    assert stage1_model is not None
    train_mechanism_norm = stage1_model.mechanism_predict(train_x_raw).mean.detach().unsqueeze(-1)
    residual_train_norm = train_y_norm - train_mechanism_norm

    stage2_result = fit_stage2_residual_gp(
        bounds=bounds,
        train_x_raw=train_x_raw,
        residual_train_norm=residual_train_norm,
        config=config,
        logger=logger,
    )

    stage3_result = fit_stage3_joint_model(
        bounds=bounds,
        raw_feature_functions=raw_feature_functions,
        feature_names=feature_names,
        train_x_raw=train_x_raw,
        train_y_norm=train_y_norm,
        feature_ref_x_raw=feature_ref_x_raw,
        stage1_result=stage1_result,
        stage2_result=stage2_result,
        config=config,
        logger=logger,
    )

    final_model = stage3_result.model
    assert final_model is not None
    if logger is not None:
        logger.section("Feature Stats")
        logger.log(f"feature_names={json_safe(list(feature_names))}")
        logger.log(f"feature_mean={json_safe(_to_float_list(final_model.feature_mean))}")
        logger.log(f"feature_scale={json_safe(_to_float_list(final_model.feature_scale))}")
    return ThreeStageFitResult(
        feature_names=list(feature_names),
        target_normalization=target_normalization,
        feature_mean=_to_float_list(final_model.feature_mean),
        feature_scale=_to_float_list(final_model.feature_scale),
        stage1_result=stage1_result,
        stage2_result=stage2_result,
        stage3_result=stage3_result,
        final_model=final_model,
    )

def build_fit_summary_payload(
    *,
    stage: str,
    round_index: int | None,
    fit_result: ThreeStageFitResult,
    dataset_summary: dict[str, Any],
    task_name: str = "task",
) -> dict[str, Any]:
    return {
        "artifact_type": f"limbo_{task_name}_fit_summary",
        "format_version": 1,
        "stage": stage,
        "round_index": round_index,
        "dataset_summary": dataset_summary,
        "feature_names": fit_result.feature_names,
        "target_normalization": fit_result.target_normalization,
        "feature_mean": fit_result.feature_mean,
        "feature_scale": fit_result.feature_scale,
        "stage1": fit_result.stage1_result.to_dict(),
        "stage2": fit_result.stage2_result.to_dict(),
        "stage3": fit_result.stage3_result.to_dict(),
    }

def save_model_package(
    *,
    path: str | Any,
    fit_result: ThreeStageFitResult,
    feature_code: str,
    config: RunConfig,
    seed: int,
    round_index: int | None,
) -> dict[str, Any]:
    final_model = fit_result.final_model
    if final_model is None:
        raise RuntimeError("fit_result.final_model is empty")
    payload = {
        "artifact_type": f"limbo_{config.task_name}_model_package",
        "format_version": 1,
        "seed": seed,
        "round_index": round_index,
        "config": config.to_dict(mask_secrets=True),
        "fit_result": fit_result.to_dict(),
        "state_dict": final_model.state_dict(),
        "feature_code": feature_code,
        "feature_names": fit_result.feature_names,
    }
    torch.save(payload, path)
    return payload
