from __future__ import annotations

"""KL-UCB acquisition utilities for LIMBO."""

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from limbo.schemas import AcquisitionTraceRecord, SuggestedExperimentRecord
from limbo.s_model import zscore_denormalize_mean, zscore_denormalize_sigma

Tensor = torch.Tensor

@dataclass
class AcquisitionComponents:

    mu_f: Tensor
    var_f: Tensor
    var_f_safe: Tensor
    sigma_f: Tensor
    mu_int: Tensor
    var_int: Tensor
    var_int_safe: Tensor
    sigma_int: Tensor
    delta: Tensor
    kl_raw: Tensor
    kl: Tensor
    kl_log1p: Tensor
    ucb_term: Tensor
    kl_bonus: Tensor
    acq: Tensor

@dataclass
class AcquisitionResult:

    best_x_raw: Tensor
    best_x_scaled: Tensor
    best_value: float
    best_mu_f: float
    best_sigma_f: float
    best_mu_int: float
    best_sigma_int: float
    best_kl: float
    best_kl_log1p: float
    best_ucb_term: float
    history_best_values: list[float]
    all_restart_final_values: list[float]

class MechanismFailureAwareUCB:

    def __init__(
        self,
        model: Any,
        objective_direction: str = "maximize",
        beta_ucb: float = 2.0,
        lambda_kl: float = 0.5,
        var_floor: float = 1e-8,
        smooth_floor_tau: float = 1e-6,
        num_restarts: int = 16,
        num_init_candidates: int = 128,
        num_steps: int = 150,
        lr: float = 0.05,
        seed: int = 7,
        logit_eps: float = 1e-6,
        kl_correction_tau: float = 1e-12,
        multistart_expand_factor: int = 3,
        ea_generations: int = 40,
        ea_elite_fraction: float = 0.25,
        ea_mutation_std: float = 0.08,
        ea_mutation_decay: float = 0.98,
        ea_tournament_size: int = 3,
        verbose: bool = False,
        log_interval: int = 20,
        use_raw_kl: bool = False,
    ) -> None:
        self.model = model
        self.objective_direction = str(objective_direction).strip().lower()
        self.beta_ucb = float(beta_ucb)
        self.lambda_kl = float(lambda_kl)
        self.use_raw_kl = use_raw_kl
        self.var_floor = float(var_floor)
        self.smooth_floor_tau = float(smooth_floor_tau)
        self.num_restarts = int(num_restarts)
        self.num_init_candidates = int(num_init_candidates)
        self.num_steps = int(num_steps)
        self.lr = float(lr)
        self.seed = int(seed)
        self.logit_eps = float(logit_eps)
        self.kl_correction_tau = float(kl_correction_tau)
        self.multistart_expand_factor = int(multistart_expand_factor)
        self.ea_generations = int(ea_generations)
        self.ea_elite_fraction = float(ea_elite_fraction)
        self.ea_mutation_std = float(ea_mutation_std)
        self.ea_mutation_decay = float(ea_mutation_decay)
        self.ea_tournament_size = int(ea_tournament_size)
        self.verbose = bool(verbose)
        self.log_interval = int(log_interval)
        self.acq_failure_penalty = -1e12
        self._posterior_failure_count = 0
        self._max_logged_posterior_failures = 8

        self._validate_hyperparameters()
        self._check_model_ready()

        self.device = self.model.device
        self.dtype = self.model.dtype
        self.bounds = self.model.bounds
        self.lower = self.bounds[0]
        self.upper = self.bounds[1]
        self.input_dim = self.bounds.shape[-1]

    def _validate_hyperparameters(self) -> None:
        if self.objective_direction not in {"maximize", "minimize"}:
            raise ValueError("objective_direction must be 'maximize' or 'minimize'.")
        if self.beta_ucb < 0.0:
            raise ValueError("beta_ucb must be >= 0.")
        if self.lambda_kl < 0.0:
            raise ValueError("lambda_kl must be >= 0.")
        if self.var_floor <= 0.0:
            raise ValueError("var_floor must be > 0.")
        if self.smooth_floor_tau <= 0.0:
            raise ValueError("smooth_floor_tau must be > 0.")
        if self.kl_correction_tau <= 0.0:
            raise ValueError("kl_correction_tau must be > 0.")
        if self.num_restarts <= 0:
            raise ValueError("num_restarts must be >= 1.")
        if self.num_init_candidates < self.num_restarts:
            raise ValueError("num_init_candidates must be >= num_restarts.")
        if self.num_steps < 0:
            raise ValueError("num_steps must be non-negative.")
        if self.lr <= 0.0:
            raise ValueError("lr must be > 0.")
        if not (0.0 < self.logit_eps < 0.5):
            raise ValueError("logit_eps must be in (0, 0.5).")
        if self.multistart_expand_factor < 1:
            raise ValueError("multistart_expand_factor must be >= 1.")
        if self.ea_generations < 0:
            raise ValueError("ea_generations must be >= 0.")
        if not (0.0 < self.ea_elite_fraction <= 1.0):
            raise ValueError("ea_elite_fraction must be in (0, 1].")
        if self.ea_mutation_std <= 0.0:
            raise ValueError("ea_mutation_std must be > 0.")
        if not (0.0 < self.ea_mutation_decay <= 1.0):
            raise ValueError("ea_mutation_decay must be in (0, 1].")
        if self.ea_tournament_size < 2:
            raise ValueError("ea_tournament_size must be >= 2.")
        if self.log_interval <= 0:
            raise ValueError("log_interval must be > 0.")

    def _check_model_ready(self) -> None:
        if hasattr(self.model, "_check_is_fitted"):
            self.model._check_is_fitted()
            return

        train_x = getattr(self.model, "train_x", None)
        train_y = getattr(self.model, "train_y", None)
        if train_x is None or train_y is None:
            raise RuntimeError("model must be fitted before building the acquisition function.")

    def _scalar(self, value: float) -> Tensor:
        return torch.tensor(value, device=self.device, dtype=self.dtype)

    def _apply_objective_direction(self, mean: Tensor) -> Tensor:
        if self.objective_direction == "maximize":
            return mean
        return -mean

    def _log(self, message: str) -> None:
        if self.verbose:
            print(f"[ACQ] {message}", flush=True)

    def _is_linear_algebra_failure(self, error: Exception) -> bool:
        text = str(error).lower()
        keywords = (
            "cholesky",
            "not positive-definite",
            "singular",
            "linalg",
        )
        return any(keyword in text for keyword in keywords)

    def _log_posterior_failure(self, error: Exception) -> None:
        self._posterior_failure_count += 1
        count = self._posterior_failure_count
        if count <= self._max_logged_posterior_failures or count % 20 == 0:
            self._log(
                "posterior_eval_fallback "
                f"count={count} reason={str(error).strip()[:240]}"
            )

    def _build_failure_components(self, x_raw_tensor: Tensor) -> AcquisitionComponents:
        anchor = x_raw_tensor.sum(dim=-1) * 0.0
        penalty = anchor + self._scalar(self.acq_failure_penalty)
        safe_var = anchor + self._scalar(self.var_floor)
        safe_sigma = torch.sqrt(safe_var)
        zero = anchor

        return AcquisitionComponents(
            mu_f=penalty,
            var_f=safe_var,
            var_f_safe=safe_var,
            sigma_f=safe_sigma,
            mu_int=penalty,
            var_int=safe_var,
            var_int_safe=safe_var,
            sigma_int=safe_sigma,
            delta=zero,
            kl_raw=zero,
            kl=zero,
            kl_log1p=zero,
            ucb_term=zero,
            kl_bonus=zero,
            acq=penalty,
        )

    def _prepare_batch(self, x: Tensor | Sequence[float] | Sequence[Sequence[float]], name: str) -> Tensor:
        if isinstance(x, torch.Tensor):
            x_tensor = x.to(device=self.device, dtype=self.dtype)
        else:
            x_tensor = torch.as_tensor(x, device=self.device, dtype=self.dtype)

        if x_tensor.ndim == 1:
            x_tensor = x_tensor.unsqueeze(0)

        if x_tensor.ndim != 2 or x_tensor.shape[-1] != self.input_dim:
            raise ValueError(
                f"{name} must have shape [n, {self.input_dim}] or "
                f"[{self.input_dim}], got {tuple(x_tensor.shape)}."
            )
        return x_tensor

    def scaled_to_raw(self, z: Tensor | Sequence[float] | Sequence[Sequence[float]]) -> Tensor:
        z_tensor = self._prepare_batch(z, name="z")
        return self.lower + (self.upper - self.lower) * z_tensor

    def raw_to_scaled(self, x_raw: Tensor | Sequence[float] | Sequence[Sequence[float]]) -> Tensor:
        x_tensor = self._prepare_batch(x_raw, name="x_raw")
        return (x_tensor - self.lower) / (self.upper - self.lower)

    def _smooth_floor(self, value: Tensor) -> Tensor:
        eps = self._scalar(self.var_floor)
        tau = self._scalar(self.smooth_floor_tau)
        return eps + tau * F.softplus((value - eps) / tau)

    def _smooth_nonnegative(self, value: Tensor) -> Tensor:
        tau = self._scalar(self.kl_correction_tau)
        return tau * F.softplus(value / tau)

    def _full_posterior_differentiable(self, x_raw: Tensor) -> tuple[Tensor, Tensor]:
        self._check_model_ready()

        if not hasattr(self.model, "_posterior_cache") or not hasattr(self.model, "latent_covariance"):
            posterior = self.model.predict(x_raw)
            return posterior.mean, posterior.var

        test_x = self.model._prepare_x(x_raw) if hasattr(self.model, "_prepare_x") else x_raw
        train_x = self.model.train_x
        if train_x is None:
            raise RuntimeError("model.train_x is empty; posterior cache cannot be computed.")

        chol, alpha = self.model._posterior_cache()
        k_star = self.model.latent_covariance(train_x, test_x)
        mean = self.model.mu_0 + (k_star.transpose(-1, -2) @ alpha).squeeze(-1)

        v = torch.linalg.solve_triangular(chol, k_star, upper=False)
        prior_var = torch.diagonal(self.model.latent_covariance(test_x, test_x), dim1=-2, dim2=-1)
        var = prior_var - v.pow(2).sum(dim=0)
        return mean, var

    def _intrinsic_posterior_differentiable(self, x_raw: Tensor) -> tuple[Tensor, Tensor]:
        self._check_model_ready()

        if not hasattr(self.model, "theta_posterior") or not hasattr(self.model, "phi"):
            posterior = self.model.intrinsic_mechanism_predict(x_raw, var_floor=0.0)
            return posterior.mean, posterior.var

        test_x = self.model._prepare_x(x_raw) if hasattr(self.model, "_prepare_x") else x_raw
        theta_post = self.model.theta_posterior()
        phi_x = self.model.phi(test_x)

        mean = self.model.mu_0 + (phi_x @ theta_post.mean).squeeze(-1)
        var = torch.sum((phi_x @ theta_post.cov) * phi_x, dim=-1)
        return mean, var

    def evaluate_from_raw(
        self, x_raw: Tensor | Sequence[float] | Sequence[Sequence[float]]
    ) -> AcquisitionComponents:
        x_raw_tensor = self._prepare_batch(x_raw, name="x_raw")

        try:
            mu_f, var_f = self._full_posterior_differentiable(x_raw_tensor)
            mu_int, var_int = self._intrinsic_posterior_differentiable(x_raw_tensor)
        except RuntimeError as error:
            if self._is_linear_algebra_failure(error):
                self._log_posterior_failure(error)
                return self._build_failure_components(x_raw_tensor)
            raise

        if (not torch.isfinite(mu_f).all()) or (not torch.isfinite(var_f).all()):
            self._log_posterior_failure(RuntimeError("full posterior contains non-finite values"))
            return self._build_failure_components(x_raw_tensor)
        if (not torch.isfinite(mu_int).all()) or (not torch.isfinite(var_int).all()):
            self._log_posterior_failure(RuntimeError("intrinsic posterior contains non-finite values"))
            return self._build_failure_components(x_raw_tensor)

        var_f_safe = self._smooth_floor(var_f)
        var_int_safe = self._smooth_floor(var_int)

        sigma_f = torch.sqrt(var_f_safe)
        sigma_int = torch.sqrt(var_int_safe)

        mu_f_internal = self._apply_objective_direction(mu_f)
        mu_int_internal = self._apply_objective_direction(mu_int)

        delta = mu_f_internal - mu_int_internal

        kl_raw = 0.5 * (
            torch.log(var_int_safe / var_f_safe)
            + (var_f_safe + delta.pow(2)) / var_int_safe
            - self._scalar(1.0)
        )

        kl = self._smooth_nonnegative(kl_raw)
        kl_log1p = torch.log1p(kl)

        ucb_term = self._scalar(self.beta_ucb) * sigma_f
        kl_bonus = self._scalar(self.lambda_kl) * (kl if self.use_raw_kl else kl_log1p)
        acq = mu_f_internal + ucb_term + kl_bonus

        return AcquisitionComponents(
            mu_f=mu_f_internal,
            var_f=var_f,
            var_f_safe=var_f_safe,
            sigma_f=sigma_f,
            mu_int=mu_int_internal,
            var_int=var_int,
            var_int_safe=var_int_safe,
            sigma_int=sigma_int,
            delta=delta,
            kl_raw=kl_raw,
            kl=kl,
            kl_log1p=kl_log1p,
            ucb_term=ucb_term,
            kl_bonus=kl_bonus,
            acq=acq,
        )

    def evaluate_from_scaled(
        self, z: Tensor | Sequence[float] | Sequence[Sequence[float]]
    ) -> AcquisitionComponents:
        z_tensor = self._prepare_batch(z, name="z")
        x_raw = self.scaled_to_raw(z_tensor)
        return self.evaluate_from_raw(x_raw)

    def _ea_tournament_pick(self, population: Tensor, values: Tensor) -> Tensor:
        pop_size = int(population.shape[0])
        k = min(self.ea_tournament_size, pop_size)
        candidate_indices = torch.randperm(pop_size, device=self.device)[:k]
        winner_local = torch.argmax(values[candidate_indices])
        winner_idx = candidate_indices[winner_local]
        return population[winner_idx : winner_idx + 1]

    def _run_ea(self, initial_population: Tensor, history_best_values: list[float]) -> tuple[Tensor, Tensor, Tensor]:
        with torch.no_grad():
            population = initial_population.clamp(0.0, 1.0).clone()
            pop_size = int(population.shape[0])
            elite_count = max(1, int(round(pop_size * self.ea_elite_fraction)))
            elite_count = min(elite_count, pop_size)

            components = self.evaluate_from_scaled(population)
            values = components.acq
            best_idx = int(torch.argmax(values).item())
            best_z = population[best_idx : best_idx + 1].clone()
            best_value = values[best_idx].clone()
            history_best_values.append(float(best_value.detach().cpu()))

            mutation_std = self.ea_mutation_std
            for gen in range(1, self.ea_generations + 1):
                components = self.evaluate_from_scaled(population)
                values = components.acq

                order = torch.argsort(values, descending=True)
                elite_idx = order[:elite_count]
                elites = population[elite_idx].clone()
                elite_values = values[elite_idx]

                if elite_values[0] > best_value:
                    best_value = elite_values[0].clone()
                    best_z = elites[0:1].clone()

                num_children = pop_size - elite_count
                if num_children > 0:
                    children: list[Tensor] = []
                    for _ in range(num_children):
                        parent_a = self._ea_tournament_pick(population, values)
                        parent_b = self._ea_tournament_pick(population, values)
                        alpha = torch.rand((1, 1), device=self.device, dtype=self.dtype)
                        child = alpha * parent_a + (1.0 - alpha) * parent_b
                        child = child + torch.randn_like(child) * mutation_std
                        child = child.clamp(0.0, 1.0)
                        children.append(child)
                    child_tensor = torch.cat(children, dim=0)
                    population = torch.cat([elites, child_tensor], dim=0)
                else:
                    population = elites

                history_best_values.append(float(best_value.detach().cpu()))
                if self.verbose and (
                    gen == 1 or gen == self.ea_generations or gen % self.log_interval == 0
                ):
                    self._log(
                        f"ea_gen={gen:03d}/{self.ea_generations} "
                        f"best_acq={float(best_value.detach().cpu()):.6f} "
                        f"mutation_std={mutation_std:.6f}"
                    )

                mutation_std = max(mutation_std * self.ea_mutation_decay, self.ea_mutation_std * 0.05)

            final_components = self.evaluate_from_scaled(population)
            final_values = final_components.acq
            final_best_idx = int(torch.argmax(final_values).item())
            if final_values[final_best_idx] > best_value:
                best_value = final_values[final_best_idx].clone()
                best_z = population[final_best_idx : final_best_idx + 1].clone()

        return best_z, best_value, final_values

    def optimize(self) -> AcquisitionResult:
        self._check_model_ready()
        self._log(
            "start acquisition optimization: "
            f"multi-start Adam, num_restarts={self.num_restarts}, "
            f"num_init_candidates={self.num_init_candidates}, "
            f"num_steps={self.num_steps}, lr={self.lr:.4f}, "
            f"multistart_expand_factor={self.multistart_expand_factor}, "
            f"ea_generations={self.ea_generations}"
        )

        sobol = torch.quasirandom.SobolEngine(
            dimension=self.input_dim,
            scramble=True,
            seed=self.seed,
        )

        with torch.no_grad():
            init_pool = sobol.draw(self.num_init_candidates).to(device=self.device, dtype=self.dtype)
            init_components = self.evaluate_from_scaled(init_pool)
            init_values = init_components.acq

            candidate_pool = init_pool
            candidate_values = init_values
            train_x = getattr(self.model, "train_x", None)
            if train_x is not None:
                train_z = self.raw_to_scaled(train_x.detach())
                train_z = train_z.clamp(0.0, 1.0)
                train_components = self.evaluate_from_scaled(train_z)
                train_values = train_components.acq
                candidate_pool = torch.cat([candidate_pool, train_z], dim=0)
                candidate_values = torch.cat([candidate_values, train_values], dim=0)

            expanded_restarts = min(
                int(candidate_values.shape[0]),
                max(self.num_restarts, self.num_restarts * self.multistart_expand_factor),
            )
            topk = torch.topk(candidate_values, k=expanded_restarts, largest=True)
            start_z = candidate_pool[topk.indices].clone()
            self._log(
                "selected expanded multi-start seeds: "
                f"count={expanded_restarts}, "
                f"best_init={float(topk.values.max().detach().cpu()):.6f}, "
                f"worst_selected={float(topk.values.min().detach().cpu()):.6f}"
            )

        start_z = start_z.clamp(self.logit_eps, 1.0 - self.logit_eps)
        u = torch.nn.Parameter(torch.logit(start_z))
        optimizer = torch.optim.Adam([u], lr=self.lr)

        with torch.no_grad():
            z0 = torch.sigmoid(u)
            components0 = self.evaluate_from_scaled(z0)
            best_restart_values = components0.acq.clone()
            best_restart_z = z0.clone()
            history_best_values = [float(best_restart_values.max().detach().cpu())]

        for step in range(1, self.num_steps + 1):
            optimizer.zero_grad(set_to_none=True)

            z = torch.sigmoid(u)
            components = self.evaluate_from_scaled(z)

            loss = -components.acq.sum()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                z_curr = torch.sigmoid(u)
                components_curr = self.evaluate_from_scaled(z_curr)

                improved = components_curr.acq > best_restart_values
                if improved.any():
                    best_restart_values = torch.where(improved, components_curr.acq, best_restart_values)
                    best_restart_z = torch.where(improved.unsqueeze(-1), z_curr, best_restart_z)

                history_best_values.append(float(best_restart_values.max().detach().cpu()))
                if self.verbose and (
                    step == 1 or step == self.num_steps or step % self.log_interval == 0
                ):
                    self._log(
                        f"local_step={step:03d}/{self.num_steps} "
                        f"loss={float(loss.detach().cpu()):.6f} "
                        f"best_acq={float(best_restart_values.max().detach().cpu()):.6f}"
                    )

        if self.ea_generations:
            best_z, _, final_values = self._run_ea(best_restart_z, history_best_values)
        else:
            final_values = best_restart_values
            best_z = best_restart_z[final_values.argmax()].unsqueeze(0)

        with torch.no_grad():
            best_x_raw = self.scaled_to_raw(best_z)
            best_components = self.evaluate_from_scaled(best_z)
            self._log(
                "finished acquisition optimization: "
                f"best_acq={float(best_components.acq.squeeze(0).detach().cpu()):.6f}, "
                f"best_kl={float(best_components.kl.squeeze(0).detach().cpu()):.6f}, "
                f"best_sigma={float(best_components.sigma_f.squeeze(0).detach().cpu()):.6f}"
            )
            self._log(f"best_x_scaled={best_z.squeeze(0).detach().cpu().tolist()}")
            self._log(f"best_x_raw={best_x_raw.squeeze(0).detach().cpu().tolist()}")

        return AcquisitionResult(
            best_x_raw=best_x_raw.squeeze(0).detach().clone(),
            best_x_scaled=best_z.squeeze(0).detach().clone(),
            best_value=float(best_components.acq.squeeze(0).detach().cpu()),
            best_mu_f=float(best_components.mu_f.squeeze(0).detach().cpu()),
            best_sigma_f=float(best_components.sigma_f.squeeze(0).detach().cpu()),
            best_mu_int=float(best_components.mu_int.squeeze(0).detach().cpu()),
            best_sigma_int=float(best_components.sigma_int.squeeze(0).detach().cpu()),
            best_kl=float(best_components.kl.squeeze(0).detach().cpu()),
            best_kl_log1p=float(best_components.kl_log1p.squeeze(0).detach().cpu()),
            best_ucb_term=float(best_components.ucb_term.squeeze(0).detach().cpu()),
            history_best_values=history_best_values,
            all_restart_final_values=[float(v) for v in final_values.detach().cpu().tolist()],
        )

    def suggest(self) -> AcquisitionResult:
        return self.optimize()

def _to_float_list(x: Tensor) -> list[float]:
    return [float(v) for v in x.detach().cpu().reshape(-1).tolist()]

def _objective_mode(objective_direction: str | None) -> str:
    mode = str(objective_direction or "maximize").strip().lower()
    if mode not in {"maximize", "minimize"}:
        raise ValueError(f"Unsupported objective_direction: {objective_direction!r}")
    return mode

def _effective_beta_ucb(beta_ucb: float, round_index: int | None) -> tuple[float, float]:
    if round_index is None:
        return float(beta_ucb), 1.0
    safe_round = max(0, int(round_index))
    decay_factor = math.sqrt(float(safe_round + 1))
    if decay_factor <= 0.0:
        return float(beta_ucb), 1.0
    return float(beta_ucb) / decay_factor, decay_factor

def _is_linear_algebra_failure(error: Exception) -> bool:
    message = str(error).lower()
    keywords = (
        "cholesky",
        "not positive-definite",
        "singular",
        "linalg",
    )
    return any(keyword in message for keyword in keywords)

def _fallback_raw_point_from_model(
    *,
    model: Any,
    bounds: Tensor,
    objective_mode: str,
) -> Tensor:
    train_x = getattr(model, "train_x", None)
    train_y = getattr(model, "train_y", None)

    if isinstance(train_x, torch.Tensor):
        if train_x.ndim == 1:
            x_tensor = train_x.reshape(1, -1)
        elif train_x.ndim == 2:
            x_tensor = train_x
        else:
            x_tensor = None
        if x_tensor is not None and x_tensor.shape[0] > 0:
            x_tensor = x_tensor.to(device=bounds.device, dtype=bounds.dtype)
            if isinstance(train_y, torch.Tensor):
                y_flat = train_y.reshape(-1)
                if y_flat.shape[0] >= x_tensor.shape[0]:
                    y_slice = y_flat[: x_tensor.shape[0]]
                    if objective_mode == "maximize":
                        index = int(torch.argmax(y_slice).item())
                    else:
                        index = int(torch.argmin(y_slice).item())
                    return x_tensor[index : index + 1].detach().clone()
            return x_tensor[:1].detach().clone()

    center = 0.5 * (bounds[0] + bounds[1])
    return center.reshape(1, -1).to(device=bounds.device, dtype=bounds.dtype)

def _safe_model_posterior(
    *,
    model: Any,
    method_name: str,
    x_raw: Tensor,
    fallback_mean_norm: float,
    fallback_sigma_norm: float,
    logger: Any | None,
) -> tuple[Tensor, Tensor]:
    method = getattr(model, method_name, None)
    if not callable(method):
        mean = torch.tensor([float(fallback_mean_norm)], device=x_raw.device, dtype=x_raw.dtype)
        sigma = max(float(fallback_sigma_norm), 1e-6)
        var = torch.tensor([sigma * sigma], device=x_raw.device, dtype=x_raw.dtype)
        return mean, var

    try:
        prediction = method(x_raw)
        mean = torch.as_tensor(prediction.mean, device=x_raw.device, dtype=x_raw.dtype).reshape(-1)
        var = torch.as_tensor(prediction.var, device=x_raw.device, dtype=x_raw.dtype).reshape(-1)
        if mean.numel() == 0 or var.numel() == 0:
            raise RuntimeError(f"{method_name} returned empty tensors")
        if (not torch.isfinite(mean).all()) or (not torch.isfinite(var).all()):
            raise RuntimeError(f"{method_name} returned non-finite values")
        return mean, torch.clamp(var, min=1e-12)
    except RuntimeError as error:
        error_text = str(error).lower()
        if (not _is_linear_algebra_failure(error)) and ("non-finite" not in error_text):
            raise
        if logger is not None:
            logger.log(
                f"{method_name}_fallback=use_acquisition_snapshot reason={str(error).strip()[:240]}"
            )
        mean = torch.tensor([float(fallback_mean_norm)], device=x_raw.device, dtype=x_raw.dtype)
        sigma = max(float(fallback_sigma_norm), 1e-6)
        var = torch.tensor([sigma * sigma], device=x_raw.device, dtype=x_raw.dtype)
        return mean, var

def suggest_next_point(
    *,
    model: Any,
    variable_specs: tuple[Any, ...],
    bounds: Tensor,
    target_normalization: dict[str, float],
    objective_name: str,
    objective_direction: str,
    raw_to_scaled_fn: Callable[[Tensor, Tensor], Tensor],
    raw_variable_mapping_fn: Callable[[list[float], tuple[Any, ...]], dict[str, float]],
    beta_ucb: float,
    lambda_kl: float,
    num_restarts: int,
    num_init_candidates: int,
    num_steps: int,
    lr: float,
    seed: int,
    round_index: int | None,
    logger: Any | None,
    sqrt_beta: bool = False,
    raw_kl: bool = False,
    adam_only: bool = False,
) -> tuple[SuggestedExperimentRecord, AcquisitionTraceRecord]:
    objective_mode = _objective_mode(objective_direction)
    direction_sign = 1.0 if objective_mode == "maximize" else -1.0
    if sqrt_beta:
        effective_beta_ucb, ucb_decay_factor = math.sqrt(beta_ucb), 1.0
    else:
        effective_beta_ucb, ucb_decay_factor = _effective_beta_ucb(beta_ucb, round_index)
    acquisition = MechanismFailureAwareUCB(
        model=model,
        objective_direction=objective_mode,
        beta_ucb=effective_beta_ucb,
        use_raw_kl=raw_kl,
        multistart_expand_factor=1 if adam_only else 3,
        ea_generations=0 if adam_only else 40,
        lambda_kl=lambda_kl,
        var_floor=1e-8,
        smooth_floor_tau=1e-6,
        num_restarts=num_restarts,
        num_init_candidates=num_init_candidates,
        num_steps=num_steps,
        lr=lr,
        seed=seed,
        verbose=True,
        log_interval=max(10, num_steps // 40) if num_steps > 0 else 10,
    )

    try:
        result = acquisition.optimize()
        x_raw = result.best_x_raw.reshape(1, -1).to(device=bounds.device, dtype=bounds.dtype)
        x_scaled_reference = result.best_x_scaled.reshape(1, -1).to(device=bounds.device, dtype=bounds.dtype)
        best_value = float(result.best_value)
        best_kl = float(result.best_kl)
        best_kl_log1p = float(result.best_kl_log1p)
        best_ucb_term = float(result.best_ucb_term)
        best_mu_f = float(result.best_mu_f)
        best_sigma_f = float(result.best_sigma_f)
        best_mu_int = float(result.best_mu_int)
        best_sigma_int = float(result.best_sigma_int)
        history_best_values = [float(v) for v in result.history_best_values]
        all_restart_final_values = [float(v) for v in result.all_restart_final_values]
        fallback_full_mean_norm = direction_sign * best_mu_f
        fallback_full_sigma_norm = best_sigma_f
        fallback_mechanism_mean_norm = direction_sign * best_mu_int
        fallback_mechanism_sigma_norm = best_sigma_int
    except RuntimeError as error:
        if not _is_linear_algebra_failure(error):
            raise
        if logger is not None:
            logger.section("Acquisition Fallback")
            logger.log("acquisition_optimize_fallback=incumbent_or_center")
            logger.log(f"reason={str(error).strip()[:240]}")
        x_raw = _fallback_raw_point_from_model(
            model=model,
            bounds=bounds,
            objective_mode=objective_mode,
        )
        x_scaled_reference = raw_to_scaled_fn(x_raw, bounds)
        components = acquisition.evaluate_from_raw(x_raw)

        best_value = float(components.acq.reshape(-1)[0].detach().cpu())
        best_kl = float(components.kl.reshape(-1)[0].detach().cpu())
        best_kl_log1p = float(components.kl_log1p.reshape(-1)[0].detach().cpu())
        best_ucb_term = float(components.ucb_term.reshape(-1)[0].detach().cpu())
        best_mu_f = float(components.mu_f.reshape(-1)[0].detach().cpu())
        best_sigma_f = float(components.sigma_f.reshape(-1)[0].detach().cpu())
        best_mu_int = float(components.mu_int.reshape(-1)[0].detach().cpu())
        best_sigma_int = float(components.sigma_int.reshape(-1)[0].detach().cpu())
        history_best_values = [best_value]
        all_restart_final_values = [best_value]
        fallback_full_mean_norm = direction_sign * best_mu_f
        fallback_full_sigma_norm = best_sigma_f
        fallback_mechanism_mean_norm = direction_sign * best_mu_int
        fallback_mechanism_sigma_norm = best_sigma_int

    x_scaled = raw_to_scaled_fn(x_raw, bounds)
    roundtrip_error = float(
        (x_scaled - x_scaled_reference)
        .abs()
        .max()
        .detach()
        .cpu()
    )

    mechanism_mean_norm, mechanism_var_norm = _safe_model_posterior(
        model=model,
        method_name="mechanism_predict",
        x_raw=x_raw,
        fallback_mean_norm=fallback_mechanism_mean_norm,
        fallback_sigma_norm=fallback_mechanism_sigma_norm,
        logger=logger,
    )
    full_mean_norm, full_var_norm = _safe_model_posterior(
        model=model,
        method_name="predict",
        x_raw=x_raw,
        fallback_mean_norm=fallback_full_mean_norm,
        fallback_sigma_norm=fallback_full_sigma_norm,
        logger=logger,
    )

    mechanism_raw = float(zscore_denormalize_mean(mechanism_mean_norm, target_normalization).detach().cpu().reshape(-1)[0])
    full_raw = float(zscore_denormalize_mean(full_mean_norm, target_normalization).detach().cpu().reshape(-1)[0])
    target_mean = float(target_normalization["mean"])
    target_std = float(target_normalization["std"])
    acquisition_value_raw = float(direction_sign * best_value * target_std + target_mean)
    trace = AcquisitionTraceRecord(
        round_index=round_index,
        best_x_raw=_to_float_list(x_raw.squeeze(0)),
        best_x_scaled=_to_float_list(x_scaled.squeeze(0)),
        best_value=best_value,
        best_kl=best_kl,
        best_kl_log1p=best_kl_log1p,
        best_ucb_term=best_ucb_term,
        beta_ucb_base=float(beta_ucb),
        beta_ucb_effective=float(effective_beta_ucb),
        ucb_decay_factor=float(ucb_decay_factor),
        best_mu_f=best_mu_f,
        best_sigma_f=best_sigma_f,
        best_mu_int=best_mu_int,
        best_sigma_int=best_sigma_int,
        history_best_values=history_best_values,
        all_restart_final_values=all_restart_final_values,
        roundtrip_scaled_error=roundtrip_error,
    )
    suggestion = SuggestedExperimentRecord(
        stage="optimization" if round_index is not None else "final_summary",
        round_index=round_index,
        x_raw=raw_variable_mapping_fn(_to_float_list(x_raw.squeeze(0)), variable_specs),
        x_scaled=raw_variable_mapping_fn(_to_float_list(x_scaled.squeeze(0)), variable_specs),
        mechanism_only_prediction_raw=mechanism_raw,
        full_model_prediction_raw=full_raw,
        observed_objective_raw=None,
        kl_divergence=best_kl,
        acquisition_value_raw=acquisition_value_raw,
        objective_name=objective_name,
    )
    if logger is not None:
        logger.section("Acquisition Summary")
        logger.log(f"best_x_raw={trace.best_x_raw}")
        logger.log(f"best_x_scaled={trace.best_x_scaled}")
        logger.log(f"best_value={trace.best_value:.6f}")
        logger.log(f"best_kl={trace.best_kl:.6f}")
        logger.log(f"best_kl_log1p={trace.best_kl_log1p:.6f}")
        logger.log(f"best_ucb_term={trace.best_ucb_term:.6f}")
        logger.log(f"beta_ucb_base={trace.beta_ucb_base:.6f}")
        logger.log(f"beta_ucb_effective={trace.beta_ucb_effective:.6f}")
        logger.log(f"ucb_decay_factor={trace.ucb_decay_factor:.6f}")
        logger.log(f"history_best_values={trace.history_best_values}")
        logger.log(f"all_restart_final_values={trace.all_restart_final_values}")
        logger.log(
            f"mechanism_prediction_raw={mechanism_raw:.6f} full_model_prediction_raw={full_raw:.6f} "
            f"posterior_sigma_raw={float(zscore_denormalize_sigma(torch.sqrt(full_var_norm), target_normalization).detach().cpu().reshape(-1)[0]):.6f}"
        )
    return suggestion, trace

def attach_observation(
    suggestion: SuggestedExperimentRecord,
    observed_objective_raw: float,
    logger: Any | None,
) -> SuggestedExperimentRecord:
    updated = SuggestedExperimentRecord(
        stage=suggestion.stage,
        round_index=suggestion.round_index,
        x_raw=suggestion.x_raw,
        x_scaled=suggestion.x_scaled,
        mechanism_only_prediction_raw=suggestion.mechanism_only_prediction_raw,
        full_model_prediction_raw=suggestion.full_model_prediction_raw,
        observed_objective_raw=observed_objective_raw,
        kl_divergence=suggestion.kl_divergence,
        acquisition_value_raw=suggestion.acquisition_value_raw,
        objective_name=suggestion.objective_name,
    )
    if logger is not None:
        logger.section("Evaluation Summary")
        logger.log(f"observed_new_y={observed_objective_raw:.6f}")
    return updated
