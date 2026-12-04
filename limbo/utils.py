from __future__ import annotations

from dataclasses import dataclass

import torch

Tensor = torch.Tensor

def inverse_softplus(value: Tensor) -> Tensor:
    return torch.log(torch.expm1(value))

def normalize_inputs(x: Tensor, bounds: Tensor) -> Tensor:
    lower, upper = bounds
    return (x - lower) / (upper - lower)

def draw_sobol_points(
    n: int,
    bounds: Tensor,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    sobol = torch.quasirandom.SobolEngine(dimension=bounds.shape[-1], scramble=True, seed=seed)
    unit = sobol.draw(n).to(device=device, dtype=dtype)
    lower, upper = bounds
    return lower + (upper - lower) * unit

@dataclass
class PredictionResult:
    mean: Tensor
    var: Tensor

@dataclass
class ThetaPosterior:
    mean: Tensor
    cov: Tensor
