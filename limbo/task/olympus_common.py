from __future__ import annotations

import ctypes
import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ConfigSpace import ConfigurationSpace, UniformFloatHyperparameter

from limbo.task.prompt_common import (
    PromptTaskConfig,
    build_final_summary_prompt as build_generic_final_summary_prompt,
    build_initial_prompt as build_generic_initial_prompt,
    build_iteration_prompt as build_generic_iteration_prompt,
    build_system_prompt as build_generic_system_prompt,
)
from limbo.utils import draw_sobol_points

Tensor = torch.Tensor

_OLYMPUS_BOOTSTRAPPED = False
_OLYMPUS_IMPORTS: dict[str, Any] | None = None
_EMULATOR_CACHE: dict[tuple[str, str], Any] = {}


@dataclass(frozen=True)
class VariableSpec:
    key: str
    index: int
    lower_bound: float
    upper_bound: float
    description: str
    interpretation: str
    unit: str = ""

    def range_text(self) -> str:
        unit_text = f" {self.unit}" if self.unit else ""
        return f"[{self.lower_bound:.6g}, {self.upper_bound:.6g}]{unit_text}"


def _bootstrap_olympus() -> dict[str, Any]:
    global _OLYMPUS_BOOTSTRAPPED, _OLYMPUS_IMPORTS
    if _OLYMPUS_BOOTSTRAPPED and _OLYMPUS_IMPORTS is not None:
        return _OLYMPUS_IMPORTS

    conda_libstdcpp = Path(sys.prefix) / "lib" / "libstdc++.so.6"
    if conda_libstdcpp.exists():
        ctypes.CDLL(str(conda_libstdcpp), mode=ctypes.RTLD_GLOBAL)

    import matplotlib
    import matplotlib.pyplot as plt

    if not hasattr(plt, "register_cmap"):
        def _register_cmap(*args: Any, **kwargs: Any) -> None:
            cmap = kwargs.get("cmap")
            name = kwargs.get("name")
            if cmap is None and args:
                cmap = args[0]
            if name is None and cmap is not None:
                name = getattr(cmap, "name", None)
            if cmap is not None:
                matplotlib.colormaps.register(cmap, name=name)

        plt.register_cmap = _register_cmap  # type: ignore[attr-defined]

    try:
        olympus_module = importlib.import_module("olympus")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Chemistry benchmarks require Olympus. Install dependencies via `pip install -r requirements-chem.txt`."
        ) from error

    datasets_package = importlib.import_module("olympus.datasets")
    dataset_module = importlib.import_module("olympus.datasets.dataset")
    datasets_home = Path(getattr(datasets_package, "__home__", Path(dataset_module.__file__).resolve().parent))
    olympus_dataset_names = sorted(
        path.name[8:]
        for path in datasets_home.glob("dataset_*")
        if path.is_dir() and path.name.startswith("dataset_")
    )
    datasets_package.datasets_list = olympus_dataset_names
    datasets_package.list_datasets = lambda: sorted(datasets_package.datasets_list).copy()

    original_validate = dataset_module._validate_dataset_args

    def _patched_validate_dataset_args(kind: str | None, data: Any, columns: Any, target_names: Any) -> None:
        if kind is None:
            original_validate(kind, data, columns, target_names)
            return
        if kind not in olympus_dataset_names:
            dataset_module.Logger.log(
                f"Could not find dataset `{kind}`. Available: {', '.join(olympus_dataset_names)}.",
                "FATAL",
            )

    dataset_module._validate_dataset_args = _patched_validate_dataset_args

    def _patched_splits(
        self: Any,
        test_frac: float = 0.2,
        num_folds: int = 5,
        test_indices: np.ndarray | None = None,
    ) -> None:
        self.test_frac = len(test_indices) / len(self.data) if test_indices is not None else test_frac
        self.num_folds = num_folds
        np.random.seed(self.random_seed)
        indices = np.arange(self.data.shape[0])
        n_test = int(round(self.data.shape[0] * self.test_frac, ndigits=0))
        self.test_indices = (
            np.random.choice(indices, size=n_test, replace=False)
            if test_indices is None
            else np.asarray(test_indices, dtype=int)
        )
        self.train_indices = np.setdiff1d(indices, self.test_indices)
        shuffled = np.random.permutation(self.train_indices)
        self.cv_fold_indices = list(np.array_split(shuffled, self.num_folds))
        self.cross_val_indices = [
            [
                np.concatenate([f for i, f in enumerate(self.cv_fold_indices) if i != fold_idx], axis=0)
                if len(self.cv_fold_indices) > 1
                else np.array([], dtype=int),
                self.cv_fold_indices[fold_idx],
            ]
            for fold_idx in range(self.num_folds)
        ]

    if not getattr(dataset_module.Dataset.create_train_validate_test_splits, "__name__", "").startswith("_patched_"):
        dataset_module.Dataset.create_train_validate_test_splits = _patched_splits

    emulators_module = importlib.import_module("olympus.emulators")
    emulators_emulator_module = importlib.import_module("olympus.emulators.emulator")
    emulators_emulator_module._validate_dataset_args = _patched_validate_dataset_args
    models_module = importlib.import_module("olympus.models")
    models_home = Path(getattr(models_module, "__home__", ""))
    if models_home.exists():
        model_files = sorted(
            path.name[6:]
            for path in models_home.glob("model_*")
            if path.is_dir() and path.name.startswith("model_")
        )
        file_to_class = models_module.ModelLoader.file_to_class
        models_module.model_files = model_files
        models_module.model_names = sorted(file_to_class(name) for name in model_files)

    _OLYMPUS_IMPORTS = {
        "olympus": olympus_module,
        "Emulator": emulators_module.Emulator,
    }
    _OLYMPUS_BOOTSTRAPPED = True
    return _OLYMPUS_IMPORTS


def _try_force_tensorflow_cpu(force_cpu: bool) -> None:
    if not force_cpu:
        return
    try:
        import tensorflow as tf
    except Exception:
        return
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError as error:
        if tf.config.get_visible_devices("GPU"):
            raise RuntimeError("TensorFlow initialized GPU before CPU pinning.") from error


def _patch_tensorflow_l2_compat() -> None:
    import tensorflow as tf

    if not hasattr(tf, "python"):
        import tensorflow.python as tf_python

        setattr(tf, "python", tf_python)

    original_l2 = tf.keras.regularizers.l2
    if getattr(original_l2, "_olympus_l_kw_compat", False):
        return

    def l2_with_legacy_keyword(*args: Any, **kwargs: Any) -> Any:
        if "l" in kwargs and "l2" not in kwargs:
            kwargs["l2"] = kwargs.pop("l")
        return original_l2(*args, **kwargs)

    setattr(l2_with_legacy_keyword, "_olympus_l_kw_compat", True)
    tf.keras.regularizers.l2 = l2_with_legacy_keyword


def get_olympus_emulator(
    dataset: str,
    model: str = "NeuralNet",
    *,
    show_progress: bool = False,
    force_cpu: bool = True,
) -> Any:
    key = (dataset, model)
    if key in _EMULATOR_CACHE:
        return _EMULATOR_CACHE[key]

    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    olympus_imports = _bootstrap_olympus()
    _try_force_tensorflow_cpu(force_cpu)
    _patch_tensorflow_l2_compat()
    if show_progress:
        print(f"[OLYMPUS] Loading {dataset} ({model}) emulator...", flush=True)
    emulator = olympus_imports["Emulator"](dataset=dataset, model=model)
    _EMULATOR_CACHE[key] = emulator
    return emulator


class OlympusNeuralNetEvaluator:
    def __init__(
        self,
        *,
        dataset: str,
        objective_name: str,
        emulator: Any,
        noise_level: float = 0.0,
        clip_nonnegative: bool = False,
        rng_seed: int = 20260419,
    ) -> None:
        self.dataset = dataset
        self.objective_name = objective_name
        self._emulator = emulator
        self._noise_level = float(noise_level)
        self._clip_nonnegative = bool(clip_nonnegative)
        self._rng = np.random.default_rng(rng_seed)

    def evaluate(self, x_in: Any) -> np.ndarray:
        x_array = np.asarray(x_in, dtype=np.float64)
        if x_array.ndim == 1:
            x_array = x_array.reshape(1, -1)
        pred = np.asarray(self._emulator.run(x_array), dtype=np.float64)
        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        response = pred[:, 0:1].copy()
        if self._noise_level > 0.0:
            scale = self._noise_level / 100.0
            response = response + response * self._rng.normal(scale=scale, size=response.shape)
        if self._clip_nonnegative:
            response = np.clip(response, 0.0, None)
        return response

    def describe(self) -> dict[str, Any]:
        return {
            "library": "olympus",
            "dataset": self.dataset,
            "model": "NeuralNet",
            "objective_name": self.objective_name,
        }


def softmax_composition(x_raw: Tensor) -> Tensor:
    x_raw = torch.as_tensor(x_raw)
    if x_raw.ndim == 1:
        x_raw = x_raw.unsqueeze(0)
    return torch.softmax(x_raw, dim=-1)


def build_bounds(
    variable_specs: tuple[VariableSpec, ...],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    if device is None:
        device = "cpu"
    return torch.tensor(
        [[s.lower_bound for s in variable_specs], [s.upper_bound for s in variable_specs]],
        device=device,
        dtype=dtype,
    )


def build_space(variable_specs: tuple[VariableSpec, ...]) -> ConfigurationSpace:
    space = ConfigurationSpace()
    for spec in variable_specs:
        space.add_hyperparameter(
            UniformFloatHyperparameter(spec.key, lower=spec.lower_bound, upper=spec.upper_bound)
        )
    return space


def raw_to_scaled(x_raw: Tensor, bounds: Tensor) -> Tensor:
    lower, upper = bounds
    return (x_raw - lower) / (upper - lower)


def scaled_to_raw(x_scaled: Tensor, bounds: Tensor) -> Tensor:
    lower, upper = bounds
    return lower + (upper - lower) * x_scaled


def normalization_diagnostics(
    x_raw: Tensor,
    bounds: Tensor,
    *,
    include_softmax: bool = False,
) -> dict[str, Any]:
    if x_raw.ndim == 1:
        x_raw = x_raw.unsqueeze(0)
    scaled_unclamped = raw_to_scaled(x_raw, bounds)
    scaled_clamped = scaled_unclamped.clamp(0.0, 1.0)
    lower, upper = bounds
    max_violation = torch.maximum((lower - x_raw).clamp_min(0.0), (x_raw - upper).clamp_min(0.0)).max()
    payload: dict[str, Any] = {
        "scaled_unclamped": scaled_unclamped.detach().cpu().tolist(),
        "scaled_clamped": scaled_clamped.detach().cpu().tolist(),
        "max_abs_bound_violation": float(max_violation.detach().cpu()),
        "within_bounds": bool(float(max_violation.detach().cpu()) <= 1e-10),
    }
    if include_softmax:
        payload["softmax_composition"] = softmax_composition(x_raw).detach().cpu().tolist()
    return payload


def assert_in_bounds(x_raw: Tensor, bounds: Tensor, *, label: str, tol: float = 1e-10) -> None:
    diagnostics = normalization_diagnostics(x_raw, bounds)
    if diagnostics["max_abs_bound_violation"] > tol:
        raise ValueError(
            f"{label} exceeds bounds, max_abs_bound_violation={diagnostics['max_abs_bound_violation']:.6e}"
        )


def draw_design(n: int, bounds: Tensor, *, seed: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    return draw_sobol_points(n=n, bounds=bounds, seed=seed, device=device, dtype=dtype)


def raw_variable_mapping(x_vector: list[float], variable_specs: tuple[VariableSpec, ...]) -> dict[str, float]:
    return {spec.key: float(x_vector[spec.index]) for spec in variable_specs}


def build_chemistry_prompt_namespace(
    *,
    config: PromptTaskConfig,
    build_task_metadata: Any,
) -> dict[str, Any]:
    def build_system_prompt() -> str:
        return build_generic_system_prompt(config)

    def build_code_only_system_prompt() -> str:
        return build_generic_system_prompt(config)

    def build_initial_prompt(
        *,
        variable_specs: tuple[Any, ...],
        dataset_summary: dict[str, Any],
        history_pairs_full: list[dict[str, Any]] | None = None,
        history_focus_summary: dict[str, Any] | None = None,
    ) -> str:
        return build_generic_initial_prompt(
            config=config,
            variable_specs=variable_specs,
            metadata=build_task_metadata(),
            dataset_summary=dataset_summary,
            history_pairs_full=history_pairs_full,
            history_focus_summary=history_focus_summary,
        )

    def build_iteration_prompt(
        *,
        variable_specs: tuple[Any, ...],
        dataset_summary: dict[str, Any],
        previous_feature_bundle: dict[str, Any],
        history_pairs_full: list[dict[str, Any]] | None = None,
        history_model_diagnostics: dict[str, Any] | None = None,
        history_focus_summary: dict[str, Any] | None = None,
    ) -> str:
        return build_generic_iteration_prompt(
            config=config,
            variable_specs=variable_specs,
            metadata=build_task_metadata(),
            dataset_summary=dataset_summary,
            previous_feature_bundle=previous_feature_bundle,
            history_pairs_full=history_pairs_full,
            history_model_diagnostics=history_model_diagnostics,
            history_focus_summary=history_focus_summary,
        )

    def build_final_summary_prompt(
        *,
        variable_specs: tuple[Any, ...],
        dataset_summary: dict[str, Any],
        history_pairs_full: list[dict[str, Any]] | None = None,
        history_model_diagnostics: dict[str, Any] | None = None,
        history_focus_summary: dict[str, Any] | None = None,
        feature_evolution_summary: dict[str, Any],
    ) -> str:
        return build_generic_final_summary_prompt(
            config=config,
            variable_specs=variable_specs,
            dataset_summary=dataset_summary,
            history_pairs_full=history_pairs_full,
            history_model_diagnostics=history_model_diagnostics,
            history_focus_summary=history_focus_summary,
            feature_evolution_summary=feature_evolution_summary,
        )

    def build_messages(
        *,
        stage: str,
        variable_specs: tuple[Any, ...],
        dataset_summary: dict[str, Any],
        previous_feature_bundle: dict[str, Any] | None = None,
        latest_point_feedback: dict[str, Any] | None = None,
        feature_evolution_summary: dict[str, Any] | None = None,
        history_pairs_full: list[dict[str, Any]] | None = None,
        history_model_diagnostics: dict[str, Any] | None = None,
        history_focus_summary: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        del latest_point_feedback
        if stage == "initialization":
            user_prompt = build_initial_prompt(
                variable_specs=variable_specs,
                dataset_summary=dataset_summary,
                history_pairs_full=history_pairs_full,
                history_focus_summary=history_focus_summary,
            )
        elif stage == "iteration":
            if previous_feature_bundle is None:
                raise ValueError("The iteration stage requires previous_feature_bundle.")
            user_prompt = build_iteration_prompt(
                variable_specs=variable_specs,
                dataset_summary=dataset_summary,
                previous_feature_bundle=previous_feature_bundle,
                history_pairs_full=history_pairs_full,
                history_model_diagnostics=history_model_diagnostics,
                history_focus_summary=history_focus_summary,
            )
        elif stage == "final_summary":
            user_prompt = build_final_summary_prompt(
                variable_specs=variable_specs,
                dataset_summary=dataset_summary,
                history_pairs_full=history_pairs_full,
                history_model_diagnostics=history_model_diagnostics,
                history_focus_summary=history_focus_summary,
                feature_evolution_summary=feature_evolution_summary or {},
            )
        else:
            raise ValueError(f"Unknown prompt stage: {stage}")
        return [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": user_prompt},
        ]

    return {
        "CONFIG": config,
        "build_system_prompt": build_system_prompt,
        "build_code_only_system_prompt": build_code_only_system_prompt,
        "build_initial_prompt": build_initial_prompt,
        "build_iteration_prompt": build_iteration_prompt,
        "build_final_summary_prompt": build_final_summary_prompt,
        "build_messages": build_messages,
    }
