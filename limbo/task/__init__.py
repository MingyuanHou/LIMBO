from __future__ import annotations

import importlib
from types import ModuleType

AVAILABLE_TASKS: dict[str, tuple[str, ...]] = {
    "synthetic": (
        "ackley_dim6",
        "hartmann_dim3",
        "schwefel_dim6",
        "rosenbrock_dim2",
        "levy_dim2",
        "griewank_dim2",
    ),
    "hpo": (
        "iaml_glmnet_auc_dim2",
        "iaml_glmnet_f1_dim2",
        "iaml_rpart_auc_dim4",
        "iaml_rpart_f1_dim4",
        "rbv2_ranger_acc_dim4",
        "rbv2_ranger_bac_dim4",
        "svm_acc_dim3",
        "svm_bac_dim3",
        "rbv2_super_acc_dim30",
        "rbv2_super_bac_dim30",
    ),
    "chemistry": (
        "alkox",
        "snar",
        "photo_wf3",
        "photo_pce10",
    ),
}


def load_task_module(task_name: str) -> ModuleType:
    return importlib.import_module(f"limbo.task.{task_name}.{task_name}_task")


def load_prompt_module(task_name: str) -> ModuleType:
    return importlib.import_module(f"limbo.task.{task_name}.{task_name}_prompt")
