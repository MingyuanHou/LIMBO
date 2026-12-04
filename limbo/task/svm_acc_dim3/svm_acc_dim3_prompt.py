from __future__ import annotations

from limbo.task.hpo_prompt_factory import build_standard_prompt_namespace
from limbo.task.hpo_task_registry import TASK_REGISTRY
from limbo.task.svm_acc_dim3.svm_acc_dim3_task import build_task_metadata

TASK_CONFIG = TASK_REGISTRY["svm_acc_dim3"]
globals().update(build_standard_prompt_namespace(TASK_CONFIG, build_task_metadata))
