from __future__ import annotations

from limbo.task.hpo_prompt_factory import build_standard_prompt_namespace
from limbo.task.hpo_task_registry import TASK_REGISTRY
from limbo.task.iaml_glmnet_auc_dim2.iaml_glmnet_auc_dim2_task import build_task_metadata

TASK_CONFIG = TASK_REGISTRY["iaml_glmnet_auc_dim2"]
globals().update(build_standard_prompt_namespace(TASK_CONFIG, build_task_metadata))
