from __future__ import annotations

from limbo.task.hpo_prompt_factory import build_standard_prompt_namespace
from limbo.task.hpo_task_registry import TASK_REGISTRY
from limbo.task.rbv2_ranger_acc_dim4.rbv2_ranger_acc_dim4_task import build_task_metadata

TASK_CONFIG = TASK_REGISTRY["rbv2_ranger_acc_dim4"]
globals().update(build_standard_prompt_namespace(TASK_CONFIG, build_task_metadata))
