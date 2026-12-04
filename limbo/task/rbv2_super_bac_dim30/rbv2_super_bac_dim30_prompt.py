from __future__ import annotations

from limbo.task.hpo_prompt_factory import build_standard_prompt_namespace
from limbo.task.hpo_task_registry import TASK_REGISTRY
from limbo.task.rbv2_super_bac_dim30.rbv2_super_bac_dim30_task import build_task_metadata

TASK_CONFIG = TASK_REGISTRY["rbv2_super_bac_dim30"]
globals().update(build_standard_prompt_namespace(TASK_CONFIG, build_task_metadata))
