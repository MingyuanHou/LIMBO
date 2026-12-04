from __future__ import annotations

from limbo.task.hpo_task_factory import build_standard_task_namespace
from limbo.task.hpo_task_registry import TASK_REGISTRY

TASK_CONFIG = TASK_REGISTRY["rbv2_ranger_acc_dim4"]
globals().update(build_standard_task_namespace(TASK_CONFIG))
