from __future__ import annotations

from limbo.task.synthetic_prompt_factory import build_standard_synthetic_prompt_namespace
from limbo.task.synthetic_task_registry import TASK_REGISTRY

TASK_CONFIG = TASK_REGISTRY["rosenbrock_dim2"]
globals().update(build_standard_synthetic_prompt_namespace(TASK_CONFIG))
