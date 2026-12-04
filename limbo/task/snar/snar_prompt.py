from __future__ import annotations

from limbo.task.olympus_common import build_chemistry_prompt_namespace
from limbo.task.prompt_common import PromptTaskConfig
from limbo.task.snar.snar_task import build_task_metadata, build_variable_specs

_SPECS = build_variable_specs()
CONFIG = PromptTaskConfig(
    task_label="Olympus continuous-flow SnAr impurity minimization",
    objective_name="impurity",
    objective_direction="minimize",
    objective_description="Minimize reaction impurity in continuous-flow SnAr",
    input_dim=len(_SPECS),
    variable_keys=tuple(s.key for s in _SPECS),
    variable_meanings={s.key: s.interpretation for s in _SPECS},
    domain_hint=(
        "Prefer smooth chemical-kinetics basis functions such as Arrhenius-like inverse-temperature terms, "
        "residence-time and temperature interactions, concentration-ratio couplings, and saturation terms."
    ),
)

globals().update(build_chemistry_prompt_namespace(config=CONFIG, build_task_metadata=build_task_metadata))
