from __future__ import annotations

from limbo.task.alkox.alkox_task import build_task_metadata, build_variable_specs
from limbo.task.olympus_common import build_chemistry_prompt_namespace
from limbo.task.prompt_common import PromptTaskConfig

_SPECS = build_variable_specs()
CONFIG = PromptTaskConfig(
    task_label="Olympus alkoxylation reaction rate optimization",
    objective_name="reaction_rate",
    objective_direction="maximize",
    objective_description="Maximize alkoxylation reaction rate",
    input_dim=len(_SPECS),
    variable_keys=tuple(s.key for s in _SPECS),
    variable_meanings={s.key: s.interpretation for s in _SPECS},
    domain_hint=(
        "Prefer smooth reaction-kinetics basis functions such as factor products, ratios, "
        "log transforms, saturation terms, and pairwise interactions."
    ),
)

globals().update(build_chemistry_prompt_namespace(config=CONFIG, build_task_metadata=build_task_metadata))
