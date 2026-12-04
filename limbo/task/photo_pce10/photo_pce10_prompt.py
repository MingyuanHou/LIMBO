from __future__ import annotations

from limbo.task.olympus_common import build_chemistry_prompt_namespace
from limbo.task.photo_pce10.photo_pce10_task import build_task_metadata, build_variable_specs
from limbo.task.prompt_common import PromptTaskConfig

_SPECS = build_variable_specs()
CONFIG = PromptTaskConfig(
    task_label="Olympus photobleaching PCE10 blend optimization",
    objective_name="degradation",
    objective_direction="minimize",
    objective_description="Minimize photobleaching degradation for the PCE10/P3HT/PCBM/oIDTBR blend",
    input_dim=len(_SPECS),
    variable_keys=tuple(s.key for s in _SPECS),
    variable_meanings={s.key: s.interpretation for s in _SPECS},
    domain_hint=(
        "Note that raw inputs in [0, 1]^4 are projected via softmax onto the 4-component blend simplex before evaluation. "
        "Prefer smooth composition-aware basis functions over softmax-normalized blend weights such as pairwise ratios, "
        "products, mixing entropy, concentration, and donor-acceptor balance terms."
    ),
)

globals().update(build_chemistry_prompt_namespace(config=CONFIG, build_task_metadata=build_task_metadata))
