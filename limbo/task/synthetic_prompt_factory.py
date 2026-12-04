from __future__ import annotations

from typing import Any

from limbo.task.prompt_common import (
    PromptTaskConfig,
    build_final_summary_prompt as build_generic_final_summary_prompt,
    build_initial_prompt as build_generic_initial_prompt,
    build_iteration_prompt as build_generic_iteration_prompt,
    build_system_prompt as build_generic_system_prompt,
)
from limbo.task.synthetic_common import (
    SyntheticTaskConfig,
    build_prompt_metadata,
    build_prompt_variable_meanings,
)

def build_standard_synthetic_prompt_namespace(task_config: SyntheticTaskConfig) -> dict[str, Any]:
    config = PromptTaskConfig(
        task_label=task_config.task_label,
        objective_name=task_config.objective_name,
        objective_direction=task_config.objective_direction,
        objective_description=task_config.objective_description,
        input_dim=task_config.input_dim,
        variable_keys=task_config.variable_keys,
        variable_meanings=build_prompt_variable_meanings(task_config),
        domain_hint=(
            "Prefer smooth low-order coordinates, interactions, distances, bounded transforms, log transforms, "
            "or curvature terms suitable for a box-constrained landscape with limited semantic context."
        ),
    )

    def build_system_prompt() -> str:
        return build_generic_system_prompt(config)

    def build_code_only_system_prompt() -> str:
        return build_generic_system_prompt(config)

    def build_initial_prompt(
        *,
        variable_specs: tuple[Any, ...],
        dataset_summary: dict[str, Any],
        history_pairs_full: list[dict[str, Any]] | None = None,
        history_focus_summary: dict[str, Any] | None = None,
    ) -> str:
        return build_generic_initial_prompt(
            config=config,
            variable_specs=variable_specs,
            metadata=build_prompt_metadata(task_config),
            dataset_summary=dataset_summary,
            history_pairs_full=history_pairs_full,
            history_focus_summary=history_focus_summary,
        )

    def build_iteration_prompt(
        *,
        variable_specs: tuple[Any, ...],
        dataset_summary: dict[str, Any],
        previous_feature_bundle: dict[str, Any],
        history_pairs_full: list[dict[str, Any]] | None = None,
        history_model_diagnostics: dict[str, Any] | None = None,
        history_focus_summary: dict[str, Any] | None = None,
    ) -> str:
        return build_generic_iteration_prompt(
            config=config,
            variable_specs=variable_specs,
            metadata=build_prompt_metadata(task_config),
            dataset_summary=dataset_summary,
            previous_feature_bundle=previous_feature_bundle,
            history_pairs_full=history_pairs_full,
            history_model_diagnostics=history_model_diagnostics,
            history_focus_summary=history_focus_summary,
        )

    def build_final_summary_prompt(
        *,
        variable_specs: tuple[Any, ...],
        dataset_summary: dict[str, Any],
        history_pairs_full: list[dict[str, Any]] | None = None,
        history_model_diagnostics: dict[str, Any] | None = None,
        history_focus_summary: dict[str, Any] | None = None,
        feature_evolution_summary: dict[str, Any],
    ) -> str:
        return build_generic_final_summary_prompt(
            config=config,
            variable_specs=variable_specs,
            dataset_summary=dataset_summary,
            history_pairs_full=history_pairs_full,
            history_model_diagnostics=history_model_diagnostics,
            history_focus_summary=history_focus_summary,
            feature_evolution_summary=feature_evolution_summary,
        )

    def build_messages(
        *,
        stage: str,
        variable_specs: tuple[Any, ...],
        dataset_summary: dict[str, Any],
        previous_feature_bundle: dict[str, Any] | None = None,
        latest_point_feedback: dict[str, Any] | None = None,
        feature_evolution_summary: dict[str, Any] | None = None,
        history_pairs_full: list[dict[str, Any]] | None = None,
        history_model_diagnostics: dict[str, Any] | None = None,
        history_focus_summary: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        del latest_point_feedback
        if stage == "initialization":
            user_prompt = build_initial_prompt(
                variable_specs=variable_specs,
                dataset_summary=dataset_summary,
                history_pairs_full=history_pairs_full,
                history_focus_summary=history_focus_summary,
            )
        elif stage == "iteration":
            if previous_feature_bundle is None:
                raise ValueError("The iteration stage requires previous_feature_bundle.")
            user_prompt = build_iteration_prompt(
                variable_specs=variable_specs,
                dataset_summary=dataset_summary,
                previous_feature_bundle=previous_feature_bundle,
                history_pairs_full=history_pairs_full,
                history_model_diagnostics=history_model_diagnostics,
                history_focus_summary=history_focus_summary,
            )
        elif stage == "final_summary":
            user_prompt = build_final_summary_prompt(
                variable_specs=variable_specs,
                dataset_summary=dataset_summary,
                history_pairs_full=history_pairs_full,
                history_model_diagnostics=history_model_diagnostics,
                history_focus_summary=history_focus_summary,
                feature_evolution_summary=feature_evolution_summary or {},
            )
        else:
            raise ValueError(f"Unknown prompt stage: {stage}")
        return [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": user_prompt},
        ]

    return {
        "CONFIG": config,
        "build_code_only_system_prompt": build_code_only_system_prompt,
        "build_final_summary_prompt": build_final_summary_prompt,
        "build_initial_prompt": build_initial_prompt,
        "build_iteration_prompt": build_iteration_prompt,
        "build_messages": build_messages,
        "build_system_prompt": build_system_prompt,
    }
