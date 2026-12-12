from __future__ import annotations

"""LLM mechanism-feature code generation, validation, repair, and loading."""

import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Callable

import torch

from limbo.llm_client import make_openai_client, stream_chat_completion
from limbo.schemas import CodegenResult

Tensor = torch.Tensor
RawFeatureFn = Callable[[Tensor], Tensor]

RAW_GENERATED_CODE_HEADER = """from __future__ import annotations

from typing import Callable

import torch

Tensor = torch.Tensor
RawFeatureFn = Callable[[Tensor], Tensor]
"""

FEATURE_NAME_SANITIZER_CODE = """

def _limbo_sanitize_feature_name(name, fallback_index):
    text = str(name).strip().lower()
    chars = []
    previous_is_underscore = False
    for char in text:
        is_ascii_letter = "a" <= char <= "z"
        is_digit = "0" <= char <= "9"
        if is_ascii_letter or is_digit:
            chars.append(char)
            previous_is_underscore = False
        elif not previous_is_underscore:
            chars.append("_")
            previous_is_underscore = True
    cleaned = "".join(chars).strip("_")
    if not cleaned:
        return f"feature_{fallback_index}"
    if not ("a" <= cleaned[0] <= "z"):
        return f"feature_{fallback_index}_{cleaned}"
    return cleaned

def _limbo_sanitize_feature_names(feature_names):
    sanitized_names = []
    used_names = set()
    for index, name in enumerate(feature_names):
        base_name = _limbo_sanitize_feature_name(name, index)
        candidate = base_name
        suffix = 2
        while candidate in used_names:
            candidate = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(candidate)
        sanitized_names.append(candidate)
    return sanitized_names

_limbo_original_build_raw_feature_functions = build_raw_feature_functions

def build_raw_feature_functions():
    feature_functions, feature_names = _limbo_original_build_raw_feature_functions()
    return feature_functions, _limbo_sanitize_feature_names(feature_names)
"""

def normalize_generated_code(code: str) -> str:
    body = re.sub(
        r"^\s*from __future__ import annotations\s*\n",
        "",
        code.strip(),
        flags=re.MULTILINE,
    ).strip()
    body = re.sub(
        r"^\s*(?:from\s+\S+\s+import\s+.*|import\s+.*)\s*$",
        "",
        body,
        flags=re.MULTILINE,
    ).strip()
    normalized = f"{RAW_GENERATED_CODE_HEADER}\n\n{body}\n"
    if "def build_raw_feature_functions(" in body:
        normalized = f"{normalized}{FEATURE_NAME_SANITIZER_CODE}\n"
    return normalized

def _runtime_namespace() -> dict[str, Any]:
    return {
        "__builtins__": __builtins__,
        "torch": torch,
        "Tensor": Tensor,
        "RawFeatureFn": RawFeatureFn,
        "Callable": Callable,
    }

def _build_probe_x(variable_specs: tuple[Any, ...]) -> Tensor:
    dim = len(variable_specs)
    lower = torch.tensor([spec.lower_bound for spec in variable_specs], dtype=torch.float32)
    upper = torch.tensor([spec.upper_bound for spec in variable_specs], dtype=torch.float32)
    span = upper - lower
    center = 0.5 * (lower + upper)

    seeds = [
        lower + 0.2 * span,
        center,
        lower + 0.8 * span,
    ]
    rows = [row.clone() for row in seeds]
    for dim_index in range(dim):
        low_row = center.clone()
        high_row = center.clone()
        low_row[dim_index] = lower[dim_index]
        high_row[dim_index] = upper[dim_index]
        rows.append(low_row)
        rows.append(high_row)

    probe_x = torch.stack(rows, dim=0)
    max_points = max(64, min(512, 8 * dim))
    if probe_x.shape[0] < max_points:
        extra_count = max_points - probe_x.shape[0]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(1729 + dim)
        random_unit = torch.rand((extra_count, dim), generator=generator, dtype=torch.float32)
        random_rows = lower.unsqueeze(0) + random_unit * span.unsqueeze(0)
        probe_x = torch.cat([probe_x, random_rows], dim=0)
    return probe_x

def _build_corner_probe_x(variable_specs: tuple[Any, ...]) -> Tensor:
    dim = len(variable_specs)
    lower = [float(spec.lower_bound) for spec in variable_specs]
    upper = [float(spec.upper_bound) for spec in variable_specs]
    lower_t = torch.tensor(lower, dtype=torch.float32)
    upper_t = torch.tensor(upper, dtype=torch.float32)
    span = upper_t - lower_t

    if dim <= 12:
        corner_count = 1 << dim
        rows = torch.empty((corner_count, dim), dtype=torch.float32)
        for idx in range(corner_count):
            mask = torch.tensor([(idx >> bit) & 1 for bit in range(dim)], dtype=torch.bool)
            rows[idx] = torch.where(mask, upper_t, lower_t)
        return rows

    rows = [lower_t.clone(), upper_t.clone()]
    for dim_index in range(dim):
        mostly_lower = lower_t.clone()
        mostly_upper = upper_t.clone()
        mostly_lower[dim_index] = upper_t[dim_index]
        mostly_upper[dim_index] = lower_t[dim_index]
        rows.append(mostly_lower)
        rows.append(mostly_upper)

    probe_x = torch.stack(rows, dim=0)
    max_corners = max(128, min(2048, 16 * dim))
    if probe_x.shape[0] < max_corners:
        extra_count = max_corners - probe_x.shape[0]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(4096 + dim)
        random_bits = torch.randint(0, 2, (extra_count, dim), generator=generator, dtype=torch.int64)
        random_rows = lower_t.unsqueeze(0) + random_bits.to(torch.float32) * span.unsqueeze(0)
        probe_x = torch.cat([probe_x, random_rows], dim=0)
    return probe_x

def _is_snake_case(name: str) -> bool:
    return bool(re.fullmatch(r"[a-z][a-z0-9_]*", name))

def validate_generated_code(code: str, variable_specs: tuple[Any, ...]) -> dict[str, Any]:
    checks: dict[str, bool] = {
        "has_builder": "def build_raw_feature_functions(" in code,
        "has_check_input": "def _check_input(" in code,
    }
    details: dict[str, Any] = {
        "input_dim": len(variable_specs),
        "warning_messages": [],
        "has_nonfinite_on_boundary": False,
    }

    try:
        compiled = compile(code, "<limbo_raw_feature_codegen>", "exec")
        checks["is_valid_python"] = True
    except SyntaxError as error:
        checks["is_valid_python"] = False
        details["syntax_error"] = str(error)
        return {"passed": False, "checks": checks, "failed_checks": [k for k, v in checks.items() if not v], "details": details}

    namespace = _runtime_namespace()
    try:
        exec(compiled, namespace, namespace)
        checks["executes_without_error"] = True
    except Exception as error:
        checks["executes_without_error"] = False
        details["exec_error"] = repr(error)
        return {"passed": False, "checks": checks, "failed_checks": [k for k, v in checks.items() if not v], "details": details}

    builder = namespace.get("build_raw_feature_functions")
    checks["builder_is_callable"] = callable(builder)
    if not callable(builder):
        return {"passed": False, "checks": checks, "failed_checks": [k for k, v in checks.items() if not v], "details": details}

    try:
        feature_functions, feature_names = builder()
        checks["builder_returns_valid_structure"] = isinstance(feature_functions, list) and isinstance(feature_names, list)
    except Exception as error:
        checks["builder_returns_valid_structure"] = False
        details["builder_error"] = repr(error)
        return {"passed": False, "checks": checks, "failed_checks": [k for k, v in checks.items() if not v], "details": details}

    checks["feature_names_match"] = len(feature_functions) == len(feature_names) and len(feature_functions) > 0
    checks["feature_names_snake_case"] = all(isinstance(name, str) and _is_snake_case(name) for name in feature_names)
    checks["feature_names_unique"] = len(feature_names) == len(set(feature_names))
    details["feature_names"] = feature_names
    details["feature_count"] = len(feature_functions)

    probe_x = _build_probe_x(variable_specs)
    single_probe_x = probe_x[:1]
    corner_probe_x = _build_corner_probe_x(variable_specs)
    output_shapes: list[list[int]] = []
    singleton_output_shapes: list[list[int]] = []
    standardized_corner_max_abs: list[float] = []
    raw_corner_max_abs: list[float] = []
    warning_messages: list[str] = []
    try:
        for feature_index, feature_fn in enumerate(feature_functions):
            output = feature_fn(probe_x)
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"feature output is not Tensor: {type(output)!r}")
            if output.ndim == 1:
                valid_shape = output.shape[0] == probe_x.shape[0]
            elif output.ndim == 2:
                valid_shape = output.shape == (probe_x.shape[0], 1)
            else:
                valid_shape = False
            if not valid_shape:
                raise ValueError(f"invalid feature shape: {tuple(output.shape)}")
            if not torch.isfinite(output).all():
                raise ValueError("feature output contains non-finite values")
            output_shapes.append(list(output.shape))

            corner_output = feature_fn(corner_probe_x)
            if not isinstance(corner_output, torch.Tensor):
                raise TypeError(f"corner feature output is not Tensor: {type(corner_output)!r}")
            if corner_output.ndim == 2 and corner_output.shape[1] == 1:
                corner_output = corner_output.reshape(-1)
            elif corner_output.ndim == 1:
                corner_output = corner_output.reshape(-1)
            else:
                raise ValueError(f"invalid corner feature shape: {tuple(corner_output.shape)}")
            if corner_output.shape[0] != corner_probe_x.shape[0]:
                raise ValueError(
                    f"corner feature batch mismatch: expected {corner_probe_x.shape[0]}, got {corner_output.shape[0]}"
                )
            if not torch.isfinite(corner_output).all():
                details["has_nonfinite_on_boundary"] = True
                raise ValueError("corner feature output contains non-finite values")

            raw_corner_max_abs.append(float(corner_output.abs().max().detach().cpu()))
            probe_center = output.reshape(-1).mean()
            probe_scale = output.reshape(-1).std(unbiased=False).clamp_min(1e-6)
            standardized_corner = (corner_output - probe_center) / probe_scale
            corner_zmax = float(standardized_corner.abs().max().detach().cpu())
            standardized_corner_max_abs.append(corner_zmax)
            feature_name = feature_names[feature_index] if feature_index < len(feature_names) else f"feature_{feature_index}"
            if corner_zmax > 1e4:
                warning_messages.append(
                    f"{feature_name}: standardized corner magnitude is very large (max_abs_z={corner_zmax:.6e})"
                )
            raw_corner_value = raw_corner_max_abs[-1]
            if raw_corner_value > 1e6:
                warning_messages.append(
                    f"{feature_name}: raw corner magnitude is large (max_abs={raw_corner_value:.6e})"
                )

            single_output = feature_fn(single_probe_x)
            if not isinstance(single_output, torch.Tensor):
                raise TypeError(f"single-point feature output is not Tensor: {type(single_output)!r}")
            if single_output.ndim == 1:
                valid_single_shape = single_output.shape[0] == 1
            elif single_output.ndim == 2:
                valid_single_shape = single_output.shape == (1, 1)
            else:
                valid_single_shape = False
            if not valid_single_shape:
                raise ValueError(f"invalid singleton feature shape: {tuple(single_output.shape)}")
            if not torch.isfinite(single_output).all():
                raise ValueError("singleton feature output contains non-finite values")
            singleton_output_shapes.append(list(single_output.shape))
        checks["feature_outputs_valid"] = True
    except Exception as error:
        checks["feature_outputs_valid"] = False
        details["feature_runtime_error"] = repr(error)
        if "too many indices for tensor of dimension 2" in repr(error):
            details["feature_runtime_hint"] = (
                "You likely treated x_raw as a 3D tensor. The input is strictly 2D [n, d]; "
                "use x_raw[:, i] or x_raw[:, i:i+1]."
            )
        if "non-finite" in repr(error):
            details["feature_runtime_hint"] = (
                "Some features produced inf or NaN on probe points. A common cause is a zero denominator "
                "near a lower boundary. Stabilize every denominator, for example denom.abs().clamp_min(1e-8)."
            )
        if "singleton" in repr(error) or "invalid singleton feature shape" in repr(error):
            details["feature_runtime_hint"] = (
                "A feature returned an invalid shape for a single-point input (n=1). Avoid bare squeeze(), "
                "or use squeeze(-1) while preserving an output of [n] or [n, 1]."
            )
        if "corner feature output contains non-finite values" in repr(error):
            details["feature_runtime_hint"] = (
                "A boundary corner produced inf or NaN. Fix division by zero, invalid log/sqrt, "
                "or fragile boundary expressions."
            )

    details["feature_output_shapes"] = output_shapes
    details["singleton_feature_output_shapes"] = singleton_output_shapes
    details["raw_corner_max_abs"] = raw_corner_max_abs
    details["standardized_corner_max_abs"] = standardized_corner_max_abs
    details["warning_messages"] = warning_messages
    failed_checks = [name for name, passed in checks.items() if not passed]
    return {
        "passed": not failed_checks,
        "checks": checks,
        "failed_checks": failed_checks,
        "details": details,
    }

def build_repair_messages(
    messages: list[dict[str, str]],
    raw_response: str,
    validation: dict[str, Any],
    input_dim: int,
    *,
    require_json: bool = True,
) -> list[dict[str, str]]:
    failed_checks = ", ".join(validation.get("failed_checks", [])) or "unknown issue"
    details = json.dumps(validation.get("details", {}), ensure_ascii=False, indent=2)
    error_text = str(validation.get("details", {}).get("error", ""))
    parse_or_format_error = (
        "Could not find json code block" in error_text
        or "Could not find python code block" in error_text
        or "JSON block top level must be an object" in error_text
        or "Could not find a complete JSON object" in error_text
        or "Expecting value" in error_text
        or "Unterminated string" in error_text
        or "Expecting ',' delimiter" in error_text
        or not validation.get("checks", {}).get("is_valid_python", True)
    )
    if require_json:
        output_format_lines = (
            "- Return exactly two fenced code blocks: first `json`, then `python`.\n"
            "- Do not include extra prose, comments, docstrings, or imports.\n"
            "- The JSON top level must be an object with `overall_rationale`, `feature_rationales`, and `numerical_stability_notes`.\n"
            "- `feature_rationales` must be a list whose items contain at least `name` and `reason`."
        )
    else:
        output_format_lines = (
            "- Return exactly one fenced `python` code block.\n"
            "- Output code only. Do not output JSON, prose, comments, docstrings, or imports."
        )
    repair_prompt = f"""
<Repair Prompt>
The previous feature bundle failed LIMBO's local validation. Regenerate the complete feature bundle from scratch.

Validation failures:
- Failed checks: {failed_checks}
- Details:
{details}

Numerical stability requirements:
- Every feature must be finite and smooth on the full box, including boundary and corner probe points.
- Fix division by zero, invalid log/sqrt arguments, non-finite values, fragile branching, and invalid tensor shapes.
- Large but finite boundary magnitudes are warnings; simplify them if possible without changing correctness.

Implementation requirements:
- Continue using the existing LIMBO Torch builder contract. Do not introduce wrapper objects.
- Feature names must be unique English snake_case strings, aligned with the function order.
- Each feature output must have shape `[n]` or `[n, 1]`.
- The real input `x_raw` is a two-dimensional raw-space tensor with shape `[n, d]`, where `d={input_dim}`.
- Access variables only through `x_raw[:, i]` or `x_raw[:, i:i+1]`; do not treat `x_raw` as a 3D tensor, dict, or tuple.
- Define `_check_input(x_raw)` and make it the first statement inside every feature function.
- Protect every denominator that can approach zero, for example with `denom.abs().clamp_min(1e-8)`.
- Do not use argument-free `squeeze()`.
- Prefer stable log, log-ratio, difference-of-logs, bounded transforms, and low-order interactions.
- LIMBO standardizes accepted features externally, so do not standardize features inside generated code.
- Do not call or approximate the black-box objective.
- Do not propose a BO query point.
- Do not hard-code training examples, observation indices, best points, or objective values.

Output format:
{output_format_lines}
- The builder must be named `build_raw_feature_functions()`.
- The builder must return `feature_functions, feature_names` as two lists.
- Do not write imports; the runtime already provides `torch`, `Tensor`, and `RawFeatureFn`.
</Repair Prompt>
""".strip()
    if parse_or_format_error:
        expected_output = "two fenced code blocks" if require_json else "fenced python code block"
        repair_prompt += (
            "\nThe previous response was likely truncated or malformed. Do not continue it. "
            f"Return a fresh complete {expected_output} from scratch."
        )
    next_messages = [dict(message) for message in messages]
    if raw_response and not parse_or_format_error:
        next_messages.append({"role": "assistant", "content": raw_response})
    next_messages.append({"role": "user", "content": repair_prompt})
    return next_messages

def _extract_fenced_block(text: str, block_type: str) -> str:
    full_pattern = rf"```{block_type}\s*(.*?)```"
    match = re.search(full_pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    opening_pattern = rf"```{block_type}\s*"
    opening_match = re.search(opening_pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if not opening_match:
        raise RuntimeError(f"Could not find {block_type} code block.")
    return text[opening_match.end() :].strip()

def _extract_balanced_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise RuntimeError("Could not find the start of a JSON object.")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            depth += 1
            continue
        if char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise RuntimeError("Could not find a complete JSON object.")

def extract_json_payload(text: str) -> dict[str, Any]:
    stripped = text.strip()
    candidates: list[str] = []
    try:
        candidates.append(_extract_fenced_block(stripped, "json"))
    except RuntimeError:
        pass
    candidates.append(stripped)
    seen: set[str] = set()
    parse_errors: list[str] = []
    payload: Any = None
    parsed = False
    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            payload = json.loads(candidate)
            parsed = True
            break
        except Exception as error:
            parse_errors.append(str(error))
        try:
            balanced = _extract_balanced_json_object(candidate).strip()
        except RuntimeError as error:
            parse_errors.append(str(error))
            continue
        if not balanced or balanced in seen:
            continue
        seen.add(balanced)
        try:
            payload = json.loads(balanced)
            parsed = True
            break
        except Exception as error:
            parse_errors.append(str(error))
    if not parsed:
        raise RuntimeError(parse_errors[0] if parse_errors else "Could not find json code block.")
    if not isinstance(payload, dict):
        raise RuntimeError("JSON block top level must be an object.")
    return payload

def extract_python_code(text: str) -> str:
    stripped = text.strip()
    try:
        return _extract_fenced_block(stripped, "python")
    except RuntimeError:
        if "def build_raw_feature_functions(" in stripped:
            return stripped
        raise

def extract_artifact_fields(text: str, *, require_json: bool = True) -> tuple[dict[str, Any], str]:
    raw_code = extract_python_code(text)
    if require_json:
        return extract_json_payload(text), raw_code
    return {
        "overall_rationale": "",
        "feature_rationales": [],
        "numerical_stability_notes": [],
    }, raw_code

def _is_missing_python_block_error(error: Exception | str) -> bool:
    return "Could not find python code block" in str(error)

def _python_only_repair_prompt() -> str:
    return (
        "Your previous reply did not include a Python code block.\n"
        "Return exactly one fenced python code block containing _check_input(x_raw) and build_raw_feature_functions().\n"
        "Do not output JSON, prose, comments, docstrings, or imports."
    )

def _recover_missing_python_block(
    *,
    client: Any,
    messages: list[dict[str, str]],
    raw_response: str,
    llm_config: dict[str, Any],
    attempt_index: int,
    show_progress: bool,
    logger: Any | None,
) -> tuple[str, str, str, str] | None:
    try:
        payload = extract_json_payload(raw_response)
    except RuntimeError:
        return None

    repair_messages = [dict(message) for message in messages]
    repair_messages.append({"role": "assistant", "content": raw_response})
    repair_messages.append({"role": "user", "content": _python_only_repair_prompt()})

    base_seed = int(llm_config.get("llm_seed", 0))
    repair_seed = base_seed + max(1, int(attempt_index))

    if logger is not None:
        logger.log("codegen_python_block_repair_request=true")

    repair_response, repair_reasoning = stream_chat_completion(
        client,
        repair_messages,
        model=llm_config["llm_model"],
        provider_defaults=llm_config.get("provider_defaults", False),
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        seed=repair_seed,
        enable_thinking=False,
        thinking_budget=0,
        show_progress=show_progress,
    )
    try:
        recovered_python = extract_python_code(repair_response)
    except RuntimeError:
        return None

    combined_response = (
        "```json\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
        "```\n\n"
        "```python\n"
        f"{recovered_python.strip()}\n"
        "```"
    )
    combined_reasoning = "\n\n".join(
        part.strip() for part in ("", repair_reasoning) if str(part).strip()
    )
    return combined_response, combined_reasoning, repair_response, repair_reasoning

def _attempt_prefix(attempt_index: int) -> str:
    return f"attempt_{attempt_index:02d}"

def _write_attempt_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(content)
        if content and not content.endswith("\n"):
            file.write("\n")

def _write_attempt_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")

def _log_block(logger: Any | None, title: str, content: str) -> None:
    if logger is None:
        return
    logger.section(title)
    if not content.strip():
        logger.log("<EMPTY>")
        return
    for line in content.splitlines():
        logger.log(line)

def _prompt_contains_diagnostics_marker(messages: list[dict[str, str]]) -> bool:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = str(message.get("content", ""))
        if "DIAGNOSTICS_INJECTED=true" in content:
            return True
    return False

def _requires_json_artifact(stage: str, messages: list[dict[str, str]]) -> bool:
    return False

def _context_with_prompt_flags(
    llm_context: dict[str, Any],
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    diagnostics_payload = llm_context.get("history_model_diagnostics")
    focus_summary = llm_context.get("history_focus_summary")
    has_records = (
        isinstance(diagnostics_payload, dict)
        and isinstance(diagnostics_payload.get("records"), list)
        and bool(diagnostics_payload.get("records"))
    )
    has_error = isinstance(diagnostics_payload, dict) and bool(diagnostics_payload.get("error"))
    flagged_context = dict(llm_context)
    flagged_context["diagnostics_available"] = bool(has_records or has_error or focus_summary)
    flagged_context["diagnostics_injected"] = _prompt_contains_diagnostics_marker(messages)
    return flagged_context

def generate_feature_code(
    *,
    stage: str,
    variable_specs: tuple[Any, ...],
    llm_context: dict[str, Any],
    llm_config: dict[str, Any],
    previous_result: CodegenResult | None,
    allow_fallback: bool,
    build_messages_fn: Callable[..., list[dict[str, str]]],
    logger: Any | None = None,
    show_progress: bool = True,
    attempt_dir: Path | None = None,
) -> CodegenResult:
    messages = build_messages_fn(
        stage=stage,
        variable_specs=variable_specs,
        dataset_summary=llm_context["dataset_summary"],
        previous_feature_bundle=llm_context.get("previous_feature_bundle"),
        latest_point_feedback=llm_context.get("latest_point_feedback"),
        feature_evolution_summary=llm_context.get("feature_evolution_summary"),
        history_pairs_full=llm_context.get("history_pairs_full"),
        history_model_diagnostics=llm_context.get("history_model_diagnostics"),
        history_focus_summary=llm_context.get("history_focus_summary"),
    )
    context_with_prompt_flags = _context_with_prompt_flags(llm_context, messages)
    client = make_openai_client(
        api_key=llm_config["llm_api_key"],
        base_url=llm_config["llm_base_url"],
        timeout_s=llm_config["llm_timeout_s"],
    )

    max_attempts = int(llm_config["llm_max_attempts"])
    enable_codegen_validation = bool(llm_config.get("codegen_enable_validation", False))
    last_error = "unknown error"
    last_validation: dict[str, Any] = {}
    last_raw_response = ""
    last_reasoning = ""
    strict_format_mode = False
    require_json = _requires_json_artifact(stage, messages)

    for attempt_index in range(1, max_attempts + 1):
        if logger is not None:
            logger.log(f"codegen_attempt={attempt_index}/{max_attempts} stage={stage}")
        try:
            request_temperature = float(llm_config.get("llm_temperature", 0.3))
            request_top_p = float(llm_config.get("llm_top_p", 0.95))
            request_top_k = int(llm_config.get("llm_top_k", 0))
            request_min_p = float(llm_config.get("llm_min_p", 0.0))
            request_presence_penalty = float(llm_config.get("llm_presence_penalty", 0.0))
            request_repetition_penalty = float(llm_config.get("llm_repetition_penalty", 1.0))
            request_enable_thinking = bool(llm_config.get("llm_enable_thinking", True))
            request_thinking_budget = int(llm_config.get("llm_thinking_budget", 1024))

            if strict_format_mode:
                request_temperature = 0.0
                request_top_p = 1.0
                request_top_k = 0
                request_min_p = 0.0
                request_presence_penalty = 0.0
                request_repetition_penalty = 1.0
                request_enable_thinking = False
                request_thinking_budget = 0
                if logger is not None:
                    logger.log("codegen_strict_format_mode=true")

            raw_response, reasoning = stream_chat_completion(
                client,
                messages,
                model=llm_config["llm_model"],
                provider_defaults=llm_config.get("provider_defaults", False),
                temperature=request_temperature,
                top_p=request_top_p,
                top_k=request_top_k,
                min_p=request_min_p,
                presence_penalty=request_presence_penalty,
                repetition_penalty=request_repetition_penalty,
                seed=int(llm_config.get("llm_seed", 0)),
                enable_thinking=request_enable_thinking,
                thinking_budget=request_thinking_budget,
                show_progress=show_progress,
            )
            last_raw_response = raw_response
            last_reasoning = reasoning
            if attempt_dir is not None:
                prefix = _attempt_prefix(attempt_index)
                _write_attempt_file(attempt_dir / f"{prefix}_response.txt", raw_response)
                _write_attempt_file(attempt_dir / f"{prefix}_reasoning.txt", reasoning)
                _write_attempt_json(attempt_dir / f"{prefix}_messages.json", {"messages": messages})
            if show_progress:
                if logger is not None:
                    logger.log(
                        f"llm_stream_completed attempt={attempt_index} "
                        f"response_chars={len(raw_response)} reasoning_chars={len(reasoning)}"
                    )
            else:
                _log_block(logger, f"LLM Response Attempt {attempt_index:02d}", raw_response)
                if reasoning.strip():
                    _log_block(logger, f"LLM Reasoning Attempt {attempt_index:02d}", reasoning)

            try:
                payload, raw_code = extract_artifact_fields(raw_response, require_json=require_json)
            except RuntimeError as parse_error:
                if not _is_missing_python_block_error(parse_error):
                    raise
                strict_format_mode = True
                if not require_json:
                    raise
                recovery = _recover_missing_python_block(
                    client=client,
                    messages=messages,
                    raw_response=raw_response,
                    llm_config=llm_config,
                    attempt_index=attempt_index,
                    show_progress=show_progress,
                    logger=logger,
                )
                if recovery is None:
                    raise
                combined_response, repair_reasoning, repair_response, repair_reasoning_raw = recovery
                raw_response = combined_response
                reasoning = "\n\n".join(
                    part.strip() for part in (reasoning, repair_reasoning) if str(part).strip()
                )
                last_raw_response = raw_response
                last_reasoning = reasoning
                if logger is not None:
                    logger.log("codegen_python_block_repair_result=success")
                if attempt_dir is not None:
                    prefix = _attempt_prefix(attempt_index)
                    _write_attempt_file(attempt_dir / f"{prefix}_response_recovered.txt", raw_response)
                    _write_attempt_file(attempt_dir / f"{prefix}_reasoning_recovered.txt", reasoning)
                    _write_attempt_file(attempt_dir / f"{prefix}_python_repair_response.txt", repair_response)
                    _write_attempt_file(attempt_dir / f"{prefix}_python_repair_reasoning.txt", repair_reasoning_raw)
                payload, raw_code = extract_artifact_fields(raw_response, require_json=require_json)

            code = normalize_generated_code(raw_code)
            if enable_codegen_validation:
                validation = validate_generated_code(code, variable_specs)
            else:
                validation = {
                    "passed": True,
                    "checks": {"validation_enabled": False},
                    "failed_checks": [],
                    "details": {"validation_skipped": True},
                }
            last_validation = validation
            if attempt_dir is not None:
                prefix = _attempt_prefix(attempt_index)
                _write_attempt_json(attempt_dir / f"{prefix}_validation.json", validation)
                _write_attempt_file(attempt_dir / f"{prefix}_code.py", code)
            if logger is not None:
                if enable_codegen_validation:
                    logger.log(
                        f"attempt_validation_passed={validation['passed']} "
                        f"failed_checks={validation.get('failed_checks', [])}"
                    )
                    if not validation["passed"]:
                        logger.log(
                            f"attempt_validation_details={json.dumps(validation.get('details', {}), ensure_ascii=False)}"
                        )
                else:
                    logger.log("attempt_validation_skipped=true")
            if validation["passed"]:
                overall_rationale = str(payload.get("overall_rationale", "")).strip()
                feature_rationales = payload.get("feature_rationales", [])
                numerical_stability_notes = payload.get("numerical_stability_notes", [])
                if enable_codegen_validation:
                    result_feature_names = [str(name) for name in validation["details"].get("feature_names", [])]
                else:
                    result_feature_names = [
                        str(item.get("name", "")).strip()
                        for item in feature_rationales
                        if isinstance(item, dict) and str(item.get("name", "")).strip()
                    ]
                result = CodegenResult(
                    stage=stage,
                    messages=messages,
                    raw_response=raw_response,
                    reasoning_content=reasoning,
                    code=code,
                    overall_rationale=overall_rationale,
                    feature_rationales=[
                        {"name": str(item.get("name", "")).strip(), "reason": str(item.get("reason", "")).strip()}
                        for item in feature_rationales
                        if isinstance(item, dict)
                    ],
                    numerical_stability_notes=[str(item).strip() for item in numerical_stability_notes],
                    feature_names=result_feature_names,
                    validation=validation,
                    source="llm_generated",
                    actual_attempt_count=attempt_index,
                    llm_context=context_with_prompt_flags,
                )
                if logger is not None:
                    logger.log(
                        f"codegen_success attempts={attempt_index} feature_count={len(result.feature_names)}"
                    )
                return result
            last_error = ", ".join(validation.get("failed_checks", [])) or "validation_failed"
            messages = build_repair_messages(
                messages,
                raw_response,
                validation,
                len(variable_specs),
                require_json=require_json,
            )
        except Exception as error:
            last_error = str(error)
            if _is_missing_python_block_error(last_error):
                strict_format_mode = True
            last_validation = {
                "passed": False,
                "checks": {},
                "failed_checks": ["runtime_or_parse_error"],
                "details": {"error": last_error},
            }
            if attempt_dir is not None:
                prefix = _attempt_prefix(attempt_index)
                _write_attempt_json(attempt_dir / f"{prefix}_validation.json", last_validation)
            messages = build_repair_messages(
                messages,
                last_raw_response,
                last_validation,
                len(variable_specs),
                require_json=require_json,
            )
            if logger is not None:
                logger.log(f"codegen_failure attempt={attempt_index} error={last_error}")

    if allow_fallback and previous_result is not None:
        if logger is not None:
            logger.log("codegen_fallback=reuse_previous_artifact")
        return CodegenResult(
            stage=stage,
            messages=messages,
            raw_response=f"[FALLBACK] generation failed after {max_attempts} attempts: {last_error}",
            reasoning_content="",
            code=previous_result.code,
            overall_rationale=previous_result.overall_rationale,
            feature_rationales=previous_result.feature_rationales,
            numerical_stability_notes=previous_result.numerical_stability_notes,
            feature_names=previous_result.feature_names,
            validation=previous_result.validation,
            source="fallback_previous_artifact",
            actual_attempt_count=max_attempts,
            llm_context=context_with_prompt_flags,
        )

    raise RuntimeError(
        f"Code generation failed: stage={stage}, attempts={max_attempts}, last_error={last_error}, "
        f"validation={json.dumps(last_validation, ensure_ascii=False)}"
    )

def load_feature_bundle_from_code(code: str) -> tuple[list[RawFeatureFn], list[str]]:
    namespace = _runtime_namespace()
    compiled = compile(code, "<limbo_runtime_feature_bundle>", "exec")
    exec(compiled, namespace, namespace)
    builder = namespace.get("build_raw_feature_functions")
    if not callable(builder):
        raise RuntimeError("Generated code is missing build_raw_feature_functions()")
    feature_functions, feature_names = builder()
    if not isinstance(feature_functions, list) or not isinstance(feature_names, list):
        raise RuntimeError("build_raw_feature_functions() must return two lists")
    return feature_functions, feature_names

def load_feature_bundle(module_path: Path) -> tuple[list[RawFeatureFn], list[str]]:
    spec = importlib.util.spec_from_file_location("limbo_raw_feature_module", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create an import loader from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builder = getattr(module, "build_raw_feature_functions", None)
    if not callable(builder):
        raise RuntimeError("Generated code is missing build_raw_feature_functions()")
    feature_functions, feature_names = builder()
    if not isinstance(feature_functions, list) or not isinstance(feature_names, list):
        raise RuntimeError("build_raw_feature_functions() must return two lists")
    return feature_functions, feature_names
