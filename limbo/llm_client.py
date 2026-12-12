from __future__ import annotations

"""OpenAI-compatible chat client helpers used by LIMBO code generation."""

import ipaddress
from typing import Any
from urllib.parse import urlparse

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

def _extract_host(base_url: str) -> str:
    parsed = urlparse(str(base_url).strip())
    return (parsed.hostname or "").strip().lower()

def _is_local_or_private_host(host: str) -> bool:
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback
    except ValueError:
        return False

def _is_deepseek_endpoint(base_url: str) -> bool:
    return _extract_host(base_url) == "api.deepseek.com"

def _is_gemini_request(model_name: str, base_url: str) -> bool:
    host = _extract_host(base_url)
    return "gemini" in model_name or host == "generativelanguage.googleapis.com"

def _supports_vllm_qwen_extra_body(model_name: str, base_url: str) -> bool:
    host = _extract_host(base_url)
    return (
        "qwen" in model_name
        or "dashscope" in host
        or _is_local_or_private_host(host)
    )

def make_openai_client(
    *,
    api_key: str,
    base_url: str,
    timeout_s: float,
    verify_ssl: bool = True,
) -> OpenAI:
    if not api_key:
        raise RuntimeError(
            "LLM API key is missing. Set LIMBO_LLM_API_KEY in your environment or .env file."
        )
    if not base_url:
        raise RuntimeError(
            "LLM base URL is missing. Set LIMBO_LLM_BASE_URL (or pass --llm-base-url)."
        )

    timeout = httpx.Timeout(connect=30.0, read=timeout_s, write=60.0, pool=60.0)
    http_client = httpx.Client(timeout=timeout, verify=verify_ssl, trust_env=True)
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_s,
        max_retries=2,
        http_client=http_client,
    )

def stream_chat_completion(
    client: OpenAI,
    messages: list[dict[str, str]],
    *,
    model: str,
    temperature: float = 0.3,
    top_p: float = 0.95,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float = 0.0,
    repetition_penalty: float | None = None,
    seed: int | None = None,
    enable_thinking: bool = True,
    thinking_budget: int = 1024,
    show_progress: bool = True,
    provider_defaults: bool = False,
) -> tuple[str, str]:
    if not model:
        raise RuntimeError(
            "LLM model is missing. Set LIMBO_LLM_MODEL (or pass --llm-model)."
        )
    if show_progress:
        print(f"[CODEGEN] model={model}", flush=True)

    model_name = str(model).strip().lower()
    base_url = str(getattr(client, "base_url", "")).rstrip("/").lower()
    is_gemini = _is_gemini_request(model_name, base_url)
    is_deepseek_api = _is_deepseek_endpoint(base_url)
    use_vllm_qwen_extras = _supports_vllm_qwen_extra_body(model_name, base_url) or bool(enable_thinking)
    request_temperature = float(temperature)
    request_top_p = float(top_p)
    request_stream = True

    extra_body: dict[str, Any] | None = None
    if is_gemini:
        request_temperature = 0.0
        request_stream = False
        extra_body = None
    elif is_deepseek_api:
        request_stream = False
        extra_body = {"thinking": {"type": "enabled" if enable_thinking else "disabled"}}
        if enable_thinking and thinking_budget > 0:
            extra_body["thinking"]["budget_tokens"] = int(thinking_budget)
    elif use_vllm_qwen_extras:
        extra_body = {"enable_thinking": bool(enable_thinking)}
        if enable_thinking and thinking_budget > 0:
            extra_body["thinking_budget"] = int(thinking_budget)
        if top_k is not None:
            extra_body["top_k"] = int(top_k)
        if min_p is not None:
            extra_body["min_p"] = float(min_p)
        if repetition_penalty is not None:
            extra_body["repetition_penalty"] = float(repetition_penalty)

    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": request_temperature,
        "top_p": request_top_p,
        "stream": request_stream,
        "presence_penalty": float(presence_penalty),
        "frequency_penalty": 0.0,
    }
    if provider_defaults:
        request_kwargs = {"model": model, "messages": messages, "stream": request_stream}
    elif seed is not None:
        request_kwargs["seed"] = int(seed)
    if extra_body and not provider_defaults:
        request_kwargs["extra_body"] = extra_body

    try:
        response = client.chat.completions.create(**request_kwargs)
    except APIStatusError as error:
        if error.status_code == 400 and "extra_body" in request_kwargs:
            if show_progress:
                print(
                    "[CODEGEN] Endpoint rejected vendor extra_body (HTTP 400); "
                    "retrying with standard OpenAI parameters.",
                    flush=True,
                )
            fallback_kwargs = dict(request_kwargs)
            fallback_kwargs.pop("extra_body", None)
            try:
                response = client.chat.completions.create(**fallback_kwargs)
            except APITimeoutError as retry_error:
                raise RuntimeError(f"LLM request timed out: {retry_error}") from retry_error
            except APIConnectionError as retry_error:
                raise RuntimeError(f"LLM connection failed: {retry_error}") from retry_error
            except APIStatusError as retry_error:
                raise RuntimeError(
                    f"LLM status error: {retry_error.status_code} {getattr(retry_error, 'body', None)}"
                ) from retry_error
        else:
            raise RuntimeError(
                f"LLM status error: {error.status_code} {getattr(error, 'body', None)}"
            ) from error
    except APITimeoutError as error:
        raise RuntimeError(f"LLM request timed out: {error}") from error
    except APIConnectionError as error:
        raise RuntimeError(f"LLM connection failed: {error}") from error

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    seen_thinking = False
    seen_answer = False

    if not request_stream:
        if not response.choices:
            return "", ""
        choice = response.choices[0]
        message = choice.message
        finish_reason = getattr(choice, "finish_reason", None)
        usage = getattr(response, "usage", None)
        reasoning_text = getattr(message, "reasoning_content", None)
        content_text = getattr(message, "content", None)
        if isinstance(reasoning_text, str) and reasoning_text:
            reasoning_parts.append(reasoning_text)
            if show_progress:
                print("[THINKING]", flush=True)
                print(reasoning_text, end="", flush=True)
                seen_thinking = True
        if isinstance(content_text, str) and content_text:
            content_parts.append(content_text)
            if show_progress:
                if seen_thinking:
                    print("\n", flush=True)
                print("[ANSWER]", flush=True)
                print(content_text, end="", flush=True)
                seen_answer = True
        if show_progress:
            if seen_thinking or seen_answer:
                print(flush=True)
            if finish_reason is not None:
                print(f"[FINISH_REASON] {finish_reason}", flush=True)
            if usage is not None:
                print(
                    "[USAGE] "
                    f"prompt_tokens={getattr(usage, 'prompt_tokens', None)} "
                    f"completion_tokens={getattr(usage, 'completion_tokens', None)} "
                    f"total_tokens={getattr(usage, 'total_tokens', None)}",
                    flush=True,
                )
        return "".join(content_parts).strip(), "".join(reasoning_parts).strip()

    for chunk in response:
        if not chunk.choices:
            continue
        delta = getattr(chunk.choices[0], "delta", None)
        if delta is None:
            continue

        reasoning_delta = getattr(delta, "reasoning_content", None)
        if isinstance(reasoning_delta, str) and reasoning_delta:
            reasoning_parts.append(reasoning_delta)
            if show_progress:
                if not seen_thinking:
                    print("[THINKING]", flush=True)
                    seen_thinking = True
                print(reasoning_delta, end="", flush=True)

        content_delta = getattr(delta, "content", None)
        if isinstance(content_delta, str) and content_delta:
            content_parts.append(content_delta)
            if show_progress:
                if not seen_answer:
                    print("\n\n[ANSWER]", flush=True)
                    seen_answer = True
                print(content_delta, end="", flush=True)

    if show_progress and (seen_thinking or seen_answer):
        print(flush=True)
    return "".join(content_parts).strip(), "".join(reasoning_parts).strip()
