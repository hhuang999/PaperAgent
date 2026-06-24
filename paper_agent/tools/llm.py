"""LLM factory — ChatOpenAI pointed at SiliconFlow (OpenAI-compatible).

Roles map to models via ``config.ROLE_MODELS`` (strong reasoning vs. light).
Structured output uses ``method="function_calling"`` with ``include_raw=True``
(verified working on both DeepSeek-V4-Pro and -Flash) and is wrapped in a small
runner that retries on parse failure, so a reasoning model that omits its tool
call degrades gracefully instead of crashing the pipeline mid-step.
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import Type, TypeVar

from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APITimeoutError
from pydantic import BaseModel

from .. import config, utils
from .metrics import MetricsHandler

T = TypeVar("T", bound=BaseModel)


def invoke_retry(fn, role: str):
    """Run an LLM call, retrying transient network errors (connection/timeout)
    with backoff so a momentary network blip doesn't abort the whole pipeline."""
    for attempt in range(4):
        try:
            return fn()
        except (APIConnectionError, APITimeoutError) as exc:
            if attempt == 3:
                raise
            utils.emit("⚠️", role, f"网络错误，重试 ({attempt + 1}/3): {type(exc).__name__}")
            time.sleep(2 * (attempt + 1))


@lru_cache(maxsize=None)
def get_llm(role: str, max_tokens: int | None = None, timeout: float = 150) -> ChatOpenAI:
    model = config.ROLE_MODELS[role]
    return ChatOpenAI(
        model=model,
        base_url=config.SILICONFLOW_BASE_URL,
        api_key=config.SILICONFLOW_API_KEY,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=max_tokens or config.LLM_MAX_TOKENS,
        timeout=timeout,
        max_retries=2,
        # v2: count every physical LLM completion into the global metrics counter
        # (budget enforcement + orchestration trace). Harmless for v1/v1.1, which
        # never read it. See tools/metrics.py.
        callbacks=[MetricsHandler()],
    )


class _StructuredRunner:
    """Wraps ``with_structured_output(..., include_raw=True)`` with retry + fallback.

    A reasoning model can occasionally return only content/reasoning_content and
    no tool call, which would raise OutputParserException. We retry a few times,
    then fall back to ``schema()`` (all-default instance) or None.

    ``timeout`` defaults high (240s) because structured output on a reasoning model
    with a large prompt (e.g. the ConsistencyAgent reading all section drafts) can
    comfortably exceed the 90s client default."""

    def __init__(self, role: str, schema: Type[T], timeout: float = 240) -> None:
        self._bound = get_llm(role, timeout=timeout).with_structured_output(
            schema, method="function_calling", include_raw=True
        )
        self._schema = schema
        self._role = role

    def invoke(self, messages) -> T | None:
        err = None
        for attempt in range(3):
            res = invoke_retry(lambda: self._bound.invoke(messages), self._role)
            parsed = res.get("parsed") if isinstance(res, dict) else res
            err = res.get("parsing_error") if isinstance(res, dict) else None
            if parsed is not None and not err:
                return parsed
            utils.emit("⚠️", self._role, f"结构化输出解析失败（第 {attempt + 1}/3 次），重试…")
        # Final fallback: a default instance if the schema allows it, else None.
        try:
            return self._schema()
        except Exception:  # noqa: BLE001 — required fields without defaults
            return None


def structured_llm(role: str, schema: Type[T], timeout: float = 240) -> _StructuredRunner:
    return _StructuredRunner(role, schema, timeout=timeout)
