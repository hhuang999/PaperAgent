"""Global LLM call/token counter for v2 orchestration metrics + budget enforcement.

v1/v1.1 had no notion of "how many API calls did this run cost". v2 makes that a
first-class concern: the Orchestrator's saturation/budget stop reads
``counter.api_calls``, and the orchestration trace records the final tally.

Counting is done by ``_MetricsHandler`` (a langchain ``BaseCallbackHandler``)
attached to every ``ChatOpenAI`` built by ``tools.llm.get_llm``. It counts
PHYSICAL LLM HTTP calls — so the ``invoke_retry`` (network) and ``_StructuredRunner``
(parse) retry loops inflate it slightly. That is the safe direction for a budget
cap (over-counting stops earlier rather than later) and is noted in the trace.

This is a process-global singleton, not per-run state: callers ``reset()`` at the
start of a v2 run (the Orchestrator does) so each run's tally is self-contained.
"""
from __future__ import annotations

import threading
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler


class _Counter:
    """Thread-safe running tally of LLM calls and tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.api_calls = 0
        self.tokens = 0

    def reset(self) -> None:
        with self._lock:
            self.api_calls = 0
            self.tokens = 0

    def bump(self, tokens: int = 0) -> None:
        with self._lock:
            self.api_calls += 1
            self.tokens += int(tokens or 0)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {"api_calls": self.api_calls, "tokens": self.tokens}


# Singleton. Imported by tools.llm (to attach the handler) and by v2 graph nodes
# (to read the budget / write the trace).
counter = _Counter()


def _extract_tokens(response: Any) -> int:
    """Best-effort total-token extraction from an LLMResult.llm_output."""
    try:
        llm_output = getattr(response, "llm_output", None) or {}
        usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
        # OpenAI-style: total_tokens; some providers expose prompt+completion only.
        total = usage.get("total_tokens")
        if total:
            return int(total)
        return int((usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0))
    except Exception:  # noqa: BLE001 — token accounting must never break the call
        return 0


class MetricsHandler(BaseCallbackHandler):
    """Counts every LLM HTTP completion into the global ``counter``.

    ``BaseCallbackHandler`` has no abstract methods, so overriding only
    ``on_llm_end`` is sufficient. Raising here would poison the LLM call path, so
    token extraction is fully defensive (failures just record the call with 0
    tokens — the api_calls count, which is what the budget depends on, still bumps
    before any try/except)."""

    def on_llm_end(self, response, **kwargs: Any) -> None:  # noqa: ARG002
        tokens = _extract_tokens(response)
        counter.bump(tokens=tokens)
