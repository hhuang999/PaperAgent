"""Progress emission for the demo/CLI.

Agents and graph nodes call ``emit(emoji, agent, msg)``. The active sink decides
how to render it — Rich panels in ``demo.py``, plain lines in ``main.py``. This
keeps agents free of any UI dependency.
"""
from __future__ import annotations

from typing import Callable

# sink signature: (emoji, agent, message) -> None
Sink = Callable[[str, str, str], None]

_sink: Sink | None = None
_verbose: bool = True


def set_sink(fn: Sink | None) -> None:
    global _sink
    _sink = fn


def set_verbose(v: bool) -> None:
    global _verbose
    _verbose = v


def emit(emoji: str, agent: str, msg: str) -> None:
    if _sink is not None:
        _sink(emoji, agent, msg)
    else:
        print(f"{emoji} {agent}: {msg}")


def debug(emoji: str, agent: str, msg: str) -> None:
    """Verbose-only detail (e.g. per-query result counts)."""
    if _verbose:
        emit(emoji, agent, msg)
