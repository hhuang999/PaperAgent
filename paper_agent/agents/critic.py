"""Critic Agent — judge whether a section's papers cover its description.

Returns PASS (sufficient) or NEED_MORE (with fresh supplementary queries for the
Retriever). Bounded by ``CRITIC_MAX_ROUNDS`` supplementary rounds in the subgraph.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .. import config, utils
from ..graph.state import SectionWorkerState
from ..tools.llm import structured_llm


class CriticDecision(BaseModel):
    status: Literal["PASS", "NEED_MORE"]
    feedback: str = Field(description="what is covered well and what is missing")
    new_queries: list[str] = Field(
        default_factory=list,
        description="only when NEED_MORE: 1-3 fresh Semantic Scholar queries to fill gaps",
    )


_SYSTEM = (
    "You are a rigorous survey editor. Given a section's intended scope and the "
    "papers gathered (title + extracted method/contribution), judge coverage. "
    "Return PASS if the papers meaningfully cover the described scope; otherwise "
    "NEED_MORE with 1-3 specific, fresh search queries that target the gaps "
    "(do not repeat queries that were obviously already used)."
)


def _summarize_papers(papers) -> str:
    lines = []
    for p in papers:
        method = (p.method or "(no method extracted)")[:120]
        lines.append(f"- {p.title} [{p.year}] — {method}")
    return "\n".join(lines)


def critique(state: SectionWorkerState) -> dict:
    section = state["section_outline"]
    papers = state.get("papers", []) or []
    revision_count = state.get("revision_count", 0)
    forced = revision_count >= config.CRITIC_MAX_ROUNDS
    opaque = sum(1 for p in papers if not p.method)   # papers the Reader couldn't extract

    decision = structured_llm("critic", CriticDecision).invoke(
        [
            ("system", _SYSTEM),
            (
                "human",
                f"Section: {section.title}\nScope: {section.description}\n"
                f"Papers ({len(papers)} gathered"
                f"{f', {opaque} without extractable content — judge on the rest' if opaque else ''}):\n"
                f"{_summarize_papers(papers)}\n\n"
                f"Judgement? ({'this is the final allowed round — only NEED_MORE if a gap is severe' if forced else ''})",
            ),
        ]
    )
    if decision is None:
        decision = CriticDecision(status="PASS", feedback="(critic unavailable; accepting current coverage)", new_queries=[])

    status = decision.status
    if forced and status == "NEED_MORE":
        status = "PASS"  # cannot retrieve more; accept current coverage
        decision.feedback = (decision.feedback or "") + " (reached max rounds; accepting current coverage)"

    new_queries = list(decision.new_queries) if status == "NEED_MORE" else []
    utils.emit(
        "🔎",
        "Critic",
        f"章节“{section.title}”覆盖度: {status}"
        + (f"，生成 {len(new_queries)} 条补充 query" if new_queries else ""),
    )
    return {
        "critic_feedback": decision.feedback,
        "new_queries": new_queries,
        "revision_count": revision_count + (1 if status == "NEED_MORE" else 0),
    }
