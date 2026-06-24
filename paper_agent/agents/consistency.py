"""ConsistencyAgent — review all section drafts for cross-section coherence (v1.1).

Writer stage 2. Mirrors ArchiDocGen's PolishAgent (a global-consistency pass): it
reads the parallel section drafts *together* and flags contradictions between
sections, inconsistent descriptions of the same paper across sections, weak logical
transitions, and citation-number errors — then returns concrete fixes the Polish
stage applies. Strong reasoning model. Tolerant: returns empty issues if the drafts
are already consistent.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import utils
from ..graph.state import MainState
from ..tools.llm import structured_llm


class ConsistencyReport(BaseModel):
    has_issues: bool
    issues: list[str] = Field(
        default_factory=list,
        description="concrete cross-section problems found",
    )
    fixes: list[str] = Field(
        default_factory=list,
        description="ordered, concrete rewrite instructions the Polish stage should apply",
    )


_SYSTEM = (
    "You are a senior editor reviewing a multi-section survey for cross-section "
    "consistency. Read all section drafts together. Flag: (1) contradictions between "
    "sections; (2) the same paper described inconsistently in different sections; "
    "(3) missing or weak logical transitions between adjacent sections; "
    "(4) citation-number errors. For each problem give a concrete, actionable fix the "
    "Polish stage can apply. If the drafts are consistent, set has_issues=false."
)


def _drafts_block(drafts) -> str:
    return "\n\n".join(f"## {d.title}\n{d.text}" for d in drafts)


def check_consistency(state: MainState) -> dict:
    drafts = state.get("section_drafts", []) or []
    if not drafts:
        return {"consistency_issues": ""}

    report = structured_llm("consistency", ConsistencyReport).invoke(
        [
            ("system", _SYSTEM),
            (
                "human",
                f"Survey topic: {state.get('topic', '')}\n\n"
                f"=== SECTION DRAFTS ===\n{_drafts_block(drafts)}\n\n"
                "Review for cross-section consistency. Output has_issues + concrete fixes.",
            ),
        ]
    )
    if report is None:
        return {"consistency_issues": ""}

    if report.has_issues and report.fixes:
        blob = "\n".join(f"- {f}" for f in report.fixes)
        utils.emit("🧐", "Consistency", f"发现 {len(report.fixes)} 条跨章节一致性修正")
        return {"consistency_issues": blob}
    utils.debug("🧐", "Consistency", "各章节草稿一致，无需修正")
    return {"consistency_issues": ""}
