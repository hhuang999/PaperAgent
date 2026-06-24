"""CrossChecker Agent — cross-validate a hard section's papers (v1.1).

Runs only on ``hard`` sections, after the adaptive Critic loop has passed. It
surfaces where the gathered papers *agree* (consensus), *disagree* (contradictions),
and where questions stay *open* — so the Writer can mark "X and Y disagree on …"
instead of papering over real disagreement. Lightweight model; tolerant of thin
extractions (returns empty notes if there is too little to compare).
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import utils
from ..graph.state import PaperInfo, SectionWorkerState
from ..tools.llm import structured_llm


class CrossCheckResult(BaseModel):
    contradictions: list[str] = Field(
        default_factory=list,
        description="specific points where papers make conflicting claims or method choices",
    )
    consensus: list[str] = Field(
        default_factory=list,
        description="points of broad agreement across the papers",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="unresolved or contested questions the survey should flag",
    )


_SYSTEM = (
    "You cross-check a set of papers gathered for a survey section. Compare their "
    "stated problems, methods, and contributions. Identify (a) consensus — points "
    "most papers agree on; (b) contradictions — specific claims or method choices "
    "that conflict between papers; (c) open questions — debated or unresolved "
    "issues the survey should flag rather than hide. Be concrete and name the papers. "
    "If the papers are too thin to compare, return empty lists."
)


def _paper_lines(papers: list[PaperInfo]) -> str:
    out = []
    for p in papers:
        out.append(
            f"- {p.title} ({p.year})\n"
            f"    method: {p.method or '(n/a)'}\n"
            f"    contribution: {p.contribution or '(n/a)'}"
        )
    return "\n".join(out)


def _format(result: CrossCheckResult | None) -> str:
    """Render a verdict as a compact note the Writer folds into the section."""
    if result is None:
        return ""
    parts = []
    if result.contradictions:
        parts.append("分歧：" + " | ".join(result.contradictions))
    if result.consensus:
        parts.append("共识：" + " | ".join(result.consensus))
    if result.open_questions:
        parts.append("开放问题：" + " | ".join(result.open_questions))
    return " ｜ ".join(parts)


def crosscheck(state: SectionWorkerState) -> dict:
    section = state["section_outline"]
    papers: list[PaperInfo] = state.get("papers", []) or []
    if len(papers) < 2:
        return {"cross_check": ""}   # nothing to cross-validate

    result = structured_llm("crosscheck", CrossCheckResult).invoke(
        [
            ("system", _SYSTEM),
            (
                "human",
                f"Section: {section.title}\nScope: {section.description}\n"
                f"Papers:\n{_paper_lines(papers)}\n\nCross-check:",
            ),
        ]
    )
    note = _format(result)
    if note and result is not None:
        utils.emit(
            "🔬", "CrossCheck",
            f"章节“{section.title}”：{len(result.contradictions)} 分歧 / "
            f"{len(result.consensus)} 共识 / {len(result.open_questions)} 开放问题",
        )
    else:
        utils.debug("🔬", "CrossCheck", f"章节“{section.title}”：无可标注的分歧/共识")
    return {"cross_check": note}
