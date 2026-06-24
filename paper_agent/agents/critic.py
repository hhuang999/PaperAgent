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


# --------------------------------------------------------------------------- #
# v1.1 — adaptive critic (coverage-scored, drives dynamic iteration depth)
# --------------------------------------------------------------------------- #
class CriticVerdict(BaseModel):
    """Coverage verdict for adaptive routing. ``coverage_score`` is the primary
    signal: the subgraph routes to ``finalize`` (or ``crosscheck``) once it clears
    ``COVERAGE_THRESHOLD`` or the difficulty's round budget is spent."""

    coverage_score: float = Field(
        description="0.0-1.0: how well the gathered papers cover the section's described scope"
    )
    decision: Literal["PASS", "NEED_MORE"]
    missing_aspects: list[str] = Field(
        default_factory=list,
        description="specific aspects of the scope that are still missing or thin",
    )
    supplementary_queries: list[str] = Field(
        default_factory=list,
        description="only when NEED_MORE: 1-3 fresh targeted queries for the gaps",
    )
    reasoning: str = ""


_VERDICT_SYSTEM = (
    "You are a rigorous survey editor judging how well the gathered papers cover a "
    "section's intended scope. Score coverage 0.0-1.0 using this rubric:\n"
    "- 1.0: every key aspect in the scope is covered by multiple papers.\n"
    "- 0.8: most aspects covered, only minor gaps.\n"
    "- 0.5: some aspects covered but significant gaps remain.\n"
    "- 0.3: only basic coverage; major aspects missing.\n"
    "- 0.0: papers are mostly off-topic.\n"
    "Set decision=NEED_MORE and give 1-3 fresh, specific queries ONLY when coverage is "
    "low and a concrete gap can be targeted (do not repeat already-used queries). "
    "List what is missing in missing_aspects. Be honest and specific; do not inflate."
)


def critique_adaptive(state: SectionWorkerState) -> dict:
    """v1.1 Critic: emit a coverage-scored verdict.

    Policy (coverage threshold, round budget) is applied by the subgraph's
    ``route_after_critic``; this node only produces the verdict and (when the LLM
    says NEED_MORE) seeds ``new_queries`` so a follow-up retrieve round is possible.
    Returns primitives only (no schema object) — see the D7 state invariant."""
    section = state["section_outline"]
    papers = state.get("papers", []) or []
    revision_count = state.get("revision_count", 0)
    forced = revision_count >= config.DIFFICULTY_MAX_ITER.get(section.difficulty, 1)
    opaque = sum(1 for p in papers if not p.method)

    verdict = structured_llm("critic", CriticVerdict).invoke(
        [
            ("system", _VERDICT_SYSTEM),
            (
                "human",
                f"Section: {section.title}\nScope: {section.description}\n"
                f"Difficulty: {section.difficulty}\n"
                f"Papers ({len(papers)} gathered"
                f"{f', {opaque} without extractable content — judge on the rest' if opaque else ''}):\n"
                f"{_summarize_papers(papers)}\n\n"
                f"Coverage score + verdict?"
                f"{' (final allowed round — only NEED_MORE for a severe gap)' if forced else ''}",
            ),
        ]
    )
    if verdict is None:
        verdict = CriticVerdict(
            coverage_score=1.0, decision="PASS",
            missing_aspects=[], supplementary_queries=[], reasoning="(critic unavailable; accepting coverage)",
        )

    # Clamp a stray score into [0, 1].
    score = max(0.0, min(1.0, float(verdict.coverage_score or 0.0)))
    # The router treats ``coverage_score`` as the authority (>= threshold ⇒ pass),
    # so "need more" must follow the SAME signal here — NOT the LLM's PASS/NEED_MORE
    # label, which can disagree with its own score (e.g. a low-coverage PASS).
    # Seed queries from the verdict, falling back to the section's own queries so a
    # retrieve round is always possible when coverage is genuinely low.
    low_coverage = score < config.COVERAGE_THRESHOLD
    need_more = low_coverage and not forced
    if need_more:
        new_queries = list(verdict.supplementary_queries) or list(section.search_queries)
    else:
        new_queries = []
    utils.emit(
        "🔎", "Critic",
        f"章节“{section.title}”覆盖度: {score:.2f} ({'NEED_MORE' if need_more else 'PASS'})"
        + (f"，建议 {len(new_queries)} 条补充 query" if new_queries else "")
        + (f"｜缺：{'; '.join(verdict.missing_aspects[:3])}" if verdict.missing_aspects else ""),
    )
    return {
        "critic_feedback": verdict.reasoning or verdict.decision,
        "coverage_score": score,
        "new_queries": new_queries,
        "revision_count": revision_count + (1 if need_more else 0),
    }
