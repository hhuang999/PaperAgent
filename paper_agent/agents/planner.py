"""Planner Agent — analyze the seed paper and design the survey outline.

Produces ``{topic, outline}`` where outline is 5–7 ``SectionOutline`` items, each
with a description and 2–3 Semantic-Scholar-oriented search queries. Uses the
strong reasoning model with function-calling structured output.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import config, utils
from ..graph.state import MainState, SectionOutline
from ..tools.llm import structured_llm


class PlannerOutline(BaseModel):
    topic: str = Field(description="Concise label for the research area, e.g. 'stepwise verification of LLM reasoning'")
    sections: list[SectionOutline]


_SYSTEM = (
    "You are an expert research librarian designing a literature-survey outline. "
    "Given a seed paper, decompose its research area into 5-7 coherent sections "
    "that together give a newcomer a complete map of the field: typically including "
    "the problem background & motivation, a taxonomy of core methods, key/landmark "
    "works, evaluation & datasets, research trends over time, and open problems / gaps. "
    "Adapt the sections to the SEED's specific area. For each section write a crisp "
    "description of what it should cover, and 2-3 concrete search queries that would "
    "retrieve relevant papers (use precise technical terms, avoid overly generic "
    "single words).\n\n"
    "For EACH section also assign:\n"
    "- section_type ∈ {background, methods, comparison, trends, gaps, other}: what "
    "  role the section plays in the survey.\n"
    "- difficulty ∈ {simple, medium, hard} — how hard it is to survey well:\n"
    "    • simple: factual background, definitions, well-established content; needs "
    "      only light retrieval and no deep comparison.\n"
    "    • medium: requires surveying several papers and synthesizing their approaches.\n"
    "    • hard: requires deep cross-paper comparison, surfacing subtle differences, "
    "      contradictions, or research gaps across many papers.\n"
    "Aim for a spread: typically 1-2 simple, 2-3 medium, and 1-2 hard sections. The "
    "section_type and difficulty should agree (e.g. 'comparison'/'gaps' tend to be hard)."
)


def _build_prompt(seed, context: str) -> str:
    refs = f"\n\nKnown related works (from the seed's references/citations):\n{context}" if context else ""
    return (
        f"SEED PAPER\nTitle: {seed.title}\n"
        f"Year: {seed.year}\nAuthors: {', '.join(seed.authors[:6]) or 'unknown'}\n"
        f"Abstract: {seed.abstract or '(not available)'}{refs}\n\n"
        f"Produce {config.NUM_SECTIONS_MIN}-{config.NUM_SECTIONS_MAX} sections."
    )


def plan(state: MainState) -> dict:
    seed = state["seed_paper"]
    context = state.get("seed_context", "")
    result = structured_llm("planner", PlannerOutline).invoke(
        [("system", _SYSTEM), ("human", _build_prompt(seed, context))]
    )
    if result is None or not getattr(result, "sections", None):
        # Degrade gracefully: a single overview section seeded from the paper title.
        utils.emit("⚠️", "Planner", "结构化输出失败，回退到最小大纲")
        fallback = [SectionOutline(title="Overview", description=seed.title, search_queries=[seed.title])]
        return {"topic": seed.title, "outline": fallback}
    sections = list(result.sections)[: config.NUM_SECTIONS_MAX]
    # Normalise difficulty to the allowed enum (LLMs occasionally emit synonyms).
    for s in sections:
        d = (s.difficulty or "medium").lower()
        s.difficulty = d if d in ("simple", "medium", "hard") else "medium"
    dist = {d: sum(1 for s in sections if s.difficulty == d) for d in ("simple", "medium", "hard")}
    utils.emit(
        "📋", "Planner",
        f"生成了 {len(sections)} 个章节的大纲（主题：{result.topic}）"
        f"｜难度分布 simple/medium/hard = {dist['simple']}/{dist['medium']}/{dist['hard']}",
    )
    return {"topic": result.topic, "outline": sections}
