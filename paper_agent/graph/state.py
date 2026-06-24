"""Pydantic domain models and LangGraph TypedDict states.

These types are the shared contract between every agent and both graphs. The
Planner emits ``Outline`` items; each Section Worker (Retriever→Reader→Critic)
fills in ``PaperInfo`` fields and finally produces a ``SectionContent``; the
Writer consumes ``completed_sections`` to render the report.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Domain models
# --------------------------------------------------------------------------- #
class PaperInfo(BaseModel):
    """A single paper. ``problem/method/contribution/limitation`` are filled by the Reader."""

    paper_id: str
    title: str
    year: int | None = None
    abstract: str | None = None
    citation_count: int | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    url: str | None = None             # source link (esp. for Tavily-sourced papers)
    # Reader-extracted structured fields (None until extracted / unavailable).
    problem: str | None = None
    method: str | None = None
    contribution: str | None = None
    limitation: str | None = None

    @property
    def has_abstract(self) -> bool:
        return bool(self.abstract and self.abstract.strip())


class SectionOutline(BaseModel):
    """One section of the survey plan produced by the Planner.

    ``difficulty`` / ``section_type`` (v1.1) drive difficulty-aware routing and
    adaptive iteration depth; both default so v1.0 callers are unaffected."""

    title: str
    description: str
    search_queries: list[str] = Field(default_factory=list)
    difficulty: Literal["simple", "medium", "hard"] = "medium"
    section_type: Literal[
        "background", "methods", "comparison", "trends", "gaps", "other"
    ] = "other"


class SectionContent(BaseModel):
    """A finished section: the papers gathered plus the Writer's prose.

    ``cross_check`` carries the CrossChecker's notes (hard sections only) so the
    Writer can surface contradictions/consensus. ``citations`` are rewritten to
    GLOBAL numbers by ``sort_sections`` before drafting (v1.1)."""

    title: str
    papers: list[PaperInfo] = Field(default_factory=list)
    summary: str = ""
    citations: list[str] = Field(default_factory=list)
    cross_check: str = ""
    difficulty: Literal["simple", "medium", "hard"] = "medium"


class SectionDraft(BaseModel):
    """Stage-1 Writer output: one section's drafted prose (pre-polish)."""

    title: str
    text: str
    papers: list[PaperInfo] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Graph states
# --------------------------------------------------------------------------- #
class MainState(TypedDict, total=False):
    """Top-level graph state.

    ``completed_sections`` / ``shared_paper_pool`` / ``section_drafts`` accumulate
    via ``operator.add`` as parallel workers finish (Send-API map-reduce). The v1.1
    fields (``shared_paper_pool``, ``section_drafts``, ``consistency_issues``,
    ``wave_index``, ``global_references``) are ignored by the v1.0 graph."""

    seed_input: str                 # raw user input (title / id / arXiv link)
    seed_paper: PaperInfo
    topic: str
    seed_context: str        # titles of seed references/citations (grounding for Planner)
    outline: list[SectionOutline]
    completed_sections: Annotated[list[SectionContent], operator.add]
    shared_paper_pool: Annotated[list[PaperInfo], operator.add]   # v1.1 cross-section pool
    wave_index: int          # v1.1: which wave (1=simple,2=medium,3=hard) is running
    ordered_sections: list[SectionContent]   # v1.1: sections in outline order, global-numbered
    section_drafts: Annotated[list[SectionDraft], operator.add]   # v1.1 writer stage 1
    consistency_issues: str  # v1.1 writer stage 2 output
    global_references: str   # v1.1: deduped, globally-numbered reference list
    final_report: str


class SectionWorkerState(TypedDict, total=False):
    """Per-section subgraph state. The parent ``MainState`` fans out one of these
    per outline section via Send; each runs retrieve→read→critique to completion
    and emits a single ``SectionContent`` into ``completed_sections``.

    v1.1-only keys: ``adaptive`` (gates difficulty tuning in retrieve/read),
    ``shared_context`` (read-only snapshot of ``shared_paper_pool`` at fan-out),
    ``coverage_score`` (Critic's 0–1 verdict for adaptive routing), ``cross_check``
    (CrossChecker notes for hard sections). The v1.0 subgraph never sets them."""

    section_outline: SectionOutline
    papers: list[PaperInfo]
    new_queries: list[str]           # supplementary queries from the Critic
    critic_feedback: str | None
    revision_count: int
    completed_sections: Annotated[list[SectionContent], operator.add]
    # --- v1.1 ---
    adaptive: bool
    shared_context: list[PaperInfo]
    coverage_score: float
    cross_check: str
    shared_paper_pool: Annotated[list[PaperInfo], operator.add]   # out: contributed to parent pool


class DraftWorkerState(TypedDict, total=False):
    """Per-section Writer stage-1 state (v1.1). ``sort_sections`` fans out one
    of these per completed section. The worker returns ONLY ``section_drafts``.

    NB: every key here EXCEPT ``section_drafts`` must NOT exist in ``MainState``,
    or parallel workers would merge it back into the parent and collide on a
    non-reducer channel (the ``topic``/InvalidUpdateError trap). That is why the
    survey topic is carried as ``survey_topic`` (not ``topic``)."""

    section: SectionContent
    survey_topic: str          # deliberately NOT named `topic` (collides with MainState)
    seed_title: str
    seed_year: int | None
    section_drafts: Annotated[list[SectionDraft], operator.add]
