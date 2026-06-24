"""Pydantic domain models and LangGraph TypedDict states.

These types are the shared contract between every agent and both graphs. The
Planner emits ``Outline`` items; each Section Worker (Retriever→Reader→Critic)
fills in ``PaperInfo`` fields and finally produces a ``SectionContent``; the
Writer consumes ``completed_sections`` to render the report.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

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
    """One section of the survey plan produced by the Planner."""

    title: str
    description: str
    search_queries: list[str] = Field(default_factory=list)


class SectionContent(BaseModel):
    """A finished section: the papers gathered plus the Writer's prose."""

    title: str
    papers: list[PaperInfo] = Field(default_factory=list)
    summary: str = ""
    citations: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Graph states
# --------------------------------------------------------------------------- #
class MainState(TypedDict, total=False):
    """Top-level graph state. ``completed_sections`` accumulates via operator.add
    as parallel Section Workers finish (Send-API map-reduce)."""

    seed_input: str                 # raw user input (title / id / arXiv link)
    seed_paper: PaperInfo
    topic: str
    seed_context: str        # titles of seed references/citations (grounding for Planner)
    outline: list[SectionOutline]
    completed_sections: Annotated[list[SectionContent], operator.add]
    final_report: str


class SectionWorkerState(TypedDict, total=False):
    """Per-section subgraph state. The parent ``MainState`` fans out one of these
    per outline section via Send; each runs retrieve→read→critique to completion
    and emits a single ``SectionContent`` into ``completed_sections``."""

    section_outline: SectionOutline
    papers: list[PaperInfo]
    new_queries: list[str]           # supplementary queries from the Critic
    critic_feedback: str | None
    revision_count: int
    completed_sections: Annotated[list[SectionContent], operator.add]
