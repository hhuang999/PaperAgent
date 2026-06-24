"""Pydantic domain models and LangGraph TypedDict states.

These types are the shared contract between every agent and both graphs. The
Planner emits ``Outline`` items; each Section Worker (Retriever→Reader→Critic)
fills in ``PaperInfo`` fields and finally produces a ``SectionContent``; the
Writer consumes ``completed_sections`` to render the report.
"""
from __future__ import annotations

import operator
from enum import Enum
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


# ========================================================================== #
# v2.0 — perspective-guided conversation + dynamic mind map
# (STORM: multi-perspective question asking; Co-STORM: turn-managed discourse
#  + dynamic knowledge graph; Anthropic MAS: orchestrator-driven dynamic workers)
# ========================================================================== #
class Complexity(str, Enum):
    """Topic complexity bucket. The Orchestrator picks this from the initial
    retrieval and it scales expert count, conversation rounds, and moderator use."""

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class Perspective(BaseModel):
    """One academic lens on the topic (STORM perspective-guided questioning).

    Each Perspective is bound to one ExpertAgent; its ``initial_questions`` seed
    that expert's first turns and act as a fallback when structured output fails."""

    name: str
    description: str
    initial_questions: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    """A retrieved fact/snippet tied to the question that surfaced it.

    ``question_that_led_to_it`` is what makes the conversation traceable: every
    piece of evidence remembers the utterance that produced it."""

    content: str
    source_title: str
    source_authors: str | None = None
    source_year: int | None = None
    source_url: str | None = None
    citation_count: int | None = None
    question_that_led_to_it: str = ""


class UtteranceIntent(str, Enum):
    """What a speaker is doing in a turn (Co-STORM turn-management policy)."""

    ASK_QUESTION = "ask_question"   # pose a new retrieval query
    FOLLOW_UP = "follow_up"         # drill into the previous answer
    ANSWER = "answer"               # synthesize retrieved evidence
    CHALLENGE = "challenge"         # question another expert's claim
    MODERATE = "moderate"           # moderator redirects the discussion


class Utterance(BaseModel):
    """One turn in the simulated research conversation."""

    speaker: str                        # perspective name or "moderator"
    intent: UtteranceIntent
    content: str
    search_query: str | None = None     # set for ASK_QUESTION / FOLLOW_UP
    retrieved_evidence: list[Evidence] = Field(default_factory=list)


class MindMapNode(BaseModel):
    """A node in the dynamic knowledge graph (Co-STORM mind map).

    Recursive: ``children`` are sub-concepts. ``evidence`` is the supporting
    material filed under this concept. ``saturation`` (0–1) is a local
    information-adequacy heuristic computed by ``mind_map.update_saturation``."""

    concept: str
    children: list["MindMapNode"] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    saturation: float = 0.0


MindMapNode.model_rebuild()   # resolve the recursive forward reference


class ResearchPlan(BaseModel):
    """The Orchestrator's plan: how hard the topic is and how much budget to spend."""

    topic: str
    complexity: Complexity = Complexity.MODERATE
    max_conversation_rounds: int = 6
    perspectives_count: int = 3
    saturation_threshold: float = 0.8
    use_moderator: bool = False


class ConversationState(BaseModel):
    """Live conversation bookkeeping. ``rounds_since_new_node`` drives Moderator
    intervention (Co-STORM): when the mind map stops growing, the Moderator
    redirects.

    ``current_round`` counts EVERY utterance (experts + moderator) and bounds the
    turn budget. ``expert_turn_count`` counts only EXPERT turns and drives the
    round-robin — so a Moderator intervention inserts BETWEEN expert slots instead
    of stealing one (otherwise the perspective whose slot the moderator overrode
    would be permanently skipped)."""

    utterances: list[Utterance] = Field(default_factory=list)
    current_round: int = 0
    expert_turn_count: int = 0
    saturation_score: float = 0.0
    rounds_since_new_node: int = 0


class OutlineSection(BaseModel):
    """v2 outline item: a chapter rooted in a mind-map subtree.

    ``relevant_evidence_ids`` indexes into the flat ``all_evidence`` list so each
    SectionWriter gets exactly the evidence its subtree owns."""

    title: str
    key_points: list[str] = Field(default_factory=list)
    relevant_evidence_ids: list[int] = Field(default_factory=list)


class DraftedSection(BaseModel):
    """v2 SectionWriter output: one chapter's drafted prose + its citations."""

    title: str
    content: str
    citations: list[str] = Field(default_factory=list)
    word_count: int = 0


class V2MainState(TypedDict, total=False):
    """v2 top-level graph state.

    The research-conversation subgraph SHARES this schema and runs exactly once,
    so its plain-channel writes (``perspectives``, ``conversation``, ``mind_map``,
    ``all_evidence``) merge back without collision. Only ``section_drafts`` is a
    reducer (``operator.add``): the parallel SectionWriters fan out via Send and
    accumulate into it — the one legitimate parent↔worker overlap.

    ``total_api_calls`` / ``total_tokens_used`` are populated from
    ``tools.metrics`` near the end of the run for the orchestration trace; the
    live budget check reads ``metrics.counter`` directly (single source of truth)."""

    topic: str
    research_plan: ResearchPlan
    perspectives: list[Perspective]
    conversation: ConversationState
    mind_map: MindMapNode | None
    all_evidence: list[Evidence]
    outline: list[OutlineSection]
    section_drafts: Annotated[list[DraftedSection], operator.add]
    integrated_report: str
    final_report: str

    # Transient: which speaker's turn is next (set by select_next_speaker, read by
    # generate_utterance). Plain channel, scoped to the conversation subgraph.
    next_speaker: str
    # Transient: the saturation check's routing verdict ("continue"/"stop"), set by
    # the check_saturation node so its decision can be logged there and merely read
    # by the conditional edge (which cannot itself mutate state).
    conversation_decision: str

    # Orchestration metrics + the human-readable decision log (the v2 differentiator).
    total_api_calls: int
    total_tokens_used: int
    orchestration_log: list[str]


class SectionWriterState(TypedDict, total=False):
    """Per-section writer subgraph state (v2). The main graph fans out one of these
    per outline section via Send; each returns ONLY ``section_drafts``.

    NB: every key here EXCEPT ``section_drafts`` must NOT exist in ``V2MainState``,
    or parallel writers merge it back into the parent and collide on a non-reducer
    channel — the ``topic`` / InvalidUpdateError trap (re-hit in v1.1 draft_worker,
    which is why it carried ``survey_topic``). The v2 writer inputs are therefore
    prefixed ``writer_*``."""

    writer_topic: str
    writer_outline: OutlineSection
    writer_evidence_block: str    # this chapter's evidence, pre-formatted with GLOBAL [n] numbers
    writer_global_context: str    # conversation digest + full reference list (for consistent [n])
    section_drafts: Annotated[list[DraftedSection], operator.add]
