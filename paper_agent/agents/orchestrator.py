"""v2 Orchestrator — the lead agent that sizes up the topic and sets the plan.

This is the Anthropic-MAS "orchestrator": it does a quick initial retrieval, asks
the strong model to gauge the topic's complexity, and scales expert count /
conversation rounds / moderator use to match that complexity. Effort is matched to
difficulty instead of being fixed. Every decision is appended to
``orchestration_log`` — the run's explainable decision trail.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import config, utils
from ..graph.state import Complexity, ConversationState, Evidence, ResearchPlan
from ..graph.v2_common import append_log
from ..mind_map import mind_map as mm
from ..tools import metrics
from ..tools.llm import structured_llm
from .retriever_v2 import retrieve_evidence


class ComplexityAssessment(BaseModel):
    """The strong model's read of how hard the topic is to survey."""

    complexity: Complexity = Complexity.MODERATE
    domain_breadth: str = Field(default="", description="how many sub-fields the topic spans")
    method_diversity: str = Field(default="", description="how varied the methods are")
    time_span: str = Field(default="", description="rough year range of the literature")
    reasoning: str = Field(default="", description="one sentence justifying the complexity call")


_SYSTEM = (
    "You are the lead researcher sizing up an academic survey topic. Given the topic "
    "and a few seed papers, judge its COMPLEXITY as exactly one of: simple, moderate, "
    "complex.\n"
    "  simple   = narrow scope, few methods, largely settled;\n"
    "  moderate = several methods, moderate breadth, some open questions;\n"
    "  complex  = broad scope, many diverse methods, active/open problems, long history.\n"
    "Decide from domain breadth, method diversity, and time span. Be decisive; do not "
    "hedhe. Return the single best-fitting complexity plus a one-line justification."
)


def _plan_for(complexity: Complexity, topic: str) -> ResearchPlan:
    """Map a complexity bucket to a concrete ResearchPlan via V2_ORCHESTRATION knobs."""
    o = config.V2_ORCHESTRATION
    if complexity == Complexity.SIMPLE:
        rounds, experts, moderator = o["simple_max_rounds"], o["simple_experts"], False
    elif complexity == Complexity.COMPLEX:
        rounds, experts, moderator = o["complex_max_rounds"], o["complex_experts"], True
    else:  # MODERATE
        rounds, experts, moderator = o["moderate_max_rounds"], o["moderate_experts"], False
    return ResearchPlan(
        topic=topic,
        complexity=complexity,
        max_conversation_rounds=rounds,
        perspectives_count=experts,
        saturation_threshold=o["saturation_threshold"],
        use_moderator=moderator,
    )


def _apply_override(plan: ResearchPlan) -> ResearchPlan:
    """Apply the optional ``--max-rounds`` CLI cap (``config.V2_MAX_ROUNDS_OVERRIDE``)."""
    cap = config.V2_MAX_ROUNDS_OVERRIDE
    if cap and cap > 0:
        plan.max_conversation_rounds = min(plan.max_conversation_rounds, cap)
    return plan


def _seed_block(papers: list[Evidence]) -> str:
    if not papers:
        return "(no seed papers retrieved — judge from the topic alone)"
    lines = []
    for i, p in enumerate(papers, 1):
        snip = (p.content or "")[:280].replace("\n", " ")
        lines.append(f"[{i}] {p.source_title} ({p.source_year or 'n.d.'})\n    {snip}")
    return "\n".join(lines)


def orchestrate(state) -> dict:
    """Entry node: reset metrics, retrieve seeds, assess complexity, emit the plan."""
    metrics.counter.reset()  # fresh per-run tally (single source of truth for the budget)
    topic = (state.get("topic") or "").strip()
    log: list[str] = ["[Orchestrator] " + "=" * 60, f"[Orchestrator] Topic: {topic}"]
    if not topic:
        log.append("[Orchestrator] ERROR: empty topic — aborting research")
        return {"orchestration_log": log, "research_plan": ResearchPlan(topic="", max_conversation_rounds=0, perspectives_count=0)}

    # 1) Initial retrieval — 3-5 foundational papers (Tavily primary).
    seed = retrieve_evidence(topic, question=topic, n=5)
    log.append(f"[Orchestrator] Initial retrieval: {len(seed)} foundational papers")
    utils.emit("🔍", "Orchestrator", f"初始检索 {len(seed)} 篇核心论文")

    # 2) Complexity assessment (strong model, structured). Fall back to moderate.
    prompt = (
        f"Topic: {topic}\n\nSeed papers:\n{_seed_block(seed)}\n\n"
        f"Assess the complexity of producing a thorough literature survey on this topic."
    )
    assessment = structured_llm("orchestrator", ComplexityAssessment, timeout=180).invoke(
        [("system", _SYSTEM), ("human", prompt)]
    )
    if assessment is None:
        assessment = ComplexityAssessment(
            complexity=Complexity.MODERATE, reasoning="fallback: structured output failed"
        )
        log.append("[Orchestrator] Complexity assessment FAILED → defaulting to moderate")
    plan = _apply_override(_plan_for(assessment.complexity, topic))
    log.append(f"[Orchestrator] Complexity: {assessment.complexity.value} — {assessment.reasoning}")
    log.append(
        f"[Orchestrator] Plan: {plan.perspectives_count} experts, "
        f"{plan.max_conversation_rounds} conversation turns, "
        f"moderator={'ON' if plan.use_moderator else 'OFF'}, "
        f"saturation_threshold={plan.saturation_threshold}"
    )
    utils.emit(
        "🧭", "Orchestrator",
        f"复杂度={assessment.complexity.value} → {plan.perspectives_count} 专家 / "
        f"{plan.max_conversation_rounds} 轮 / moderator={'开' if plan.use_moderator else '关'}",
    )

    # 3) Seed the mind map + flat evidence store with the foundational papers.
    root = mm.make_root(topic)
    for ev in seed:
        mm.insert_evidence(root, ev, ["Foundational Literature"])
    mm.update_saturation(root)

    return {
        "topic": topic,
        "research_plan": plan,
        "mind_map": root,
        "all_evidence": list(seed),
        "conversation": ConversationState(),
        "perspectives": [],
        "orchestration_log": log,
    }
