"""v2 PerspectiveDiscoverer — derive distinct academic lenses on the topic (STORM).

STORM's core move is perspective-GUIDED question asking: instead of searching one
keyword per section, you first establish the different expert lenses that should
interrogate the topic, then let each ask its own questions. This node produces
``perspectives_count`` Perspectives (name + description + initial questions),
scaled to the complexity the Orchestrator chose.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import utils
from ..graph.state import Evidence, Perspective
from ..graph.v2_common import append_log
from ..tools.llm import structured_llm


class DiscoveredPerspectives(BaseModel):
    perspectives: list[Perspective] = Field(default_factory=list)


_SYSTEM = (
    "You are organizing a multi-perspective literature investigation (STORM-style). "
    "Given a research topic and any seed papers, propose N DISTINCT academic "
    "perspectives (lenses) that TOGETHER cover the topic from different angles.\n"
    "Each perspective MUST have:\n"
    "  - name: a short label (2-4 words);\n"
    "  - description: one sentence on what this lens focuses on;\n"
    "  - initial_questions: 2-3 concrete, specific questions an expert in this lens "
    "would ask to start digging into the literature.\n"
    "Perspectives must be genuinely different (e.g. methodological, theoretical, "
    "efficiency/engineering, comparative, empirical/evaluation, frontier/open-problems). "
    "Avoid near-duplicates. Return exactly N perspectives."
)

# Deterministic fallback if structured output fails — keeps the pipeline moving.
_FALLBACK_LENSES = [
    ("Methodological", "the technical mechanisms and algorithm designs"),
    ("Theoretical", "why the approach works — principles, guarantees, theory"),
    ("Efficiency & Engineering", "compute cost, latency, scalability, deployment"),
    ("Comparative", "how different methods compare — strengths, weaknesses, trade-offs"),
    ("Frontier & Open Problems", "latest advances, unsolved problems, future directions"),
]


def _fallback(topic: str, n: int) -> list[Perspective]:
    out: list[Perspective] = []
    for name, desc in _FALLBACK_LENSES[:n]:
        out.append(
            Perspective(
                name=name,
                description=f"For “{topic}”, focuses on {desc}.",
                initial_questions=[
                    f"What are the core {name.lower()} approaches to {topic}?",
                    f"What recent {name.lower()} advances address {topic}?",
                ],
            )
        )
    return out


def _seed_block(papers: list[Evidence]) -> str:
    if not papers:
        return "(no seed papers)"
    return "\n".join(f"- {p.source_title} ({p.source_year or 'n.d.'})" for p in papers[:8])


def discover_perspectives(state) -> dict:
    topic = state["topic"]
    plan = state.get("research_plan")
    n = max(2, getattr(plan, "perspectives_count", 3) if plan else 3)
    seed = state.get("all_evidence", []) or []

    prompt = (
        f"Topic: {topic}\nNumber of perspectives to propose: {n}\n\n"
        f"Seed papers:\n{_seed_block(seed)}\n\nPropose {n} distinct perspectives."
    )
    res = structured_llm("perspective_discoverer", DiscoveredPerspectives, timeout=180).invoke(
        [("system", _SYSTEM), ("human", prompt)]
    )
    if res and res.perspectives:
        perspectives = res.perspectives[:n]
        # Backfill any missing initial_questions so experts always have a seed question.
        for p in perspectives:
            if not p.initial_questions:
                p.initial_questions = [f"What are the key {p.name} considerations for {topic}?"]
        src = "LLM"
    else:
        perspectives = _fallback(topic, n)
        src = "fallback"
        utils.emit("⚠️", "PerspectiveDiscoverer", "结构化输出失败，使用兜底视角")

    names = ", ".join(p.name for p in perspectives)
    utils.emit("🔎", "PerspectiveDiscoverer", f"发现 {len(perspectives)} 个视角（{src}）：{names}")
    return {
        "perspectives": perspectives,
        "orchestration_log": append_log(
            state, f"[PerspectiveDiscoverer] {len(perspectives)} perspectives ({src}): {names}"
        ),
    }
