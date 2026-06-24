"""Section Worker subgraph (v1.1) — adaptive retrieve→read→critique with difficulty routing.

Each section runs an isolated subgraph whose path depends on its ``difficulty``:

  START → retrieve → read →(route_after_read)→ … → finalize → END

  • simple : retrieve → read(light) → finalize            (skip Critic entirely)
  • medium : retrieve → read → critique_adaptive →(loop)→ finalize
  • hard   : retrieve → read → critique_adaptive →(loop)→ crosscheck → finalize

The Critic loop is bounded AND coverage-driven: it continues only while
``coverage_score < COVERAGE_THRESHOLD`` AND the difficulty's round budget remains
AND there are fresh supplementary queries. ``finalize`` emits one ``SectionContent``
(plus the section's papers into ``shared_paper_pool`` for later waves).
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .. import config, utils
from ..agents.critic import critique_adaptive
from ..agents.crosscheck import crosscheck
from ..agents.reader import read
from ..agents.retriever import retrieve
from ..graph.state import SectionContent, SectionWorkerState


def finalize_v11(state: SectionWorkerState) -> dict:
    section = state["section_outline"]
    papers = list(state.get("papers", []) or [])
    cross = state.get("cross_check", "") or ""
    content = SectionContent(
        title=section.title,
        papers=papers,
        summary="",
        # Local numbering here; sort_sections rewrites these to GLOBAL numbers
        # (deduped across sections) before the Writer drafts.
        citations=[f"[{i + 1}] {p.title}" for i, p in enumerate(papers)],
        cross_check=cross,
        difficulty=section.difficulty,
    )
    utils.emit(
        "📦", "Section",
        f"章节“{section.title}”完成（{len(papers)} 篇，难度 {section.difficulty}"
        + ("，含交叉验证" if cross else "") + "）",
    )
    # D7 invariant: return ONLY these two keys (both have operator.add reducers and
    # exist in MainState); never leak adaptive/shared_context/etc. back to the parent.
    return {"completed_sections": [content], "shared_paper_pool": papers}


def _route_after_read(state: SectionWorkerState) -> str:
    """simple sections skip the Critic entirely (0 rounds by policy)."""
    if state["section_outline"].difficulty == "simple":
        return "finalize"
    return "critique"


def _route_after_critic(state: SectionWorkerState) -> str:
    """Coverage-driven loop, then difficulty-tailored exit.

    Continue retrieving only when coverage is still low AND the difficulty's round
    budget remains AND the Critic supplied fresh queries. Otherwise: hard sections
    cross-check first, the rest finalize directly.

    NB: the budget is INCLUSIVE (``<=``). ``revision_count`` is bumped inside
    ``critique_adaptive`` on every low-coverage verdict *before* this routing
    fires, so ``rounds`` already counts the round just critiqued. With ``<=`` a
    difficulty gets exactly ``DIFFICULTY_MAX_ITER`` supplementary retrieves
    (medium=1, hard=3); a strict ``<`` would silently short-change it by one."""
    difficulty = state["section_outline"].difficulty
    coverage = state.get("coverage_score", 1.0)
    rounds = state.get("revision_count") or 0
    max_iter = config.DIFFICULTY_MAX_ITER.get(difficulty, 1)
    need_more = coverage < config.COVERAGE_THRESHOLD
    can_retrieve = rounds <= max_iter and bool(state.get("new_queries"))
    if need_more and can_retrieve:
        return "retrieve"
    return "crosscheck" if difficulty == "hard" else "finalize"


def build_section_subgraph_v11():
    g = StateGraph(SectionWorkerState)
    g.add_node("retrieve", retrieve)
    g.add_node("read", read)
    g.add_node("critique", critique_adaptive)
    g.add_node("crosscheck", crosscheck)
    g.add_node("finalize", finalize_v11)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "read")
    g.add_conditional_edges("read", _route_after_read, ["critique", "finalize"])
    g.add_conditional_edges("critique", _route_after_critic, ["retrieve", "crosscheck", "finalize"])
    g.add_edge("crosscheck", "finalize")
    g.add_edge("finalize", END)
    return g.compile()
