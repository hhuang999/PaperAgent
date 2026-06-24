"""Section Worker subgraph — the inner retrieve→read→critique loop.

Each section runs as an isolated subgraph: the Retriever gathers papers, the
Reader extracts structured info, the Critic judges coverage, and if coverage is
insufficient (and rounds remain) it loops back for more. On PASS the Finalizer
emits one ``SectionContent`` into ``completed_sections`` (merged into the parent
``MainState`` via the shared operator.add reducer).
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .. import config, utils
from ..agents.critic import critique
from ..agents.reader import read
from ..agents.retriever import retrieve
from ..graph.state import SectionContent, SectionWorkerState


def finalize(state: SectionWorkerState) -> dict:
    section = state["section_outline"]
    papers = list(state.get("papers", []) or [])
    content = SectionContent(
        title=section.title,
        papers=papers,
        summary="",
        citations=[f"[{i+1}] {p.title}" for i, p in enumerate(papers)],
    )
    utils.emit("📦", "Section", f"章节“{section.title}”完成（{len(papers)} 篇论文）")
    return {"completed_sections": [content]}


def _route_after_critic(state: SectionWorkerState) -> str:
    """Loop back only if the Critic wants more AND rounds remain (hard stop).

    Self-contained: ``rounds`` increments on every NEED_MORE, so even if the
    Critic never force-PASSes this can never loop past ``CRITIC_MAX_ROUNDS``
    supplementary rounds. The int-guard handles a missing/None counter."""
    wants_more = bool(state.get("new_queries"))
    rounds = state.get("revision_count") or 0
    if wants_more and isinstance(rounds, int) and rounds <= config.CRITIC_MAX_ROUNDS:
        return "retrieve"
    return "finalize"


def build_section_subgraph():
    g = StateGraph(SectionWorkerState)
    g.add_node("retrieve", retrieve)
    g.add_node("read", read)
    g.add_node("critique", critique)
    g.add_node("finalize", finalize)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "read")
    g.add_edge("read", "critique")
    g.add_conditional_edges("critique", _route_after_critic, ["retrieve", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()
