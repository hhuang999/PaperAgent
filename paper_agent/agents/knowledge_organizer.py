"""v2 KnowledgeOrganizer — files evidence into the dynamic mind map (Co-STORM).

Two roles:
  * ``route`` — used each conversation turn by the ``update_mind_map`` node. Given a
    new piece of evidence and the current concept outline, the light model decides
    which 1-3 level concept path to file it under (reusing existing concepts when
    they fit, creating a new sub-concept only when nothing fits). This is what makes
    the mind map GROW organically as the conversation proceeds.
  * ``organize`` — the post-conversation node. A final pure-logic reorganization
    (``merge_siblings`` + ``update_saturation``) that folds duplicate concept nodes
    and refreshes per-node adequacy. Kept LLM-free for the v2 first version, per the
    spec ("reorganize as an enhancement").
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import utils
from ..graph.state import Evidence
from ..graph.v2_common import append_log
from ..mind_map import mind_map as mm
from ..tools.llm import structured_llm


class FilingDecision(BaseModel):
    concept_path: list[str] = Field(
        default_factory=list,
        description="1-3 concept names, root→leaf, where this evidence belongs",
    )


_SYSTEM = (
    "You organize a dynamic knowledge graph (Co-STORM-style mind map). Given one "
    "piece of evidence and the concepts already in the map, decide WHERE to file it.\n"
    "Rules:\n"
    "  - Prefer reusing an EXISTING concept (or existing parent → new leaf) when it fits.\n"
    "  - Only introduce a brand-new top-level concept if nothing existing fits.\n"
    "  - Return a path of 1-3 short concept names, most general → most specific.\n"
    "  - Concept names are lowercase noun phrases (e.g. ['Methods', 'process reward models'])."
)


def route(evidence: Evidence, concepts_outline: list[str], topic: str, fallback_leaf: str = "General") -> list[str]:
    """Return the concept path to file ``evidence`` under (non-empty)."""
    outline = "\n".join(concepts_outline) if concepts_outline else "(empty mind map)"
    snip = (evidence.content or "")[:400].replace("\n", " ")
    prompt = (
        f"Topic: {topic}\n\n"
        f"=== EXISTING MIND MAP CONCEPTS ===\n{outline}\n\n"
        f"=== EVIDENCE TO FILE ===\n"
        f"Title: {evidence.source_title}\n"
        f"Source: {evidence.source_authors or 'unknown'} ({evidence.source_year or 'n.d.'})\n"
        f"Content: {snip}\n\n"
        f"Where should this be filed? Return the concept path."
    )
    res = structured_llm("knowledge_organizer", FilingDecision, timeout=150).invoke(
        [("system", _SYSTEM), ("human", prompt)]
    )
    path = [c.strip() for c in (res.concept_path if res else []) if c and c.strip()]
    if not path:
        path = [fallback_leaf]
    return path


def organize(state) -> dict:
    """Post-conversation: fold duplicate concept nodes and refresh saturation."""
    root = state.get("mind_map")
    all_ev = state.get("all_evidence", []) or []
    before = mm.count_nodes(root) if root else 0
    if root:
        mm.merge_siblings(root)
        mm.update_saturation(root)
    after = mm.count_nodes(root) if root else 0
    utils.emit("🧩", "KnowledgeOrganizer", f"整理思维导图：{before}→{after} 节点，{len(all_ev)} 条证据")
    return {
        "mind_map": root,
        "orchestration_log": append_log(
            state,
            f"[KnowledgeOrganizer] reorganized mind map: {before}→{after} concept nodes, "
            f"{len(all_ev)} evidence items filed",
        ),
    }
