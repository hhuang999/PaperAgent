"""v2 OutlineGenerator — turn the mind map into a 5-8 chapter outline.

Reads the reorganized mind map (the conceptual structure), the conversation digest
(the synthesized findings), and the flat evidence store (the citation material),
and emits ``OutlineSection`` items. Each chapter points at a slice of the evidence
via ``relevant_evidence_ids`` (1-based indices into ``all_evidence``) so the parallel
SectionWriters each get exactly the material their subtree owns.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import utils
from ..graph.state import Evidence, MindMapNode, OutlineSection
from ..graph.v2_common import append_log, conversation_digest
from ..mind_map import mind_map as mm
from ..tools.llm import structured_llm


class OutlineList(BaseModel):
    sections: list[OutlineSection] = Field(default_factory=list)


_SYSTEM = (
    "You are planning the structure of an academic literature survey derived from a "
    "completed multi-perspective investigation.\n"
    "Given the topic, the MIND MAP (the conceptual structure that emerged), the "
    "CONVERSATION DIGEST (key synthesized findings), and a numbered EVIDENCE LIST, "
    "produce a coherent 5-8 chapter outline.\n"
    "For EACH chapter return:\n"
    "  - title: a clear section heading;\n"
    "  - key_points: 3-5 bullet strings the chapter must cover;\n"
    "  - relevant_evidence_ids: the 1-based [n] numbers from the EVIDENCE LIST that "
    "support this chapter (only valid ids; every chapter needs at least one unless the "
    "evidence list is empty).\n"
    "Chapters should flow logically (introduction → methods → comparison → trends → "
    "gaps). Cover the whole topic; avoid near-duplicate chapters. Do not invent ids."
)


def _evidence_index_block(all_evidence: list[Evidence]) -> str:
    if not all_evidence:
        return "(no evidence collected)"
    return "\n".join(
        f"[{i}] {e.source_title} ({e.source_year or 'n.d.'})"
        for i, e in enumerate(all_evidence, 1)
    )


def _fallback_outline(root: MindMapNode | None, all_evidence: list[Evidence]) -> list[OutlineSection]:
    """Derive chapters from the mind map's top-level concepts if the LLM fails."""
    if not root or not root.children:
        return [OutlineSection(title="Overview", key_points=["Survey the topic"], relevant_evidence_ids=list(range(1, len(all_evidence) + 1)))]
    sections: list[OutlineSection] = []
    for child in root.children[:7]:
        sub_evidence = mm.subtree_evidence(child)
        ids = [mm.index_of(e, all_evidence) + 1 for e in sub_evidence if mm.index_of(e, all_evidence) is not None]
        sections.append(
            OutlineSection(
                title=child.concept.title(),
                key_points=[f"Cover {child.concept} and its sub-aspects."],
                relevant_evidence_ids=ids,
            )
        )
    return sections or [OutlineSection(title="Overview", key_points=[], relevant_evidence_ids=[])]


def _sanitize(sections: list[OutlineSection], n_evidence: int) -> list[OutlineSection]:
    """Clamp each section's evidence ids to the valid 1..N range; drop dups/invalid."""
    cleaned: list[OutlineSection] = []
    for s in sections:
        valid: list[int] = []
        seen: set[int] = set()
        for one_based in s.relevant_evidence_ids or []:
            if isinstance(one_based, int) and 1 <= one_based <= n_evidence and one_based not in seen:
                seen.add(one_based)
                valid.append(one_based)
        s.relevant_evidence_ids = valid
        if not s.key_points:
            s.key_points = [f"Survey {s.title}"]
        cleaned.append(s)
    return cleaned


def generate_outline(state) -> dict:
    topic = state["topic"]
    root = state.get("mind_map")
    all_evidence = state.get("all_evidence", []) or []
    n = len(all_evidence)

    concepts = "\n".join(mm.collect_concepts(root)) if root else "(empty mind map)"
    digest = conversation_digest(state)
    prompt = (
        f"Topic: {topic}\n\n"
        f"=== MIND MAP (concept · evidence count) ===\n{concepts}\n\n"
        f"=== KEY FINDINGS (conversation digest) ===\n{digest}\n\n"
        f"=== EVIDENCE LIST (cite by these [n] numbers) ===\n{_evidence_index_block(all_evidence)}\n\n"
        f"Produce a 5-8 chapter survey outline."
    )
    res = structured_llm("outline_generator", OutlineList, timeout=180).invoke(
        [("system", _SYSTEM), ("human", prompt)]
    )
    if res and res.sections:
        sections = _sanitize(res.sections[:8], n)
        src = "LLM"
    else:
        sections = _fallback_outline(root, all_evidence)
        src = "fallback"
        utils.emit("⚠️", "OutlineGenerator", "结构化输出失败，使用思维导图兜底大纲")
    # Drop chapters that ended up with zero evidence when evidence exists.
    if n:
        sections = [s for s in sections if s.relevant_evidence_ids] or sections

    utils.emit("📐", "OutlineGenerator", f"生成 {len(sections)} 章大纲（{src}）")
    return {
        "outline": sections,
        "orchestration_log": append_log(
            state,
            f"[OutlineGenerator] {len(sections)} chapters ({src}): "
            + "; ".join(f"{s.title}({len(s.relevant_evidence_ids)})" for s in sections),
        ),
    }
