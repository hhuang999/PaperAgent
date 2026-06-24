"""v2 SectionWriter — drafts one chapter from its evidence subset (parallel via Send).

One ``SectionWriterState`` subgraph is fanned out per outline chapter. Each writer
sees ONLY its own evidence block (pre-formatted with the GLOBAL [n] numbering) plus
shared context (conversation digest + full reference list), so citations stay
consistent across the parallel writers without any post-hoc renumbering. Uses the
strong model; a single chapter is bounded so 4096 tokens / 240s is plenty.

The worker subgraph returns ONLY ``section_drafts`` — its other keys
(``writer_*``) deliberately do not exist in ``V2MainState``, dodging the
parallel-merge ``InvalidUpdateError`` (the v1.1 ``draft_worker``/``survey_topic``
rule).
"""
from __future__ import annotations

import re

from langgraph.graph import END, START, StateGraph

from .. import utils
from ..graph.state import DraftedSection, SectionWriterState
from ..tools.llm import get_llm, invoke_retry

WRITER_MAX_TOKENS = 4096
_CITE_RE = re.compile(r"\[(\d+)\]")

_SYSTEM = (
    "You are a senior researcher writing ONE chapter of an academic literature survey. "
    "Write clear, accurate, flowing Markdown prose. Cite the provided evidence by its "
    "[n] number — only use [n] numbers that appear in this chapter's evidence block. "
    "Be specific and concrete; never invent papers, numbers, or results. Synthesize "
    "across the evidence rather than listing sources one-by-one. Cover every key point."
)


def _prompt(state: SectionWriterState) -> str:
    outline = state["writer_outline"]
    kp = "\n".join(f"  - {p}" for p in outline.key_points) or "  - (none provided)"
    return (
        f"Survey topic: {state['writer_topic']}\n\n"
        f"=== CHAPTER TO WRITE ===\n"
        f"Title: {outline.title}\n"
        f"Key points to cover:\n{kp}\n\n"
        f"=== THIS CHAPTER'S EVIDENCE (cite by [n]) ===\n{state['writer_evidence_block']}\n\n"
        f"=== SHARED CONTEXT (for cross-reference, do NOT cite ids outside your block) ===\n"
        f"{state['writer_global_context']}\n\n"
        f"Write the chapter now (2-4 paragraphs of synthesis; a small table only if comparing methods)."
    )


def write_section(state: SectionWriterState) -> dict:
    outline = state["writer_outline"]
    resp = invoke_retry(
        lambda: get_llm("section_writer", max_tokens=WRITER_MAX_TOKENS, timeout=240).invoke(
            [("system", _SYSTEM), ("human", _prompt(state))]
        ),
        "section_writer",
    )
    content = (resp.content if resp and resp.content else "") or ""
    if not content:
        utils.emit("⚠️", "SectionWriter", f"章节“{outline.title}”生成空内容")
        content = f"## {outline.title}\n\n(No content generated for this chapter.)"
    # Distinct [n] markers actually used, in numeric order.
    used = sorted({int(m) for m in _CITE_RE.findall(content)})
    citations = [f"[{n}]" for n in used]
    utils.emit("✍️", "SectionWriter", f"章节“{outline.title}”：{len(content.split())} 词，引用 {citations}")
    return {"section_drafts": [DraftedSection(
        title=outline.title,
        content=content.strip(),
        citations=citations,
        word_count=len(content.split()),
    )]}


def build_section_writer_subgraph():
    """One-node subgraph: the per-chapter worker added to the main graph via Send."""
    g = StateGraph(SectionWriterState)
    g.add_node("write_section", write_section)
    g.add_edge(START, "write_section")
    g.add_edge("write_section", END)
    return g.compile()
