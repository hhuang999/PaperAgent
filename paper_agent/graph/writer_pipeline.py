"""3-stage Writer pipeline (v1.1) — sort → Draft → Consistency → Polish.

Stage 0 ``sort_sections``: order sections by the Planner's outline and assign
GLOBALLY deduped citation numbers (one paper shared across sections ⇒ one [n]),
then build the global reference list. (Cannot reuse the ``operator.add``
``completed_sections`` channel for the reordered list, so it is written to the
plain ``ordered_sections`` channel — a single writer, no reducer.)

Stage 1 ``draft_worker``: each section drafted in parallel via Send (much shorter
per-call prompts than v1.0's single giant Writer call → no timeout). Stage 2
``consistency_check`` (agents/consistency.py): a ConsistencyAgent reviews all drafts
together — ArchiDocGen's PolishAgent analogue. Stage 3 ``polish``: apply the fixes
and add overview / comparison table / timeline / gaps / references → final report.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .. import utils
from ..agents.consistency import check_consistency
from ..graph.state import DraftWorkerState, MainState, PaperInfo, SectionContent, SectionDraft
from ..tools.llm import get_llm, invoke_retry

DRAFT_MAX_TOKENS = 2048
POLISH_MAX_TOKENS = 8192


# --------------------------------------------------------------------------- #
# Stage 0 — order sections + global, deduped citation numbering
# --------------------------------------------------------------------------- #
def _outline_order(outline, completed: list[SectionContent]) -> list[SectionContent]:
    """Sections in the Planner's order (matched by title); any extras appended."""
    by_title = {s.title.strip().lower(): s for s in completed}
    ordered = [
        by_title[t.title.strip().lower()]
        for t in outline
        if t.title.strip().lower() in by_title
    ]
    seen = {s.title for s in ordered}
    ordered += [s for s in completed if s.title not in seen]
    return ordered


def _format_reference(p: PaperInfo, n: int) -> str:
    if p.authors:
        auth = ", ".join(p.authors[:3])
        if len(p.authors) > 3:
            auth += " et al."
        ref = f"[{n}] {auth} ({p.year or 'n.d.'}). {p.title}."
    else:
        ref = f"[{n}] {p.title} ({p.year or 'n.d.'})."   # web-sourced, no author meta
    if p.venue:
        ref += f" {p.venue}."
    if p.url:
        ref += f" {p.url}"
    return ref


def sort_sections(state: MainState) -> dict:
    completed: list[SectionContent] = list(state.get("completed_sections", []) or [])
    outline = state.get("outline", []) or []
    if outline:
        completed = _outline_order(outline, completed)

    # Global, deduped citation numbering keyed by paper_id (first occurrence wins).
    num: dict[str, int] = {}
    order: list[str] = []          # paper_ids in assignment order
    by_id: dict[str, PaperInfo] = {}
    for sec in completed:
        for p in sec.papers:
            by_id[p.paper_id] = p
            if p.paper_id not in num:
                num[p.paper_id] = len(num) + 1
                order.append(p.paper_id)

    # Rewrite each section's citations to its global numbers (in-text [n] == ref [n]).
    for sec in completed:
        sec.citations = [f"[{num[p.paper_id]}] {p.title}" for p in sec.papers]

    refs = "\n".join(_format_reference(by_id[pid], num[pid]) for pid in order)
    utils.emit(
        "🗂️", "Writer",
        f"归约 {len(completed)} 章节 → 全局引用 {len(num)} 篇（跨章节去重）",
    )
    return {"ordered_sections": completed, "global_references": refs}


def fan_out_drafts(state: MainState):
    """Stage-1 fan-out: one draft_worker per section that actually has papers.
    If no section is draftable, skip straight to the consistency stage."""
    ordered = [s for s in (state.get("ordered_sections", []) or []) if s.papers]
    if not ordered:
        return ["consistency_check"]
    seed = state.get("seed_paper")
    return [
        Send(
            "draft_worker",
            {
                "section": s,
                "survey_topic": state.get("topic", ""),
                "seed_title": seed.title if seed else "",
                "seed_year": seed.year if seed else None,
            },
        )
        for s in ordered
    ]


# --------------------------------------------------------------------------- #
# Stage 1 — per-section draft (parallel)
# --------------------------------------------------------------------------- #
_DRAFT_SYSTEM = (
    "You are a senior researcher drafting ONE section of a literature survey. Write "
    "flowing academic Markdown, 300-500 words, synthesizing across the provided papers "
    "(do not merely list them). Cite each paper by its [n] number exactly as given. Be "
    "specific and concrete; never invent papers or results. If cross-check notes are "
    "provided, weave the disagreements / open questions in honestly rather than hiding them."
)


def draft_section(state: DraftWorkerState) -> dict:
    section: SectionContent = state["section"]
    topic = state.get("survey_topic", "")
    seed_title = state.get("seed_title", "")

    lines = [f"## {section.title}", f"(Survey topic: {topic}; seed: {seed_title})"]
    if section.cross_check:
        lines.append(f"Cross-check notes to weave in: {section.cross_check}")
    for p, cite in zip(section.papers, section.citations):
        lines.append(
            f"{cite} ({p.year})\n"
            f"    Problem: {p.problem or 'n/a'}\n"
            f"    Method: {p.method or 'n/a'}\n"
            f"    Contribution: {p.contribution or 'n/a'}\n"
            f"    Limitation: {p.limitation or 'n/a'}"
        )
    prompt = "Draft this survey section (300-500 words, cite as [n]):\n\n" + "\n".join(lines)

    utils.emit("✍️", "Drafter", f"起草章节“{section.title}”（{len(section.papers)} 篇）")
    resp = invoke_retry(
        lambda: get_llm("drafter", max_tokens=DRAFT_MAX_TOKENS, timeout=180).invoke(
            [("system", _DRAFT_SYSTEM), ("human", prompt)]
        ),
        "drafter",
    )
    text = (resp.content if resp and resp.content else "") or ""
    if not text:
        utils.emit("⚠️", "Drafter", f"章节“{section.title}”草稿为空（可能仅输出推理）")
    return {"section_drafts": [SectionDraft(title=section.title, text=text, papers=section.papers)]}


def build_draft_subgraph():
    g = StateGraph(DraftWorkerState)
    g.add_node("draft", draft_section)
    g.add_edge(START, "draft")
    g.add_edge("draft", END)
    return g.compile()


# --------------------------------------------------------------------------- #
# Stage 3 — polish + assemble
# --------------------------------------------------------------------------- #
_POLISH_SYSTEM = (
    "You are a senior researcher assembling the final literature-survey report from "
    "per-section drafts. Write clean Markdown. Apply the provided consistency fixes. "
    "Preserve each section's [n] citations — they all share ONE global numbering scheme. "
    "Add a cohesive overview, a methods-comparison table, a timeline, and a gaps/future-"
    "directions section. Do not invent papers; use the provided reference list verbatim."
)

_POLISH_INSTRUCTIONS = (
    "Produce the final survey report in Markdown with these parts:\n"
    "1. `# <Topic>` title + a 2-3 paragraph overview grounded in the seed paper.\n"
    "2. The provided section drafts (apply the consistency fixes; keep [n] citations).\n"
    "3. A `## 方法对比` (Methods Comparison) TABLE: Method | Key Idea | Strength | "
    "Limitation, one row per representative paper.\n"
    "4. A `## 研究时间线` (Timeline) list of landmark works ordered by year.\n"
    "5. A `## 研究空白与未来方向` (Gaps & Future Directions) section.\n"
    "6. A `## 参考文献` (References) section using the provided reference list verbatim.\n"
)


def polish(state: MainState) -> dict:
    drafts = state.get("section_drafts", []) or []
    refs = state.get("global_references", "") or ""
    issues = state.get("consistency_issues", "") or ""
    seed = state.get("seed_paper")
    topic = state.get("topic") or (seed.title if seed else "")

    body = "\n\n".join(f"## {d.title}\n{d.text}" for d in drafts) if drafts else "(no section drafts)"
    prompt = (
        f"Topic: {topic}\nSeed paper: {seed.title if seed else ''} ({seed.year if seed else ''})\n"
        f"Seed abstract: {(seed.abstract if seed else '') or 'n/a'}\n\n"
        f"=== SECTION DRAFTS ===\n{body}\n\n"
        + (f"=== CONSISTENCY FIXES TO APPLY ===\n{issues}\n\n" if issues else "")
        + f"=== REFERENCE LIST (use verbatim) ===\n{refs}\n\n{_POLISH_INSTRUCTIONS}"
    )

    utils.emit("✨", "Polish", "整合章节草稿 + 一致性修正，生成最终报告...")
    resp = invoke_retry(
        lambda: get_llm("writer", max_tokens=POLISH_MAX_TOKENS, timeout=300).invoke(
            [("system", _POLISH_SYSTEM), ("human", prompt)]
        ),
        "writer",
    )
    content = (resp.content if resp and resp.content else "") or ""
    if not content:
        utils.emit("⚠️", "Polish", "模型返回空内容（可能命中 token 上限或仅输出推理）")
    else:
        meta = getattr(resp, "response_metadata", {}) or {}
        if meta.get("finish_reason") == "length":
            utils.emit("⚠️", "Polish", "生成可能被 max_tokens 截断（finish_reason=length）")
        utils.emit("✅", "Polish", "报告生成完成")
    return {"final_report": content}
