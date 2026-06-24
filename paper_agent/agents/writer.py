"""Writer Agent — synthesise all sections into a structured Markdown survey report.

Consumes ``completed_sections`` (each with gathered papers + Reader extractions)
and the seed paper, then writes a cohesive report: overview, per-section prose,
a methods-comparison table, a timeline, a research-gaps summary, and a reference
list. In-text [n] numbers and the reference list share ONE global numbering
scheme so citations always resolve. Uses the strong model with a large window.
"""
from __future__ import annotations

from .. import utils
from ..graph.state import MainState, SectionContent
from ..tools.llm import get_llm, invoke_retry

WRITER_MAX_TOKENS = 8192


def _section_brief(sec: SectionContent, offset: int) -> str:
    """Material for one section. ``offset`` is the global index of its first paper,
    kept in lockstep with ``_references`` so in-text [n] == reference list [n]."""
    lines = [f"## {sec.title}"]
    for i, p in enumerate(sec.papers, offset):
        lines.append(
            f"[{i}] {p.title} ({p.year}) — cites: {p.citation_count}\n"
            f"    Problem: {p.problem or 'n/a'}\n"
            f"    Method: {p.method or 'n/a'}\n"
            f"    Contribution: {p.contribution or 'n/a'}\n"
            f"    Limitation: {p.limitation or 'n/a'}"
        )
    return "\n".join(lines)


def _references(sections: list[SectionContent]) -> str:
    n = 0
    out = []
    for sec in sections:
        for p in sec.papers:
            n += 1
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
            out.append(ref)
    return "\n".join(out)


_SYSTEM = (
    "You are a senior researcher writing a clear, accurate literature-survey report "
    "for a newcomer to the field. Write flowing Markdown. Cite papers by their [n] "
    "number. Be specific and concrete; never invent papers or results not provided. "
    "Synthesize across papers rather than listing them one-by-one."
)

_INSTRUCTIONS = (
    "Write a complete survey report in Markdown with these parts:\n"
    "1. `# <Topic>` title + a 2-3 paragraph overview grounded in the seed paper.\n"
    "2. One `##` section per provided section, each 2-4 paragraphs synthesizing its papers.\n"
    "3. A `## 方法对比` (Methods Comparison) Markdown TABLE: columns "
    "Method | Key Idea | Strength | Limitation, one row per representative paper.\n"
    "4. A `## 研究时间线` (Timeline) list of landmark works ordered by year.\n"
    "5. A `## 研究空白与未来方向` (Gaps & Future Directions) section.\n"
    "6. A `## 参考文献` (References) section using the provided reference list verbatim.\n"
)


def write(state: MainState) -> dict:
    # Drop empty sections so the model isn't pressured to fabricate content.
    sections: list[SectionContent] = [s for s in (state.get("completed_sections", []) or []) if s.papers]
    seed = state["seed_paper"]
    topic = state.get("topic") or seed.title

    parts, offset = [], 1
    for s in sections:
        parts.append(_section_brief(s, offset))
        offset += len(s.papers)
    body = "\n\n".join(parts)
    refs = _references(sections)
    prompt = (
        f"Topic: {topic}\nSeed paper: {seed.title} ({seed.year})\n"
        f"Seed abstract: {seed.abstract or 'n/a'}\n\n"
        f"=== SECTION MATERIALS ===\n{body}\n\n"
        f"=== REFERENCE LIST (use verbatim) ===\n{refs}\n\n{_INSTRUCTIONS}"
    )

    utils.emit("✍️", "Writer", "正在整合所有章节，生成最终调研报告...")
    # Long report + reasoning model: needs a generous timeout (default 90s is too short).
    resp = invoke_retry(
        lambda: get_llm("writer", max_tokens=WRITER_MAX_TOKENS, timeout=300).invoke(
            [("system", _SYSTEM), ("human", prompt)]
        ),
        "writer",
    )

    content = (resp.content if resp and resp.content else "") or ""
    if not content:
        utils.emit("⚠️", "Writer", "模型返回空内容（可能命中 token 上限或仅输出推理）")
    else:
        meta = getattr(resp, "response_metadata", {}) or {}
        if meta.get("finish_reason") == "length":
            utils.emit("⚠️", "Writer", "生成可能被 max_tokens 截断（finish_reason=length）")
        utils.emit("✅", "Writer", "报告生成完成")
    return {"final_report": content}
