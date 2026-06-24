"""Reader Agent — extract Problem / Method / Contribution / Limitation per paper.

Papers WITH a real abstract are batched (chunks of 6) through the lightweight
model with structured output. Papers WITHOUT an abstract get a best-effort Tavily
lookup used ONLY as a local low-confidence extraction hint — it is never written
back to ``PaperInfo.abstract`` (which would contaminate extraction and skew the
Retriever's abstract-based ranking in later rounds). If both fail, the structured
fields stay None and the Writer falls back to the title.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import utils
from ..graph.state import PaperInfo, SectionWorkerState
from ..tools import tavily_search
from ..tools.llm import structured_llm

CHUNK = 6


class ReaderExtraction(BaseModel):
    paper_id: str
    problem: str | None = Field(description="the problem the paper addresses")
    method: str | None = Field(description="core method / approach")
    contribution: str | None = Field(description="main contribution")
    limitation: str | None = Field(description="stated or evident limitation")


class ReaderBatch(BaseModel):
    extractions: list[ReaderExtraction]


_SYSTEM = (
    "You read paper abstracts and extract a structured summary for each. "
    "For every paper give: problem (what it tackles), method (core approach), "
    "contribution (main result/advance), limitation (stated or evident weakness). "
    "One or two crisp sentences each. If the abstract truly does not reveal a field, "
    "set that field to null rather than guessing. Return exactly one entry per provided id."
)

_SYSTEM_LIGHT = (
    "You skim paper abstracts for a brief background section. For each paper extract ONLY "
    "the main contribution (one crisp sentence) and set problem/method/limitation to null. "
    "Return exactly one entry per provided id."
)


def _norm(pid: str) -> str:
    """Canonical id for robust LLM-echoed-id matching."""
    return str(pid).strip().strip("[]#() ").lower()


def _tavily_hint(p: PaperInfo) -> str | None:
    """Best-effort web summary for a bare title. Returns None on failure/empty
    (so transient failures are not cached as success)."""
    if p.has_abstract:
        return None
    results = tavily_search.search(f"{p.title} {' '.join(p.authors[:1])} abstract")
    if results:
        snippet = (results[0].get("content") or "").strip()
        if snippet:
            return f"[web-derived, low confidence] {snippet[:1200]}"
    return None


def _extract_batch(
    papers: list[PaperInfo], texts: dict[str, str], light: bool = False
) -> dict[str, ReaderExtraction]:
    if not papers:
        return {}
    catalog = "\n\n".join(
        f"[{p.paper_id}] {p.title}\nAbstract: {texts.get(p.paper_id) or '(none)'}"
        for p in papers
    )
    if light:
        prompt = (
            "For EACH paper give ONLY a one-sentence contribution; set "
            f"problem/method/limitation to null.\n\n{catalog}"
        )
    else:
        prompt = (
            "Extract structured info for EACH paper below (use the bracketed id verbatim). "
            f"Return one ReaderExtraction per paper id.\n\n{catalog}"
        )
    batch = structured_llm("reader", ReaderBatch).invoke(
        [("system", _SYSTEM_LIGHT if light else _SYSTEM), ("human", prompt)]
    )
    if not batch or not batch.extractions:
        return {}
    by_id = {_norm(e.paper_id): e for e in batch.extractions}
    if len(by_id) < len(papers):
        missing = [p.paper_id for p in papers if _norm(p.paper_id) not in by_id]
        utils.debug("⚠️", "Reader", f"模型遗漏 {len(missing)} 篇的提取: {missing}")
    return by_id


def read(state: SectionWorkerState) -> dict:
    papers: list[PaperInfo] = state.get("papers", []) or []
    section = state["section_outline"]
    section_title = section.title

    # v1.1 light mode (gated): simple sections extract contribution-only and skip
    # the extra web lookups for bare titles (fewer Tavily calls, cheaper model use).
    adaptive = bool(state.get("adaptive"))
    light = adaptive and section.difficulty == "simple"

    # Build a LOCAL extraction-text map. Real abstracts are authoritative; bare
    # titles may borrow a low-confidence Tavily hint. Never mutate p.abstract.
    texts: dict[str, str] = {}
    for p in papers:
        if p.has_abstract:
            texts[p.paper_id] = p.abstract
        elif not light:
            hint = _tavily_hint(p)
            if hint:
                texts[p.paper_id] = hint
    extractable = [p for p in papers if p.paper_id in texts]

    by_id: dict[str, ReaderExtraction] = {}
    done = 0
    for i in range(0, len(extractable), CHUNK):
        chunk = extractable[i : i + CHUNK]
        by_id.update(_extract_batch(chunk, texts, light=light))
        done += len(chunk)
        utils.debug("📖", "Reader", f"[{section_title}] extracted {done}/{len(extractable)}")

    for p in papers:
        ext = by_id.get(_norm(p.paper_id))
        if ext:
            p.problem, p.method = ext.problem, ext.method
            p.contribution, p.limitation = ext.contribution, ext.limitation

    n_ext = sum(1 for p in papers if p.method or (light and p.contribution))
    mode = "（轻量·仅贡献）" if light else ""
    utils.emit("📖", "Reader", f"章节“{section_title}”：已提取 {n_ext}/{len(papers)} 篇论文的结构化信息{mode}")
    return {"papers": papers}
