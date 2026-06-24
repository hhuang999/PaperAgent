"""v2 Retriever — a non-LLM tool that turns one query into ranked ``Evidence``.

v2 has no separate Reader-extraction step (unlike v1.1): experts reason directly
over snippets, so retrieval maps straight to ``Evidence`` (content = abstract /
snippet). It reuses v1.1's Tavily backend and its ranking heuristics
(``_score`` / ``_norm_title`` / ``_ACADEMIC_VENUES`` from ``agents.retriever``),
so academic venues and cited/recent/abstract-bearing sources still win.

Tavily is PRIMARY (it has a working key and broad coverage); Semantic Scholar's
anonymous pool hard-429s from this network, so S2 is not on the default path.
"""
from __future__ import annotations

from .. import config, utils
from ..graph.state import Evidence, PaperInfo
from ..tools import semantic_scholar as s2
from ..tools import tavily_search
from .retriever import _norm_title, _score  # reuse v1.1 ranking verbatim


def paper_to_evidence(p: PaperInfo, question: str) -> Evidence:
    """Map a ranked ``PaperInfo`` to a v2 ``Evidence`` tagged with its source question."""
    authors: str | None = None
    if p.authors:
        authors = ", ".join(p.authors[:3])
        if len(p.authors) > 3:
            authors += " et al."
    return Evidence(
        content=(p.abstract or p.title or "").strip(),
        source_title=(p.title or "(untitled)").strip(),
        source_authors=authors,
        source_year=p.year,
        source_url=p.url,
        citation_count=p.citation_count,
        question_that_led_to_it=(question or "").strip(),
    )


def retrieve_evidence(query: str, question: str = "", n: int | None = None) -> list[Evidence]:
    """Run one Tavily query and return up to ``n`` deduped, ranked ``Evidence`` items.

    Empty/whitespace queries and Tavily failures (budget exhausted, network) both
    yield ``[]`` — callers branch on truthiness rather than try/except."""
    if not query or not query.strip():
        return []
    n = n or config.V2_ORCHESTRATION["max_evidence_per_query"]
    raw = tavily_search.search_papers(query, max_results=max(n, 5))
    if not raw:
        return []

    seen_titles: set[str] = set()
    scored: list[tuple[float, PaperInfo]] = []
    for d in raw:
        nt = _norm_title(d.get("title"))
        if nt and nt in seen_titles:        # same paper, different source URL
            continue
        seen_titles.add(nt)
        try:
            p = s2.dict_to_paper_info(d)
        except Exception:  # noqa: BLE001 — skip malformed rows, keep going
            continue
        scored.append((_score(p), p))

    scored.sort(key=lambda x: x[0], reverse=True)
    out = [paper_to_evidence(p, question) for _, p in scored[:n]]
    utils.debug("🔎", "Retriever", f"query “{query[:60]}” → {len(raw)} raw, {len(out)} kept")
    return out
