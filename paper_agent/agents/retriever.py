"""Retriever Agent — gather candidate papers for one section via Semantic Scholar.

Runs each of the section's search queries, dedups by paper id, and ranks by a
blend of citation count, recency, and whether an abstract is available. Already-
kept papers from prior rounds are PINNED at the front (their Reader extractions
must not be discarded); only newly fetched papers compete for the remaining
slots. Robust to S2 failures: empty results just yield fewer papers.
"""
from __future__ import annotations

import datetime
import math
import re

from .. import config, utils
from ..graph.state import PaperInfo, SectionWorkerState
from ..tools import semantic_scholar as s2
from ..tools import tavily_search


def _norm_title(t: str | None) -> str:
    """Normalized title for cross-source dedup (Tavily often returns the same
    paper via several URLs — blog, project page, arXiv — which we fold into one)."""
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


_ACADEMIC_VENUES = (
    "arxiv", "openreview", "aclanthology", "semanticscholar", "acm.org", "dl.acm",
    "ieee", "springer", "mlr.press", "proceedings.mlr", "thecvf.com", "openaccess",
    "papers.nips", "jmlr", "pmc.ncbi", "ncbi.nlm.nih", "biorxiv", "nature.com",
    "sciencedirect", "wiley.com", "mdpi.com", "aps.org", "proceedings.mlr.press",
)


def _score(p: PaperInfo) -> float:
    """Higher = more relevant to keep. Favors cited, recent, abstract-bearing,
    academically-sourced papers. A missing year is treated neutrally."""
    cites = p.citation_count or 0
    if p.year is None:
        recency_term = 0.0
    else:
        recency = max(0, datetime.date.today().year - p.year)
        recency_term = max(0.0, 3.0 - 0.3 * recency)
    venue = (p.venue or "").lower()
    academic = any(a in venue for a in _ACADEMIC_VENUES)
    return (
        math.log1p(cites)
        + recency_term
        + (1.5 if p.has_abstract else 0.0)
        + (2.0 if academic else 0.0)   # prefer real paper repositories over blogs
    )


def retrieve(state: SectionWorkerState) -> dict:
    section = state["section_outline"]
    queries = state.get("new_queries") or section.search_queries

    # Pin papers already gathered (preserves Reader extractions); only NEW ids fetch.
    existing: list[PaperInfo] = list(state.get("papers", []) or [])
    have = {p.paper_id for p in existing}
    seen_titles = {_norm_title(p.title) for p in existing}
    fetched: dict[str, PaperInfo] = {}
    for q in queries:
        before = len(fetched)
        for d in tavily_search.search_papers(q, max_results=config.S2_SEARCH_LIMIT):
            pid = d.get("paperId")
            nt = _norm_title(d.get("title"))
            if not pid or pid in have or pid in fetched:
                continue
            if nt and nt in seen_titles:    # same paper, different source URL
                continue
            seen_titles.add(nt)
            fetched[pid] = s2.dict_to_paper_info(d)
        utils.debug("🔎", "Retriever", f"[{section.title}] query “{q}” → +{len(fetched) - before} new")

    # Existing papers keep their slots; new papers compete only for the remainder.
    max_keep = config.PAPERS_PER_SECTION[1]
    remaining = max(0, max_keep - len(existing))
    ranked_new = sorted(fetched.values(), key=_score, reverse=True)
    kept = existing + ranked_new[:remaining]

    utils.emit(
        "🔍", "Retriever",
        f"章节“{section.title}”：本轮新增 {len(fetched)} 篇，累计 {len(kept)} 篇",
    )
    return {"papers": kept, "new_queries": []}   # revision_count owned solely by the Critic
