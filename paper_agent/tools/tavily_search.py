"""Tavily web search — backup only.

Used when Semantic Scholar returns a paper with no abstract, to recover a
readable summary from the open web. Capped at ``TAVILY_MAX_CALLS`` real calls
(the counter advances only on an actual network attempt, never on a cache hit).
Failures return None so they are not cached as success.
"""
from __future__ import annotations

import hashlib
import re
import threading
from typing import Any
from urllib.parse import urlparse

from .. import config
from . import cache

_call_count = 0
_lock = threading.Lock()


def remaining() -> int:
    with _lock:
        return max(0, config.TAVILY_MAX_CALLS - _call_count)


def search(query: str, max_results: int = 3, exclude_domains: list[str] | None = None) -> list[dict[str, Any]]:
    """Return [{'title','url','content'}]. None-equivalent miss on failure/exhaustion."""
    exclude = tuple(exclude_domains) if exclude_domains else ()

    def _do() -> list[dict[str, Any]] | None:
        global _call_count
        with _lock:
            if _call_count >= config.TAVILY_MAX_CALLS:
                return None          # budget exhausted — not cached
            _call_count += 1         # count only a real attempt
        try:
            from tavily import TavilyClient
            client = TavilyClient(api_key=config.TAVILY_API_KEY)
            resp = client.search(
                query=query, max_results=max_results,
                exclude_domains=list(exclude) if exclude else None,
            )
            return [
                {"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")}
                for r in resp.get("results", [])
            ]
        except Exception as exc:  # noqa: BLE001 — degrade, and don't cache the failure
            from .. import utils
            utils.emit("⚠️", "Tavily", f"search failed: {exc}")
            return None

    return cache.cached_or_call(("tavily", query, max_results, exclude), _do) or []


# Domains that are never useful as paper sources — excluded from paper search.
_JUNK_DOMAINS = [
    "youtube.com", "reddit.com", "news.ycombinator.com", "twitter.com", "x.com",
    "facebook.com", "tiktok.com", "instagram.com", "quora.com", "amazon.com",
    "pinterest.com", "linkedin.com",
]


# --------------------------------------------------------------------------- #
# Paper-oriented search (PRIMARY retrieval backend)
# --------------------------------------------------------------------------- #
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def _result_to_paper_dict(r: dict) -> dict:
    """Shape a raw Tavily web result into a PaperInfo-compatible dict (same keys
    ``dict_to_paper_info`` reads): title, abstract (web content), parsed year,
    venue (host), and url for provenance. Authors/citations are unknown from the
    open web and left empty/None."""
    title = (r.get("title") or "").strip() or "(untitled)"
    content = (r.get("content") or "").strip() or None
    url = (r.get("url") or "").strip() or None
    m = _YEAR_RE.search(title) or (_YEAR_RE.search(content) if content else None)
    year = int(m.group(0)) if m else None
    src = (url or title).encode("utf-8")
    pid = hashlib.sha1(src).hexdigest()[:16]
    venue = None
    if url:
        venue = urlparse(url).netloc.lower().replace("www.", "")
    return {
        "paperId": pid,
        "title": title,
        "abstract": content,
        "year": year,
        "citationCount": None,
        "authors": [],
        "venue": venue,
        "url": url,
    }


def search_papers(query: str, max_results: int = 5) -> list[dict]:
    """PRIMARY academic search via Tavily → list of PaperInfo-compatible dicts.
    Excludes known non-paper domains (YouTube/Reddit/HN/…). Same caching/budget
    as ``search`` (real calls counted, failures not cached)."""
    results = search(query, max_results=max_results, exclude_domains=_JUNK_DOMAINS)
    return [
        _result_to_paper_dict(r)
        for r in results
        if (r.get("title") or "").strip() or (r.get("content") or "").strip()
    ]
