"""Semantic Scholar Graph API client.

Wraps search / detail / references / citations with:
  * global rate limiting (>= ``S2_MIN_INTERVAL`` between calls, process-wide),
  * exponential-backoff retries on 429 / 5xx / timeouts,
  * disk caching of every GET (dedups across queries and runs),
  * a ``resolve_seed`` helper that accepts a title, arXiv id, or S2 paper id.

All return values are plain dicts (the raw API JSON); conversion to ``PaperInfo``
happens in ``dict_to_paper_info``.
"""
from __future__ import annotations

import re
import threading
import time
from typing import Any

import requests

from .. import config
from . import cache

_client_lock = threading.Lock()
_last_call_at = 0.0          # monotonic timestamp of the most recent request


def _throttle() -> None:
    """Reserve a globally-spaced slot for the next call WITHOUT holding the lock
    during the sleep, so parallel Section Workers keep real S2 concurrency while
    still respecting ``S2_MIN_INTERVAL`` overall."""
    global _last_call_at
    with _client_lock:
        now = time.monotonic()
        next_allowed = max(now, _last_call_at + config.S2_MIN_INTERVAL)
        _last_call_at = next_allowed
        wait = next_allowed - now
    if wait > 0:
        time.sleep(wait)


def _headers() -> dict[str, str]:
    return {"x-api-key": config.S2_API_KEY} if config.S2_API_KEY else {}


def _parse_retry_after(resp) -> float | None:
    """Honour Retry-After in either delta-seconds or HTTP-date form (RFC 7231)."""
    if resp is None:
        return None
    ra = resp.headers.get("Retry-After")
    if not ra:
        return None
    s = str(ra).strip()
    if s.isdigit():
        return float(s)
    try:
        from email.utils import parsedate_to_datetime
        from datetime import datetime, timezone

        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except Exception:  # noqa: BLE001
        return None


def _backoff(attempt: int, resp) -> None:
    delay = config.S2_RETRY_DELAYS[min(attempt, len(config.S2_RETRY_DELAYS) - 1)]
    ra = _parse_retry_after(resp)
    if ra is not None:
        delay = max(delay, ra)
    time.sleep(delay)


def _request(path: str, params: dict[str, Any] | None = None) -> dict | list | None:
    """Cached, throttled, retried GET against the Graph API. Returns None on
    persistent failure (callers degrade gracefully rather than crash the run).
    Retries only 429 / 5xx / timeouts / connection errors; a definitive 4xx is
    returned as None immediately so it never stalls a worker for ~95s."""
    url = f"{config.S2_BASE_URL}{path}"

    def _do() -> dict | list | None:
        last_err: Exception | None = None
        for attempt in range(config.S2_MAX_RETRIES + 1):
            resp = None
            try:
                _throttle()
                resp = requests.get(
                    url, params=params, headers=_headers(), timeout=config.S2_TIMEOUT
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_err = exc
                if attempt < config.S2_MAX_RETRIES:
                    _backoff(attempt, None)
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = RuntimeError(f"HTTP {resp.status_code}")
                if attempt < config.S2_MAX_RETRIES:
                    _backoff(attempt, resp)
                continue
            if resp.status_code >= 400:
                # Definitive client error (400/403/404 …) — not worth retrying.
                from .. import utils
                utils.emit("⚠️", "S2", f"non-retryable HTTP {resp.status_code} ({path})")
                return None
            try:
                return resp.json()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < config.S2_MAX_RETRIES:
                    _backoff(attempt, resp)
                continue
        from .. import utils
        utils.emit("⚠️", "S2", f"request failed after retries: {last_err} ({path})")
        return None

    key = ("s2", url, tuple(sorted((params or {}).items())))
    return cache.cached_or_call(key, _do)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def search(query: str, limit: int | None = None, fields: str | None = None) -> list[dict]:
    params = {
        "query": query,
        "limit": limit or config.S2_SEARCH_LIMIT,
        "fields": fields or config.S2_SEARCH_FIELDS,
    }
    data = _request("/paper/search", params)
    if not data:
        return []
    return data.get("data", []) or []


def get_paper(paper_id: str, fields: str | None = None) -> dict | None:
    return _request(
        f"/paper/{paper_id}",
        {"fields": fields or config.S2_DETAIL_FIELDS},
    )


def get_references(paper_id: str, limit: int = 20) -> list[dict]:
    data = _request(
        f"/paper/{paper_id}/references",
        {"fields": "title,abstract,year,citationCount", "limit": limit},
    )
    return [item.get("citedPaper", {}) for item in (data.get("data") or [])] if data else []


def get_citations(paper_id: str, limit: int = 20) -> list[dict]:
    data = _request(
        f"/paper/{paper_id}/citations",
        {"fields": "title,abstract,year,citationCount", "limit": limit},
    )
    return [item.get("citingPaper", {}) for item in (data.get("data") or [])] if data else []


_ARXIV_NEW = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")
_ARXIV_OLD = re.compile(r"^[a-z\-]+\.[A-Z]{2}/\d{7}$")
_ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/([\d.]{4,}|[a-z\-]+\.[A-Z]{2}/\d+)", re.IGNORECASE)
_DOI = re.compile(r"^10\.")


def resolve_seed(seed: str) -> dict | None:
    """Resolve a free-form seed into a paper dict.

    Accepts: a Semantic Scholar paper id, ``CorpusId:`` / ``arXiv:`` / ``DOI:``
    prefixed ids, a bare new-style arXiv id (``2210.03629``), an old-style
    ``cs.LG/0703001``, an arXiv URL, a DOI, or a title (→ top search hit)."""
    s = seed.strip()
    if any(s.startswith(p) for p in ("CorpusId:", "arXiv:", "DOI:", "PMID:", "ACL:")):
        return get_paper(s)
    m = _ARXIV_URL.search(s)
    if m:
        return get_paper(f"arXiv:{m.group(1)}")
    if _DOI.match(s):
        return get_paper(f"DOI:{s}")
    if _ARXIV_NEW.match(s):
        return get_paper(f"arXiv:{s}")
    if _ARXIV_OLD.match(s):
        return get_paper(s)
    # Otherwise treat as a title and take the best hit.
    hits = search(s, limit=1)
    if hits:
        return get_paper(hits[0]["paperId"])
    return None


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #
def _names(authors) -> list[str]:
    """Tolerant author extraction: handles list[dict], list[str], or junk."""
    out: list[str] = []
    if isinstance(authors, list):
        for a in authors:
            if isinstance(a, dict):
                n = (a.get("name") or "").strip()
                if n:
                    out.append(n)
            elif isinstance(a, str) and a.strip():
                out.append(a.strip())
    return out


def _to_int(v) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (ValueError, TypeError):
        return None


def dict_to_paper_info(d: dict) -> "PaperInfo":
    from ..graph.state import PaperInfo

    tldr = d.get("tldr")
    tldr_text = tldr.get("text") if isinstance(tldr, dict) else None
    abstract = d.get("abstract") or tldr_text or None
    return PaperInfo(
        paper_id=str(d.get("paperId") or d.get("paper_id") or ""),
        title=(d.get("title") or "").strip(),
        year=_to_int(d.get("year")),
        abstract=abstract,
        citation_count=_to_int(d.get("citationCount")),
        authors=_names(d.get("authors")),
        venue=d.get("venue"),
        url=d.get("url"),
    )
