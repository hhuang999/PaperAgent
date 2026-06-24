"""Disk-backed JSON cache for external API calls.

Avoids burning Semantic Scholar / Tavily quota on repeated runs and makes the
pipeline reproducible offline. One JSON file per cache key (sha1 of the
canonical request). Toggle globally via ``config.USE_CACHE``.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .. import config

_SUFFIX = ".json"


def make_key(*parts: Any) -> str:
    """Stable cache key from arbitrary parts (e.g. ('s2_search', query, fields))."""
    blob = json.dumps(
        [str(p) for p in parts], ensure_ascii=False, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


class DiskCache:
    """Tiny JSON cache over a directory. Concurrent-safe enough for our workload:
    writes go to a pid-suffixed temp file then atomically replace."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / (key + _SUFFIX)

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None   # corrupt entry → treat as miss

    def set(self, key: str, value: Any) -> None:
        path = self._path(key)
        # mkstemp guarantees a unique temp name per write (even within one process /
        # across threads), so concurrent writers never clobber each other's temp.
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp", prefix=path.stem + ".")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(value, f, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


cache = DiskCache(config.CACHE_DIR)


def cached_or_call(key_parts: tuple, fn, *args, **kwargs):
    """Return cached result for ``key_parts`` if present & caching enabled,
    otherwise call ``fn(*args, **kwargs)``, cache, and return it."""
    if not config.USE_CACHE:
        return fn(*args, **kwargs)
    key = make_key(*key_parts)
    hit = cache.get(key)
    if hit is not None:
        return hit
    value = fn(*args, **kwargs)
    if value is not None:
        cache.set(key, value)
    return value
