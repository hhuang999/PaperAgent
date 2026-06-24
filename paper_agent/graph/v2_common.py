"""Small shared helpers for v2 graph nodes.

Two concerns recur across v2 nodes and are factored out here:

* ``append_log`` — ``orchestration_log`` is a PLAIN channel (not a reducer) so that
  the conversation subgraph (which shares ``V2MainState``) can overwrite it without
  the reducer double-count that would otherwise duplicate pre-subgraph entries.
  That means each logger must read the current list and return the full extended
  list; this helper does exactly that.
* ``extend_evidence`` — ``all_evidence`` is likewise plain; new evidence is deduped
  (by URL, else content) against what's already stored before appending.
"""
from __future__ import annotations

from typing import Any

from ..graph.state import Evidence
from ..mind_map.mind_map import evidence_key


def append_log(state: Any, *entries: str) -> list[str]:
    """Return the full orchestration log with ``entries`` appended.

    Nodes return ``{"orchestration_log": append_log(state, ...)}`` so the plain
    channel carries the complete, ever-growing decision trail."""
    log = list(state.get("orchestration_log", []) or [])
    log.extend(entries)
    return log


def extend_evidence(existing: list[Evidence], new: list[Evidence]) -> list[Evidence]:
    """Dedupe ``new`` against ``existing`` (and within ``new``), return the combined list.

    Identity follows ``mind_map.evidence_key`` (URL wins, else a content prefix) so
    the same paper surfaced via different queries isn't stored twice."""
    out = list(existing or [])
    seen = {evidence_key(e) for e in out}
    for ev in new or []:
        k = evidence_key(ev)
        if k in seen:
            continue
        seen.add(k)
        out.append(ev)
    return out


def evidence_references(all_evidence: list[Evidence]) -> str:
    """Globally-numbered ``[n]`` reference list from the flat evidence store.

    Numbering is the SINGLE global scheme every writer and the integrator cite
    against, so in-text ``[n]`` always resolves. Mirrors v1.1 writer._references
    but operates on ``Evidence`` (authors may be absent for web-sourced items)."""
    lines: list[str] = []
    for i, e in enumerate(all_evidence or [], 1):
        if e.source_authors:
            ref = f"[{i}] {e.source_authors} ({e.source_year or 'n.d.'}). {e.source_title}."
        else:
            ref = f"[{i}] {e.source_title} ({e.source_year or 'n.d.'})."
        if e.source_url:
            ref += f" {e.source_url}"
        lines.append(ref)
    return "\n".join(lines)


def evidence_block(indices: list[int], all_evidence: list[Evidence]) -> str:
    """Pre-formatted evidence for one chapter: each item shown with its GLOBAL ``[n]``.

    ``indices`` are 1-based positions into ``all_evidence`` (as emitted by the
    OutlineGenerator). Invalid/out-of-range indices are skipped so a hallucinated
    id never crashes a writer."""
    lines: list[str] = []
    for one_based in indices or []:
        idx = one_based - 1
        if 0 <= idx < len(all_evidence):
            e = all_evidence[idx]
            snip = (e.content or "").strip().replace("\n", " ")
            lines.append(
                f"[{one_based}] {e.source_title} ({e.source_year or 'n.d.'}) "
                f"— cites: {e.citation_count}\n    {snip[:500]}"
            )
    return "\n".join(lines) or "(no specific evidence assigned to this chapter)"


def conversation_digest(state: Any, max_items: int = 14) -> str:
    """A compact digest of the conversation's synthesized points (ANSWER/CHALLENGE
    turns carry the real findings; questions are omitted). Feeds the outline
    generator and the section writers as shared context."""
    conv = state.get("conversation")
    utterances = (conv.utterances if conv else []) or []
    keep = [u for u in utterances if u.intent.value in ("answer", "challenge", "moderate")]
    if not keep:
        keep = utterances
    lines: list[str] = []
    for u in keep[-max_items:]:
        lines.append(f"- [{u.speaker}] {u.content.strip()}")
    return "\n".join(lines) if lines else "(conversation produced no synthesized points)"

