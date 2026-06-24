"""Pure-logic operations on the dynamic knowledge graph (Co-STORM mind map).

This module is deliberately LLM-free: every function is a deterministic tree
transformation on ``MindMapNode``. That keeps it unit-testable without network or
model calls, and lets the ``knowledge_organizer`` agent (which DOES call an LLM)
decide *where* a piece of evidence goes, then hand the routing decision to
``insert_evidence`` here.

Data model: ``MindMapNode`` (concept → children + evidence + saturation) is the
recursive tree defined in ``graph.state``. The state also keeps a flat
``all_evidence`` list (the canonical, index-addressable citation store); the two
share the same ``Evidence`` objects, and ``index_of`` / ``evidence_key`` bridge
between the tree and that flat list.
"""
from __future__ import annotations

import re

from ..graph.state import Evidence, MindMapNode

# Split a concept name into comparable tokens (used for sibling-merge matching).
_CONCEPT_SPLIT = re.compile(r"[^a-z0-9]+")


def norm_concept(name: str) -> str:
    """Canonical, case/punctuation-insensitive form of a concept name.

    ``"Verification Methods!"`` → ``"verification methods"``. Two siblings whose
    names normalize equal are candidates for ``merge_siblings``."""
    return _CONCEPT_SPLIT.sub(" ", (name or "").lower()).strip()


# --------------------------------------------------------------------------- #
# Construction / navigation
# --------------------------------------------------------------------------- #
def make_root(topic: str) -> MindMapNode:
    return MindMapNode(concept=(topic or "").strip() or "topic")


def _find_child(node: MindMapNode, name: str) -> MindMapNode | None:
    target = norm_concept(name)
    for child in node.children:
        if norm_concept(child.concept) == target:
            return child
    return None


def ensure_path(root: MindMapNode, path: list[str]) -> MindMapNode:
    """Walk/create ``path`` under ``root``, returning the leaf node."""
    cur = root
    for raw in path:
        name = (raw or "").strip()
        if not name:
            continue
        child = _find_child(cur, name)
        if child is None:
            child = MindMapNode(concept=name)
            cur.children.append(child)
        cur = child
    return cur


def find_node(root: MindMapNode, path: list[str]) -> MindMapNode | None:
    """Return the node at ``path`` or None if it doesn't exist (no creation)."""
    cur = root
    for raw in path:
        child = _find_child(cur, raw)
        if child is None:
            return None
        cur = child
    return cur


def insert_evidence(root: MindMapNode, evidence: Evidence, path: list[str]) -> MindMapNode:
    """File ``evidence`` under the concept at ``path`` (creating it if needed).

    Returns ``root`` (mutated in place) so callers can chain. The conversation
    loop calls this once per retrieved evidence batch, after the
    ``knowledge_organizer`` has decided the concept path."""
    leaf = ensure_path(root, path)
    leaf.evidence.append(evidence)
    return root


# --------------------------------------------------------------------------- #
# Querying
# --------------------------------------------------------------------------- #
def flatten_evidence(root: MindMapNode) -> list[Evidence]:
    """Every evidence object in the tree, depth-first."""
    out: list[Evidence] = []

    def walk(n: MindMapNode) -> None:
        out.extend(n.evidence)
        for child in n.children:
            walk(child)

    walk(root)
    return out


def collect_concepts(root: MindMapNode) -> list[str]:
    """Indented concept outline (for prompts / Mermaid debugging)."""
    lines: list[str] = []

    def walk(n: MindMapNode, depth: int) -> None:
        lines.append("  " * depth + f"- {n.concept} ({len(n.evidence)} evidence)")
        for child in n.children:
            walk(child, depth + 1)

    walk(root, 0)
    return lines


def count_nodes(root: MindMapNode) -> int:
    return 1 + sum(count_nodes(c) for c in root.children)


def subtree_evidence(node: MindMapNode) -> list[Evidence]:
    """All evidence in ``node`` and its descendants (a chapter's material)."""
    return flatten_evidence(node)


# --------------------------------------------------------------------------- #
# Evidence identity / dedup (bridges tree ↔ flat all_evidence list)
# --------------------------------------------------------------------------- #
def evidence_key(e: Evidence) -> tuple[str, str]:
    """Stable identity for an evidence item: URL wins, else content prefix."""
    if e.source_url:
        return ("url", e.source_url.strip())
    return ("content", (e.content or "").strip()[:120])


def dedupe_evidence(items: list[Evidence]) -> list[Evidence]:
    """Drop later duplicates (same URL, or same content when no URL). Order-preserving."""
    seen: set[tuple[str, str]] = set()
    out: list[Evidence] = []
    for e in items:
        k = evidence_key(e)
        if k in seen:
            continue
        seen.add(k)
        out.append(e)
    return out


def index_of(evidence: Evidence, lst: list[Evidence]) -> int | None:
    """Index of ``evidence`` in ``lst`` by identity key, or None if absent.

    Used to translate a mind-map subtree's evidence into ``relevant_evidence_ids``
    that index the flat ``all_evidence`` list."""
    target = evidence_key(evidence)
    for i, e in enumerate(lst):
        if evidence_key(e) == target:
            return i
    return None


# --------------------------------------------------------------------------- #
# Reorganization
# --------------------------------------------------------------------------- #
def merge_siblings(node: MindMapNode) -> None:
    """Recursively merge sibling nodes whose concept names normalize equal,
    combining their children and deduping their evidence. Idempotent."""
    for child in node.children:
        merge_siblings(child)

    groups: dict[str, list[MindMapNode]] = {}
    order: list[str] = []
    for child in node.children:
        key = norm_concept(child.concept) or "(unnamed)"
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(child)

    if not any(len(v) > 1 for v in groups.values()):
        return  # nothing to merge at this level

    merged: list[MindMapNode] = []
    for key in order:
        grp = groups[key]
        if len(grp) == 1:
            merged.append(grp[0])
            continue
        # Keep the most descriptive (longest) original name; fold the rest in.
        keeper = max(grp, key=lambda n: len(n.concept))
        for other in grp:
            if other is keeper:
                continue
            keeper.children.extend(other.children)
            keeper.evidence.extend(other.evidence)
        keeper.evidence = dedupe_evidence(keeper.evidence)
        merged.append(keeper)
    node.children = merged
    # Folding may have introduced new same-named siblings under `keeper`; re-merge.
    merge_siblings(node)


def update_saturation(node: MindMapNode, per_node: int = 3) -> None:
    """Set each node's saturation to ``min(1.0, evidence_count / per_node)``.

    A simple, deterministic adequacy heuristic: 3+ supporting evidence saturates
    a concept. This is a secondary signal — the primary research-stop is the
    novelty/saturation check in the conversation subgraph."""
    node.saturation = min(1.0, len(node.evidence) / float(per_node))
    for child in node.children:
        update_saturation(child, per_node)


# --------------------------------------------------------------------------- #
# Serialization (for output/mind_map.json)
# --------------------------------------------------------------------------- #
def to_dict(node: MindMapNode) -> dict:
    return node.model_dump()


def from_dict(d: dict) -> MindMapNode:
    return MindMapNode.model_validate(d)
