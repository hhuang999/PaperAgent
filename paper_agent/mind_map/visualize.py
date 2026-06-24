"""Render a v2 mind map to Mermaid.

Produces a ``mindmap`` diagram (concept tree) from a ``MindMapNode``. Concept nodes
carry an ``(n)`` evidence-count annotation; leaf concepts also expose their top
evidence titles so the diagram is self-explanatory in a Markdown render. Output is
capped (depth + node budget) so a large map stays readable.
"""
from __future__ import annotations

import re

from ..graph.state import MindMapNode

_MAX_DEPTH = 4
_MAX_NODES = 80
_PER_LEAF_EVIDENCE = 2


def _clean(text: str, limit: int = 44) -> str:
    """Mermaid-safe node text: strip syntax-breaking chars, collapse whitespace."""
    text = re.sub(r"[\(\)\[\]\{\}<>\"'\n#&;:`]", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text or "?"


def to_mermaid(root: MindMapNode | None) -> str:
    """Render the mind map as a Mermaid ``mindmap`` diagram (empty map → minimal doc)."""
    if root is None:
        return "mindmap\n  root((empty))\n"

    lines: list[str] = ["mindmap", f"  root(({_clean(root.concept, 30)}))"]
    node_budget = _MAX_NODES

    def walk(node: MindMapNode, depth: int, indent: str) -> None:
        nonlocal node_budget
        if depth > _MAX_DEPTH:
            return
        for child in node.children:
            if node_budget <= 0:
                return
            node_budget -= 1
            label = _clean(child.concept)
            if child.evidence:
                label = f"{label}({len(child.evidence)})"
            lines.append(f"{indent}{label}")
            # Under leaf-ish concepts, surface a couple of evidence titles.
            if not child.children and child.evidence and depth < _MAX_DEPTH:
                for ev in child.evidence[:_PER_LEAF_EVIDENCE]:
                    if node_budget <= 0:
                        return
                    node_budget -= 1
                    lines.append(f"{indent}  📄 {_clean(ev.source_title, 36)}")
            walk(child, depth + 1, indent + "  ")

    walk(root, 1, "    ")
    if node_budget <= 0:
        lines.append("    …(truncated)")
    return "\n".join(lines) + "\n"
