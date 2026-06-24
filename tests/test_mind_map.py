"""Deterministic unit tests for the v2 mind-map logic (no LLM, no network).

    conda activate vb
    python tests/test_mind_map.py
    # or:  python -m pytest tests/test_mind_map.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paper_agent import utils  # noqa: E402
from paper_agent.graph.state import Evidence, MindMapNode  # noqa: E402
from paper_agent.mind_map import mind_map as mm  # noqa: E402

utils.set_sink(lambda *a, **k: None)
utils.set_verbose(False)


def _ev(content: str, url: str | None = None, year: int | None = None) -> Evidence:
    return Evidence(
        content=content,
        source_title=content[:24],
        source_url=url,
        source_year=year,
        question_that_led_to_it="q",
    )


def test_norm_concept_collapses_case_and_punct() -> None:
    assert mm.norm_concept("Verification Methods!") == "verification methods"
    assert mm.norm_concept("  STEP-wise ") == "step wise"
    assert mm.norm_concept("") == ""


def test_insert_routes_to_correct_node() -> None:
    root = mm.make_root("LLM Reasoning")
    mm.insert_evidence(root, _ev("process reward", url="http://a"), ["Methods", "Verification"])
    node = mm.find_node(root, ["Methods", "Verification"])
    assert node is not None and len(node.evidence) == 1
    assert node.evidence[0].source_url == "http://a"
    # sibling path is empty
    assert mm.find_node(root, ["Methods"]) is not None
    assert len(mm.find_node(root, ["Methods"]).evidence) == 0


def test_insert_creates_intermediate_nodes() -> None:
    root = mm.make_root("topic")
    mm.insert_evidence(root, _ev("deep"), ["A", "B", "C"])
    assert mm.count_nodes(root) == 4  # root + A + B + C
    assert mm.find_node(root, ["A", "B", "C"]) is not None
    assert mm.find_node(root, ["A", "X"]) is None


def test_no_data_loss_across_paths() -> None:
    root = mm.make_root("topic")
    paths = [["M1"], ["M1", "sub"], ["M2"], ["M3", "deep", "deeper"]]
    for i, p in enumerate(paths):
        mm.insert_evidence(root, _ev(f"evidence {i}", url=f"http://u{i}"), p)
    flat = mm.flatten_evidence(root)
    assert len(flat) == len(paths), f"expected {len(paths)} evidence, got {len(flat)}"
    urls = sorted(e.source_url for e in flat)
    assert urls == [f"http://u{i}" for i in range(len(paths))]


def test_dedupe_by_url_then_content() -> None:
    items = [
        _ev("a", url="http://x"),
        _ev("different text but same url", url="http://x"),  # dup by url
        _ev("same content no url"),
        _ev("same content no url"),  # dup by content
        _ev("unique", url="http://y"),
    ]
    out = mm.dedupe_evidence(items)
    assert len(out) == 3


def test_index_of_finds_and_misses() -> None:
    lst = [_ev("a", url="http://1"), _ev("b", url="http://2")]
    assert mm.index_of(_ev("x", url="http://2"), lst) == 1
    assert mm.index_of(_ev("x", url="http://9"), lst) is None


def test_insert_dedupes_normalized_concept() -> None:
    # ensure_path routes by NORMALIZED name, so insert never creates a dup sibling.
    root = mm.make_root("topic")
    mm.insert_evidence(root, _ev("a", url="http://1"), ["Methods"])
    mm.insert_evidence(root, _ev("b", url="http://2"), ["methods"])  # same concept, diff case
    assert len(root.children) == 1, "insert should reuse the normalized-matching node"
    assert len(root.children[0].evidence) == 2


def test_reorganize_merges_similar_concepts() -> None:
    # Construct duplicate siblings directly (simulating an LLM that named nodes
    # inconsistently, bypassing ensure_path's insert-time dedup).
    root = mm.make_root("topic")
    root.children.append(MindMapNode(concept="Verification", evidence=[_ev("v1", url="http://1")]))
    root.children.append(MindMapNode(concept="verification", evidence=[_ev("v2", url="http://2")]))
    root.children.append(MindMapNode(concept="Methods", evidence=[_ev("m1", url="http://3")]))
    assert len(root.children) == 3
    mm.merge_siblings(root)
    assert len(root.children) == 2, f"expected 2 after merge, got {len(root.children)}"
    ver = mm.find_node(root, ["Verification"])
    assert ver is not None and len(ver.evidence) == 2  # both folded in, no data loss


def test_reorganize_is_idempotent() -> None:
    root = mm.make_root("topic")
    mm.insert_evidence(root, _ev("v1", url="http://1"), ["A", "X"])
    mm.insert_evidence(root, _ev("v2", url="http://2"), ["a", "x"])
    mm.merge_siblings(root)
    after = mm.count_nodes(root)
    mm.merge_siblings(root)  # again — must not change
    assert mm.count_nodes(root) == after


def test_reorganize_merges_across_levels() -> None:
    # Two siblings with the same normalized name, each carrying a same-named child.
    # Merging the parents must then cascade: the two "shared" children become
    # siblings and themselves merge — no duplicate left at any level.
    root = mm.make_root("topic")
    root.children = [
        MindMapNode(concept="Approach A", children=[MindMapNode(concept="shared", evidence=[_ev("e1", url="http://1")])]),
        MindMapNode(concept="approach a", children=[MindMapNode(concept="shared", evidence=[_ev("e2", url="http://2")])]),
    ]
    mm.merge_siblings(root)
    assert len(root.children) == 1, f"parents did not merge: {[c.concept for c in root.children]}"
    flat = mm.flatten_evidence(root)
    assert len(flat) == 2
    assert _no_dup_siblings(root), "duplicate siblings remain after merge"


def _no_dup_siblings(node: "MindMapNodeLike") -> bool:  # noqa: ANN202
    names = [mm.norm_concept(c.concept) for c in node.children]
    if len(names) != len(set(names)):
        return False
    return all(_no_dup_siblings(c) for c in node.children)


class MindMapNodeLike:  # for type hint only
    children: list


def test_saturation_is_bounded_and_monotone() -> None:
    root = mm.make_root("topic")
    leaf = mm.ensure_path(root, ["X"])
    for i in range(5):
        leaf.evidence.append(_ev(f"e{i}", url=f"http://u{i}"))
    mm.update_saturation(root)
    assert 0.0 <= root.saturation <= 1.0
    assert leaf.saturation == 1.0  # 5 evidence >= per_node(3)
    empty = mm.ensure_path(root, ["Y"])
    assert empty.saturation == 0.0


def test_roundtrip_serialize_preserves_structure() -> None:
    root = mm.make_root("LLM Reasoning")
    mm.insert_evidence(root, _ev("v", url="http://x", year=2024), ["Methods", "PRM"])
    d = mm.to_dict(root)
    root2 = mm.from_dict(d)
    assert root2.concept == root.concept
    assert mm.count_nodes(root2) == mm.count_nodes(root)
    node = mm.find_node(root2, ["Methods", "PRM"])
    assert node is not None and len(node.evidence) == 1
    assert node.evidence[0].source_year == 2024


def _main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fails = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - fails}/{len(fns)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(_main())
