#!/usr/bin/env python
"""CLI entry point for PaperAgent.

    # v2 (default): survey a TOPIC via perspective-guided conversation + mind map
    python -m paper_agent.main --topic "Stepwise Verification Methods for LLM Reasoning"
    python -m paper_agent.main --topic "ReAct Synergizing Reasoning and Acting" --max-rounds 4

    # v1.1 / v1: survey from a SEED paper (title / S2 id / arXiv link)
    python -m paper_agent.main --seed "ReAct Synergizing Reasoning and Acting" --mode v1.1

For v2 the input is a topic (the Orchestrator does its own initial retrieval); for
v1/v1.1 it is a seed paper. v2 runs also persist the orchestration trace and the
mind map alongside the report.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

# Allow running both as `python -m paper_agent.main` and `python paper_agent/main.py`.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paper_agent import config, utils
from paper_agent.graph.main_graph import build_app
from paper_agent.mind_map import mind_map as mm


def _plain_sink(emoji: str, agent: str, msg: str) -> None:
    print(f"{emoji} {agent}: {msg}")


def _slug(s: str) -> str:
    s = re.sub(r"[^\w]+", "_", s).strip("_")[:40]
    return s or "survey"


def _is_v2(mode: str) -> bool:
    return (mode or "").strip().lower() in ("v2", "2", "2.0")


def _save_v2_artifacts(result: dict, slug: str, ts: str) -> None:
    """Persist the v2 orchestration trace + mind map (the explainable artifacts)."""
    out_dir = config.OUTPUT_DIR
    trace = {
        "topic": result.get("topic"),
        "research_plan": result.get("research_plan").model_dump() if result.get("research_plan") else None,
        "perspectives": [p.model_dump() for p in (result.get("perspectives") or [])],
        "conversation_turns": (result.get("conversation").current_round if result.get("conversation") else 0),
        "saturation_score": (result.get("conversation").saturation_score if result.get("conversation") else 0.0),
        "evidence_count": len(result.get("all_evidence") or []),
        "mind_map_nodes": mm.count_nodes(result["mind_map"]) if result.get("mind_map") else 0,
        "outline_chapters": len(result.get("outline") or []),
        "total_api_calls": result.get("total_api_calls"),
        "total_tokens_used": result.get("total_tokens_used"),
        "orchestration_log": result.get("orchestration_log") or [],
    }
    with open(out_dir / f"{slug}_{ts}_trace.json", "w", encoding="utf-8") as f:
        json.dump(trace, f, ensure_ascii=False, indent=2)
    root = result.get("mind_map")
    if root is not None:
        with open(out_dir / f"{slug}_{ts}_mindmap.json", "w", encoding="utf-8") as f:
            json.dump(mm.to_dict(root), f, ensure_ascii=False, indent=2)
        from .mind_map.visualize import to_mermaid
        with open(out_dir / f"{slug}_{ts}_mindmap.mermaid", "w", encoding="utf-8") as f:
            f.write(to_mermaid(root))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="paper_agent",
        description="Multi-agent academic-paper survey generator (LangGraph + SiliconFlow).",
    )
    p.add_argument("--seed", default=None, help="[v1/v1.1] Seed paper: title, S2 id, or arXiv id/link")
    p.add_argument("--topic", default=None, help="[v2] Research topic to survey (default mode)")
    p.add_argument("--output", "-o", default=None, help="Output .md path (default: output/<slug>_<ts>.md)")
    p.add_argument(
        "--mode", default=config.ORCHESTRATION_MODE, choices=["v1", "v1.1", "v2"],
        help="Orchestration mode: v2 (conversation+mind-map, default) | v1.1 (adaptive) | v1 (original)",
    )
    p.add_argument("--verbose", action="store_true", help="Show per-query detail logs")
    p.add_argument("--no-cache", action="store_true", help="Disable the disk API cache (re-fetch everything)")
    p.add_argument("--max-rounds", type=int, default=None, help="[v2] Cap on conversation turns (overrides the plan)")
    args = p.parse_args(argv)

    # Resolve the input string: v2 takes a topic; v1/v1.1 take a seed paper.
    subject = (args.topic or args.seed or "").strip()
    if not subject:
        p.error(f"--{'topic' if _is_v2(args.mode) else 'seed'} is required for mode {args.mode}")

    utils.set_sink(_plain_sink)
    utils.set_verbose(args.verbose)
    if args.no_cache:
        config.USE_CACHE = False
    if args.max_rounds:
        config.V2_MAX_ROUNDS_OVERRIDE = args.max_rounds

    v2 = _is_v2(args.mode)
    label = "主题" if v2 else "种子论文"
    print(f"🌱 {label}：{subject}（编排模式：{args.mode}）")
    app = build_app(args.mode)
    t0 = time.time()
    inp = {"topic": subject} if v2 else {"seed_input": subject}
    limit = config.V2_RECURSION_LIMIT if v2 else config.RECURSION_LIMIT
    result = app.invoke(inp, config={"recursion_limit": limit})
    dt = time.time() - t0

    report = result.get("final_report", "") or ""
    ts = time.strftime("%Y%m%d_%H%M%S")
    slug = _slug(subject)
    out = args.output or os.path.join(str(config.OUTPUT_DIR), f"{slug}_{ts}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report if report.strip() else "# (空报告)\n")
    print(f"\n✅ 报告已保存到 {out}  ({len(report)} chars, {dt:.1f}s)")
    if v2:
        _save_v2_artifacts(result, slug, ts)
        print(f"   编排轨迹 → {slug}_{ts}_trace.json | 思维导图 → {slug}_{ts}_mindmap.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
