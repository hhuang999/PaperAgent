#!/usr/bin/env python
"""CLI entry point for PaperAgent.

    python -m paper_agent.main --seed "ReAct Synergizing Reasoning and Acting in Language Models"
    python paper_agent/main.py --seed "2210.03629" --output out.md --verbose

Resolves the seed paper, runs the multi-agent graph, and writes a Markdown survey
report to ``output/`` (or ``--output``).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time

# Allow running both as `python -m paper_agent.main` and `python paper_agent/main.py`.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paper_agent import config, utils
from paper_agent.graph.main_graph import build_app


def _plain_sink(emoji: str, agent: str, msg: str) -> None:
    print(f"{emoji} {agent}: {msg}")


def _slug(s: str) -> str:
    s = re.sub(r"[^\w]+", "_", s).strip("_")[:40]
    return s or "survey"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="paper_agent",
        description="Multi-agent academic-paper survey generator (LangGraph + SiliconFlow).",
    )
    p.add_argument("--seed", required=True, help="Seed paper: title, Semantic Scholar id, or arXiv id/link")
    p.add_argument("--output", "-o", default=None, help="Output .md path (default: output/<slug>_<ts>.md)")
    p.add_argument("--mode", default=config.ORCHESTRATION_MODE, choices=["v1", "v1.1"],
                   help="Orchestration mode: v1.1 (adaptive, default) or v1 (original single-wave flow)")
    p.add_argument("--verbose", action="store_true", help="Show per-query detail logs")
    p.add_argument("--no-cache", action="store_true", help="Disable the disk API cache (re-fetch everything)")
    args = p.parse_args(argv)

    utils.set_sink(_plain_sink)
    utils.set_verbose(args.verbose)
    if args.no_cache:
        config.USE_CACHE = False

    print(f"🌱 种子论文：{args.seed}（编排模式：{args.mode}）")
    app = build_app(args.mode)
    t0 = time.time()
    result = app.invoke({"seed_input": args.seed}, config={"recursion_limit": config.RECURSION_LIMIT})
    dt = time.time() - t0

    report = result.get("final_report", "") or ""
    out = args.output or os.path.join(
        str(config.OUTPUT_DIR), f"{_slug(args.seed)}_{time.strftime('%Y%m%d_%H%M%S')}.md"
    )
    with open(out, "w", encoding="utf-8") as f:
        f.write(report if report.strip() else "# (空报告)\n")
    print(f"\n✅ 报告已保存到 {out}  ({len(report)} chars, {dt:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
