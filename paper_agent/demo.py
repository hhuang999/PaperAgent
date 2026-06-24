#!/usr/bin/env python
"""Interactive Rich demo for PaperAgent.

    python -m paper_agent.demo
    python paper_agent/demo.py

Prompts for a seed paper, streams coloured agent progress to the terminal, then
renders and saves the generated Markdown survey report.
"""
from __future__ import annotations

import os
import re
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from paper_agent import config, utils
from paper_agent.graph.main_graph import build_app

console = Console()


def _slug(s: str) -> str:
    s = re.sub(r"[^\w]+", "_", s).strip("_")[:40]
    return s or "survey"


def _make_sink() -> utils.Sink:
    def sink(emoji: str, agent: str, msg: str) -> None:
        console.print(f"[bold cyan]{emoji} {agent:<9}[/] · {msg}")
    return sink


def main() -> int:
    console.print(
        Panel.fit(
            "[bold]PaperAgent[/] — 多 Agent 学术论文调研系统\n"
            "[dim]Planner → Retriever → Reader → Critic → Writer[/]",
            border_style="cyan",
        )
    )
    console.print(
        "[dim]提示：可输入论文标题、Semantic Scholar ID，或 arXiv 链接/ID。"
        "示例：ReAct Synergizing Reasoning and Acting in Language Models[/]\n"
    )
    seed = console.input("[bold yellow]请输入种子论文 👉 [/]").strip()
    if not seed:
        console.print("[red]未输入种子论文，退出。[/]")
        return 1
    mode = console.input(
        f"[bold yellow]编排模式 v1.1 / v1（回车默认 {config.ORCHESTRATION_MODE}）👉 [/]"
    ).strip().lower() or config.ORCHESTRATION_MODE

    utils.set_sink(_make_sink())
    utils.set_verbose(True)

    console.rule(f"[bold cyan]编排模式：{mode}[/]")
    t0 = time.time()
    app = build_app(mode)
    result = app.invoke({"seed_input": seed}, config={"recursion_limit": config.RECURSION_LIMIT})
    dt = time.time() - t0
    report = result.get("final_report", "") or ""

    out = os.path.join(str(config.OUTPUT_DIR), f"{_slug(seed)}_{time.strftime('%Y%m%d_%H%M%S')}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report if report.strip() else "# (空报告)\n")

    console.rule(f"[bold green]调研报告（耗时 {dt:.1f}s）[/]")
    if report.strip():
        console.print(Markdown(report))
    else:
        console.print("[red]报告为空（可能外部 API 不可用，见上方日志）。[/]")
    console.print(f"\n[bold]已保存：[/]{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
