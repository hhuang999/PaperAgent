#!/usr/bin/env python
"""Interactive Rich demo for PaperAgent.

    python -m paper_agent.demo
    python paper_agent/demo.py

Prompts for a topic (v2) or seed paper (v1/v1.1), streams COLOURED per-agent
progress to the terminal — each agent gets its own colour, with a palette fallback
for the dynamic expert names the v2 conversation spawns — then renders and saves the
generated Markdown survey report (plus the orchestration trace + mind map for v2).
"""
from __future__ import annotations

import json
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
from paper_agent.mind_map import mind_map as mm

console = Console()

# Fixed role → colour. v2's expert agents are named after their (dynamic)
# Perspective, so unknown names fall back to a stable palette pick by hash.
_AGENT_COLORS = {
    "Orchestrator": "bold magenta",
    "PerspectiveDiscoverer": "bold blue",
    "Retriever": "cyan",
    "Moderator": "bold red",
    "KnowledgeOrganizer": "green",
    "OutlineGenerator": "bold yellow",
    "SectionWriter": "blue",
    "Integrator": "bold green",
    "Polish": "bold white",
    "Saturation": "bold red",
    # v1/v1.1 roles
    "Planner": "bold magenta",
    "Reader": "cyan",
    "Critic": "yellow",
    "Writer": "bold green",
    "Bootstrap": "dim cyan",
}
_PALETTE = ["magenta", "blue", "yellow", "green", "red", "cyan"]


def _color_for(agent: str) -> str:
    return _AGENT_COLORS.get(agent) or _PALETTE[hash(agent) % len(_PALETTE)]


def _slug(s: str) -> str:
    s = re.sub(r"[^\w]+", "_", s).strip("_")[:40]
    return s or "survey"


def _make_sink() -> utils.Sink:
    def sink(emoji: str, agent: str, msg: str) -> None:
        console.print(f"[{_color_for(agent)}]{emoji} {agent:<22}[/] · {msg}")

    return sink


def _is_v2(mode: str) -> bool:
    return (mode or "").strip().lower() in ("v2", "2", "2.0")


def _save_v2_artifacts(result: dict, slug: str, ts: str) -> None:
    out_dir = config.OUTPUT_DIR
    trace = {
        "topic": result.get("topic"),
        "research_plan": result.get("research_plan").model_dump() if result.get("research_plan") else None,
        "perspectives": [p.model_dump() for p in (result.get("perspectives") or [])],
        "conversation_turns": (result.get("conversation").current_round if result.get("conversation") else 0),
        "saturation_score": (result.get("conversation").saturation_score if result.get("conversation") else 0.0),
        "evidence_count": len(result.get("all_evidence") or []),
        "mind_map_nodes": mm.count_nodes(result["mind_map"]) if result.get("mind_map") else 0,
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


def main() -> int:
    console.print(
        Panel.fit(
            "[bold]PaperAgent v2[/] — 多视角对话式学术调研系统\n"
            "[dim]Orchestrator → Perspectives → Simulated Conversation → Mind Map[/]\n"
            "[dim]→ Outline → Parallel Writers → Integrate[/]",
            border_style="cyan",
        )
    )
    console.print(
        "[dim]v2：输入研究主题（topic）；v1.1/v1：输入论文标题 / S2 ID / arXiv 链接。"
        "示例主题：Stepwise Verification Methods for LLM Reasoning[/]\n"
    )
    subject = console.input("[bold yellow]请输入主题或种子论文 👉 [/]").strip()
    if not subject:
        console.print("[red]未输入，退出。[/]")
        return 1
    mode = console.input(
        f"[bold yellow]编排模式 v2 / v1.1 / v1（回车默认 {config.ORCHESTRATION_MODE}）👉 [/]"
    ).strip().lower() or config.ORCHESTRATION_MODE

    utils.set_sink(_make_sink())
    utils.set_verbose(True)

    v2 = _is_v2(mode)
    console.rule(f"[bold cyan]编排模式：{mode}[/]")
    t0 = time.time()
    app = build_app(mode)
    inp = {"topic": subject} if v2 else {"seed_input": subject}
    limit = config.V2_RECURSION_LIMIT if v2 else config.RECURSION_LIMIT
    result = app.invoke(inp, config={"recursion_limit": limit})
    dt = time.time() - t0
    report = result.get("final_report", "") or ""

    ts = time.strftime("%Y%m%d_%H%M%S")
    slug = _slug(subject)
    out = os.path.join(str(config.OUTPUT_DIR), f"{slug}_{ts}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(report if report.strip() else "# (空报告)\n")
    if v2:
        _save_v2_artifacts(result, slug, ts)

    console.rule(f"[bold green]调研报告（耗时 {dt:.1f}s）[/]")
    if report.strip():
        console.print(Markdown(report))
    else:
        console.print("[red]报告为空（可能外部 API 不可用，见上方日志）。[/]")
    console.print(f"\n[bold]已保存：[/]{out}")
    if v2:
        console.print(f"[bold]编排轨迹/思维导图：[/]{slug}_{ts}_trace.json · {slug}_{ts}_mindmap.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
