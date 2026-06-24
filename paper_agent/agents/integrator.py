"""v2 Integrator — stitch the parallel chapter drafts into one coherent report,
then a deterministic polish pass that appends the orchestration summary.

``integrate`` (strong model): reads all ``section_drafts`` plus the conversation
digest and the globally-numbered reference list, and emits a UNIFIED report —
consistent voice, smooth transitions, cross-section de-duplication, a methods
comparison table, a timeline, and a research-gaps section. Drafts keep their
substance and their [n] citations (already globally consistent from the writers).

``polish`` (deterministic, no LLM): appends an auto-generated "Research Process"
footer that surfaces the orchestration (complexity, experts, turns, evidence, API
cost) — the explainable layer — and snapshots ``tools.metrics`` into state for the
trace. Keeping polish LLM-free avoids a second expensive pass on already-good prose.
"""
from __future__ import annotations

from .. import utils
from ..graph.state import DraftedSection
from ..graph.v2_common import append_log, conversation_digest, evidence_references
from ..mind_map import mind_map as mm
from ..tools import metrics
from ..tools.llm import get_llm, invoke_retry

INTEGRATOR_MAX_TOKENS = 8192

_SYSTEM = (
    "You are a senior researcher finalizing a literature survey from independently "
    "written chapter drafts. Produce ONE coherent Markdown report.\n"
    "Requirements:\n"
    "  - A `# <Topic>` title + 2-3 paragraph overview.\n"
    "  - The chapter material in a logical order, with smooth transitions between "
    "chapters and cross-references where they reinforce each other.\n"
    "  - Remove redundancy across chapters (the same paper cited for the same point).\n"
    "  - Preserve every [n] citation exactly (they index the reference list).\n"
    "  - Add a `## Methods Comparison` Markdown TABLE (Method | Key Idea | Strength | "
    "Limitation) covering the representative methods.\n"
    "  - Add a `## Timeline` list of landmark works by year.\n"
    "  - Add a `## Research Gaps & Future Directions` section grounded in the evidence.\n"
    "  - End with a `## References` section using the provided REFERENCE LIST verbatim.\n"
    "Never fabricate papers, results, or [n] numbers not in the material."
)


def _drafts_block(drafts: list[DraftedSection]) -> str:
    return "\n\n".join(f"## {d.title}\n{d.content}" for d in drafts) if drafts else "(no chapter drafts)"


def integrate(state) -> dict:
    topic = state["topic"]
    drafts = state.get("section_drafts", []) or []
    all_evidence = state.get("all_evidence", []) or []
    root = state.get("mind_map")

    prompt = (
        f"Topic: {topic}\n\n"
        f"=== CHAPTER DRAFTS (unify these; keep their [n] citations) ===\n{_drafts_block(drafts)}\n\n"
        f"=== KEY FINDINGS (conversation digest) ===\n{conversation_digest(state)}\n\n"
        f"=== MIND MAP STRUCTURE ===\n"
        + ("\n".join(mm.collect_concepts(root)) if root else "(empty)")
        + f"\n\n=== REFERENCE LIST (use verbatim for the References section) ===\n{evidence_references(all_evidence)}\n\n"
        f"Write the complete unified survey report."
    )
    utils.emit("🧪", "Integrator", f"整合 {len(drafts)} 章草稿为统一报告...")
    resp = invoke_retry(
        lambda: get_llm("integrator", max_tokens=INTEGRATOR_MAX_TOKENS, timeout=300).invoke(
            [("system", _SYSTEM), ("human", prompt)]
        ),
        "integrator",
    )
    content = (resp.content if resp and resp.content else "") or ""
    if not content:
        utils.emit("⚠️", "Integrator", "整合器返回空内容；回退到拼接草稿")
        content = "# " + topic + "\n\n" + _drafts_block(drafts)
    meta = getattr(resp, "response_metadata", {}) or {}
    if meta.get("finish_reason") == "length":
        utils.emit("⚠️", "Integrator", "报告可能被 max_tokens 截断（finish_reason=length）")
    return {"integrated_report": content}


def _process_footer(state) -> str:
    plan = state.get("research_plan")
    conv = state.get("conversation")
    all_evidence = state.get("all_evidence", []) or []
    root = state.get("mind_map")
    perspectives = state.get("perspectives", []) or []
    snap = metrics.counter.snapshot()
    # Find the saturation stop reason in the log (last [Saturation] STOP line).
    reason = ""
    for line in reversed(state.get("orchestration_log", []) or []):
        if line.startswith("[Saturation] STOP"):
            reason = line.split("—", 1)[-1].strip()
            break
    names = ", ".join(p.name for p in perspectives) or "n/a"
    return (
        "\n\n---\n\n## Research Process\n\n"
        f"This report was produced by a multi-agent pipeline: an Orchestrator sized the "
        f"topic, {len(perspectives)} expert perspectives held a simulated conversation "
        f"({getattr(conv, 'current_round', 0)} turns), evidence was organized into a "
        f"dynamic mind map, and chapter drafts were written in parallel then integrated.\n\n"
        f"- **Complexity**: {getattr(plan, 'complexity', None).value if plan and getattr(plan, 'complexity', None) else 'n/a'}\n"
        f"- **Perspectives**: {names}\n"
        f"- **Conversation turns**: {getattr(conv, 'current_round', 0)}"
        + (f" (stopped: {reason})" if reason else "") + "\n"
        f"- **Evidence collected**: {len(all_evidence)}\n"
        f"- **Mind map concept nodes**: {mm.count_nodes(root) if root else 0}\n"
        f"- **LLM calls**: {snap['api_calls']} | **Tokens**: {snap['tokens']:,}\n"
    )


def polish(state) -> dict:
    report = (state.get("integrated_report") or "").rstrip()
    if not report:
        report = "# " + (state.get("topic") or "Survey") + "\n\n(No report generated.)"
    final = report + _process_footer(state)
    snap = metrics.counter.snapshot()
    utils.emit("✨", "Polish", f"报告定稿：{len(final)} 字符，{snap['api_calls']} 次调用 / {snap['tokens']:,} tokens")
    return {
        "final_report": final,
        "total_api_calls": snap["api_calls"],
        "total_tokens_used": snap["tokens"],
        "orchestration_log": append_log(
            state,
            f"[Integrator] unified {len(state.get('section_drafts', []) or [])} chapters; "
            f"[Polish] finalized report ({len(final)} chars). "
            f"TOTAL: {snap['api_calls']} LLM calls, {snap['tokens']:,} tokens",
        ),
    }
