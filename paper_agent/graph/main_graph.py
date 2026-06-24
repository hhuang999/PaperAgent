"""Main orchestrator graph — Orchestrator-Worker (map-reduce) over sections.

    START → bootstrap → planner → [Send → section_worker ×N (parallel)] → writer → END

The Planner produces the outline; one ``Send`` per section fans out to the shared
``section_worker`` subgraph (which itself runs retrieve→read→critique). After all
parallel workers finish, their ``completed_sections`` (reduced via operator.add)
flow into the Writer, which renders the final report.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .. import config, utils
from ..agents.consistency import check_consistency
from ..agents.planner import plan
from ..agents.writer import write
from ..graph.section_subgraph import build_section_subgraph
from ..graph.section_subgraph_v11 import build_section_subgraph_v11
from ..graph.state import MainState, PaperInfo, SectionOutline, V2MainState
from ..graph.writer_pipeline import build_draft_subgraph, fan_out_drafts, polish, sort_sections
from ..tools import semantic_scholar as s2
from ..tools import tavily_search

# v2.0 imports
from ..agents.integrator import integrate as v2_integrate
from ..agents.integrator import polish as v2_polish
from ..agents.knowledge_organizer import organize as v2_organize
from ..agents.orchestrator import orchestrate as v2_orchestrate
from ..agents.outline_generator import generate_outline as v2_generate_outline
from ..agents.perspective_discoverer import discover_perspectives as v2_discover_perspectives
from ..agents.section_writer import build_section_writer_subgraph
from ..graph.conversation_subgraph import build_conversation_subgraph
from ..graph.v2_common import conversation_digest, evidence_block, evidence_references

_CONTEXT_TITLES = 15


def _build_seed_context(raw: dict) -> str:
    """Grounding for the Planner: titles of the seed's references & citations."""
    titles: list[str] = []
    for key in ("references", "citations"):
        for item in (raw.get(key) or [])[:_CONTEXT_TITLES]:
            paper = item.get("citedPaper") or item.get("citingPaper") or item
            t = (paper.get("title") or "").strip()
            if t:
                titles.append(f"- {t}")
    return "\n".join(titles[:_CONTEXT_TITLES])


def _resolve_seed(seed_input: str):
    """Resolve the seed into a raw paper dict (+ Planner context).

    Tavily is the PRIMARY backend (always available). Semantic Scholar is tried
    first ONLY when an API key is configured, because its metadata (authors,
    citation counts, references) is richer — but its failures are tolerated."""
    if config.S2_API_KEY:
        try:
            raw = s2.resolve_seed(seed_input)
            if raw:
                return raw, _build_seed_context(raw)
        except Exception as exc:  # noqa: BLE001 — S2 is best-effort
            utils.debug("⚠️", "Bootstrap", f"S2 seed lookup failed, falling back to Tavily: {exc}")
    papers = tavily_search.search_papers(seed_input, max_results=1)
    if papers:
        return papers[0], ""
    return None, ""


def bootstrap(state: MainState) -> dict:
    """Resolve the raw seed input into a PaperInfo (+ reference context)."""
    seed_input = state["seed_input"]
    raw, context = _resolve_seed(seed_input)
    if not raw:
        utils.emit("⚠️", "Bootstrap", f"无法解析种子论文“{seed_input}”，将使用输入文本作为种子继续")
        seed = PaperInfo(paper_id="seed", title=seed_input, abstract=None)
        return {"seed_paper": seed, "topic": seed_input, "seed_context": ""}
    seed = s2.dict_to_paper_info(raw)
    src = f" — {seed.url}" if seed.url else ""
    utils.emit("🌱", "Bootstrap", f"种子论文：{seed.title} ({seed.year}){src}")
    return {"seed_paper": seed, "topic": seed.title, "seed_context": context}


def fan_out_sections(state: MainState) -> list[Send]:
    """Map: emit one Send per outline section into the shared worker subgraph.

    NB: only ``section_outline`` + ``revision_count`` are sent. ``topic`` is NOT
    put in the worker payload/state, because every parallel worker would otherwise
    write it back to the parent's plain (no-reducer) ``topic`` channel and raise
    InvalidUpdateError. The only overlapping key is ``completed_sections`` (which
    has an operator.add reducer, so parallel writes merge correctly)."""
    return [
        Send("section_worker", {"section_outline": sec, "revision_count": 0})
        for sec in state["outline"]
    ]


def build_graph_v1():
    """v1.0 flow — single wave, single Writer. Used by ``--mode v1``."""
    g = StateGraph(MainState)
    g.add_node("bootstrap", bootstrap)
    g.add_node("planner", plan)
    g.add_node("section_worker", build_section_subgraph())   # compiled subgraph as a node
    g.add_node("writer", write)

    g.add_edge(START, "bootstrap")
    g.add_edge("bootstrap", "planner")
    g.add_conditional_edges("planner", fan_out_sections, ["section_worker"])
    g.add_edge("section_worker", "writer")   # fires once after all parallel workers finish
    g.add_edge("writer", END)
    return g.compile()


# --------------------------------------------------------------------------- #
# v1.1 — wave execution + 3-stage writer
# --------------------------------------------------------------------------- #
def _sections_of(outline: list[SectionOutline], difficulty: str) -> list[SectionOutline]:
    return [s for s in (outline or []) if s.difficulty == difficulty]


def _worker_payload(state: MainState, section: SectionOutline) -> dict:
    """Build a v1.1 section-worker Send payload.

    ``adaptive`` gates difficulty tuning in retrieve/read; ``shared_context`` is a
    read-only snapshot of the cross-section pool accumulated by earlier waves. These
    keys live only in ``SectionWorkerState`` (never written back to MainState)."""
    return {
        "section_outline": section,
        "adaptive": True,
        "shared_context": list(state.get("shared_paper_pool", []) or []),
        "revision_count": 0,
    }


def wave_simple(_: MainState) -> dict:
    return {"wave_index": 1}


def wave_medium(_: MainState) -> dict:
    return {"wave_index": 2}


def wave_hard(_: MainState) -> dict:
    return {"wave_index": 3}


def route_wave_simple(state: MainState):
    secs = _sections_of(state.get("outline", []), "simple")
    if secs:
        return [Send("section_worker", _worker_payload(state, s)) for s in secs]
    return ["wave_medium"]   # empty wave → skip to next


def route_wave_medium(state: MainState):
    secs = _sections_of(state.get("outline", []), "medium")
    if secs:
        return [Send("section_worker", _worker_payload(state, s)) for s in secs]
    return ["wave_hard"]


def route_wave_hard(state: MainState):
    secs = _sections_of(state.get("outline", []), "hard")
    if secs:
        return [Send("section_worker", _worker_payload(state, s)) for s in secs]
    return ["sort_sections"]


def route_next(state: MainState) -> str:
    """After a wave's parallel workers join, advance to the next wave (or the
    writer). Fires once per wave (proven barrier semantics)."""
    idx = state.get("wave_index", 0)
    return {1: "wave_medium", 2: "wave_hard"}.get(idx, "sort_sections")


def build_graph_v11():
    """v1.1 flow — 3 difficulty waves (shared pool) + adaptive sections + 3-stage
    Writer. Used by ``--mode v1.1`` (default)."""
    g = StateGraph(MainState)
    g.add_node("bootstrap", bootstrap)
    g.add_node("planner", plan)
    g.add_node("wave_simple", wave_simple)
    g.add_node("wave_medium", wave_medium)
    g.add_node("wave_hard", wave_hard)
    g.add_node("section_worker", build_section_subgraph_v11())
    g.add_node("sort_sections", sort_sections)
    g.add_node("draft_worker", build_draft_subgraph())
    g.add_node("consistency_check", check_consistency)
    g.add_node("polish", polish)

    g.add_edge(START, "bootstrap")
    g.add_edge("bootstrap", "planner")
    g.add_edge("planner", "wave_simple")
    # Each wave fans out its sections (or skips to the next wave if empty).
    g.add_conditional_edges("wave_simple", route_wave_simple, ["section_worker", "wave_medium"])
    g.add_conditional_edges("wave_medium", route_wave_medium, ["section_worker", "wave_hard"])
    g.add_conditional_edges("wave_hard", route_wave_hard, ["section_worker", "sort_sections"])
    # Barrier after each wave → advance.
    g.add_conditional_edges("section_worker", route_next, ["wave_medium", "wave_hard", "sort_sections"])
    # 3-stage writer.
    g.add_conditional_edges("sort_sections", fan_out_drafts, ["draft_worker", "consistency_check"])
    g.add_edge("draft_worker", "consistency_check")
    g.add_edge("consistency_check", "polish")
    g.add_edge("polish", END)
    return g.compile()


# --------------------------------------------------------------------------- #
# v2.0 — perspective-guided conversation + mind map + parallel writers
# --------------------------------------------------------------------------- #
def fan_out_writers(state: V2MainState):
    """Map: one Send per outline chapter into the shared section_writer subgraph.

    Each writer gets its own evidence block (with GLOBAL [n] numbers, built here from
    the chapter's ``relevant_evidence_ids``) plus shared context (digest + full
    reference list). Returns ``["integrate"]`` when there is no outline so the
    integrator still runs and produces a (degenerate) report instead of crashing.

    Worker payload keys (``writer_*``) deliberately do NOT exist in ``V2MainState``,
    so the parallel merge only touches the reduced ``section_drafts`` channel."""
    outline = state.get("outline", []) or []
    all_evidence = state.get("all_evidence", []) or []
    if not outline:
        return ["integrate"]
    global_context = (
        f"Survey topic: {state['topic']}\n"
        f"Key findings (conversation digest):\n{conversation_digest(state)}\n\n"
        f"Full reference list (global [n] scheme):\n{evidence_references(all_evidence)}"
    )
    return [
        Send(
            "section_writer",
            {
                "writer_topic": state["topic"],
                "writer_outline": sec,
                "writer_evidence_block": evidence_block(sec.relevant_evidence_ids, all_evidence),
                "writer_global_context": global_context,
            },
        )
        for sec in outline
    ]


def build_graph_v2():
    """v2 flow — STORM conversation + Co-STORM mind map + Anthropic-style parallel writers.

        START → orchestrate → discover_perspectives → research_conversation(subgraph)
              → organize_knowledge → generate_outline → [Send → section_writer ×N]
              → integrate → polish → END

    Uses ``V2MainState``. The conversation subgraph shares this schema (runs once);
    only ``section_drafts`` is a reducer (parallel writers)."""
    g = StateGraph(V2MainState)
    g.add_node("orchestrate", v2_orchestrate)
    g.add_node("discover_perspectives", v2_discover_perspectives)
    g.add_node("research_conversation", build_conversation_subgraph())
    g.add_node("organize_knowledge", v2_organize)
    g.add_node("generate_outline", v2_generate_outline)
    g.add_node("section_writer", build_section_writer_subgraph())
    g.add_node("integrate", v2_integrate)
    g.add_node("polish", v2_polish)

    g.add_edge(START, "orchestrate")
    g.add_edge("orchestrate", "discover_perspectives")
    g.add_edge("discover_perspectives", "research_conversation")
    g.add_edge("research_conversation", "organize_knowledge")
    g.add_edge("organize_knowledge", "generate_outline")
    g.add_conditional_edges("generate_outline", fan_out_writers, ["section_writer", "integrate"])
    g.add_edge("section_writer", "integrate")  # barrier: fires once after all parallel writers join
    g.add_edge("integrate", "polish")
    g.add_edge("polish", END)
    return g.compile()


def build_app(mode: str = "v1.1"):
    """Select the orchestration graph by mode (``v1`` original | ``v1.1`` adaptive | ``v2`` conversation)."""
    mode = (mode or "v1.1").strip().lower()
    if mode in ("v2", "2", "2.0"):
        return build_graph_v2()
    if mode in ("v1", "1", "1.0"):
        return build_graph_v1()
    return build_graph_v11()


# Shared compiled instance (graph objects are reusable / thread-safe to invoke).
APP = build_app(config.ORCHESTRATION_MODE)


def run(seed_input: str, mode: str = "v1.1") -> str:
    """Run the v1/v1.1 pipeline and return the final Markdown report."""
    app = build_app(mode)
    result = app.invoke(
        {"seed_input": seed_input}, config={"recursion_limit": config.RECURSION_LIMIT}
    )
    return result.get("final_report", "")


def run_v2(topic: str) -> dict:
    """Run the v2 pipeline on a TOPIC (not a seed paper) and return the full final state.

    v2 starts from a topic string (the Orchestrator does its own initial retrieval),
    uses the deeper recursion limit, and returns the whole result dict so callers can
    read ``final_report``, ``orchestration_log``, ``mind_map``, and the metrics."""
    app = build_app("v2")
    return app.invoke({"topic": topic}, config={"recursion_limit": config.V2_RECURSION_LIMIT})
