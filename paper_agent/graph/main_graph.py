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
from ..agents.planner import plan
from ..agents.writer import write
from ..graph.state import MainState, PaperInfo
from ..tools import semantic_scholar as s2
from ..tools import tavily_search
from .section_subgraph import build_section_subgraph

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


def build_graph():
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


# Shared compiled instance (graph objects are reusable / thread-safe to invoke).
APP = build_graph()


def run(seed_input: str) -> str:
    """Run the full pipeline and return the final Markdown report."""
    result = APP.invoke({"seed_input": seed_input}, config={"recursion_limit": 60})
    return result.get("final_report", "")
