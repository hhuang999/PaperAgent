"""Offline end-to-end test for PaperAgent (v1 / v1.1 / v2).

Tavily (the primary retrieval backend) is faked with real fixture papers so the
test makes no network calls for retrieval, while the ENTIRE rest of each pipeline
runs for real: the live SiliconFlow LLM drives every agent, and the full LangGraph
graphs execute (v1 single-wave; v1.1 adaptive waves + 3-stage writer; v2
perspective-guided conversation + mind map + parallel writers). Validates everything
that can fail except the Tavily HTTP calls themselves.

Run:
    conda activate vb
    python tests/offline_e2e.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paper_agent.tools.semantic_scholar as s2        # noqa: E402
import paper_agent.tools.tavily_search as tavily        # noqa: E402
from paper_agent import config, utils                   # noqa: E402
from paper_agent.graph.main_graph import build_app      # noqa: E402
from paper_agent.mind_map import mind_map as mm         # noqa: E402

# --------------------------------------------------------------------------- #
# Fixture: real papers (LLM reasoning + tool-using agents) in S2 JSON shape.
# --------------------------------------------------------------------------- #
def _p(pid, title, year, cites, authors, abstract, venue=""):
    return {
        "paperId": pid, "title": title, "year": year, "citationCount": cites,
        "venue": venue, "abstract": abstract,
        "authors": [{"name": a} for a in authors],
        "externalIds": {}, "tldr": None,
    }


SEED = _p(
    "react2022", "ReAct: Synergizing Reasoning and Acting in Language Models", 2022, 4500,
    ["Shunyu Yao", "Jeffrey Zhao", "Dian Yu", "Nan Du", "Yuan Cao"],
    "While large language models (LLMs) show impressive reasoning and acting "
    "capabilities on their own, we study how to interleave reasoning traces and "
    "task-specific actions in a synergistic manner. We introduce ReAct, a general "
    "paradigm that combines reasoning (thinking steps that guide the model) with "
    "acting (calling external tools such as search engines or knowledge bases). "
    "ReAct prompts the LLM to emit both verbal reasoning and actions to external "
    "tools, then grounds each step on tool observations, reducing hallucination and "
    "improving decision making. On question answering and fact verification, ReAct "
    "outperforms pure chain-of-thought and acting baselines.",
    "NeurIPS",
)
SEED["references"] = [
    {"citedPaper": {"title": "Chain-of-Thought Prompting Elicits Reasoning in LLMs"}},
    {"citedPaper": {"title": "PAL: Program-aided Language Models"}},
]
SEED["citations"] = [
    {"citingPaper": {"title": "Reflexion: Language Agents with Verbal Reinforcement Learning"}},
    {"citingPaper": {"title": "Tree of Thoughts: Deliberate Problem Solving with LLMs"}},
]

POOL = [
    SEED,
    _p("cot2022", "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", 2022, 12000,
       ["Jason Wei", "Xuezhi Wang", "Dale Schuurmans", "Maarten Bosma"],
       "We show that chain-of-thought prompting—providing a few exemplars where the "
       "reasoning steps are written out—substantially improves the ability of large "
       "language models to perform complex reasoning. On math, commonsense and "
       "symbolic benchmarks, CoT prompting enables LLMs to solve multi-step problems "
       "they otherwise fail, and the gains scale with model size.", "NeurIPS"),
    _p("sc2022", "Self-Consistency Improves Chain of Thought Reasoning in Language Models", 2022, 5000,
       ["Xuezhi Wang", "Jason Wei", "Dale Schuurmans"],
       "Self-consistency replaces greedy decoding in chain-of-thought with a "
       "sample-and-marginalize strategy: sample many diverse reasoning paths and "
       "select the most common final answer. This simple method improves accuracy on "
       "arithmetic and reasoning benchmarks, reducing the variance of a single CoT path.", "ICLR"),
    _p("tot2023", "Tree of Thoughts: Deliberate Problem Solving with Large Language Models", 2023, 2000,
       ["Shunyu Yao", "Dian Yu", "Jeffrey Zhao", "Yuan Cao"],
       "We frame language model reasoning as search over a tree of intermediate "
       "thoughts. At each step the model generates, evaluates and explores multiple "
       "candidate thoughts using breadth- or depth-first search, enabling lookahead "
       "and backtracking. Tree of Thoughts (ToT) solves tasks requiring planning and "
       "search where linear CoT fails.", "NeurIPS"),
    _p("toolformer2023", "Toolformer: Language Models Can Teach Themselves to Use Tools", 2023, 2500,
       ["Timo Schick", "Jane Dwivedi-Yu", "Roberto Dessì"],
       "Toolformer enables a language model to teach itself, via self-supervision, "
       "when and how to call external APIs by inserting API calls inline in its "
       "generation. The model learns to emit tool calls only when they reduce "
       "perplexity, giving tool use for free at inference.", "NeurIPS"),
    _p("reflexion2023", "Reflexion: Language Agents with Verbal Reinforcement Learning", 2023, 1500,
       ["Noah Shinn", "Federico Cassano", "Ashwin Gopinath"],
       "Reflexion equips an agent with self-reflection: after acting, it receives a "
       "textual feedback signal summarising its mistakes and stores it in an episodic "
       "memory buffer that guides the next attempt. This verbal reinforcement learning "
       "improves performance on coding, decision-making and reasoning tasks without "
       "updating weights.", "NeurIPS"),
    _p("pal2022", "PAL: Program-aided Language Models", 2022, 1800,
       ["Luyu Gao", "Aman Madaan", "Shuyan Zhou"],
       "Program-aided language models (PAL) decouple reasoning from computation: the "
       "LLM generates a program (Python) that encodes the reasoning steps and offloads "
       "the arithmetic to a deterministic interpreter, avoiding calculation errors "
       "common in pure chain-of-thought.", "ICML"),
    _p("ps2023", "Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought by Large Language Models", 2023, 800,
       ["Lei Wang", "Wanyu Xu", "Yihuai Lan"],
       "Zero-shot chain-of-thought is improved by explicitly asking the model to first "
       "devise a plan to decompose the task into subtasks and then carry it out step "
       "by step. Plan-and-Solve reduces reasoning errors from the vague single 'think "
       "step by step' cue.", "ACL"),
    _p("selfrefine2023", "Self-Refine: Iterative Refinement with Self-Feedback", 2023, 1500,
       ["Aman Madaan", "Niket Tandon", "Prakhar Gupta"],
       "Self-Refine shows a single LLM can iteratively improve its own outputs: "
       "generate, then produce feedback on the output, then refine using that feedback, "
       "looping until a stopping criterion. It needs no extra training data or models "
       "and improves tasks from dialogue to code optimization.", "NeurIPS"),
    _p("rewoo2023", "ReWOO: Decoupling Reasoning from Tools", 2023, 300,
       ["Binfeng Xu", "Xukun Liu", "Shuang Li"],
       "ReWOO decouples reasoning from tool execution: the model first writes a "
       "complete plan of tool calls with variable placeholders, executes them all, "
       "then substitutes observations back. This cuts token usage and removes the "
       "need to feed tool outputs back into the prompt for each reasoning step."),
    _p("selfask2022", "Measuring and Narrowing the Compositionality Gap in Language Models", 2022, 700,
       ["Ofir Press", "Muru Zhang", "Sarah K. Srivastava"],
       "Self-Ask decomposes a multi-hop question into sub-questions the model answers "
       "with a search engine, then combines the answers. It narrows the "
       "compositionality gap on multi-hop QA by structuring follow-up queries."),
    _p("toolllm2023", "ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs", 2023, 600,
       ["Yujia Qin", "Shihao Liang", "Yining Ye"],
       "ToolLLM trains LLMs to use a large collection of real-world REST APIs via "
       "automatically constructed instruction data and a DFSDT search strategy, "
       "scaling tool use to thousands of heterogeneous APIs with multi-step planning."),
]

_BY_ID = {p["paperId"]: p for p in POOL}


def _fake_search_papers(query, max_results=5):
    # max_results=1 is seed resolution (→ seed); otherwise surface the pool.
    if max_results == 1:
        return [SEED]
    nbrs = [p for p in POOL if p["paperId"] != SEED["paperId"]]
    return nbrs[: (max_results or 5)]


def _fake_search(query, limit=None, fields=None):
    nbrs = [p for p in POOL if p["paperId"] != SEED["paperId"]]
    return nbrs[: (limit or 5)]


def _fake_get_paper(pid, fields=None):
    return _BY_ID.get(pid)


def _fake_resolve_seed(seed):
    return SEED


def _install_fakes() -> None:
    """Patch ONLY the network layer; LLM calls stay live."""
    tavily.search_papers = _fake_search_papers
    tavily.search = lambda *a, **k: []
    s2.search = _fake_search
    s2.get_paper = _fake_get_paper
    s2.resolve_seed = _fake_resolve_seed
    config.USE_CACHE = False


# --------------------------------------------------------------------------- #
# Per-mode runners
# --------------------------------------------------------------------------- #
SEED_QUERY = "ReAct Synergizing Reasoning and Acting"


def run_v11() -> bool:
    print("=" * 70)
    print("OFFLINE E2E (v1.1) — Tavily faked, LLM agents + graph LIVE")
    print("=" * 70)
    t0 = time.time()
    result = build_app("v1.1").invoke({"seed_input": SEED_QUERY}, config={"recursion_limit": config.RECURSION_LIMIT})
    dt = time.time() - t0
    report = result.get("final_report", "") or ""
    sections = result.get("completed_sections", []) or []
    outline = result.get("outline", []) or []
    drafts = result.get("section_drafts", []) or []
    pool = result.get("shared_paper_pool", []) or []
    print(f"sections: {len(outline)} planned, {len(sections)} completed | pool {len(pool)} | drafts {len(drafts)} | report {len(report)} chars | {dt:.1f}s")

    ok = True
    if not outline:
        print("FAIL v1.1: no outline"); ok = False
    if not sections:
        print("FAIL v1.1: no sections"); ok = False
    if len(report) < 500:
        print("FAIL v1.1: report too short"); ok = False
    if not drafts:
        print("FAIL v1.1: no drafts"); ok = False
    print("v1.1:", "PASS ✅" if ok else "FAIL ❌")
    return ok


def run_v1() -> bool:
    print("\n" + "-" * 70)
    print("V1 SMOKE — original single-wave/single-writer flow (--mode v1)")
    print("-" * 70)
    try:
        r1 = build_app("v1").invoke({"seed_input": SEED_QUERY}, config={"recursion_limit": 120})
        rep1 = r1.get("final_report", "") or ""
        ok = len(rep1) > 200
        print(f"v1 report len: {len(rep1)} chars -> {'OK ✅' if ok else 'FAIL ❌'}")
        return ok
    except Exception as exc:  # noqa: BLE001
        print(f"v1 smoke FAILED: {exc}")
        return False


def run_v2() -> bool:
    print("\n" + "-" * 70)
    print("V2 E2E — perspective conversation + mind map + parallel writers (Tavily faked, LLM LIVE)")
    print("-" * 70)
    # Cap turns so the offline test stays fast; saturation usually stops it sooner anyway.
    config.V2_MAX_ROUNDS_OVERRIDE = 3
    try:
        t0 = time.time()
        result = build_app("v2").invoke({"topic": SEED_QUERY}, config={"recursion_limit": config.V2_RECURSION_LIMIT})
        dt = time.time() - t0
    finally:
        config.V2_MAX_ROUNDS_OVERRIDE = None

    report = result.get("final_report", "") or ""
    plan = result.get("research_plan")
    perspectives = result.get("perspectives", []) or []
    conv = result.get("conversation")
    all_ev = result.get("all_evidence", []) or []
    root = result.get("mind_map")
    outline = result.get("outline", []) or []
    drafts = result.get("section_drafts", []) or []

    print(
        f"complexity={plan.complexity.value if plan else None} | perspectives={len(perspectives)} "
        f"| turns={conv.current_round if conv else 0} | evidence={len(all_ev)} "
        f"| mindmap_nodes={mm.count_nodes(root) if root else 0} | chapters={len(outline)} "
        f"| drafts={len(drafts)} | report={len(report)} chars | {dt:.1f}s"
    )

    ok = True
    if not perspectives:
        print("FAIL v2: no perspectives"); ok = False
    if conv is None or conv.current_round < 1:
        print("FAIL v2: conversation did not run"); ok = False
    if root is None or mm.count_nodes(root) < 2:
        print("FAIL v2: mind map too small"); ok = False
    if not outline:
        print("FAIL v2: no outline"); ok = False
    if not drafts:
        print("FAIL v2: no section drafts"); ok = False
    if len(report) < 500:
        print("FAIL v2: report too short"); ok = False
    if not result.get("orchestration_log"):
        print("FAIL v2: no orchestration log"); ok = False
    print("v2:", "PASS ✅" if ok else "FAIL ❌")
    return ok


def main() -> int:
    _install_fakes()
    utils.set_sink(lambda e, a, m: print(f"{e} {a}: {m}"))
    utils.set_verbose(False)

    ok = True
    ok = run_v11() and ok
    ok = run_v1() and ok
    ok = run_v2() and ok

    print("\n" + "=" * 70)
    print("FINAL:", "ALL PASS ✅ (v1.1 + v1 + v2 offline; Tavily faked)" if ok else "FAILURES ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
