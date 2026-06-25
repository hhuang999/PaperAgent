# PaperAgent v2

> A multi-agent academic research system with perspective-guided conversation and adaptive orchestration, built on LangGraph.

Given a research topic, PaperAgent produces a cited Markdown literature survey. v2 replaces the static pipeline of fixed agents with a **simulated multi-perspective conversation** (à la Stanford STORM), a **dynamic knowledge graph / mind map** that tracks what has been discovered (à la Co-STORM), and an **orchestrator that scales the workforce to the topic's complexity** (à la Anthropic's multi-agent research system). Every orchestration decision is logged, so a run leaves behind a fully explainable trace.

> A personal project / research prototype, not a production tool. Retrieval is web-search-based (Tavily), so depth is bounded by abstracts and snippets. LLM via SiliconFlow (OpenAI-compatible DeepSeek models).

## Repository branches

| Branch | Content | Notes |
|---|---|---|
| **`main`** (default) | **v2.0** — perspective-guided conversation + mind map | What you see by default; the current development version |
| `v1.1` | v1.1 — ArchiDocGen-style adaptive orchestration (waves + 3-stage writer) | The prior version; switch with `git checkout v1.1` |

Both are runnable via `--mode v2` (default) / `--mode v1.1` / `--mode v1`.

---

## Motivation

I'm interested in *agent orchestration* — how a controller decides who does what, when to stop, and how to spend a limited budget. Academic surveying is a good test bed: the task is open-ended, the value is in asking the right questions rather than the first keyword search, and "good enough" is genuinely hard to define. STORM/Co-STORM and the ArchiDocGen pattern (outline → per-section retrieve+generate → polish) suggested that a *conversation* between perspective-bound experts, organized into a living knowledge graph, could discover deeper, less redundant material than single-shot retrieval. v2 is an exploration of that idea.

## Architecture

```mermaid
flowchart TD
    S([START: topic]) --> Orc["<b>Orchestrator</b><br/>initial retrieval → complexity<br/>→ ResearchPlan (experts / turns / moderator)"]
    Orc --> Disc["<b>PerspectiveDiscoverer</b><br/>2–5 academic lenses<br/>(name + description + seed questions)"]
    Disc --> Conv["<b>Research Conversation</b> (subgraph)"]
    subgraph ConvLoop [conversation loop · per turn]
        T1["select_next_speaker<br/>(turn policy)"] --> T2["generate_utterance<br/>(Expert / Moderator)"]
        T2 --> T3["retrieve_if_needed<br/>(Tavily, on ASK/FOLLOW_UP)"]
        T3 --> T4["update_mind_map<br/>(file evidence → concept node)"]
        T4 --> T5{"check_saturation<br/>novelty + budget"} -.->|continue| T1
    end
    Conv --> Org["<b>KnowledgeOrganizer</b><br/>merge siblings · refresh saturation"]
    Org --> Out["<b>OutlineGenerator</b><br/>mind map → 5–8 chapters<br/>(each → evidence ids)"]
    Out --> SW["<b>SectionWriters</b> (parallel, Send)<br/>one per chapter · global [n] citations"]
    SW --> Int["<b>Integrator</b><br/>unify · dedup · methods table · timeline · gaps · references"]
    Int --> Pol["<b>Polish</b><br/>+ Research-Process footer · metrics snapshot"]
    Pol --> E([END: report + trace + mind map])
    T5 -->|stop| Org
```

## Key design decisions

**Why a multi-perspective simulated conversation instead of direct keyword search?** STORM's central insight is that *good questions matter more than good searches*. Rather than have one planner emit a fixed query list, PaperAgent first establishes the distinct academic lenses on a topic (methodological, theoretical, empirical, …) and gives each to a dedicated expert who asks, follows up, answers, and challenges in turn. Different lenses probe different failure modes — the theoretical expert asks *why* a method works while the efficiency expert asks *what it costs* — so the conversation surfaces material a single perspective would miss. Each turn's question becomes a fresh retrieval query, so the search itself adapts to what the conversation has already learned.

**Why generate workers dynamically instead of fixing the agent count?** Borrowed from Anthropic's orchestrator-worker pattern: effort should match complexity. The Orchestrator reads the initial retrieval and judges the topic `simple`, `moderate`, or `complex`, then scales the plan — a simple topic gets 2 experts and 3 turns with no moderator; a complex one gets 5 experts, 10 turns, and a Moderator that intervenes when the discussion stalls. A fixed pipeline either over-spends on easy topics or under-covers hard ones; dynamic sizing avoids both.

**Why track knowledge state in a dynamic mind map?** This is Co-STORM's contribution: as evidence is retrieved it is *filed* under the concept it supports (decided by a light model), so the tree grows organically — `Methods → Process Reward Models → (3 evidence)`. The map does three jobs at once: it prevents the same paper being re-retrieved and re-discussed (dedup by URL/content), it exposes *gaps* (concepts with little evidence) that experts then ask about, and it gives the outline generator a ready-made chapter structure instead of asking it to invent one from a flat list.

**Why saturation as the stop condition?** Fixed turn counts are a guess — too few leaves coverage thin, too many waste budget re-treading ground. PaperAgent computes a running novelty score from the conversation's retrieval history: of the sources surfaced in the last few turns, how many were already known? When the duplicate ratio crosses a threshold (default 0.8), the research stops early. On topics where retrieval keeps finding genuinely new material, it runs to the turn cap instead. Two hard stops back it up: the turn budget and a global API-call budget.

**Why an orchestration log?** Explainable orchestration is the point of the exercise. Every decision — the complexity call and its one-line reasoning, each perspective discovered, every conversation turn (speaker, intent, query, how many results, whether the mind map grew), the saturation verdict, the chapter outline — is appended to `orchestration_log` and serialized to `*_trace.json`. A run is therefore debuggable after the fact and, frankly, demonstrable: the trace *is* the system's reasoning made visible.

## Example output

From `--topic "Self-Consistency Improves Chain of Thought Reasoning in Language Models"` (moderate complexity → 3 experts, 6 turns, 33 evidence, 28 mind-map nodes, 7 chapters, ~35k-char report):

> ## The Core Self-Consistency Framework
>
> The self-consistency decoding strategy, introduced by Wang et al. [21] and published at ICLR 2023, replaces the naive greedy decoding used in standard chain-of-thought prompting with a three-stage ensemble procedure. First, instead of taking the single most probable reasoning path, the language model is prompted to generate **k diverse reasoning paths** via temperature sampling (e.g., T = 0.7) [21,3]. … Empirically, self-consistency yields substantial accuracy improvements over single-path CoT: using PaLM-540B with k = 40, GSM8K rose from 74.1% to 78.0%, SVAMP from 80.4% to 86.5%, and last-letter concatenation from 70.8% to 97.6% [4,21].
>
> | Benchmark | Greedy CoT | Self-Consistency | Gain |
> |---|---|---|---|
> | GSM8K (arithmetic) | 74.1% | 78.0% | +3.9% |
> | StrategyQA (commonsense) | 73.5% | 81.6% | +8.1% |
> | Last-Letter Concat. (symbolic) | 70.8% | 97.6% | +26.8% |

The report also includes a **Methods Comparison** table, a **Timeline**, **Research Gaps & Future Directions**, a globally-numbered **References** list, and an auto-generated **Research Process** footer (complexity / experts / turns / evidence / API cost).

## Orchestration trace example

Excerpt from `*_trace.json` (the full run logs every turn):

```json
[
  "[Orchestrator] Initial retrieval: 5 foundational papers",
  "[Orchestrator] Complexity: moderate — The topic is a single well-defined technique with a short history, yet it spans multiple reasoning benchmarks, has spawned non-trivial variants, and still has open questions around cost-quality trade-offs.",
  "[Orchestrator] Plan: 3 experts, 6 conversation turns, moderator=OFF, saturation_threshold=0.8",
  "[PerspectiveDiscoverer] 3 perspectives (LLM): Methodological & Algorithmic Design, Theoretical Foundations & Rationale, Empirical Performance & Practical Trade-offs",
  "[Conversation] turn 1: Methodological & Algorithmic Design [ask_question] — …what algorithmic variants exist beyond majority voting?",
  "[Retriever] turn 1 \"self-consistency aggregation mechanisms beyond majority voting\" → 5 results",
  "[MindMap] turn 1: filed 5 evidence, concept nodes 2→8",
  "[Saturation] CONTINUE — turn 1, saturation 0.00 < 0.8",
  "[MindMap] turn 3: filed 5 evidence, concept nodes 8→15",
  "[MindMap] turn 5: filed 4 evidence, concept nodes 15→24",
  "[Saturation] STOP — max turns reached (6/6)",
  "[KnowledgeOrganizer] reorganized mind map: 28→28 concept nodes, 33 evidence items filed",
  "[OutlineGenerator] 7 chapters (LLM): Introduction(4); The Core Framework(9); Algorithmic Variants(4); Theoretical Foundations(3); Empirical Performance(4); Failure Modes(3); Emerging Directions(4)",
  "[Integrator] unified 7 chapters; [Polish] finalized report (34749 chars). TOTAL: 45 LLM calls, 94,923 tokens"
]
```

The mind map is also emitted as JSON (`*_mindmap.json`) and renderable as Mermaid:

```mermaid
mindmap
  root((LLM Reasoning Verification))
    Methods
      Process Reward Models(2)
        PRM
        Step Voting
      Outcome Reward Models(1)
        ORM
      Aggregation(1)
        Self-Consistency
```

## Comparison with v1.1

| Dimension | v1.1 | v2.0 |
|---|---|---|
| Information discovery | Planner emits fixed queries → Retriever | Multi-perspective experts converse → queries emerge per turn |
| Agent count | Fixed 5 roles | Dynamic 2–8 (Orchestrator scales to complexity) |
| Stop condition | Fixed per-difficulty rounds | Saturation-adaptive (novelty heuristic) + turn/budget caps |
| Knowledge representation | Flat paper list + per-section evidence | Hierarchical mind map (concept → sub-concept → evidence) |
| Orchestration complexity | Routing + loop + 3 parallel waves | Conversation protocol + dynamic agents + turn policy + saturation |
| Writing input | Per-section paper list | Per-chapter mind-map subtree + global citation scheme |
| Explainability | None | `*_trace.json` records every decision |

v1 and v1.1 are preserved and runnable (`--mode v1` / `--mode v1.1`); v2 is the default. See **Legacy modes** below.

## Quick start

```bash
# 1. Environment (conda env `vb`, Python 3.12)
conda activate vb
uv pip install -r requirements.txt   # or: pip install -r requirements.txt

# 2. Credentials — create a .env (gitignored) with:
#    SILICONFLOW_API_KEY=sk-...     (LLM provider, OpenAI-compatible)
#    TAVILY_API_KEY=tvly-...        (primary retrieval backend)
#    (optional) SEMANTIC_SCHOLAR_API_KEY=...   for richer metadata

# 3. Run. v2 is the default and takes a TOPIC:
python -m paper_agent.main --topic "Stepwise Verification Methods for LLM Reasoning"

#    v1.1 / v1 take a SEED paper (title / Semantic Scholar id / arXiv link):
python -m paper_agent.main --seed "ReAct Synergizing Reasoning and Acting in Language Models" --mode v1.1

#    Optional flags:
python -m paper_agent.main --topic "..." --max-rounds 4 --output report.md --verbose
```

Outputs land in `output/`: the Markdown report, and (for v2) `*_trace.json` + `*_mindmap.json`. An interactive Rich demo (each agent a distinct colour) is available via `python -m paper_agent.demo`.

### Tests

```bash
# Deterministic unit tests (no LLM, no network)
python tests/test_mind_map.py          # mind-map insert / reorganize / dedup
python tests/test_conversation.py      # turn policy, saturation, termination (mocked agents)

# Agent wiring smoke (mocked LLM + mocked Tavily)
python tests/test_agents_smoke.py
python tests/test_adaptive_routing.py  # v1.1 routing regression

# Full offline e2e (Tavily faked, LLM live) — v1.1 + v1 + v2
python tests/offline_e2e.py
```

## Legacy modes (v1 / v1.1)

The original pipelines are intact and selected with `--mode`:

- **v1.1** (`--mode v1.1`, the prior default) — ArchiDocGen-style adaptive orchestration: the Planner tags each section `simple | medium | hard`; sections run in three sequential waves over a shared paper pool; an adaptive Critic loops while coverage < threshold; a three-stage Writer (parallel drafts → ConsistencyAgent → polish) renders the report.
- **v1** (`--mode v1`) — the original single-wave, single-writer flow.

Both take a seed paper via `--seed` rather than a topic.

## Project layout

```
paper_agent/
├── agents/          v2: orchestrator, perspective_discoverer, expert_agent, moderator,
│                    knowledge_organizer, outline_generator, section_writer, integrator, retriever_v2
│                    v1.1: planner, retriever, reader, critic, writer, crosscheck, consistency
├── graph/           state.py (v1/v1.1/v2 models), main_graph.py (build_app v1|v1.1|v2),
│                    conversation_subgraph.py, v2_common.py, section_subgraph(_v11), writer_pipeline
├── mind_map/        mind_map.py (pure insert/reorganize/query), visualize.py (Mermaid)
├── tools/           llm.py (SiliconFlow + structured output + retry), cache.py,
│                    tavily_search.py, semantic_scholar.py, metrics.py (call/token counter)
├── config.py        models, API keys, V2_ORCHESTRATION knobs
├── main.py          CLI (--topic/--seed, --mode, --max-rounds, --output, --verbose)
└── demo.py          Rich coloured interactive demo
tests/               test_mind_map, test_conversation, test_agents_smoke,
                    test_adaptive_routing, offline_e2e (v1 + v1.1 + v2)
```

## References

- **STORM** — Shao et al., *Assisting in Writing Wikipedia-like Articles From Scratch with Large Language Models*, NAACL 2024. Perspective-guided question asking + simulated conversation.
- **Co-STORM** — Shao et al., *Collaborative STORM: Enhancing Nuanced Text Generation by Collaborative LLM Agents and Human-AI Interaction*, EMNLP 2024. Turn-management policy + dynamic mind map.
- **Anthropic Multi-Agent Research System** — *How we built our multi-agent research system*, Anthropic Engineering blog, 2025. Orchestrator-worker with dynamic subagent generation.
- **ArchiDocGen** — ACL Industry 2025. The outline → per-section retrieve+generate → polish surveying pattern that PaperAgent v1/v1.1 mirrors.
