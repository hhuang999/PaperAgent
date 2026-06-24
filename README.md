# PaperAgent

A multi-agent system that turns a single **seed paper** into a structured **literature-survey report** (Markdown). Built with [LangGraph](https://github.com/langchain-ai/langgraph) and OpenAI-compatible LLMs, it mirrors the multi-agent document-generation pattern of [ArchiDocGen](https://aclanthology.org/2025.acl-industry.43/) (ACL Industry 2025) and adapts it to academic literature surveying.

> A small research prototype / personal project — not a production tool. Retrieval is web-search-based (Tavily) rather than full-paper parsing, so depth is bounded by abstracts and snippets.

## Motivation

When you enter a new research area you don't know what to read, how the papers relate, or where the open gaps are. PaperAgent takes one seed paper and produces a "map of the field": sectioned synthesis, a method-comparison table, a timeline, and a gaps/future-directions section. It is also an exercise in porting ArchiDocGen's *adaptive* orchestration ideas — section-type routing, iterative retrieval, and a global polish pass — onto LangGraph.

## Architecture

```mermaid
flowchart TD
    S([START]) --> BOOT["Bootstrap<br/>resolve seed via Tavily"]
    BOOT --> PLAN["Planner<br/>outline + difficulty/type tags"]
    PLAN --> W1["Wave 1: simple"]
    W1 --> W2["Wave 2: medium (shared pool)"]
    W2 --> W3["Wave 3: hard (shared pool)"]
    W3 --> SORT["sort_sections<br/>global deduped citations"]
    SORT --> DRAFT["Stage 1: Draft (parallel)"]
    DRAFT --> CONSIST["Stage 2: ConsistencyAgent"]
    CONSIST --> POLISH["Stage 3: Polish + assemble"]
    POLISH --> E([END: Markdown report])

    subgraph sec["Section Worker (routes by difficulty)"]
        direction LR
        SP["simple: Retriever → Reader(light) → Finalize"]
        MP["medium: Retriever → Reader → Critic(≤1) → Finalize"]
        HP["hard: Retriever(top-10) → Reader → Critic(≤3) → CrossChecker → Finalize"]
    end
    W1 -.-> sec
    W2 -.-> sec
    W3 -.-> sec
```

## Key Design Decisions

- **Difficulty-aware routing** — the Planner tags each section `simple | medium | hard`; each runs a different-depth sub-path (simple skips the Critic and uses a light Reader; hard adds a CrossChecker).
- **Coverage-driven adaptive iteration** — the Critic emits a 0–1 coverage score; the retrieve loop continues only while coverage is below threshold *and* the difficulty's round budget remains (simple 0 / medium 1 / hard 3), instead of a fixed round cap.
- **Cross-section knowledge sharing** — sections run in three sequential waves (simple → medium → hard) over a shared paper pool, so later/harder sections reuse earlier findings and avoid duplicate searches.
- **Three-stage writer** — per-section drafts (parallel) → a ConsistencyAgent that checks cross-section coherence → a final Polish + assemble pass, replacing one giant prompt.
- **Tavily-first retrieval** — Tavily is the primary backend (broad web coverage); Semantic Scholar is optional, used only when an API key is provided for richer metadata.

## Results

End-to-end runs with **real Tavily + LLM** (DeepSeek-V4 via SiliconFlow):

| Seed paper | Version | Sections | Report | Notes |
|---|---|---|---|---|
| ReAct | v1.1 | 7 (2 simple / 3 medium / 2 hard) | ~35k chars | 24 globally-deduped refs; hard wave reused 33 papers from the shared pool |
| ReAct / VoG / Chain-of-Thought | v1.0 | 7 each | ~26–30k chars | all produced a comparison table + timeline + references |

The adaptive behavior is observable: simple sections skip the Critic, hard sections run up to three supplementary rounds then cross-check, and the ConsistencyAgent flags cross-section inconsistencies. Verified by an offline e2e test (Tavily faked, LLM live), deterministic unit tests for the routing logic, and an adversarial code review.

## Quick Start

```bash
conda create -n paperagent python=3.12 -y && conda activate paperagent
uv pip install -r requirements.txt          # or: pip install -r requirements.txt

# Provide API keys (never committed to the repo)
export SILICONFLOW_API_KEY="sk-..."          # https://siliconflow.cn
export TAVILY_API_KEY="tvly-..."             # https://tavily.com

# Run — v1.1 adaptive orchestration is the default
python -m paper_agent.main --seed "ReAct Synergizing Reasoning and Acting in Language Models" --output out.md

# Use the original single-wave / single-writer flow
python -m paper_agent.main --seed "..." --mode v1
```

Offline regression (uses no API quota): `python tests/offline_e2e.py`.

## Project Structure

```
paper_agent/
├── agents/        # planner, retriever, reader, critic, writer, crosscheck, consistency
├── graph/         # state, main_graph (v1 + v1.1 + build_app), section_subgraph(_v11), writer_pipeline
├── tools/         # tavily_search, semantic_scholar, cache, llm
├── config.py      # models, paths, rate limits, v1.1 knobs (keys read from env)
├── main.py        # CLI (--seed / --output / --mode / --verbose / --no-cache)
└── demo.py        # Rich interactive demo
tests/
├── offline_e2e.py           # e2e with Tavily faked (+ v1 smoke)
└── test_adaptive_routing.py # deterministic routing-logic unit tests
```

## References

- **ArchiDocGen** — the work this project mirrors. ACL Industry 2025. [Paper](https://aclanthology.org/2025.acl-industry.43/)
- **LangGraph** — Orchestrator-Worker / Send API, conditional edges, subgraphs. [Docs](https://docs.langchain.com/oss/python/langgraph)
- Seed papers used for testing: [ReAct](https://arxiv.org/abs/2210.03629), [Chain-of-Thought](https://arxiv.org/abs/2201.11903)
