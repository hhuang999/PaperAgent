"""PaperAgent — multi-agent academic paper survey system built on LangGraph.

Given a seed paper, a fleet of agents (Planner, Retriever, Reader, Critic, Writer)
collaborate to produce a structured Markdown survey report of the surrounding
research area. Mirrors the Orchestrator-Worker pattern (cf. ArchiDocGen).
"""

__version__ = "0.1.0"
