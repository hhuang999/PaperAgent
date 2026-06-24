"""Central configuration: API keys, model routing, paths, rate limits, knobs.

All tunables live here so agents/tools never hard-code magic numbers. API keys are
read from environment variables first, falling back to the values supplied in the
project brief so the system runs out-of-the-box. Override any key by exporting
the matching env var (see README → Setup).
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR: Path = Path(__file__).resolve().parent.parent          # project root
CACHE_DIR: Path = BASE_DIR / "data" / "cache"                     # API-call cache
OUTPUT_DIR: Path = BASE_DIR / "output"                            # generated reports
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# LLM (SiliconFlow, OpenAI-compatible)
# --------------------------------------------------------------------------- #
SILICONFLOW_BASE_URL: str = "https://api.siliconflow.cn/v1"
# ⚠️ SECURITY: a key is embedded here ONLY so the project runs out-of-the-box as
# requested. For any shared/public deployment, ROTATE this key and supply it via
# the SILICONFLOW_API_KEY env var instead (do not commit real secrets).
SILICONFLOW_API_KEY: str = os.environ.get(
    "SILICONFLOW_API_KEY",
    "***REMOVED***",
)

# Strong reasoning model: Planner / Writer / Critic.
STRONG_MODEL: str = os.environ.get("PA_STRONG_MODEL", "deepseek-ai/DeepSeek-V4-Pro")
# Lightweight model: Reader extraction + formatting.
LIGHT_MODEL: str = os.environ.get("PA_LIGHT_MODEL", "deepseek-ai/DeepSeek-V4-Flash")

# Default generation params (per-call overrides possible).
LLM_TEMPERATURE: float = 0.3
LLM_MAX_TOKENS: int = 2048

# Map a logical role to a concrete model id.
ROLE_MODELS: dict[str, str] = {
    "planner": STRONG_MODEL,
    "writer": STRONG_MODEL,
    "critic": STRONG_MODEL,
    "reader": LIGHT_MODEL,
    # v1.1 roles
    "drafter": STRONG_MODEL,      # per-section draft generation (writer stage 1)
    "consistency": STRONG_MODEL,  # cross-section consistency review (writer stage 2)
    "crosscheck": LIGHT_MODEL,    # cross-validation of a hard section's papers
}

# --------------------------------------------------------------------------- #
# Semantic Scholar
# --------------------------------------------------------------------------- #
S2_BASE_URL: str = "https://api.semanticscholar.org/graph/v1"
# Optional key for higher rate limits (1 req/s with key, shared pool without).
S2_API_KEY: str = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
# Minimum spacing between calls (seconds). Without a key the shared pool 429s fast.
S2_MIN_INTERVAL: float = float(os.environ.get("PA_S2_INTERVAL", "1.5"))
S2_MAX_RETRIES: int = 5
# Backoff schedule (seconds) between retries on 429/5xx. The no-key shared pool
# can stay blocked for tens of seconds, so we wait longer than a naive 2^n.
S2_RETRY_DELAYS: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0, 30.0)
S2_SEARCH_LIMIT: int = 5         # top-k per query
S2_TIMEOUT: float = 25.0
# Fields requested for search results and detail lookups.
S2_SEARCH_FIELDS: str = ",".join([
    "paperId", "title", "abstract", "year", "citationCount",
    "authors", "venue", "externalIds", "tldr",
])
S2_DETAIL_FIELDS: str = S2_SEARCH_FIELDS + ",references,citations"

# --------------------------------------------------------------------------- #
# Tavily — PRIMARY web/paper retrieval backend
# (Semantic Scholar's anonymous pool is hard-rate-limited from some networks,
#  so Tavily — which has a working key and broad web coverage — is the default
#  source for both seed resolution and per-section paper search. S2 is used only
#  opportunistically when an S2 key is configured.)
# --------------------------------------------------------------------------- #
TAVILY_API_KEY: str = os.environ.get(
    "TAVILY_API_KEY",
    "***REMOVED***",
)
# Hard cap on REAL Tavily calls per run (monthly plan quota is 1000). A typical
# run is bootstrap(1) + ~7 sections × 3 queries × 1–2 rounds ≈ 50–90 calls.
TAVILY_MAX_CALLS: int = 200

# --------------------------------------------------------------------------- #
# Pipeline knobs
# --------------------------------------------------------------------------- #
NUM_SECTIONS_MIN: int = 5         # Planner target range
NUM_SECTIONS_MAX: int = 7
QUERIES_PER_SECTION: int = (2, 3)  # (min, max) search queries per section
PAPERS_PER_SECTION: tuple[int, int] = (5, 8)   # (min, max) papers kept per section
CRITIC_MAX_ROUNDS: int = 2        # supplementary retrieve rounds before forced pass

# Global cache switch (CLI --no-cache flips this at runtime).
USE_CACHE: bool = True

# --------------------------------------------------------------------------- #
# v1.1 — adaptive orchestration knobs
# --------------------------------------------------------------------------- #
# Execution order of difficulty waves (simple fills the shared pool first so
# medium/hard can reuse its findings). Empty waves are skipped at routing time.
WAVE_ORDER: tuple[str, ...] = ("simple", "medium", "hard")

# Max supplementary Critic rounds per difficulty (adaptive iteration depth).
DIFFICULTY_MAX_ITER: dict[str, int] = {"simple": 0, "medium": 1, "hard": 3}

# A section whose Critic coverage_score >= this passes immediately, even before
# its difficulty's round budget is spent (early-exit when coverage is good).
COVERAGE_THRESHOLD: float = 0.8

# Per-difficulty retrieval depth: (queries→) top-k per query, and (min,max) kept.
SEARCH_LIMIT_BY_DIFFICULTY: dict[str, int] = {"simple": 5, "medium": 5, "hard": 10}
PAPERS_PER_SECTION_BY_DIFFICULTY: dict[str, tuple[int, int]] = {
    "simple": (3, 5),
    "medium": (5, 8),
    "hard": (8, 12),
}

# LangGraph recursion limit. v1.1 serializes 3 waves (each with a deep
# retrieve→Read→Critic loop) plus a 3-stage writer, so the worst-case superstep
# chain (~47) exceeds v1.0's shallow single wave; 90 gives ~2× headroom.
RECURSION_LIMIT: int = int(os.environ.get("PA_RECURSION_LIMIT", "90"))

# Orchestration mode: "v1.1" (adaptive, default) or "v1" (original single-wave,
# single-writer flow). Flipped at runtime via the CLI --mode flag.
ORCHESTRATION_MODE: str = os.environ.get("PA_MODE", "v1.1")
