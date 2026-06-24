"""Deterministic unit tests for the v1.1 adaptive-loop logic (no LLM, no network).

Pins exactly what the offline e2e CANNOT assert: the supplementary-retrieve round
count per difficulty (Finding: off-by-one), and that a low-coverage Critic verdict
still seeds queries (Finding: decoupled PASS/NEED_MORE vs coverage_score).

    python tests/test_adaptive_routing.py
    # or:  python -m pytest tests/test_adaptive_routing.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paper_agent import config                                         # noqa: E402
from paper_agent.agents import critic as critic_mod                    # noqa: E402
from paper_agent.agents.critic import CriticVerdict                    # noqa: E402
from paper_agent.graph.section_subgraph_v11 import (                   # noqa: E402
    _route_after_critic, _route_after_read,
)
from paper_agent.graph.state import SectionOutline, SectionWorkerState  # noqa: E402
from paper_agent import utils                                          # noqa: E402

utils.set_sink(lambda *a, **k: None)
utils.set_verbose(False)


def _outline(difficulty: str) -> SectionOutline:
    return SectionOutline(
        title=f"sec-{difficulty}", description="d",
        search_queries=["q1", "q2"], difficulty=difficulty, section_type="other",
    )


def _state(outline, **kw) -> dict:
    s: SectionWorkerState = {"section_outline": outline, "papers": [], "revision_count": 0}  # type: ignore
    s.update(kw)  # type: ignore
    return s  # type: ignore


def _mock_critic(coverage: float, decision: str = "NEED_MORE", queries=None):
    """Return a fake structured_llm whose .invoke yields a fixed verdict."""
    verdict = CriticVerdict(
        coverage_score=coverage, decision=decision,
        missing_aspects=[], supplementary_queries=queries or [], reasoning="r",
    )

    class _R:
        def invoke(self, msgs):
            return verdict

    def factory(role, schema, timeout=240):
        return _R()

    return factory


def _simulate_supplementary_rounds(difficulty: str, coverage: float,
                                   verdict_queries=None, decision="NEED_MORE") -> int:
    """Run critique_adaptive (mocked) + _route_after_critic until finalize,
    counting how many 'retrieve' rounds happen (= supplementary retrieves)."""
    outline = _outline(difficulty)
    critic_mod.structured_llm = _mock_critic(coverage, decision, verdict_queries)  # type: ignore
    state = _state(outline)
    # simple sections never reach the critic (route_after_read short-circuits).
    if difficulty == "simple":
        assert _route_after_read(state) == "finalize"
        return 0
    retrieves = 0
    # Cap iterations well above any max_iter to detect runaway loops.
    for _ in range(20):
        out = critic_mod.critique_adaptive(state)
        state["coverage_score"] = out["coverage_score"]
        state["new_queries"] = out["new_queries"]
        state["revision_count"] = out["revision_count"]
        nxt = _route_after_critic(state)
        if nxt == "retrieve":
            retrieves += 1
            continue
        # finalize or crosscheck -> done
        return retrieves
    raise AssertionError("loop did not terminate")


def test_simple_never_supplements():
    assert _simulate_supplementary_rounds("simple", 0.1) == 0


def test_medium_gets_exactly_one_round():
    n = _simulate_supplementary_rounds("medium", 0.3)
    assert n == config.DIFFICULTY_MAX_ITER["medium"] == 1, f"medium got {n} rounds"


def test_hard_gets_exactly_three_rounds():
    n = _simulate_supplementary_rounds("hard", 0.3)
    assert n == config.DIFFICULTY_MAX_ITER["hard"] == 3, f"hard got {n} rounds"


def test_high_coverage_short_circuits():
    # coverage >= threshold => 0 supplementary rounds regardless of difficulty.
    assert _simulate_supplementary_rounds("hard", config.COVERAGE_THRESHOLD) == 0
    assert _simulate_supplementary_rounds("hard", 0.95) == 0


def test_low_coverage_pass_still_retrieves():
    # Finding #2: a low-coverage PASS must still seed queries (fallback) and retrieve.
    n = _simulate_supplementary_rounds("medium", 0.3, decision="PASS", verdict_queries=[])
    assert n == 1, f"low-coverage PASS got {n} rounds (expected 1)"


def test_low_coverage_with_explicit_queries():
    n = _simulate_supplementary_rounds("hard", 0.4, decision="NEED_MORE",
                                       verdict_queries=["fresh1", "fresh2"])
    assert n == 3


def _main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fails = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - fails}/{len(fns)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(_main())
