"""Smoke tests for each v2 agent (mocked LLM + mocked Tavily — no quota, no network).

Calls every agent once with a hand-built state and a mocked ``structured_llm``
(returns a canned valid schema), asserting the output dict has the right shape and
the agent doesn't raise. This pins the wiring (prompt building, output mapping,
fallbacks). Real-LLM behavior is exercised end-to-end by ``offline_e2e.py``.

    conda activate vb
    python tests/test_agents_smoke.py
    # or:  python -m pytest tests/test_agents_smoke.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paper_agent import config, utils  # noqa: E402
from paper_agent import tools  # noqa: E402
import paper_agent.tools.tavily_search as tavily_search  # noqa: E402
from paper_agent.agents import (  # noqa: E402
    expert_agent,
    knowledge_organizer,
    moderator,
    orchestrator,
    perspective_discoverer,
    retriever_v2,
)
from paper_agent.graph.state import (  # noqa: E402
    Complexity,
    ConversationState,
    Evidence,
    MindMapNode,
    Perspective,
    ResearchPlan,
    UtteranceIntent,
)
from paper_agent.mind_map import mind_map as mm  # noqa: E402

utils.set_sink(lambda *a, **k: None)
utils.set_verbose(False)


def _mock_structured(obj):
    class _R:
        def invoke(self, msgs):
            return obj

    def factory(role, schema, timeout=240):
        return _R()

    return factory


def _state(**kw) -> dict:
    base = {
        "topic": "Stepwise Verification for LLM Reasoning",
        "research_plan": ResearchPlan(topic="t", max_conversation_rounds=3, perspectives_count=2),
        "perspectives": [Perspective(name="Methodological", description="d", initial_questions=["q1"])],
        "conversation": ConversationState(),
        "mind_map": mm.make_root("Stepwise Verification for LLM Reasoning"),
        "all_evidence": [Evidence(content="seed", source_title="Seed Paper", source_url="http://seed")],
        "orchestration_log": [],
    }
    base.update(kw)
    return base


def test_orchestrator_smoke() -> None:
    orchestrator.retrieve_evidence = lambda query, question="", n=5: [
        Evidence(content="abstract", source_title="A Paper", source_year=2024, source_url="http://a")
    ]
    from paper_agent.agents.orchestrator import ComplexityAssessment

    orchestrator.structured_llm = _mock_structured(
        ComplexityAssessment(complexity=Complexity.COMPLEX, reasoning="broad, many methods")
    )
    out = orchestrator.orchestrate({"topic": "some topic"})
    assert out["research_plan"].complexity == Complexity.COMPLEX
    assert out["research_plan"].perspectives_count == config.V2_ORCHESTRATION["complex_experts"]
    assert out["research_plan"].use_moderator is True
    assert out["mind_map"] is not None and len(out["all_evidence"]) == 1
    assert any("Complexity: complex" in line for line in out["orchestration_log"])


def test_perspective_discoverer_smoke() -> None:
    from paper_agent.agents.perspective_discoverer import DiscoveredPerspectives

    perspective_discoverer.structured_llm = _mock_structured(
        DiscoveredPerspectives(
            perspectives=[
                Perspective(name="Methodological", description="m", initial_questions=["q1", "q2"]),
                Perspective(name="Theoretical", description="t", initial_questions=["q3"]),
            ]
        )
    )
    out = perspective_discoverer.discover_perspectives(_state())
    assert len(out["perspectives"]) == 2
    assert all(p.initial_questions for p in out["perspectives"])


def test_expert_agent_smoke() -> None:
    from paper_agent.agents.expert_agent import ExpertTurn

    expert_agent.structured_llm = _mock_structured(
        ExpertTurn(intent=UtteranceIntent.ASK_QUESTION, content="How does PRM verify steps?", search_query="process reward models step verification")
    )
    pers = _state()["perspectives"][0]
    utt = expert_agent.speak(pers, _state())
    assert utt.speaker == pers.name
    assert utt.intent == UtteranceIntent.ASK_QUESTION
    assert utt.search_query


def test_expert_fallback_on_failure() -> None:
    # structured_llm returns None → expert falls back to a seed question.
    expert_agent.structured_llm = _mock_structured(None)
    pers = Perspective(name="Lens", description="d", initial_questions=["seed question A", "seed question B"])
    utt = expert_agent.speak(pers, _state())
    assert utt.intent == UtteranceIntent.ASK_QUESTION
    assert utt.search_query  # fell back to a seed question


def test_moderator_smoke() -> None:
    from paper_agent.agents.moderator import ModeratorTurn

    moderator.structured_llm = _mock_structured(
        ModeratorTurn(content="Let's look at efficiency costs.", search_query="verification compute cost overhead")
    )
    utt = moderator.speak(_state())
    assert utt.speaker == "moderator"
    assert utt.intent == UtteranceIntent.MODERATE
    assert utt.search_query


def test_knowledge_organizer_route_and_organize() -> None:
    from paper_agent.agents.knowledge_organizer import FilingDecision

    knowledge_organizer.structured_llm = _mock_structured(FilingDecision(concept_path=["Methods", "PRM"]))
    ev = Evidence(content="PRM verifies each step", source_title="PRM Paper", source_url="http://prm")
    path = knowledge_organizer.route(ev, ["- root", "- Methods"], "topic")
    assert path == ["Methods", "PRM"]

    # organize is pure logic: build a tiny map, reorganize, assert it ran.
    root = mm.make_root("topic")
    mm.insert_evidence(root, ev, ["Methods", "PRM"])
    out = knowledge_organizer.organize({"mind_map": root, "all_evidence": [ev], "orchestration_log": []})
    assert out["mind_map"] is not None
    assert any("reorganized" in line for line in out["orchestration_log"])


def test_retriever_v2_maps_and_dedups() -> None:
    # Fake Tavily results in PaperInfo-compatible dict shape.
    raw = [
        {"paperId": "1", "title": "Process Reward Models", "abstract": "verifies each step", "year": 2024,
         "citationCount": 50, "authors": [{"name": "A"}], "venue": "arxiv.org", "url": "http://1"},
        {"paperId": "2", "title": "Process Reward Models", "abstract": "dup via different url", "year": 2023,
         "citationCount": 1, "authors": [], "venue": "blog", "url": "http://2"},  # dup title → folded
        {"paperId": "3", "title": "Self-Consistency", "abstract": "majority vote", "year": 2022,
         "citationCount": 500, "authors": [{"name": "B"}], "venue": "openreview.net", "url": "http://3"},
    ]
    tavily_search.search_papers = lambda query, max_results=5: raw
    out = retriever_v2.retrieve_evidence("prm", question="how", n=5)
    titles = {e.source_title for e in out}
    assert len(out) == 2, f"expected dup-title fold → 2 kept, got {len(out)}"  # PRM folded, Self-Consistency kept
    assert "Self-Consistency" in titles
    assert all(isinstance(e, Evidence) for e in out)
    assert all(e.question_that_led_to_it == "how" for e in out)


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
