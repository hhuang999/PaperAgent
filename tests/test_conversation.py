"""Offline tests for the v2 conversation subgraph (no real LLM, no network).

Drives the real conversation-loop nodes with mocked agents + mocked retrieval to
verify the TURN POLICY (round-robin + Moderator intervention), the SATURATION
heuristic, and the TERMINATION conditions (max turns / saturation / no perspectives).

    conda activate vb
    python tests/test_conversation.py
    # or:  python -m pytest tests/test_conversation.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paper_agent import config, utils  # noqa: E402
from paper_agent.agents import expert_agent, knowledge_organizer, moderator  # noqa: E402
from paper_agent.graph import conversation_subgraph as csub  # noqa: E402
from paper_agent.graph.conversation_subgraph import build_conversation_subgraph  # noqa: E402
from paper_agent.graph.state import (  # noqa: E402
    Complexity,
    ConversationState,
    Evidence,
    Perspective,
    ResearchPlan,
    UtteranceIntent,
)
from paper_agent.mind_map import mind_map as mm  # noqa: E402

utils.set_sink(lambda *a, **k: None)
utils.set_verbose(False)

_SUB = build_conversation_subgraph()


# --------------------------------------------------------------------------- #
# Mock helpers (module-attribute overwrite — same idiom as test_adaptive_routing)
# --------------------------------------------------------------------------- #
def _mock_structured(obj):
    class _R:
        def invoke(self, msgs):
            return obj

    def factory(role, schema, timeout=240):
        return _R()

    return factory


def _expert_turn():
    from paper_agent.agents.expert_agent import ExpertTurn

    return _mock_structured(
        ExpertTurn(intent=UtteranceIntent.ASK_QUESTION, content="What are the core methods?", search_query="core methods")
    )


def _moderator_turn():
    from paper_agent.agents.moderator import ModeratorTurn

    return _mock_structured(
        ModeratorTurn(content="Let's examine an overlooked angle.", search_query="overlooked angle")
    )


def _filing(path):
    from paper_agent.agents.knowledge_organizer import FilingDecision

    return _mock_structured(FilingDecision(concept_path=path))


def _ev(url: str) -> Evidence:
    return Evidence(content="c", source_title=f"title-{url}", source_url=url, question_that_led_to_it="q")


def _state(plan: ResearchPlan, perspectives, all_ev=None) -> dict:
    return {
        "topic": "Test Topic",
        "research_plan": plan,
        "perspectives": perspectives,
        "conversation": ConversationState(),
        "mind_map": mm.make_root("Test Topic"),
        "all_evidence": list(all_ev or []),
        "orchestration_log": [],
    }


def _install_mocks(*, mock_expert=True, mock_moderator=True, mock_filing=True, retrieve=None) -> None:
    if mock_expert:
        expert_agent.structured_llm = _expert_turn()
    if mock_moderator:
        moderator.structured_llm = _moderator_turn()
    if mock_filing:
        knowledge_organizer.structured_llm = _filing(["Methods", "Core"])
    if retrieve is not None:
        csub.retrieve_evidence = retrieve


def _run(state: dict) -> dict:
    return _SUB.invoke(state, config={"recursion_limit": 80})


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_round_robin_and_max_rounds_stop() -> None:
    # simple plan: 2 experts, 3 turns. Unique evidence each turn → runs to max.
    counter = {"n": 0}

    def unique_retrieve(query, question="", n=5):
        counter["n"] += 1
        return [_ev(f"http://u{counter['n']}")]

    _install_mocks(retrieve=unique_retrieve)
    plan = ResearchPlan(
        topic="t", complexity=Complexity.SIMPLE, max_conversation_rounds=3, perspectives_count=2, use_moderator=False
    )
    pers = [Perspective(name="Alpha", description="d", initial_questions=["q1"]), Perspective(name="Beta", description="d")]
    res = _run(_state(plan, pers))

    conv = res["conversation"]
    speakers = [u.speaker for u in conv.utterances]
    assert speakers == ["Alpha", "Beta", "Alpha"], f"round-robin broken: {speakers}"
    assert conv.current_round == 3
    assert res["conversation_decision"] == "stop"
    assert "max turns" in res["orchestration_log"][-1]


def test_saturation_stops_early() -> None:
    # moderate plan: max 6 turns, but retrieval keeps returning the SAME already-known
    # source → novelty collapses → stop well before max.
    _install_mocks(retrieve=lambda q, question="", n=5: [_ev("http://DUP")])
    plan = ResearchPlan(
        topic="t", complexity=Complexity.MODERATE, max_conversation_rounds=6, perspectives_count=3, use_moderator=False
    )
    pers = [Perspective(name=f"P{i}", description="d") for i in range(3)]
    res = _run(_state(plan, pers))

    conv = res["conversation"]
    assert conv.current_round < 6, f"should have stopped early on saturation, got {conv.current_round} turns"
    assert conv.current_round >= 4, f"expected ~4 turns before saturation kicks in, got {conv.current_round}"
    assert res["conversation_decision"] == "stop"
    assert conv.saturation_score >= config.V2_ORCHESTRATION["saturation_threshold"]
    assert any("saturation" in line.lower() for line in res["orchestration_log"])


def test_moderator_intervenes_when_stagnant() -> None:
    # complex plan: moderator ON. Dry retrieval → no new mind-map nodes for 3 turns →
    # the Moderator takes the floor on turn 4.
    _install_mocks(retrieve=lambda q, question="", n=5: [])  # always dry
    plan = ResearchPlan(
        topic="t", complexity=Complexity.COMPLEX, max_conversation_rounds=5, perspectives_count=3, use_moderator=True
    )
    pers = [Perspective(name=f"P{i}", description="d") for i in range(3)]
    res = _run(_state(plan, pers))

    speakers = [u.speaker for u in res["conversation"].utterances]
    assert "moderator" in speakers, f"moderator never spoke: {speakers}"
    # moderator must not speak twice in a row
    for a, b in zip(speakers, speakers[1:]):
        assert not (a == "moderator" and b == "moderator"), "moderator spoke consecutively"


def test_moderator_does_not_steal_expert_slot() -> None:
    # Regression: the Moderator must insert BETWEEN expert round-robin slots, not
    # consume one. With [P0,P1,P2] and dry retrieval, the moderator fires after P2;
    # the next expert must resume the rotation at P0 (not skip to P1).
    _install_mocks(retrieve=lambda q, question="", n=5: [])
    plan = ResearchPlan(
        topic="t", complexity=Complexity.COMPLEX, max_conversation_rounds=6, perspectives_count=3, use_moderator=True
    )
    pers = [Perspective(name="P0", description="d"), Perspective(name="P1", description="d"), Perspective(name="P2", description="d")]
    res = _run(_state(plan, pers))
    speakers = [u.speaker for u in res["conversation"].utterances]
    m = speakers.index("moderator")
    assert speakers[m - 1] == "P2", f"expert before moderator should be P2, got {speakers[m - 1]} (speakers={speakers})"
    assert speakers[m + 1] == "P0", f"expert after moderator should resume at P0, got {speakers[m + 1]} (speakers={speakers})"


def test_no_perspectives_stops_immediately() -> None:
    _install_mocks(retrieve=lambda q, question="", n=5: [_ev("http://x")])
    plan = ResearchPlan(topic="t", max_conversation_rounds=5, perspectives_count=0, use_moderator=False)
    res = _run(_state(plan, []))
    # Without perspectives the first check_saturation (after one fabricated turn) stops.
    assert res["conversation_decision"] == "stop"
    assert res["conversation"].current_round <= 1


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
