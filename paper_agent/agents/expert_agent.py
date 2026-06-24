"""v2 ExpertAgent — a simulated expert bound to one Perspective (STORM/Co-STORM).

Each ExpertAgent instance speaks for one academic lens. On its turn it emits ONE
``Utterance`` whose intent drives the conversation: ASK_QUESTION / FOLLOW_UP (pose a
focused retrieval query), ANSWER (synthesize gathered evidence), or CHALLENGE
(dispute another expert's claim). Intent selection is guided by the current mind
map — an expert asks about gaps, answers when evidence is in hand, challenges on
contradictions. The light model is used (many experts × many turns).

Robust to structured-output failure: it falls back to the perspective's next
unused initial question as an ASK_QUESTION, so the conversation never stalls.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import utils
from ..graph.state import Perspective, Utterance, UtteranceIntent
from ..mind_map import mind_map as mm
from ..tools.llm import structured_llm


class ExpertTurn(BaseModel):
    """What the expert wants to do this turn."""

    intent: UtteranceIntent = UtteranceIntent.ASK_QUESTION
    content: str = Field(default="", description="the utterance text, 1-3 sentences")
    search_query: str | None = Field(
        default=None,
        description="a focused academic search query; REQUIRED for ask_question/follow_up, else null",
    )


_SYSTEM = (
    "You are {name}, an academic expert whose lens on the topic is: {desc}.\n"
    "You are one of several experts holding a simulated research conversation. On "
    "your turn, advance understanding by emitting ONE utterance. Pick the intent:\n"
    "  - ask_question: there is an UNEXPLORED gap (look at the mind map — a concept "
    "with little/no evidence, or a missing sub-topic). Provide a focused, specific "
    "academic search_query that would surface real papers.\n"
    "  - follow_up: the previous answer was incomplete; drill in. Provide search_query.\n"
    "  - answer: recent retrieved evidence lets you synthesize a clear point. No query.\n"
    "  - challenge: another expert's claim looks unsupported or contradicted by evidence. No query.\n"
    "Prefer ask_question/follow_up early; shift to answer/challenge as evidence accrues. "
    "Be specific and concrete; never fabricate citations. Keep content to 1-3 sentences."
)

_RECENT_TURNS = 6


def _recent_block(utterances: list[Utterance], self_name: str) -> str:
    if not utterances:
        return "(conversation just started)"
    lines = []
    for u in utterances[-_RECENT_TURNS:]:
        tag = u.speaker
        if u.speaker == self_name:
            tag += " (you)"
        lines.append(f"{tag} [{u.intent.value}]: {u.content}")
    return "\n".join(lines)


def _used_queries(utterances: list[Utterance], self_name: str) -> set[str]:
    return {(u.search_query or "").strip().lower() for u in utterances if u.speaker == self_name and u.search_query}


def _next_seed_question(perspective: Perspective, utterances: list[Utterance]) -> str | None:
    """First initial_question this expert hasn't yet asked (fallback fuel)."""
    used = _used_queries(utterances, perspective.name)
    for q in perspective.initial_questions:
        if q.strip().lower() not in used:
            return q
    return perspective.initial_questions[0] if perspective.initial_questions else None


def speak(perspective: Perspective, state) -> Utterance:
    """Generate this expert's utterance for the current turn."""
    topic = state["topic"]
    root = state.get("mind_map")
    utterances = (state.get("conversation").utterances if state.get("conversation") else []) or []

    concepts = "\n".join(mm.collect_concepts(root)) if root else "(empty mind map)"
    system = _SYSTEM.format(name=perspective.name, desc=perspective.description)
    prompt = (
        f"Topic: {topic}\n\n"
        f"=== MIND MAP SO FAR (concept · evidence count) ===\n{concepts}\n\n"
        f"=== RECENT CONVERSATION ===\n{_recent_block(utterances, perspective.name)}\n\n"
        f"It is your turn. Emit your utterance."
    )
    turn = structured_llm("expert", ExpertTurn, timeout=150).invoke(
        [("system", system), ("human", prompt)]
    )

    if turn is None or not turn.content.strip():
        # Fallback: ask the next unused seed question so the turn still produces a query.
        q = _next_seed_question(perspective, utterances) or f"What are the core {perspective.name} ideas for {topic}?"
        utils.emit("↩️", perspective.name, "结构化输出失败，回退到下一个种子问题")
        return Utterance(
            speaker=perspective.name,
            intent=UtteranceIntent.ASK_QUESTION,
            content=q,
            search_query=q,
        )

    # If the expert said it would search but gave no query, derive one from the content.
    if turn.intent in (UtteranceIntent.ASK_QUESTION, UtteranceIntent.FOLLOW_UP) and not (turn.search_query or "").strip():
        turn.search_query = turn.content.strip()

    utils.debug("🗣️", perspective.name, f"[{turn.intent.value}] {turn.content[:80]}")
    return Utterance(
        speaker=perspective.name,
        intent=turn.intent,
        content=turn.content.strip(),
        search_query=(turn.search_query or None),
    )
