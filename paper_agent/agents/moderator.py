"""v2 Moderator — redirects a stagnant conversation (Co-STORM turn management).

Enabled only for complex topics. When the mind map stops growing for
``moderator_intervention_after`` turns (no new concept nodes), the turn policy
hands the floor to the Moderator. Co-STORM-style, it looks at evidence that was
retrieved but never actually DISCUSSED in the conversation and uses it as
inspiration to point the experts at a neglected direction, with a fresh
search_query that triggers a new retrieval.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from .. import utils
from ..graph.state import Evidence, Utterance, UtteranceIntent
from ..mind_map import mind_map as mm
from ..tools.llm import structured_llm


class ModeratorTurn(BaseModel):
    content: str = Field(default="", description="a redirecting remark + question for the experts, 1-3 sentences")
    search_query: str = Field(default="", description="a focused academic search query opening the neglected direction")


_SYSTEM = (
    "You are the MODERATOR of a multi-expert research conversation. The discussion "
    "has stalled — no new knowledge has been added for several turns. Your job is to "
    "UNBLOCK it by pointing the experts at a neglected but relevant direction.\n"
    "Look at: the mind map (what's covered), the recent conversation (what's been "
    "said), and especially the 'retrieved-but-undiscussed' sources listed below — "
    "they hint at angles nobody has pursued. Propose ONE concrete new direction and "
    "the focused academic search_query that would open it up. Be specific."
)


def _uncited_evidence(state, limit: int = 6) -> list[Evidence]:
    """Evidence in the store whose title hasn't surfaced in any utterance."""
    all_ev = state.get("all_evidence", []) or []
    conv = state.get("conversation")
    corpus = " ".join(u.content for u in (conv.utterances if conv else [])).lower()
    out: list[Evidence] = []
    for ev in all_ev:
        title = (ev.source_title or "").lower()
        url = (ev.source_url or "").lower()
        if (title and title in corpus) or (url and url in corpus):
            continue
        out.append(ev)
        if len(out) >= limit:
            break
    return out


def _recent_block(state, n: int = 4) -> str:
    conv = state.get("conversation")
    utterances = (conv.utterances if conv else []) or []
    if not utterances:
        return "(none)"
    return "\n".join(f"{u.speaker} [{u.intent.value}]: {u.content}" for u in utterances[-n:])


def speak(state) -> Utterance:
    topic = state["topic"]
    root = state.get("mind_map")
    concepts = "\n".join(mm.collect_concepts(root)) if root else "(empty)"
    uncited = _uncited_evidence(state)
    uncited_block = (
        "\n".join(f"- {e.source_title} ({e.source_year or 'n.d.'})" for e in uncited)
        if uncited
        else "(none — consider a brand-new sub-topic)"
    )
    prompt = (
        f"Topic: {topic}\n\n"
        f"=== MIND MAP (concept · evidence count) ===\n{concepts}\n\n"
        f"=== RECENT CONVERSATION ===\n{_recent_block(state)}\n\n"
        f"=== RETRIEVED-BUT-UNDISCUSSED SOURCES (inspiration) ===\n{uncited_block}\n\n"
        f"The conversation has stalled. Redirect the experts to a neglected direction."
    )
    turn = structured_llm("moderator", ModeratorTurn, timeout=180).invoke(
        [("system", _SYSTEM), ("human", prompt)]
    )
    if turn is None or not turn.content.strip():
        # Last resort: point at the first uncited source directly.
        target = uncited[0].source_title if uncited else topic
        utils.emit("↩️", "Moderator", "结构化输出失败，回退到直接指向未讨论来源")
        return Utterance(
            speaker="moderator", intent=UtteranceIntent.MODERATE,
            content=f"Let's examine “{target}” — it's been retrieved but not discussed.",
            search_query=target,
        )
    utils.emit("🎙️", "Moderator", f"注入新方向：{turn.content[:80]}")
    return Utterance(
        speaker="moderator",
        intent=UtteranceIntent.MODERATE,
        content=turn.content.strip(),
        search_query=(turn.search_query or None),
    )
