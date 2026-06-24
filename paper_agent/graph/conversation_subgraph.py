"""v2 research-conversation subgraph (STORM + Co-STORM).

The simulated multi-expert conversation loop. Shares the ``V2MainState`` schema
(it runs exactly once from the main graph, so its plain-channel writes — mind_map,
all_evidence, conversation, orchestration_log — overwrite the parent cleanly with
the final accumulated values; no reducer double-count).

Loop per turn:
    select_next_speaker          (Co-STORM turn policy: round-robin experts,
                                  Moderator when the mind map stalls)
      → generate_utterance       (Expert or Moderator emits one Utterance)
      → retrieve_if_needed       (Tavily, only when the utterance carries a query)
      → update_mind_map          (route new evidence into the dynamic mind map)
      → check_saturation         (novelty heuristic + hard stops → continue/stop)

``check_saturation`` is a NODE (so it can log its decision + set the saturation
score); a conditional edge then merely reads ``conversation_decision`` to route.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .. import config, utils
from ..agents import expert_agent, knowledge_organizer, moderator
from ..agents.retriever_v2 import retrieve_evidence
from ..graph.state import (
    ConversationState,
    Utterance,
    UtteranceIntent,
    V2MainState,
)
from ..graph.v2_common import append_log
from ..mind_map import mind_map as mm
from ..tools import metrics

_SAT_WINDOW = 3  # turns of evidence examined by the novelty heuristic


# --------------------------------------------------------------------------- #
# Turn policy
# --------------------------------------------------------------------------- #
def select_next_speaker(state) -> dict:
    conv: ConversationState = state.get("conversation") or ConversationState()
    plan = state.get("research_plan")
    perspectives = state.get("perspectives", []) or []
    threshold = config.V2_ORCHESTRATION["moderator_intervention_after"]

    speaker = ""
    last_was_moderator = bool(conv.utterances) and conv.utterances[-1].speaker == "moderator"
    if (
        plan
        and plan.use_moderator
        and conv.rounds_since_new_node >= threshold
        and not last_was_moderator  # never let the Moderator monopolize
    ):
        speaker = "moderator"
    elif perspectives:
        # Round-robin by an EXPERT-only counter so a Moderator turn inserts between
        # expert slots instead of consuming one (which would skip a perspective).
        speaker = perspectives[conv.expert_turn_count % len(perspectives)].name
    return {"next_speaker": speaker}


# --------------------------------------------------------------------------- #
# Utterance generation
# --------------------------------------------------------------------------- #
def generate_utterance(state) -> dict:
    conv: ConversationState = state.get("conversation") or ConversationState()
    perspectives = state.get("perspectives", []) or []
    next_speaker = state.get("next_speaker") or ""

    utterance: Utterance | None = None
    if next_speaker == "moderator":
        utterance = moderator.speak(state)
    else:
        perspective = next((p for p in perspectives if p.name == next_speaker), None)
        if perspective is None and perspectives:
            perspective = perspectives[conv.current_round % len(perspectives)]
        if perspective is not None:
            utterance = expert_agent.speak(perspective, state)

    if utterance is None:
        # Defensive: no perspective available — emit a no-op ANSWER so the loop progresses.
        utterance = Utterance(
            speaker=next_speaker or "expert",
            intent=UtteranceIntent.ANSWER,
            content="(no speaker assigned)",
        )

    conv.utterances.append(utterance)
    conv.current_round += 1
    if utterance.speaker != "moderator":
        conv.expert_turn_count += 1
    log = append_log(
        state,
        f"[Conversation] turn {conv.current_round}: {utterance.speaker} "
        f"[{utterance.intent.value}] — {utterance.content[:120]}",
    )
    return {"conversation": conv, "next_speaker": "", "orchestration_log": log}


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def retrieve_if_needed(state) -> dict:
    conv = state.get("conversation")
    if not conv or not conv.utterances:
        return {}
    last = conv.utterances[-1]
    query = (last.search_query or "").strip()
    if not query:  # ANSWER / CHALLENGE carry no query
        return {}

    n = config.V2_ORCHESTRATION["max_evidence_per_query"]
    results = retrieve_evidence(query, question=last.content, n=n)
    last.retrieved_evidence = results
    utils.debug("📥", "Retriever", f"“{query[:50]}” → {len(results)} evidence")
    note = "results" if results else "DRY (no results)"
    return {
        "conversation": conv,
        "orchestration_log": append_log(
            state, f"[Retriever] turn {conv.current_round} “{query[:60]}” → {len(results)} {note}"
        ),
    }


# --------------------------------------------------------------------------- #
# Mind-map update
# --------------------------------------------------------------------------- #
def update_mind_map(state) -> dict:
    conv = state.get("conversation")
    root = state.get("mind_map")
    if conv is None or root is None or not conv.utterances:
        return {}
    last = conv.utterances[-1]
    new_evidence = last.retrieved_evidence or []
    topic = state["topic"]
    all_ev = list(state.get("all_evidence", []) or [])

    nodes_before = mm.count_nodes(root)
    filed = 0
    concepts_outline = mm.collect_concepts(root)
    for ev in new_evidence:
        if mm.index_of(ev, all_ev) is not None:
            continue  # already in the store (dedup)
        path = knowledge_organizer.route(ev, concepts_outline, topic, fallback_leaf=last.speaker)
        mm.insert_evidence(root, ev, path)
        all_ev.append(ev)
        filed += 1
        concepts_outline = mm.collect_concepts(root)  # let later filings see new concepts
    mm.update_saturation(root)

    if mm.count_nodes(root) > nodes_before:
        conv.rounds_since_new_node = 0
    else:
        conv.rounds_since_new_node += 1

    log_entries: list[str] = []
    if filed:
        log_entries.append(
            f"[MindMap] turn {conv.current_round}: filed {filed} evidence, "
            f"concept nodes {nodes_before}→{mm.count_nodes(root)}"
        )
    return {
        "mind_map": root,
        "all_evidence": all_ev,
        "conversation": conv,
        "orchestration_log": append_log(state, *log_entries),
    }


# --------------------------------------------------------------------------- #
# Saturation / stop decision (NODE — logs + sets the verdict)
# --------------------------------------------------------------------------- #
def check_saturation(state) -> dict:
    conv: ConversationState = state.get("conversation") or ConversationState()
    plan = state.get("research_plan")
    max_rounds = getattr(plan, "max_conversation_rounds", 6) if plan else 6
    threshold = getattr(plan, "saturation_threshold", config.V2_ORCHESTRATION["saturation_threshold"]) if plan else config.V2_ORCHESTRATION["saturation_threshold"]

    decision = "continue"
    reason = ""

    # Hard stop: no perspectives → nothing to converse about.
    if not (state.get("perspectives") or []):
        decision, reason = "stop", "no perspectives to converse"
    # Hard stop: turn budget.
    elif conv.current_round >= max_rounds:
        decision, reason = "stop", f"max turns reached ({conv.current_round}/{max_rounds})"
    # Hard stop: global API-call budget (single source of truth = metrics.counter).
    elif metrics.counter.api_calls >= config.V2_ORCHESTRATION["max_total_api_calls"]:
        decision, reason = "stop", f"API budget exhausted ({metrics.counter.api_calls} calls)"

    # Soft stop: novelty heuristic (only if not already hard-stopping).
    # NB: computed from the UTTERANCE retrieval history, not all_evidence — the flat
    # store is deduped on insert, so it never grows on duplicate retrieval and would
    # make the heuristic blind to "we keep re-fetching the same source".
    if decision == "continue":
        recent_turns = conv.utterances[-_SAT_WINDOW:]
        prior_turns = conv.utterances[: -_SAT_WINDOW] if len(conv.utterances) > _SAT_WINDOW else []
        recent_urls = [
            e.source_url for u in recent_turns for e in (u.retrieved_evidence or []) if e.source_url
        ]
        prior_urls = {e.source_url for u in prior_turns for e in (u.retrieved_evidence or []) if e.source_url}
        if recent_urls:
            dups = sum(1 for u in recent_urls if u in prior_urls)
            novelty = 1.0 - (dups / len(recent_urls))
            conv.saturation_score = 1.0 - novelty
            if conv.saturation_score >= threshold:
                decision, reason = "stop", (
                    f"saturation {conv.saturation_score:.2f} >= {threshold} "
                    f"(recent retrieval {dups}/{len(recent_urls)} already-known)"
                )
            else:
                reason = f"turn {conv.current_round}, saturation {conv.saturation_score:.2f} < {threshold}"
        else:
            reason = f"turn {conv.current_round}, no recent retrieval to score"

    log = append_log(state, f"[Saturation] {decision.upper()} — {reason}")
    if decision == "stop":
        utils.emit("🛑", "Saturation", f"研究停止：{reason}")
    return {"conversation": conv, "conversation_decision": decision, "orchestration_log": log}


def _route_after_saturation(state) -> str:
    return state.get("conversation_decision") or "continue"


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build_conversation_subgraph():
    g = StateGraph(V2MainState)
    g.add_node("select_next_speaker", select_next_speaker)
    g.add_node("generate_utterance", generate_utterance)
    g.add_node("retrieve_if_needed", retrieve_if_needed)
    g.add_node("update_mind_map", update_mind_map)
    g.add_node("check_saturation", check_saturation)
    g.add_edge(START, "select_next_speaker")
    g.add_edge("select_next_speaker", "generate_utterance")
    g.add_edge("generate_utterance", "retrieve_if_needed")
    g.add_edge("retrieve_if_needed", "update_mind_map")
    g.add_edge("update_mind_map", "check_saturation")
    g.add_conditional_edges(
        "check_saturation",
        _route_after_saturation,
        {"continue": "select_next_speaker", "stop": END},
    )
    return g.compile()
