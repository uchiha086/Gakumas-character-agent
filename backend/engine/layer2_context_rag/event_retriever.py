"""Resolve a character's event index to gated, traceable episode IDs."""
from __future__ import annotations

from backend.engine.layer2_context_rag.canon_retriever import (
    is_producer_episode,
    passes_canon_gates,
)
from backend.engine.shared.config import CanonStoryRagConfig
from backend.engine.shared.models import (
    CanonEpisode,
    CharacterState,
    ConversationProfile,
    EventEvidence,
)


def retrieve_event(
    profile: ConversationProfile, question: str, topic: str, episodes: list[CanonEpisode],
    state: CharacterState, config: CanonStoryRagConfig, excluded: set[str], producer_only: bool,
    *, use_routes: bool = True,
) -> EventEvidence | None:
    if not config.enabled:
        return None
    queries = (question, f"{topic} {question}") if topic else (question,)
    for query in queries:
        text = query.casefold()
        matched = [
            event for event in profile.events
            if (not event.route or (use_routes and event.route == profile.perspective))
            and (not event.season or event.season in text)
            and not (event.domain and any(
                alias.casefold() in question.casefold()
                for names in profile.alternate_routes.values() for alias in names
            ))
            and any(name.casefold() in text for name in event.participants)
            and any(term.casefold() in text for term in event.triggers)
            and not any(term.casefold() in text for term in event.exclude)
        ]
        if not matched:
            continue
        if len(matched) != 1:
            return None
        event = matched[0]
        required = list(dict.fromkeys([event.outcome, event.cause]))
        ids = list(dict.fromkeys([*required, *event.process]))
        allowed = {
            ep.id: ep for ep in episodes
            if ep.id in ids and ep.id not in excluded and ep.split == "train"
            and passes_canon_gates(config, ep, state)
            and (not producer_only or is_producer_episode(ep, config.producer_episode_terms))
        }
        return EventEvidence(
            key=event.key, required_ids=required, route=event.route, result=event.result,
            episodes=[allowed[key] for key in ids if key in allowed][:config.top_k],
        )
    return None
