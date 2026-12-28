"""Independent routes for atomic facts, episodic story, scene context, and quotations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from backend.engine.layer2_context_rag.canon_retriever import _is_japanese_like, passes_canon_gates
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    CanonEpisode,
    CanonLineHit,
    CanonSceneHit,
    CharacterState,
    ConversationState,
    EvidenceLedger,
)


@dataclass(frozen=True)
class EvidenceRoutes:
    lore: bool
    identity_only: bool
    story: bool
    scenes: bool
    lines: bool
    reason: str
    typed_only: bool = False


def evidence_routes(
    question: str, cfg: RuntimeConfig, state: ConversationState, *, suppressed: bool,
    social: bool, image: bool, forced: bool, public: bool,
) -> EvidenceRoutes:
    """Never use planner prose to license quotes or revive a suppressed story."""
    if not cfg.pipeline.understanding.typed_evidence_filter or forced:
        return EvidenceRoutes(not suppressed, suppressed, not suppressed, True, True, "legacy")
    g = cfg.gates
    story_cfg = cfg.pipeline.context_budget.canon_story_rag
    profile = bool(re.search(g.evidence_profile, question))
    dialogue = bool(re.search(g.evidence_dialogue, question) or not profile and _is_japanese_like(question))
    story = dialogue or bool(re.search(g.story_request, question) or re.search(
        story_cfg.canon_query_intent, question
    ) or re.search(g.evidence_event, question))
    # An explicit question about a person's profile survives an invitation.
    # Keep shopping, ambiguous subjects, public topics and images constrained.
    if profile and not (public or state.ambiguous or image or social or state.shopping or story):
        return EvidenceRoutes(True, False, False, False, False, "typed_profile", True)
    if suppressed:
        return EvidenceRoutes(False, True, False, False, False, "scope")
    if not story and re.search(g.evidence_social, question):
        return EvidenceRoutes(True, False, False, False, False, "social", True)
    # Episode retrieval still supports semantic questions and trusted event routes.
    # Only a typed question with supporting context can ask for a scene or line.
    return EvidenceRoutes(True, False, True, story, dialogue, "dialogue" if dialogue else
                          "typed_story" if story else "semantic")


def gated_scenes(
    scenes: list[CanonSceneHit], lines: list[CanonLineHit], parents: list[CanonEpisode],
    state: CharacterState, cfg: RuntimeConfig,
) -> tuple[list[CanonSceneHit], list[CanonLineHit]]:
    """A scene cannot bring a disabled, locked or non-training parent back into a turn."""
    # Scene-only packs can have no summary asset. The retriever already enforces
    # their own flags and stage, and only existing summaries can be linked.
    blocked = {ep.id for ep in parents if ep.split != "train"
               or not passes_canon_gates(cfg.pipeline.context_budget.canon_story_rag, ep, state)}
    return ([scene for scene in scenes if scene.episode_id not in blocked],
            [line for line in lines if line.episode_id not in blocked])


def visual_audit(ledger: EvidenceLedger, *, prior_expired: bool = False) -> dict[str, Any]:
    """Candidate provenance is local metadata. Never record account names, OCR or URLs."""
    decision = ledger.decision
    if not ledger.images:
        return {"result": "reference_missing" if prior_expired else "no_attachment"}
    # A conflicting named guess remains a diagnostic candidate, never a preferred identity.
    eligible = set(decision.sources.get("visual", [])) | set(decision.sources.get("visual_comparison", []))
    preferred = (decision.candidates[0] if len(ledger.images) == len(decision.candidates) == 1
                 and decision.identity == "tentative" and not decision.excluded_images
                 and decision.candidates[0] in eligible and ledger.images[0].parts.subject else "")
    return {
        "result": "preferred" if preferred else "candidate" if decision.candidates else "unrecognized",
        "preferred": preferred,
        "conflict": bool(decision.conflicts),
        "entries": [
            {"origin": image.origin, "subject": bool(image.parts.subject),
             "author": bool(image.parts.author), "publisher": bool(image.parts.publisher),
             "status": image.research_status}
            for image in ledger.images
        ],
    }
