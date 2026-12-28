"""Compose public lookup before and after local retrieval without duplicate outbound calls."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date

from backend.engine.layer2_context_rag.research import ResearchOutcome, research_public
from backend.engine.layer2_context_rag.web_retriever import (
    build_search_query,
    explicit_lookup,
    is_research_text_safe,
    lookup_public,
    should_auto_knowledge_lookup,
)
from backend.engine.layer4_post_gate.evidence_gate import (
    enrich_query_with_entity,
    has_unresolved_deictic,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    CanonEpisode,
    FactDecision,
    LorebookEntry,
    SearchHit,
    WorldCanonPack,
    WorldCanonSelection,
)
from backend.engine.shared.protocols import ExternalResearchProtocol, WebSearchProtocol
from backend.engine.shared.turn_budget import TurnDeadline


@dataclass
class ResearchTurn:
    cfg: RuntimeConfig
    provider: WebSearchProtocol | None
    external: ExternalResearchProtocol | None
    today: date
    deadline: TurnDeadline
    decision: FactDecision
    typed: str
    question: str
    hint: str
    safety_text: str
    phatic: bool
    deflected: bool
    sampled: bool
    image: bool
    projected: bool
    action: str
    evidence_route: str
    mode: str = ""
    reason: str = ""
    query: str = ""
    entity: str = ""
    elapsed_ms: int = 0
    outcome: ResearchOutcome = field(default_factory=ResearchOutcome)

    @property
    def requested(self) -> bool:
        return bool(self.question and explicit_lookup(self.typed, self.cfg))

    @property
    def weather(self) -> bool:
        return bool(re.search(self.cfg.gates.web_weather, self.question))

    @property
    def entity_hint(self) -> str:
        # Prior-turn model prose, free-form entities, and unresolved visual guesses are private.
        sources = self.decision.sources
        names = sources.get("user") or sources.get("quote") or []
        if not names and not self.image and not self.decision.conflicts:
            names = self.decision.focus
        return names[0] if len(names) == 1 else ""

    def precheck(self) -> str:
        cfg, g = self.cfg, self.cfg.gates
        if self.phatic:
            self.reason = "phatic_skip"
            return "not_requested"
        if self.deflected:
            self.reason = "meta_or_deflect_skip"
            return "not_requested"
        if not cfg.pipeline.web_search.enabled:
            self.reason = "disabled"
            return "skipped"
        if (self.sampled or self.hint == "private" or not is_research_text_safe(self.typed, cfg)
                or re.search(g.web_search_exclude, self.safety_text)
                or re.search(g.web_subjective, self.question if self.projected else self.typed)
                or re.search(g.web_personal_skip, self.typed)):
            self.reason = "excluded"
            return "skipped"
        if self.hint in {"needs_entity", "image_review", "opinion"}:
            self.reason = self.hint
            return "needs_entity" if self.hint == "needs_entity" else "skipped"
        if not self.requested and self.action != "retry_event":
            if self.hint == "local_event" and not self.image:
                self.reason = "local_event"
                return "skipped"
            if self.evidence_route in {"typed_profile", "social"} and not self.projected:
                self.reason = self.evidence_route
                return "skipped"
        return ""

    async def parallel(self) -> tuple[str, list[SearchHit]]:
        """Keep ordinary provider lookups parallel with local RAG."""
        if status := self.precheck():
            return status, []
        # Configured HTTP API owns explicit lookups. Automatic gap analysis still
        # uses the dedicated research transport, after verifying local coverage.
        if self.external is not None and not (
            self.weather or (self.requested and self.cfg.pipeline.web_search.provider == "api")
        ):
            return "not_requested", []
        if not self.requested:
            self.reason = "no_research_client" if self.external is None else "no_trigger"
            return "not_requested", []
        if has_unresolved_deictic(self.typed, entity_hint=self.entity_hint):
            self.reason = "needs_entity"
            return "needs_entity", []
        text = enrich_query_with_entity(self.question, self.entity_hint)
        ws = self.cfg.pipeline.web_search
        self.mode = self.reason = "weather" if self.weather else "public_search"
        if not self.deadline.seconds(ws.timeout_seconds):
            self.outcome.quality = "budget"
            return "timeout", []
        start = time.perf_counter()
        status, sources = await lookup_public(
            text, self.cfg, self.provider, self.today, deadline=self.deadline, requested=self.requested,
        )
        self.elapsed_ms = int((time.perf_counter() - start) * 1000)
        if status in {"ok", "empty", "timeout", "client_error", "unavailable"}:
            self.query = build_search_query(text, ws, self.today, self.cfg)
            self.entity = (self.entity_hint or self.query)[:ws.external_query_max_chars]
        return status, sources

    def _after_local(
        self, lore: list[LorebookEntry], world: WorldCanonSelection, stories: list[CanonEpisode],
        *, local_event: bool, correction: bool, semantic: str,
    ) -> str:
        q, g, decision = self.question, self.cfg.gates, self.decision
        if self.requested:
            self.mode, self.reason = "explicit_research", "explicit_trigger"
            return q
        if local_event and not self.image:
            self.reason = "local_event"
            return ""
        if not self.cfg.pipeline.web_search.auto_knowledge_lookup:
            self.reason = "disabled"
            return ""
        if self.image:
            # Reference resolution is already in the vision adapter. Do not
            # feed a web guess or an old/unclear image back as a new identity.
            if (len(decision.candidates) == len(decision.image_checks) == 1
                    and not decision.excluded_images and decision.sources.get("visual")
                    and not (decision.sources.get("visual_comparison") and not decision.conflicts)
                    and (decision.conflicts or correction or re.search(g.web_image_verify, q))):
                self.reason = self.mode = "image_verification"
                return f"{decision.candidates[0]} 角色 出处 官方 周边 玩偶"
            self.reason = "image_adapter"
            return ""
        if self.action == "retry_event" and q:
            self.reason = self.mode = "public_followup"
            return self.typed
        self.reason, q, _ = should_auto_knowledge_lookup(
            q, self.cfg, [] if self.projected else lore, None if self.projected else world,
            canon_hits=[] if self.projected else stories, semantic=self.hint or semantic,
        )
        if q:
            self.mode = "knowledge_gap"
        return q

    async def complete(
        self, status: str, sources: list[SearchHit], pack: WorldCanonPack,
        lore: list[LorebookEntry], world: WorldCanonSelection, stories: list[CanonEpisode],
        *, local_event: bool, correction: bool, semantic: str,
    ) -> tuple[str, list[SearchHit]]:
        if self.reason or self.external is None:
            return status, sources
        q = self._after_local(lore, world, stories, local_event=local_event,
                              correction=correction, semantic=semantic)
        if not q:
            return status, sources
        if self.mode not in {"image_verification", "public_followup"}:
            if has_unresolved_deictic(self.typed, entity_hint=self.entity_hint):
                self.reason = "needs_entity"
                return "needs_entity", []
            q = enrich_query_with_entity(q, self.entity_hint)
        start = time.perf_counter()
        self.outcome = await research_public(
            self.external, self.cfg, q, self.today, pack, self.decision,
            image_check=self.mode == "image_verification", turn_deadline=self.deadline,
        )
        self.elapsed_ms = int((time.perf_counter() - start) * 1000)
        if self.outcome.rounds:
            self.query = self.outcome.query
            self.entity = self.entity_hint or self.query
        return self.outcome.status, list(self.outcome.brief.sources)
