"""Compose public lookup before and after local retrieval without duplicate outbound calls."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from datetime import date

from backend.engine.layer2_context_rag.fusion_research import (
    focus_query,
    followup_facet,
    investigate,
)
from backend.engine.layer2_context_rag.public_anchor import (
    is_safe_public_term,
    resolve_public_anchor,
    resolve_search_keywords,
)
from backend.engine.layer2_context_rag.public_search import assess_public_hits
from backend.engine.layer2_context_rag.research import ResearchOutcome, research_public
from backend.engine.layer2_context_rag.song_index import lookup_song_index
from backend.engine.layer2_context_rag.web_continuity import with_current_facets
from backend.engine.layer2_context_rag.web_retriever import (
    EXACT_VERBATIM_RE,
    build_search_query,
    definition_subject,
    explicit_lookup,
    is_research_text_safe,
    lookup_public,
    should_auto_knowledge_lookup,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.fusion import FusionProvider
from backend.engine.shared.models import (
    CanonEpisode,
    FactDecision,
    GroupContext,
    LorebookEntry,
    RetrievalPlan,
    SearchHit,
    WorldCanonPack,
    WorldCanonSelection,
)
from backend.engine.shared.models_canon import SongIndexRef
from backend.engine.shared.protocols import (
    ExternalResearchProtocol,
    LLMClientProtocol,
    WebSearchProtocol,
)
from backend.engine.shared.text_utils import (
    enrich_query_with_entity,
    has_unresolved_deictic,
)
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
    knowledge_gap: bool = False
    lyrics: bool = False
    quote_text: str = ""
    character_name: str = ""
    understanding_plan: RetrievalPlan | None = None
    linked_texts: list[str] = field(default_factory=list)
    group_context: GroupContext | None = None
    index_title: str = ""
    song_index: SongIndexRef | None = None
    mode: str = ""
    reason: str = ""
    query: str = ""
    entity: str = ""
    elapsed_ms: int = 0
    outcome: ResearchOutcome = field(default_factory=ResearchOutcome)
    _resolved_entity: str = ""
    _search_kind: str = ""
    scoped_followup: str = ""
    pack: WorldCanonPack | None = None
    llm: LLMClientProtocol | None = None
    dry_run: bool = False

    @property
    def requested(self) -> bool:
        return bool(self.question and explicit_lookup(self.typed, self.cfg))

    @property
    def weather(self) -> bool:
        return bool(re.search(self.cfg.gates.web_weather, self.question))

    @property
    def keyless(self) -> bool:
        return self.cfg.pipeline.llm_provider.opencode_only or self.cfg.pipeline.web_search._strategy != "auto"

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
        if self.dry_run:
            self.reason = "dry_run"
            return "skipped"
        if self.phatic:
            self.reason = "phatic_skip"
            return "not_requested"
        if self.deflected:
            self.reason = "meta_or_deflect_skip"
            return "not_requested"
        if not cfg.pipeline.web_search.enabled:
            self.reason = "disabled"
            return "skipped"
        checks = g.web_claim_rules
        if cfg.pipeline.web_search.reliability_mode in {"guide", "balanced", "enforce"} and checks and (
            re.search(checks["stop_query"], self.typed)
            or re.search(checks["untrusted"], self.typed)
            or (not self.requested and re.search(checks["hypothetical"], self.typed)
                and not re.search(g.web_question_intent, self.typed))
        ):
            self.reason = "excluded"
            return "skipped"
        if (self.sampled or self.hint == "private" or not is_research_text_safe(self.typed, cfg)
                or re.search(g.web_search_exclude, self.safety_text)
                or re.search(g.web_subjective, self.question if self.projected else self.typed)
                or re.search(g.web_personal_skip, self.typed)):
            self.reason = "excluded"
            return "skipped"
        if self.index_title:
            if (self.image or self.group_context or not cfg.pipeline.web_search.song_index_enabled
                    or (not cfg.pipeline.web_search.auto_knowledge_lookup and not self.requested)
                    or re.search(g.v6_sensitive, self.safety_text)
                    or re.search(g.work_dialogue.get("song_no_network", "(?!)"), self.safety_text)):
                self.reason = "excluded"
                return "skipped"
            return ""
        if self.keyless and (
            re.search(g.work_dialogue.get("song_no_network", "(?!)"), self.safety_text)
            or re.search(g.v6_sensitive, self.typed) or re.search(g.web_room_private, self.typed)
        ):
            self.reason = "excluded"
            return "skipped"
        if self.hint in {"needs_entity", "image_review", "opinion"}:
            self.reason = self.hint
            return "needs_entity" if self.hint == "needs_entity" else "skipped"
        if not self.requested and self.action != "retry_event":
            if self.hint == "local_event" and not self.image and not self.lyrics:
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
        if self.index_title:
            # An unresolved or unavailable directory must never fall through to free-form research.
            self.mode = self.reason = "song_index"
            start = time.perf_counter()
            status, pages = await lookup_song_index(
                self.provider, self.song_index, self.index_title, self.cfg.pipeline.web_search,
                self.deadline, self.outcome,
            )
            self.elapsed_ms = int((time.perf_counter() - start) * 1000)
            if self.outcome.rounds:
                self.entity = self.index_title
                self.query = self.outcome.query
            return status, pages
        # Configured HTTP API owns explicit lookups. Automatic gap analysis still
        # uses the dedicated research transport, after verifying local coverage.
        if self.keyless and not self.requested:
            # Wait for local coverage (and lyrics query construction) before spending any public request.
            return "not_requested", []
        if not self.keyless and self.external is not None and not (
            self.requested and (self.weather or self.cfg.pipeline.web_search.provider == "api")
        ):
            return "not_requested", []
        if not self.requested:
            self.reason = "no_research_client" if self.external is None else "no_trigger"
            return "not_requested", []
        if has_unresolved_deictic(self.typed, entity_hint=self.entity_hint):
            self.reason = "needs_entity"
            return "needs_entity", []
        text = enrich_query_with_entity(self.question, self.entity_hint)
        self.mode = self.reason = "weather" if self.weather else "public_search"
        return await self._lookup(text, self.entity_hint)

    async def _lookup(self, text: str, entity: str) -> tuple[str, list[SearchHit]]:
        ws = self.cfg.pipeline.web_search
        if self.keyless:
            g = self.cfg.gates
            if (not is_research_text_safe(text, self.cfg) or re.search(g.v6_sensitive, text)
                    or re.search(g.web_room_private, text)
                    or re.search(r"@\S+", text, re.IGNORECASE)):
                self.reason = "excluded"
                return "skipped", []
            if not self.weather:
                clean = build_search_query(text, ws, self.today, self.cfg)
                subject = definition_subject(clean, self.cfg)
                if re.search(g.web_gap_private, subject or clean):
                    self.reason = "excluded"
                    return "skipped", []
                text = subject or text
        if not self.deadline.seconds(ws.timeout_seconds):
            self.outcome.quality = "budget"
            return "timeout", []
        start = time.perf_counter()
        if ws._strategy != "auto" and not self.weather:
            if not isinstance(self.provider, FusionProvider):
                self.reason = "no_research_client"
                return "disabled", []
            query = build_search_query(text, ws, self.today, self.cfg)
            query = focus_query(query, self.typed, ws)
            if not self.lyrics and not self.image and not self.projected:
                query = with_current_facets(query, self.typed, self.cfg)
            budget = ws.fusion.deep_seconds if ws._strategy == "deep" else ws.fusion.normal_seconds
            self.mode = "web_" + ws._strategy
            try:
                allowed = self.deadline.require(budget)
                async with asyncio.timeout(allowed):
                    self.outcome = await investigate(
                        query, ws, self.provider, today=self.today, cfg=self.cfg, pack=self.pack,
                        decision=self.decision, seconds=max(0.0, allowed - 0.15), llm=self.llm,
                    )
            except TimeoutError:
                self.outcome = ResearchOutcome(status="timeout", quality="budget")
            self.elapsed_ms = round((time.perf_counter() - start) * 1000)
            self.query = self.outcome.query
            self.entity = (entity or self.query)[:ws.external_query_max_chars]
            return self.outcome.status, self.outcome.brief.sources
        status, sources = await lookup_public(
            text, self.cfg, self.provider, self.today, deadline=self.deadline, requested=True,
        )
        self.elapsed_ms = int((time.perf_counter() - start) * 1000)
        if status in {"ok", "empty", "timeout", "client_error", "unavailable"}:
            self.query = build_search_query(text, ws, self.today, self.cfg)
            self.entity = (entity or self.query)[:ws.external_query_max_chars]
            if self.keyless:
                quality = status
                if status == "ok":
                    if self.weather:
                        quality = "sourced"
                    else:
                        quality, sources = assess_public_hits(
                            sources, self.query, self.cfg, self.decision, self.today,
                            allow_lyrics=self.lyrics,
                        )
                        if not sources:
                            status = "empty"
                self.outcome.status = status
                self.outcome.query = self.query
                self.outcome.quality = quality
                self.outcome.rounds.append({
                    "query": self.query, "status": status, "searched": status in {"ok", "empty"},
                    "quality": quality, "matches": len(sources), "cache": False,
                })
        return status, sources

    def _after_local(
        self, lore: list[LorebookEntry], world: WorldCanonSelection, stories: list[CanonEpisode],
        *, local_event: bool, correction: bool, semantic: str,
        pack: WorldCanonPack | None = None,
    ) -> str:
        q, g, decision = self.question, self.cfg.gates, self.decision
        plan_kind = self.understanding_plan.search_kind if self.understanding_plan else ""
        if self.lyrics and not plan_kind:
            plan_kind = "lyrics"
        if (not plan_kind and EXACT_VERBATIM_RE.search(self.typed)):
            plan_kind = "lyrics"
        self._search_kind = plan_kind
        if self.scoped_followup:
            self.reason = self.mode = "public_followup"
            return self.scoped_followup
        if self.lyrics and q:
            self.mode, self.reason = "knowledge_gap", "lyrics_lookup"
            return q
        if self.requested:
            self.mode, self.reason = "explicit_research", "explicit_trigger"
            return q
        if local_event and not self.image and not self.lyrics:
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
        candidate_q = q
        if not self.projected:
            kw_query, kw_entity = resolve_search_keywords(
                typed_question=self.typed,
                plan=self.understanding_plan,
                pack=pack,
                character_name=self.character_name,
                lore_hits=lore,
                world_selection=world,
                canon_hits=stories,
                linked_texts=self.linked_texts,
                quote_text=self.quote_text,
                group_context=self.group_context,
                cfg=self.cfg,
                search_kind=plan_kind,
                image=self.image,
            )
            if kw_query:
                candidate_q = kw_query
                self._resolved_entity = kw_entity or self.entity_hint
            else:
                anchor = resolve_public_anchor(
                    typed_question=self.typed,
                    plan=self.understanding_plan,
                    decision=decision,
                    lore_hits=lore,
                    world_selection=world,
                    canon_hits=stories,
                    linked_texts=self.linked_texts,
                    quote_text=self.quote_text,
                    group_context=self.group_context,
                    cfg=self.cfg,
                    image=self.image,
                )
                self._resolved_entity = anchor.subject or self.entity_hint
                if anchor.subject and anchor.subject.casefold() not in q.casefold():
                    prefix = (
                        f"{self.character_name} "
                        if (
                            anchor.from_character_pack
                            and self.character_name
                            and self.character_name not in anchor.subject
                            and self.character_name not in q
                            and is_research_text_safe(self.character_name, self.cfg)
                        )
                        else ""
                    )
                    cap = self.cfg.pipeline.web_search.external_query_max_chars
                    candidate_q = f"{prefix}{anchor.subject} {q}".strip()[:cap]
        if (
            plan_kind == "lyrics"
            and not re.search(r"歌詞|歌词|lyrics?", candidate_q, re.IGNORECASE)
        ):
            suffix = " 歌詞" if re.search(r"[\u3040-\u30ffA-Za-z]", candidate_q) else " 歌词"
            cap = self.cfg.pipeline.web_search.external_query_max_chars
            if len(candidate_q) + len(suffix) <= cap:
                candidate_q = candidate_q + suffix
        # Narrow follow-up fallback for an explicitly researched public work. Its name
        # must be in the pack. Do not send snippets of history or model-generated links.
        anchored = False
        if (self.cfg.pipeline.web_search._strategy != "auto" and not self.group_context and not self.image
                and not self.quote_text and not self.projected and pack and len(self.linked_texts) == 1
                and (facet := followup_facet(self.typed))):
            last = self.linked_texts[0]
            if explicit_lookup(last, self.cfg) and is_research_text_safe(last, self.cfg):
                ws = self.cfg.pipeline.web_search
                previous = focus_query(build_search_query(last, ws, self.today, self.cfg), last, ws)
                names = [name for name in pack.work_aliases if (
                    is_safe_public_term(name, None, self.cfg)
                    and previous.casefold() in {name.casefold(), name.casefold() + " 官网"}
                )]
                if len(names) == 1:
                    self._resolved_entity = names[0]
                    candidate_q = f"{names[0]} {facet}"
                    anchored = True
        self.reason, q, _ = should_auto_knowledge_lookup(
            candidate_q, self.cfg, [] if self.projected else lore, None if self.projected else world,
            canon_hits=[] if self.projected else stories, semantic=self.hint or semantic,
            knowledge_gap=anchored or self.knowledge_gap, raw_typed=self.typed, search_kind=plan_kind,
        )
        if q:
            self.mode = "knowledge_gap"
        return q

    async def complete(
        self, status: str, sources: list[SearchHit], pack: WorldCanonPack,
        lore: list[LorebookEntry], world: WorldCanonSelection, stories: list[CanonEpisode],
        *, local_event: bool, correction: bool, semantic: str,
    ) -> tuple[str, list[SearchHit]]:
        if self.reason or (not self.keyless and self.external is None):
            return status, sources
        self.pack = pack
        q = self._after_local(lore, world, stories, local_event=local_event,
                              correction=correction, semantic=semantic, pack=pack)
        if not q:
            return status, sources
        effective_entity = self._resolved_entity or self.entity_hint
        if self.mode not in {"image_verification", "public_followup"}:
            if has_unresolved_deictic(self.typed, entity_hint=effective_entity):
                self.reason = "needs_entity"
                return "needs_entity", []
            q = enrich_query_with_entity(q, effective_entity)
        if self.keyless:
            return await self._lookup(q, effective_entity)
        assert self.external is not None
        start = time.perf_counter()
        self.outcome = await research_public(
            self.external, self.cfg, q, self.today, pack, self.decision,
            image_check=self.mode == "image_verification", turn_deadline=self.deadline,
            search_kind=self._search_kind,
        )
        self.elapsed_ms = int((time.perf_counter() - start) * 1000)
        if self.outcome.rounds:
            self.query = self.outcome.query
            self.entity = effective_entity or self.query
        return self.outcome.status, list(self.outcome.brief.sources)
