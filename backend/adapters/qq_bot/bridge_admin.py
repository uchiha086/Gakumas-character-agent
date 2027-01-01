"""QQBotBridge console-facing session, memory, and hot-edit admin methods (B8a)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, cast

from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.group_social import SocialTracker
from backend.adapters.qq_bot.session_router import (
    QQAliasStore,
    QQBindingStore,
    parse_session_id,
)
from backend.adapters.qq_bot.telemetry import QQTelemetryHub
from backend.adapters.usage_meter import snapshot as usage_snapshot
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.errors import SessionNotFoundError
from backend.engine.shared.models import (
    STAGE_ORDER,
    CharacterState,
    EpisodicCategory,
    EpisodicMemory,
    EpisodicSource,
    Lorebook,
    LorebookEntry,
    MemoryScope,
    Milestone,
    RelationshipEntry,
    RelationshipsPack,
    SpeakerPolicy,
    UserProfileSlot,
    utc_now,
)
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    EmbeddingProviderProtocol,
    MemoryStoreProtocol,
    SessionStoreProtocol,
    TokenizerProtocol,
)

_STAGE_RANK = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}
_ALLOWED_PATCH_FIELDS = frozenset(
    {
        "mood",
        "expression",
        "affection",
        "relationship_stage",
        "scene",
        "next_turn_anchor",
        "next_turn_anchor_for_turn",
        "custom_flags",
    }
)


class _BridgeAdminMixin:
    """Mixin holding console inspection, memory CRUD, and pack hot-edit methods."""

    if TYPE_CHECKING:
        config: QQBotConfig
        delivery: Any
        assets: AssetProviderProtocol
        store: SessionStoreProtocol
        memory_store: MemoryStoreProtocol | None
        embedding_provider: EmbeddingProviderProtocol | None
        orchestrator: TurnOrchestrator
        bindings: QQBindingStore
        aliases: QQAliasStore
        telemetry: QQTelemetryHub
        safety_filter: Any
        tokenizer: TokenizerProtocol | None
        canon_store: Any
        style_store: Any
        voice_store: Any
        _in_flight: set[str]
        _participation: Any
        social: SocialTracker
        _queues: dict[str, Any]
        _workers: dict[str, Any]
        _recent_images: dict[str, Any]
        _pending_group_turns: dict[str, Any]
        _owner_set: set[str]
        _ops: Any

        def is_owner_openid(self, openid: str) -> bool: ...
        def list_owner_openids(self) -> list[str]: ...
        def resolve_character_id(self, session_id: str) -> str: ...
        def is_shared_session(self, session_id: str) -> bool: ...
        def require_individual_session(self, session_id: str) -> None: ...
        def build_speaker_policy(
            self, actor_openid: str, *, member_alias: str = ""
        ) -> SpeakerPolicy | None: ...
        async def _ensure_session_exists(
            self, session_id: str, character_id: str
        ) -> CharacterState: ...
        def _resolve_actor_openid_for_session(self, session_id: str) -> str: ...
        async def _embed_single(self, text: str) -> list[float] | None: ...
        def _reload_jieba_for_character(self, character_id: str) -> None: ...

    def _resolve_session_identity(
        self, session_id: str, live_map: dict[str, dict[str, Any]]
    ) -> tuple[str, str, str]:
        meta = self.aliases.get_session_meta(session_id)
        if meta:
            return (
                meta.get("channel_type", "c2c"),
                meta.get("group_openid", ""),
                meta.get("actor_openid", ""),
            )
        live = live_map.get(session_id)
        if live:
            return (
                str(live.get("channel_type", "c2c")),
                str(live.get("group_openid", "")),
                str(live.get("actor_openid", "")),
            )
        return parse_session_id(session_id, self.config.group_session_scope)

    async def list_grouped_sessions(self) -> dict[str, Any]:
        """Merge persisted SQLite QQ sessions with live queue/token telemetry, grouped by group_openid."""
        snap = self.telemetry.get_snapshot(limit=1)
        live_map: dict[str, dict[str, Any]] = {
            str(s["session_id"]): s for s in snap.get("sessions", [])
        }
        persisted = await self.store.list_sessions()
        persisted_qq = [
            s for s in persisted if s.session_id.startswith(("qq_grp_", "qq_c2c_"))
        ]
        all_ids: list[str] = []
        seen: set[str] = set()
        for s in persisted_qq:
            all_ids.append(s.session_id)
            seen.add(s.session_id)
        for sid in live_map:
            if sid not in seen:
                all_ids.append(sid)
                seen.add(sid)

        char_names = {c.id: c.name for c in self.assets.list_characters()}
        groups_map: dict[str, dict[str, Any]] = {}
        c2c_list: list[dict[str, Any]] = []

        for sid in all_ids:
            ch_type, gid, aid = self._resolve_session_identity(sid, live_map)
            live = live_map.get(sid, {})
            try:
                st = await self.store.get_state(sid)
                char_id = st.character_id
                mood = st.mood
                expression = st.expression
                affection = st.affection
                stage = st.relationship_stage
                turn_count = st.turn_count
                scene = st.scene.model_dump(mode="json")
                last_active = (
                    st.updated_at.isoformat()
                    if st.updated_at
                    else str(live.get("last_active_at", ""))
                )
            except SessionNotFoundError:
                char_id = str(live.get("character_id") or self.resolve_character_id(sid))
                mood = "neutral"
                expression = "neutral"
                affection = 0.0
                stage = "stranger"
                turn_count = int(live.get("turn_count", 0))
                scene = {"location": "", "time_of_day": "afternoon", "activity": ""}
                last_active = str(live.get("last_active_at", ""))

            prompt_tok = int(live.get("prompt_tokens", 0))
            hit_tok = int(live.get("cache_hit_tokens", 0))
            is_owner = self.is_owner_openid(aid)
            sp_pol = self.build_speaker_policy(aid) if aid else None
            member_alias = self.aliases.get_member_alias(aid) if aid else ""
            meta = self.aliases.get_session_meta(sid) or {}
            sender_name = str(meta.get("sender_name") or "").strip()
            if not sender_name:
                try:
                    for tr in await self.store.get_traces(sid, limit=5):
                        sp_name = (
                            (tr.group_context.speaker_name or "").strip()
                            if tr.group_context
                            else ""
                        )
                        if sp_name:
                            sender_name = sp_name
                            break
                except Exception:
                    pass
                if (sender_name and aid and meta.get("actor_openid") == aid
                        and (ch_type != "group" or not self.is_shared_session(sid))):
                    self.aliases.record_session_meta(
                        sid,
                        channel_type="group" if ch_type == "group" else "c2c",
                        group_openid=gid,
                        actor_openid=aid,
                        sender_name=sender_name,
                    )
            shared = self.is_shared_session(sid)
            entry: dict[str, Any] = {
                "session_id": sid,
                "channel_type": ch_type,
                "group_openid": gid,
                "group_alias": self.aliases.get_group_alias(gid) if gid else "",
                "actor_openid": aid,
                "member_alias": member_alias,
                "sender_name": sender_name,
                "display_name": member_alias or sender_name,
                "is_owner": is_owner,
                "shared_read_only": shared,
                "relationship_locked": shared or bool(sp_pol and sp_pol.lock_relationship),
                "character_id": char_id,
                "character_name": char_names.get(char_id, char_id),
                "mood": mood,
                "expression": expression,
                "affection": affection,
                "relationship_stage": stage,
                "turn_count": turn_count,
                "scene": scene,
                "in_flight": bool(live.get("in_flight", sid in self._in_flight)),
                "queue_depth": int(live.get("queue_depth", 0)),
                "total_calls": int(live.get("total_calls", 0)),
                "total_tokens": int(live.get("total_tokens", 0)),
                "prompt_tokens": prompt_tok,
                "cache_hit_tokens": hit_tok,
                "cache_hit_rate": round(hit_tok / prompt_tok, 4) if prompt_tok > 0 else 0.0,
                "overflow_count": int(live.get("overflow_count", 0)),
                "last_active_at": last_active,
            }
            if ch_type == "group":
                grp = groups_map.get(gid)
                if grp is None:
                    grp = {
                        "group_openid": gid,
                        "group_alias": self.aliases.get_group_alias(gid),
                        "member_count": 0,
                        "total_calls": 0,
                        "total_tokens": 0,
                        "in_flight_count": 0,
                        "last_active_at": "",
                        "members": [],
                    }
                    groups_map[gid] = grp
                grp["members"].append(entry)
                grp["member_count"] += 1
                grp["total_calls"] += entry["total_calls"]
                grp["total_tokens"] += entry["total_tokens"]
                grp["in_flight_count"] += int(entry["in_flight"])
                if last_active > grp["last_active_at"]:
                    grp["last_active_at"] = last_active
            else:
                c2c_list.append(entry)

        groups = sorted(groups_map.values(), key=lambda g: g["last_active_at"], reverse=True)
        for g in groups:
            g["members"].sort(key=lambda m: m["last_active_at"], reverse=True)
        c2c_list.sort(key=lambda m: m["last_active_at"], reverse=True)
        return {
            "groups": groups,
            "c2c": c2c_list,
            "aliases": self.aliases.dump_aliases(),
        }

    async def get_member_detail(
        self, session_id: str, *, knowledge_query: str = ""
    ) -> dict[str, Any]:
        """Return full member state, affection, recent messages, 3-tier memories, Lorebook & KB."""
        state = await self.store.get_state(session_id)
        char_id = state.character_id
        card = self.assets.get_character_card(char_id)
        snap = self.telemetry.get_snapshot(limit=1)
        live_map: dict[str, dict[str, Any]] = {
            str(s["session_id"]): s for s in snap.get("sessions", [])
        }
        ch_type, gid, aid = self._resolve_session_identity(session_id, live_map)

        messages = await self.store.get_messages(session_id)
        recent_messages = [m.model_dump(mode="json") for m in messages[-20:]]
        traces = await self.store.get_traces(session_id, limit=5)
        last_rag = (
            traces[0].rag_retrieval.model_dump(mode="json")
            if traces
            else None
        )

        # 3-tier memories
        profile_slots: list[dict[str, Any]] = []
        milestones: list[dict[str, Any]] = []
        episodic_memories: list[dict[str, Any]] = []
        if self.memory_store is not None:
            slots = await self.memory_store.list_profile_slots(char_id, session_id)
            profile_slots = [s.model_dump(mode="json") for s in slots]
            ms = await self.memory_store.list_milestones(char_id, session_id)
            milestones = [m.model_dump(mode="json") for m in ms]
            eps = await self.memory_store.list_episodic_memories(
                char_id, session_id, include_inactive=True
            )
            episodic_memories = [e.model_dump(mode="json") for e in eps]

        # Lorebook unlocked vs locked for this member's current stage & custom_flags
        lore_pack = self.assets.get_lorebook(char_id)
        cur_rank = _STAGE_RANK.get(state.relationship_stage, 0)
        lore_entries: list[dict[str, Any]] = []
        unlocked_count = 0
        for entry in lore_pack.entries:
            req_rank = _STAGE_RANK.get(entry.min_relationship_stage, 0)
            missing_flags = [f for f in entry.required_flags if not bool(state.custom_flags.get(f))]
            reasons: list[str] = []
            if not entry.enabled:
                reasons.append("disabled")
            if cur_rank < req_rank:
                reasons.append(f"stage>={entry.min_relationship_stage}")
            if missing_flags:
                reasons.append(f"flags:{','.join(missing_flags)}")
            unlocked = len(reasons) == 0
            if unlocked:
                unlocked_count += 1
            lore_entries.append(
                {
                    "id": entry.id,
                    "title": entry.title,
                    "triggers": entry.triggers,
                    "content": entry.content,
                    "priority": entry.priority,
                    "min_relationship_stage": entry.min_relationship_stage,
                    "required_flags": entry.required_flags,
                    "enabled": entry.enabled,
                    "unlocked": unlocked,
                    "lock_reason": " & ".join(reasons) if reasons else None,
                }
            )

        # Static character knowledge base (relationships, canon stories, style exemplars)
        q = knowledge_query.strip().lower()
        rel_pack = self.assets.get_relationships(char_id)
        rel_entries = [
            {
                "id": r.id,
                "target_name": r.target_name,
                "aliases": r.aliases,
                "relation_type": r.relation_type,
                "affiliation": r.affiliation,
                "address_forms": r.address_forms.model_dump(mode="json"),
                "how_met_or_interacted": r.how_met_or_interacted,
                "explicit_boundaries": r.explicit_boundaries,
                "attitude_and_vibe": r.attitude_and_vibe,
                "key_shared_moments": r.key_shared_moments,
                "min_relationship_stage": r.min_relationship_stage,
                "required_flags": r.required_flags,
                "priority": r.priority,
                "enabled": r.enabled,
            }
            for r in rel_pack.entries
            if not q
            or q in r.target_name.lower()
            or q in r.relation_type.lower()
            or q in r.attitude_and_vibe.lower()
            or any(q in a.lower() for a in r.aliases)
        ]

        canon_pack = self.assets.get_canon_episodes(char_id)
        canon_filtered = [
            {
                "id": ep.id,
                "story_id": ep.story_id,
                "story_category": ep.story_category,
                "title": ep.title,
                "summary": ep.summary,
                "participants": ep.participants,
                "keywords": ep.keywords,
                "min_relationship_stage": ep.min_relationship_stage,
            }
            for ep in canon_pack.episodes
            if not q
            or q in ep.title.lower()
            or q in ep.summary.lower()
            or any(q in k.lower() for k in ep.keywords)
            or any(q in p.lower() for p in ep.participants)
        ]

        style_pack = self.assets.get_style_exemplars(char_id)
        style_filtered = [
            {
                "id": ex.id,
                "mood_gear": ex.mood_gear,
                "situation": ex.situation,
                "zh_exemplar": ex.zh_exemplar,
                "trigger_keywords": ex.trigger_keywords,
            }
            for ex in style_pack.exemplars
            if not q
            or q in ex.situation.lower()
            or q in ex.zh_exemplar.lower()
            or q in ex.mood_gear.lower()
            or any(q in k.lower() for k in ex.trigger_keywords)
        ]

        is_owner = self.is_owner_openid(aid)
        sp_pol = self.build_speaker_policy(aid) if aid else None
        shared = self.is_shared_session(session_id)
        return {
            "session_id": session_id,
            "channel_type": ch_type,
            "group_openid": gid,
            "group_alias": self.aliases.get_group_alias(gid) if gid else "",
            "actor_openid": aid,
            "member_alias": self.aliases.get_member_alias(aid) if aid else "",
            "sender_name": str(
                (self.aliases.get_session_meta(session_id) or {}).get("sender_name") or ""
            ),
            "display_name": (
                self.aliases.get_member_alias(aid) if aid else ""
            ) or str((self.aliases.get_session_meta(session_id) or {}).get("sender_name") or ""),
            "is_owner": is_owner,
            "shared_read_only": shared,
            "relationship_locked": shared or bool(sp_pol and sp_pol.lock_relationship),
            "owner_role_title": self.config.owner_role_title,
            "character": {
                "id": card.id,
                "name": card.name,
                "expressions": card.expressions,
            },
            "state": state.model_dump(mode="json"),
            "recent_messages": recent_messages,
            "relationship_history": [
                {
                    "turn": t.turn_index, "gate": t.state_gate,
                    "speaker": t.group_context.speaker_name if t.group_context else "",
                    "images": len(t.image_ids),
                    "linked": len(t.group_context.recent_images) if t.group_context else 0,
                    "research": t.image_research_used,
                } for t in traces
            ],
            "memories": {
                "profile_slots": profile_slots,
                "milestones": milestones,
                "episodic_memories": episodic_memories,
            },
            "lorebook": {
                "unlocked_count": unlocked_count,
                "total_count": len(lore_entries),
                "entries": lore_entries,
            },
            "knowledge_base": {
                "relationships_total": len(rel_pack.entries),
                "relationships": rel_entries[:200],
                "canon_episodes_total": len(canon_pack.episodes),
                "canon_episodes": canon_filtered[:40],
                "style_exemplars_total": len(style_pack.exemplars),
                "style_exemplars": style_filtered[:30],
                "last_turn_rag_hits": last_rag,
            },
        }

    async def patch_member_state(
        self, session_id: str, updates: dict[str, Any], *, force: bool = False
    ) -> CharacterState:
        """Safely apply debug state overrides after draining any queued async work."""
        self.require_individual_session(session_id)
        await self.orchestrator.async_queue.drain_session(session_id)
        current = await self.store.get_state(session_id)
        actor_openid = self._resolve_actor_openid_for_session(session_id)
        non_owner = self.config.owner_lock_enabled and not self.is_owner_openid(actor_openid)
        guest_policy = self.build_speaker_policy(actor_openid) if non_owner else None
        hard_aff_max = float(self.assets.get_config().pipeline.state_transition_gate.affection_max)
        aff_ceiling = hard_aff_max
        stage_ceiling_rank = len(_STAGE_RANK) - 1
        if guest_policy is not None:
            if guest_policy.max_affection is not None:
                aff_ceiling = min(aff_ceiling, float(guest_policy.max_affection))
            if guest_policy.max_stage is not None:
                stage_ceiling_rank = min(
                    stage_ceiling_rank, _STAGE_RANK[guest_policy.max_stage]
                )
        clean: dict[str, Any] = {}
        for k, v in updates.items():
            if k not in _ALLOWED_PATCH_FIELDS or v is None:
                continue
            if k == "affection":
                aff_val = max(0.0, min(hard_aff_max, float(v)))
                if non_owner and not force and aff_val > aff_ceiling:
                    raise ValueError(
                        f"非{self.config.owner_role_title}好感最高到 {aff_ceiling:g}（亲爱度 Lv.20 / close 上限）；"
                        "如需突破请勾选强制覆写。"
                    )
                clean["affection"] = aff_val
            elif k == "relationship_stage":
                if v not in _STAGE_RANK:
                    raise ValueError(f"Invalid relationship_stage: {v}")
                if non_owner and not force and _STAGE_RANK[v] > stage_ceiling_rank:
                    raise ValueError(
                        f"非{self.config.owner_role_title}关系阶段最高到 close；"
                        "如需突破请勾选强制覆写。"
                    )
                clean["relationship_stage"] = v
            elif k == "scene" and isinstance(v, dict):
                clean["scene"] = {**current.scene.model_dump(mode="json"), **v}
            elif k == "custom_flags" and isinstance(v, dict):
                clean["custom_flags"] = v
            else:
                clean[k] = v
        if not clean:
            raise ValueError("No valid state fields to update.")
        return await self.store.update_state_columns(session_id, clean)

    def _require_mem(self, session_id: str) -> Any:
        self.require_individual_session(session_id)
        if self.memory_store is None:
            raise RuntimeError("Memory store is not configured.")
        return self.memory_store

    async def upsert_member_profile_slot(
        self,
        session_id: str,
        *,
        key: str,
        value: str,
        confidence: float = 1.0,
        pinned: bool = False,
    ) -> UserProfileSlot:
        mem = self._require_mem(session_id)
        await self.orchestrator.async_queue.drain_session(session_id)
        state = await self.store.get_state(session_id)
        clean_key = key.strip()
        clean_val = value.strip()
        if not clean_key or not clean_val:
            raise ValueError("key 和 value 不能为空")
        res = await mem.upsert_profile_slot(
            UserProfileSlot(
                character_id=state.character_id,
                session_id=session_id,
                scope="session",
                key=clean_key,
                value=clean_val[:50],
                confidence=min(1.0, max(0.0, float(confidence))),
                source_turn=state.turn_count,
                updated_at=utc_now(),
                pinned=bool(pinned),
            )
        )
        return cast(UserProfileSlot, res)

    async def delete_member_profile_slot(self, session_id: str, key: str) -> bool:
        mem = self._require_mem(session_id)
        await self.orchestrator.async_queue.drain_session(session_id)
        state = await self.store.get_state(session_id)
        return bool(await mem.delete_profile_slot(state.character_id, session_id, key))

    async def add_member_milestone(
        self,
        session_id: str,
        *,
        title: str,
        summary: str,
        pinned: bool = True,
        force: bool = False,
    ) -> Milestone:
        mem = self._require_mem(session_id)
        await self.orchestrator.async_queue.drain_session(session_id)
        state = await self.store.get_state(session_id)
        actor_openid = self._resolve_actor_openid_for_session(session_id)
        if (
            self.config.owner_lock_enabled
            and not self.is_owner_openid(actor_openid)
            and not force
        ):
            raise ValueError(
                f"该成员不是唯一{self.config.owner_role_title}，禁止新增羁绊里程碑；"
                f"如需强行添加，请先设为{self.config.owner_role_title}或勾选强制覆写。"
            )
        clean_title = title.strip()
        clean_summary = summary.strip()
        if not clean_title or not clean_summary:
            raise ValueError("title 和 summary 不能为空")
        max_pinned = self.assets.get_config().pipeline.context_budget.milestones.max_pinned
        res = await mem.add_milestone(
            Milestone(
                id=f"ms_{uuid.uuid4().hex[:10]}",
                character_id=state.character_id,
                session_id=session_id,
                scope="session",
                title=clean_title,
                summary=clean_summary,
                trigger_turn=state.turn_count,
                pinned=pinned,
                created_at=utc_now(),
            ),
            max_pinned=max_pinned,
        )
        return cast(Milestone, res)

    async def delete_member_milestone(self, session_id: str, milestone_id: str) -> bool:
        mem = self._require_mem(session_id)
        await self.orchestrator.async_queue.drain_session(session_id)
        return bool(await mem.delete_milestone(session_id, milestone_id))

    async def add_member_episodic_memory(
        self,
        session_id: str,
        *,
        content: str,
        category: str = "shared_event",
        event_date: str | None = None,
        importance: float = 0.7,
        entities: list[str] | None = None,
        ttl_days: int | None = None,
        speaker_id: str = "default",
        scope: str = "session",
    ) -> EpisodicMemory:
        mem = self._require_mem(session_id)
        await self.orchestrator.async_queue.drain_session(session_id)
        state = await self.store.get_state(session_id)
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("content 不能为空")
        valid_cats: set[str] = {
            "user_profile",
            "shared_event",
            "promise",
            "preference",
            "emotional_milestone",
        }
        cat_raw = category.strip() or "shared_event"
        if cat_raw not in valid_cats:
            raise ValueError(f"无效的记忆类别: {cat_raw}")
        cat = cast(EpisodicCategory, cat_raw)
        src: EpisodicSource = "mutual_promise" if cat == "promise" else "user_fact"
        vec = await self._embed_single(clean_content)
        now = utc_now()
        scope_raw = scope if scope in {"session", "character_global"} else "session"
        entry = EpisodicMemory(
            id=f"mem_{uuid.uuid4().hex[:10]}",
            character_id=state.character_id,
            session_id=session_id,
            scope=cast(MemoryScope, scope_raw),
            content=clean_content,
            category=cat,
            source=src,
            event_date=event_date.strip() if event_date and event_date.strip() else None,
            importance=min(1.0, max(0.0, float(importance))),
            entities=[e.strip() for e in (entities or []) if e.strip()],
            created_at=now,
            last_accessed_at=now,
            ttl_days=(int(ttl_days) if ttl_days and int(ttl_days) > 0 else None),
            speaker_id=(speaker_id.strip() or "default"),
        )
        res = await mem.add_episodic_memory(entry, vec)
        return cast(EpisodicMemory, res)

    async def update_member_episodic_memory(
        self,
        session_id: str,
        memory_id: str,
        *,
        content: str,
        category: str | None = None,
        event_date: str | None = None,
        importance: float | None = None,
        entities: list[str] | None = None,
        status: str | None = None,
    ) -> EpisodicMemory | None:
        mem = self._require_mem(session_id)
        await self.orchestrator.async_queue.drain_session(session_id)
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("content 不能为空")
        vec = await self._embed_single(clean_content) if self.embedding_provider else None
        res = await mem.update_episodic_memory(
            session_id,
            memory_id,
            content=clean_content,
            category=category,
            event_date=event_date,
            importance=importance,
            entities=entities,
            status=status,
            embedding=vec,
        )
        return cast(EpisodicMemory | None, res)

    async def delete_member_episodic_memory(self, session_id: str, memory_id: str) -> bool:
        mem = self._require_mem(session_id)
        await self.orchestrator.async_queue.drain_session(session_id)
        return bool(await mem.delete_episodic_memory(session_id, memory_id))

    def _assets_writer(self) -> Any:
        if not hasattr(self.assets, "save_lorebook") or not hasattr(
            self.assets, "save_relationships"
        ):
            raise RuntimeError("Current asset provider does not support saving KB files.")
        return self.assets

    def upsert_lorebook_entry(
        self, character_id: str, entry_data: dict[str, Any]
    ) -> LorebookEntry:
        writer = self._assets_writer()
        pack: Lorebook = self.assets.get_lorebook(character_id)
        raw = dict(entry_data)
        if not str(raw.get("id", "")).strip():
            raw["id"] = f"lore_{uuid.uuid4().hex[:8]}"
        entry = LorebookEntry.model_validate(raw)
        entries = list(pack.entries)
        replaced = False
        for i, existing in enumerate(entries):
            if existing.id == entry.id:
                entries[i] = entry
                replaced = True
                break
        if not replaced:
            entries.append(entry)
        updated = Lorebook(lorebook_version=pack.lorebook_version, entries=entries)
        writer.save_lorebook(character_id, updated)
        self.orchestrator.reload_config()
        self._reload_jieba_for_character(character_id)
        return entry

    def delete_lorebook_entry(self, character_id: str, entry_id: str) -> bool:
        writer = self._assets_writer()
        pack: Lorebook = self.assets.get_lorebook(character_id)
        entries = [e for e in pack.entries if e.id != entry_id]
        if len(entries) == len(pack.entries):
            return False
        updated = Lorebook(lorebook_version=pack.lorebook_version, entries=entries)
        writer.save_lorebook(character_id, updated)
        self.orchestrator.reload_config()
        self._reload_jieba_for_character(character_id)
        return True

    def upsert_relationship_entry(
        self, character_id: str, entry_data: dict[str, Any]
    ) -> RelationshipEntry:
        writer = self._assets_writer()
        pack: RelationshipsPack = self.assets.get_relationships(character_id)
        raw = dict(entry_data)
        if not str(raw.get("id", "")).strip():
            raw["id"] = f"rel_{uuid.uuid4().hex[:8]}"
        entry = RelationshipEntry.model_validate(raw)
        entries = list(pack.entries)
        replaced = False
        for i, existing in enumerate(entries):
            if existing.id == entry.id:
                entries[i] = entry
                replaced = True
                break
        if not replaced:
            entries.append(entry)
        updated = RelationshipsPack(
            version=pack.version,
            character_id=pack.character_id or character_id,
            split_policy=pack.split_policy,
            entries=entries,
        )
        writer.save_relationships(character_id, updated)
        self.orchestrator.reload_config()
        self._reload_jieba_for_character(character_id)
        return entry

    def delete_relationship_entry(self, character_id: str, entry_id: str) -> bool:
        writer = self._assets_writer()
        pack: RelationshipsPack = self.assets.get_relationships(character_id)
        entries = [e for e in pack.entries if e.id != entry_id]
        if len(entries) == len(pack.entries):
            return False
        updated = RelationshipsPack(
            version=pack.version,
            character_id=pack.character_id or character_id,
            split_policy=pack.split_policy,
            entries=entries,
        )
        writer.save_relationships(character_id, updated)
        self.orchestrator.reload_config()
        self._reload_jieba_for_character(character_id)
        return True
    def get_extra_info(self) -> dict[str, Any]:
        opt = self.assets.get_config().pipeline.understanding
        return {
            "v60": {"social": dict(self._participation.stats), "usage": usage_snapshot(opt),
                    "versions": self.delivery.versions(opt.field_observation_hours) if opt.telemetry else [],
                    "recent_decisions": self.social.snapshot() if opt.telemetry else [],
                    "hourly": self.delivery.hours(opt.field_observation_hours) if opt.telemetry else [], **self.telemetry.decision_summary(opt)},
            "group_session_scope": self.config.group_session_scope,
            "max_queue_depth": self.config.max_queue_depth,
            "passive_reply_ttl_seconds": self.config.passive_reply_ttl_seconds,
            "max_segment_chars": self.config.max_segment_chars,
            "send_bubbles_separately": self.config.send_bubbles_separately,
            "reply_enabled": self.config.reply_enabled,
            "vision_enabled": self.config.vision_enabled,
            "random_reply_enabled": self.config.random_reply_enabled,
            "random_reply_probability": self.config.random_reply_probability,
            "avoid_group_at_reply": self.config.avoid_group_at_reply,
            "safety_rule_count": self.safety_filter.rule_count,
            "owner_lock_enabled": self.config.owner_lock_enabled,
            "owner_role_title": self.config.owner_role_title,
            "owner_openids": self.list_owner_openids(),
            "bindings": self.bindings.list_bindings(),
            "characters": [{"id": c.id, "name": c.name} for c in self.assets.list_characters()],
        }

