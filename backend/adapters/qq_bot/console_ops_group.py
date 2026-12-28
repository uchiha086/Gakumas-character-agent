"""ConsoleOps group-memory, broadcast, batch-reset, and backup mixin (B8b)."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend.engine.shared.models import (
    STAGE_ORDER,
    EpisodicMemory,
    Milestone,
    UserProfileSlot,
    utc_now,
)

_STAGE_RANK = {s: i for i, s in enumerate(STAGE_ORDER)}


class _ConsoleOpsGroupMixin:
    """Mixin holding group-memory inspection/reset/broadcast and SQLite backup helpers."""

    if TYPE_CHECKING:
        bridge: Any
        def audit(self, action: str, *, target: str = "", before: Any = None, after: Any = None, note: str = "") -> dict[str, Any]: ...
        def _db_dir(self) -> Path | None: ...
        def _default_character_id(self) -> str: ...
        def _default_policy_for_session(self, session_id: str) -> Any: ...
        def _parse_identity(self, session_id: str) -> tuple[str, str, str]: ...
        async def _embed_single(self, text: str) -> list[float] | None: ...
        async def selective_reset(self, *args: Any, **kwargs: Any) -> Any: ...

    async def _group_member_rows(self, group_openid: str) -> list[dict[str, Any]]:
        gid = group_openid.strip()
        if not gid:
            raise ValueError("group_openid 不能为空")
        grouped = await self.bridge.list_grouped_sessions()
        members: list[dict[str, Any]] = []
        seen: set[str] = set()
        for g in grouped.get("groups", []):
            if g.get("group_openid") != gid:
                continue
            for m in g.get("members", []):
                sid = str(m.get("session_id") or "")
                if sid and sid not in seen:
                    seen.add(sid)
                    members.append(m)
        return members

    async def group_memory_overview(
        self,
        group_openid: str,
        *,
        query: str = "",
        speaker_openid: str = "",
        kind: str = "all",
    ) -> dict[str, Any]:
        members_raw = await self._group_member_rows(group_openid)
        store_any: Any = self.bridge.store
        q = query.strip().lower()
        spk_filter = speaker_openid.strip()
        members: list[dict[str, Any]] = []
        items: list[dict[str, Any]] = []
        cids: set[str] = set()

        for m in members_raw:
            sid = str(m["session_id"])
            actor = str(m.get("actor_openid") or "")
            cid = str(m.get("character_id") or "")
            cids.add(cid)
            label = (
                str(m.get("member_alias") or "")
                or str(m.get("sender_name") or "")
                or f"群友{actor[-4:] if actor else sid[-4:]}"
            )
            slots: list[UserProfileSlot] = await store_any.list_profile_slots(cid, sid)
            ms_list: list[Milestone] = await store_any.list_milestones(cid, sid)
            eps: list[EpisodicMemory] = await store_any.list_episodic_memories(
                cid, sid, include_inactive=True
            )
            priv_slots = [s for s in slots if s.scope != "character_global"]
            priv_ms = [x for x in ms_list if x.scope != "character_global"]
            priv_eps = [e for e in eps if e.scope != "character_global"]
            counts = {
                "profile": len(priv_slots),
                "milestones": len(priv_ms),
                "episodic": len(priv_eps),
            }
            members.append(
                {
                    "session_id": sid,
                    "actor_openid": actor,
                    "member_alias": m.get("member_alias") or "",
                    "sender_name": m.get("sender_name") or "",
                    "label": label,
                    "is_owner": bool(m.get("is_owner")),
                    "character_id": cid,
                    "character_name": m.get("character_name") or cid,
                    "turn_count": m.get("turn_count") or 0,
                    "affection": m.get("affection") or 0,
                    "relationship_stage": m.get("relationship_stage") or "",
                    "counts": counts,
                }
            )
            if spk_filter and actor != spk_filter:
                continue

            def _want(kind_name: str) -> bool:
                return kind in ("all", kind_name)

            for s in priv_slots:
                text = f"{s.key} {s.value}"
                if _want("profile") and (not q or q in text.lower()):
                    items.append(
                        {
                            "kind": "profile",
                            "item_id": s.key,
                            "session_id": sid,
                            "actor_openid": actor,
                            "member_label": label,
                            "character_id": cid,
                            "title": s.key,
                            "content": s.value,
                            "speaker_id": s.speaker_id,
                            "scope": s.scope,
                            "pinned": s.pinned,
                            "status": "active",
                        }
                    )
            for x in priv_ms:
                text = f"{x.title} {x.summary}"
                if _want("milestone") and (not q or q in text.lower()):
                    items.append(
                        {
                            "kind": "milestone",
                            "item_id": x.id,
                            "session_id": sid,
                            "actor_openid": actor,
                            "member_label": label,
                            "character_id": cid,
                            "title": x.title,
                            "content": x.summary,
                            "speaker_id": x.speaker_id,
                            "scope": x.scope,
                            "pinned": x.pinned,
                            "status": "active",
                        }
                    )
            for e in priv_eps:
                text = f"{e.content} {' '.join(e.entities)} {e.event_date or ''}"
                if _want("episodic") and (not q or q in text.lower()):
                    items.append(
                        {
                            "kind": "episodic",
                            "item_id": e.id,
                            "session_id": sid,
                            "actor_openid": actor,
                            "member_label": label,
                            "character_id": cid,
                            "title": f"{e.category} · {e.event_date or '无日期'}",
                            "content": e.content,
                            "speaker_id": e.speaker_id,
                            "scope": e.scope,
                            "pinned": False,
                            "status": e.status,
                        }
                    )

        # Character-global shared memories (visible to ALL sessions of that character)
        global_items: list[dict[str, Any]] = []
        seen_global: set[str] = set()
        for cid in sorted(cids):
            geps: list[EpisodicMemory] = await store_any.list_episodic_memories(
                cid, "", include_inactive=True
            )
            for e in geps:
                if e.scope != "character_global" or e.id in seen_global:
                    continue
                seen_global.add(e.id)
                if q and q not in e.content.lower():
                    continue
                global_items.append(
                    {
                        "kind": "episodic",
                        "item_id": e.id,
                        "session_id": str(members_raw[0]["session_id"]) if members_raw else "",
                        "actor_openid": e.speaker_id,
                        "member_label": "角色全局共享",
                        "character_id": cid,
                        "title": f"{e.category} · scope=character_global",
                        "content": e.content,
                        "speaker_id": e.speaker_id,
                        "scope": e.scope,
                        "pinned": False,
                        "status": e.status,
                    }
                )

        return {
            "group_openid": group_openid,
            "group_alias": self.bridge.aliases.get_group_alias(group_openid),
            "group_session_scope": self.bridge.config.group_session_scope,
            "member_count": len(members),
            "members": members,
            "items": items[:1000],
            "total_matched": len(items),
            "global_shared": global_items,
            "note": "成员私有记忆按会话隔离；scope=character_global 为角色全局共享（该角色所有会话可见）。",
        }

    async def _group_character_pairs(
        self, group_openid: str, character_id: str = ""
    ) -> dict[str, str]:
        target = character_id.strip()
        if target:
            return {target: target}
        members_raw = await self._group_member_rows(group_openid)
        pairs: dict[str, str] = {}
        for m in members_raw:
            cid = str(m.get("character_id") or "").strip()
            if cid:
                pairs.setdefault(cid, str(m.get("character_name") or cid))
        return pairs

    async def group_public_memory_overview(
        self,
        group_openid: str,
        *,
        character_id: str = "",
        query: str = "",
        include_expired: bool = False,
    ) -> dict[str, Any]:
        gid = group_openid.strip()
        if not gid:
            raise ValueError("group_openid 不能为空")
        pairs = await self._group_character_pairs(gid, character_id)
        store_any: Any = self.bridge.store
        q = query.strip().lower()
        items: list[dict[str, Any]] = []
        scopes: list[dict[str, str]] = []
        for cid, cname in pairs.items():
            rows = await store_any.list_group_public_memories(
                cid,
                gid,
                include_inactive=True,
                include_expired=True,
            )
            scopes.append({"character_id": cid, "character_name": cname})
            for item in rows:
                if not include_expired and item.is_expired():
                    continue
                text = f"{item.content} {' '.join(item.keywords)}"
                if q and q not in text.lower():
                    continue
                items.append(
                    {
                        "memory_id": item.id,
                        "character_id": item.character_id,
                        "character_name": cname,
                        "group_scope": item.group_scope,
                        "content": item.content,
                        "category": item.category,
                        "confidence": item.confidence,
                        "effective_confidence": round(item.effective_confidence(), 3),
                        "keywords": item.keywords,
                        "source_message_ids": item.source_message_ids,
                        "source_speaker_ids": item.source_speaker_ids,
                        "sources": [
                            {"message_id": mid, "speaker_id": actor}
                            for mid, actor in zip(item.source_message_ids, item.source_speaker_ids, strict=True)
                        ],
                        "mention_count": item.mention_count,
                        "active": item.active,
                        "expired": item.is_expired(),
                        "created_at": item.created_at.isoformat(),
                        "updated_at": item.updated_at.isoformat(),
                        "expires_at": item.expires_at.isoformat() if item.expires_at else None,
                    }
                )
        items.sort(key=lambda row: (row["effective_confidence"], row["updated_at"]), reverse=True)
        return {
            "group_openid": gid,
            "group_alias": self.bridge.aliases.get_group_alias(gid),
            "characters": scopes,
            "items": items,
            "total_matched": len(items),
            "note": "群公共记忆按角色×群隔离，来自公开群聊；不含私聊、画像槽位或关系推断。",
        }

    async def revoke_group_source(
        self, group_openid: str, character_id: str, message_id: str,
    ) -> dict[str, Any]:
        self._require_group_writes()
        gid, cid, mid = group_openid.strip(), character_id.strip(), message_id.strip()
        if not gid or not cid or not mid:
            raise ValueError("撤销来源需要群、角色及平台消息 ID")
        store: Any = self.bridge.store
        affected = await store.revoke_group_source(cid, gid, mid, admin=True)
        # Do not let a cached reference cause a later caption request or
        # re-introduce the message through the adapter's pre-generation reader.
        if self.bridge._room_character.get(gid) == cid:
            recent = self.bridge._group_history.get(gid)
            aliases = {mid}
            if recent:
                aliases.update(m.msg_idx for m in recent if m.message_id == mid and m.msg_idx)
                self.bridge._group_history[gid] = deque(
                    (m for m in recent if not aliases.intersection(
                        (m.message_id, m.msg_idx, m.origin_id, m.reply_to_message_id)
                    )), maxlen=recent.maxlen,
                )
            images = self.bridge._recent_images.get(gid)
            if images:
                self.bridge._recent_images[gid] = deque(
                    (im for im in images if not aliases.intersection((im.msg_id, im.msg_idx))), maxlen=images.maxlen,
                )
        self.audit("group.revoke_source", target=cid, after={"affected": affected})
        return {"affected": affected, "masked": True, "character_id": cid}

    async def delete_group_public_memory(
        self,
        group_openid: str,
        memory_id: str,
        *,
        character_id: str = "",
    ) -> dict[str, Any]:
        gid = group_openid.strip()
        self._require_group_writes()
        mid = memory_id.strip()
        if not gid or not mid:
            raise ValueError("group_openid 与 memory_id 不能为空")
        pairs = await self._group_character_pairs(gid, character_id)
        store_any: Any = self.bridge.store
        for cid in pairs:
            if await store_any.delete_group_public_memory(cid, gid, mid):
                self.audit(
                    "group.delete_public_memory",
                    target=mid,
                    after={"deleted": True, "character_id": cid, "group_openid": gid},
                )
                return {"deleted": True, "memory_id": mid, "character_id": cid}
        return {"deleted": False, "memory_id": mid, "character_id": character_id.strip()}

    async def clear_group_public_memory(
        self,
        group_openid: str,
        *,
        character_id: str = "",
    ) -> dict[str, Any]:
        self._require_group_writes()
        gid = group_openid.strip()
        if not gid:
            raise ValueError("group_openid 不能为空")
        pairs = await self._group_character_pairs(gid, character_id)
        store_any: Any = self.bridge.store
        removed = 0
        per_character: list[dict[str, Any]] = []
        for cid in pairs:
            count = await store_any.clear_group_public_memories(cid, gid)
            removed += int(count or 0)
            per_character.append({"character_id": cid, "deleted": int(count or 0)})
        self.audit(
            "group.clear_public_memory",
            target=gid,
            after={"deleted": removed, "characters": per_character},
        )
        return {"group_openid": gid, "deleted": removed, "characters": per_character}

    def _require_group_writes(self) -> None:
        if self.bridge.config.group_session_scope == "shared_group":
            from backend.engine.shared.errors import SessionConflictError

            raise SessionConflictError("共享群会话暂不支持批量修改或删除公共记忆。")

    async def group_batch_reset(
        self,
        group_openid: str,
        scopes: list[str],
        *,
        session_ids: list[str] | None = None,
        include_owner: bool = False,
        backup_first: bool = True,
    ) -> dict[str, Any]:
        self._require_group_writes()
        members = await self._group_member_rows(group_openid)
        valid_sids = {str(m["session_id"]): m for m in members}
        if session_ids:
            unknown = [s for s in session_ids if s not in valid_sids]
            if unknown:
                raise ValueError(f"所选会话不属于该群或已不存在: {unknown[:3]}")
            targets = [valid_sids[s] for s in session_ids]
        else:
            targets = members
        # Destructive default: never touch Owner's session unless explicitly opted in.
        selected: list[dict[str, Any]] = []
        skipped_owner: list[str] = []
        for m in targets:
            if m.get("is_owner") and not include_owner:
                skipped_owner.append(str(m["session_id"]))
                continue
            selected.append(m)
        if not selected:
            raise ValueError("没有可重置的目标会话（若仅选制作人需勾选 include_owner）")
        for member in selected:
            self.bridge.require_individual_session(str(member["session_id"]))

        backup_info: dict[str, Any] | None = None
        if backup_first:
            backup_info = await self.create_backup(label="before_group_reset")
        results: list[dict[str, Any]] = []
        for m in selected:
            sid = str(m["session_id"])
            try:
                r = await self.selective_reset(sid, scopes, backup_first=False)
                results.append({"session_id": sid, "ok": True, "turn_count": r["state"]["turn_count"]})
            except Exception as exc:
                results.append({"session_id": sid, "ok": False, "error": str(exc)})
        ok_n = sum(1 for r in results if r["ok"])
        self.audit(
            "group.batch_reset",
            target=group_openid,
            after={"scopes": scopes, "ok": ok_n, "total": len(results), "skipped_owner": skipped_owner},
        )
        return {
            "group_openid": group_openid,
            "scopes": scopes,
            "ok_count": ok_n,
            "total": len(results),
            "skipped_owner_sessions": skipped_owner,
            "backup": backup_info,
            "results": results,
        }

    async def group_broadcast_memory(
        self,
        group_openid: str,
        *,
        content: str,
        category: str = "shared_event",
        importance: float = 0.8,
        event_date: str | None = None,
        session_ids: list[str] | None = None,
        scope_mode: str = "member_copy",
        include_owner: bool = True,
    ) -> dict[str, Any]:
        self._require_group_writes()
        clean = content.strip()
        if not clean:
            raise ValueError("共享记忆内容不能为空")
        members = await self._group_member_rows(group_openid)
        valid_sids = {str(m["session_id"]): m for m in members}
        if session_ids:
            unknown = [s for s in session_ids if s not in valid_sids]
            if unknown:
                raise ValueError(f"所选会话不属于该群或已不存在: {unknown[:3]}")
            targets = [valid_sids[s] for s in session_ids]
        else:
            targets = members
        targets = [m for m in targets if include_owner or not m.get("is_owner")]
        if not targets:
            raise ValueError("没有目标成员会话")
        for member in targets:
            self.bridge.require_individual_session(str(member["session_id"]))

        written: list[dict[str, Any]] = []
        if scope_mode == "character_global":
            first_sid = str(targets[0]["session_id"])
            mem = await self.bridge.add_member_episodic_memory(
                first_sid,
                content=clean,
                category=category,
                importance=importance,
                event_date=event_date,
                speaker_id="*",
                scope="character_global",
            )
            written.append({"session_id": first_sid, "memory_id": mem.id, "speaker_id": "*"})
        elif scope_mode == "member_copy":
            shared_sid = f"qq_grp_{group_openid}"
            for m in targets:
                sid = str(m["session_id"])
                actor = str(m.get("actor_openid") or "")
                # Shared-group session uses "*" so every speaker in the room can recall;
                # per-user session binds to that member's speaker_id for isolation.
                spk = "*" if (sid == shared_sid or not actor) else actor
                mem = await self.bridge.add_member_episodic_memory(
                    sid,
                    content=clean,
                    category=category,
                    importance=importance,
                    event_date=event_date,
                    speaker_id=spk,
                    scope="session",
                )
                written.append({"session_id": sid, "memory_id": mem.id, "speaker_id": spk})
        else:
            raise ValueError("scope_mode 仅支持 member_copy 或 character_global")

        self.audit(
            "group.broadcast_memory",
            target=group_openid,
            after={"mode": scope_mode, "written": len(written), "content": clean[:60]},
        )
        return {
            "group_openid": group_openid,
            "scope_mode": scope_mode,
            "written_count": len(written),
            "rows": written,
            "note": (
                "已写入 1 条角色全局共享记忆（该角色所有会话可见）。"
                if scope_mode == "character_global"
                else "已按说话人边界写入各成员会话（各自归属其 speaker_id，不串他人记忆）。"
            ),
        }

    async def create_backup(self, label: str = "manual") -> dict[str, Any]:
        store_any: Any = self.bridge.store
        p = await store_any.create_online_backup(label=label)
        assert isinstance(p, Path)
        info = {
            "path": str(p),
            "name": p.name,
            "size_bytes": p.stat().st_size,
            "created_at": utc_now().isoformat(),
        }
        self.audit("backup.create", after=info)
        return info

    def list_backups(self) -> list[dict[str, Any]]:
        db_dir = self._db_dir()
        if db_dir is None:
            return []
        bdir = db_dir / "backups"
        if not bdir.exists():
            return []
        files = sorted(
            bdir.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True
        )[:30]
        out: list[dict[str, Any]] = []
        for p in files:
            st = p.stat()
            out.append(
                {
                    "name": p.name,
                    "path": str(p),
                    "size_bytes": st.st_size,
                    "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                }
            )
        return out

