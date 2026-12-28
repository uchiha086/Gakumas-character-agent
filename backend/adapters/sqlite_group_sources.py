"""Versioned public evidence inside v2 JSON columns, with durable source suppression.

Each extraction supplies one conjunction of (message, author) pairs. Separate
extractions independently support the same fact. A revocation removes every
conjunction relying on the source, and never promotes the surviving half of a
joint inference into independent evidence. All mutation helpers use the caller's
single writer and commit or roll back with it.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

import aiosqlite
from pydantic import BaseModel, Field

from backend.engine.shared.models import GroupPublicMemory, utc_now

MASK = "__source_block_v1"
PREFIX = "__blocked__:"


class Proof(BaseModel, extra="forbid"):
    authors: dict[str, str]
    observed: datetime
    expires: datetime | None
    confidence: float = Field(ge=0, le=1)
    keywords: list[str]
    category: str

    def live(self, now: datetime) -> bool:
        return self.expires is None or aware(self.expires) > aware(now)


def aware(stamp: datetime) -> datetime:
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def digest(message: str, *, fact: str = "") -> str:
    key = json.dumps([fact, message], separators=(",", ":")).encode()
    return PREFIX + hashlib.sha256(key).hexdigest()


def proof(item: GroupPublicMemory) -> Proof:
    ids = [s.strip() for s in item.source_message_ids]
    actors = [s.strip() for s in item.source_speaker_ids]
    if len(actors) == 1 and len(ids) > 1:
        actors *= len(ids)
    if not all(ids) or not all(actors) or len(ids) != len(actors) or len(ids) != len(set(ids)):
        raise ValueError("需要逐条可核验的消息与发言者")
    return Proof(
        authors=dict(zip(ids, actors, strict=True)), observed=aware(item.updated_at), expires=item.expires_at,
        confidence=item.confidence, keywords=item.keywords, category=item.category,
    )


def aggregate(item: GroupPublicMemory, proofs: list[Proof]) -> GroupPublicMemory:
    authors: dict[str, str] = {}
    for p in proofs:
        for mid, actor in p.authors.items():
            if not actor.strip() or not mid.strip() or authors.setdefault(mid, actor) != actor:
                raise ValueError("群消息来源冲突")
    last = max(proofs, key=lambda p: aware(p.observed))
    expiry = [aware(p.expires) for p in proofs if p.expires is not None]
    return item.model_copy(update={
        "source_message_ids": list(authors), "source_speaker_ids": list(authors.values()),
        "confidence": max(p.confidence for p in proofs), "mention_count": len(proofs),
        "category": last.category, "updated_at": aware(last.observed),
        "expires_at": max(expiry) if len(expiry) == len(proofs) else None,
        "keywords": list(dict.fromkeys(word for p in proofs for word in p.keywords)),
    })


def decode(row: aiosqlite.Row) -> tuple[GroupPublicMemory, list[Proof]]:
    item = GroupPublicMemory(
        id=row["id"], character_id=row["character_id"], group_scope=row["group_scope"],
        content=row["content"], active=bool(row["active"]), category=row["category"],
        confidence=row["confidence"], created_at=row["created_at"], updated_at=row["updated_at"],
        expires_at=row["expires_at"], dedup_key=row["dedup_key"],
    )
    try:
        ids = json.loads(row["source_message_ids_json"])
        payload = json.loads(row["source_speaker_ids_json"])
        if isinstance(payload, list):
            # The old writer separately de-duplicated both lists. Only one
            # speaker can be mapped unambiguously without the original log.
            if len(payload) != 1 or not isinstance(ids, list) or not ids:
                raise ValueError("不可还原的旧来源")
            item.source_message_ids, item.source_speaker_ids = ids, payload
            item.keywords = json.loads(row["keywords_json"])
            return item, [proof(item)]
        if payload["v"] != 1 or not payload["proofs"]:
            raise ValueError("来源版本或结构不支持")
        proofs = [Proof.model_validate(p) for p in payload["proofs"]]
        item = aggregate(item, proofs)
        if ids != item.source_message_ids:
            raise ValueError("消息序号不一致")
        return item, proofs
    except (AttributeError, ValueError, TypeError, KeyError):
        return item.model_copy(update={"active": False, "source_speaker_ids": [], "source_message_ids": []}), []


def visible(row: aiosqlite.Row, reference: datetime, include_expired: bool) -> GroupPublicMemory:
    item, proofs = decode(row)
    if not proofs:
        return item
    live = [p for p in proofs if p.live(reference)]
    if live or include_expired:
        return aggregate(item, live or proofs)
    return item.model_copy(update={"active": False})


async def blocked(
    conn: aiosqlite.Connection, cid: str, scope: str, messages: Iterable[str], *, fact: str = "",
) -> set[str]:
    keys = {digest(m): m for m in messages if m}
    if fact:
        keys.update({digest(m, fact=fact): m for m in list(keys.values())})
    if not keys:
        return set()
    rows = await conn.execute_fetchall(
        "SELECT dedup_key FROM group_public_memories WHERE character_id=? AND group_scope=? AND category=? "
        "AND dedup_key IN (SELECT value FROM json_each(?))",
        (cid, scope, MASK, json.dumps(list(keys))),
    )
    return {keys[r["dedup_key"]] for r in rows}


async def mask(
    conn: aiosqlite.Connection, cid: str, scope: str, ids: set[str], *, fact: str = "",
) -> None:
    stamp = utc_now().isoformat()
    await conn.executemany(
        "INSERT INTO group_public_memories(id,character_id,group_scope,content,category,active,"
        "created_at,updated_at,dedup_key) VALUES(?,?,?,'',?,0,?,?,?) "
        "ON CONFLICT(character_id,group_scope,dedup_key) DO NOTHING",
        [(f"mask_{uuid.uuid4().hex}", cid, scope, MASK, stamp, stamp, digest(mid, fact=fact)) for mid in ids],
    )


async def save(conn: aiosqlite.Connection, item: GroupPublicMemory, proofs: list[Proof]) -> GroupPublicMemory:
    record = aggregate(item, proofs)
    sources = {"v": 1, "proofs": [p.model_dump(mode="json") for p in proofs]}
    await conn.execute(
        """INSERT INTO group_public_memories(
        id, character_id, group_scope, content, category, confidence,
        keywords_json, source_message_ids_json, source_speaker_ids_json,
        mention_count, active, created_at, updated_at, expires_at, dedup_key
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(character_id,group_scope,dedup_key) DO UPDATE SET
        category=excluded.category, confidence=excluded.confidence, keywords_json=excluded.keywords_json,
        source_message_ids_json=excluded.source_message_ids_json,
        source_speaker_ids_json=excluded.source_speaker_ids_json, mention_count=excluded.mention_count,
        updated_at=excluded.updated_at, expires_at=excluded.expires_at""",
        (record.id, record.character_id, record.group_scope, record.content, record.category, record.confidence,
         json.dumps(record.keywords, ensure_ascii=False), json.dumps(record.source_message_ids),
         json.dumps(sources, ensure_ascii=False), record.mention_count, int(record.active),
         record.created_at.isoformat(), record.updated_at.isoformat(),
         record.expires_at.isoformat() if record.expires_at else None, record.dedup_key),
    )
    return record


async def upsert(conn: aiosqlite.Connection, item: GroupPublicMemory) -> GroupPublicMemory:
    cid, scope = item.character_id.strip(), item.group_scope.strip()
    key = (item.dedup_key or " ".join(item.content.split()).lower()).strip()
    if not (cid and scope and key and item.content.strip()) or key.startswith(PREFIX) or item.category == MASK:
        raise ValueError("群公共记忆的角色、范围、内容或键无效")
    candidate = proof(item)
    if await blocked(conn, cid, scope, candidate.authors, fact=key):
        return item.model_copy(update={"active": False})
    rows = list(await conn.execute_fetchall(
        "SELECT * FROM group_public_memories WHERE character_id=? AND group_scope=? AND dedup_key=?",
        (cid, scope, key),
    ))
    if not rows:
        return await save(conn, item.model_copy(update={
            "id": item.id or f"gpm_{uuid.uuid4().hex[:16]}", "character_id": cid, "group_scope": scope,
            "content": item.content.strip(), "dedup_key": key,
        }), [candidate])
    existing, proofs = decode(rows[0])
    if not existing.active or not proofs:
        return existing
    old = dict(zip(existing.source_message_ids, existing.source_speaker_ids, strict=True))
    if any(old.get(mid, actor) != actor for mid, actor in candidate.authors.items()):
        raise ValueError("群消息不能变更作者")
    if not candidate.authors.keys() - old.keys():
        return visible(rows[0], item.updated_at, False)
    if " ".join(existing.content.split()).casefold() != " ".join(item.content.split()).casefold():
        raise ValueError("同一去重键不能替换事实")
    # Replaying part of an existing claim alongside other evidence must not
    # extend the lifetime of dependencies it still requires.
    for p in proofs:
        if p.expires and p.authors.keys() & candidate.authors.keys():
            candidate.expires = min(aware(p.expires), aware(candidate.expires or p.expires))
    return await save(conn, existing, [*proofs, candidate])


async def _rows(conn: aiosqlite.Connection, cid: str, scope: str) -> list[aiosqlite.Row]:
    return list(await conn.execute_fetchall(
        "SELECT * FROM group_public_memories WHERE character_id=? AND group_scope=? AND category<>?",
        (cid, scope, MASK),
    ))


async def revoke(
    conn: aiosqlite.Connection, cid: str, scope: str, ids: set[str],
    *, actor: str = "", admin: bool = False,
) -> int:
    """A local administrator can also mask an as-yet unextracted message."""
    if not cid.strip() or not scope.strip() or not ids or any(not mid.strip() for mid in ids):
        raise ValueError("需要角色、群与消息来源")
    rows = [decode(r) for r in await _rows(conn, cid, scope)]
    if not admin:
        if not actor.strip():
            raise PermissionError("未核验的成员不能撤销公开来源")
        for mid in ids:
            speakers = {p.authors[mid] for _, proofs in rows for p in proofs if mid in p.authors}
            if speakers != {actor}:
                raise PermissionError("只能撤销自己的公开来源")
    await mask(conn, cid, scope, ids)
    affected = 0
    for item, proofs in rows:
        keep = [p for p in proofs if not ids.intersection(p.authors)]
        if len(keep) == len(proofs):
            continue
        affected += 1
        if keep:
            await save(conn, item, keep)
        else:
            await conn.execute("DELETE FROM group_public_memories WHERE id=?", (item.id,))
    return affected


async def _clear_derived(conn: aiosqlite.Connection, sid: str, turn: int) -> None:
    """Keep the audit trace. Remove only local derivatives of this session turn."""
    args = (sid, turn)
    await conn.execute(
        "DELETE FROM episodic_fts WHERE session_id=? AND memory_id IN (SELECT id FROM episodic_memories "
        "WHERE session_id=? AND source_turn=? AND scope='session')", (sid, *args),
    )
    await conn.execute(
        "DELETE FROM episodic_memories WHERE session_id=? AND source_turn=? AND scope='session'", args,
    )
    await conn.execute(
        "DELETE FROM user_profile_slots WHERE session_id=? AND scope='session' "
        "AND (source_turn=? OR updated_source_turn=?)", (*args, turn),
    )
    await conn.execute(
        "DELETE FROM milestones WHERE session_id=? AND trigger_turn=? AND scope='session'", args,
    )
    await conn.execute("DELETE FROM messages WHERE session_id=? AND turn_index=?", args)


async def hide_turn(conn: aiosqlite.Connection, sid: str, turn: int) -> None:
    await conn.execute(
        "UPDATE turn_traces SET trace_json=json_set(trace_json,'$.rag_retrieval.retrieval_status.source_revoked',1) "
        "WHERE session_id=? AND turn_index=?", (sid, turn),
    )
    await _clear_derived(conn, sid, turn)


async def hide_quote(conn: aiosqlite.Connection, sid: str, turn: int) -> None:
    """Remove the formatted quote from DB backfill, preserving the other member's own words."""
    rows = await conn.execute_fetchall(
        "SELECT content FROM messages WHERE session_id=? AND turn_index=? AND role='user'", (sid, turn),
    )
    for row in rows:
        text = row["content"]
        clean = text.partition("[被引用的原消息内容")[0]
        if "被引用消息里的图片" in clean:
            clean = clean.partition("[图片内容识别")[0]
        if clean != text:
            await conn.execute(
                "UPDATE messages SET content=? WHERE session_id=? AND turn_index=? AND role='user'",
                (clean.strip(), sid, turn),
            )


async def hide_source_history(conn: aiosqlite.Connection, cid: str, scope: str, mid: str) -> set[str]:
    """An explicit source revocation also applies to old local trigger rows, not other speakers."""
    rows = await conn.execute_fetchall(
        "SELECT t.session_id, t.turn_index, json_extract(t.trace_json,'$.group_context.trigger_message_id') mid "
        "FROM turn_traces t JOIN sessions s ON t.session_id=s.session_id "
        "WHERE s.character_id=? AND json_extract(t.trace_json,'$.group_context.mode')='group' "
        "AND json_extract(t.trace_json,'$.group_context.group_scope')=? "
        "AND (json_extract(t.trace_json,'$.group_context.trigger_message_id')=? OR "
        "json_extract(t.trace_json,'$.group_context.reply_to_message_id')=?)", (cid, scope, mid, mid),
    )
    sessions = set()
    for row in rows:
        if row["mid"] != mid:
            await hide_quote(conn, row["session_id"], row["turn_index"])
            continue
        await hide_turn(conn, row["session_id"], row["turn_index"])
        sessions.add(row["session_id"])
    return sessions


async def reapply_suppression(conn: aiosqlite.Connection, sid: str) -> None:
    # A later rollback might otherwise restore a deleted slot from its undo log.
    rows = await conn.execute_fetchall(
        "SELECT turn_index FROM turn_traces WHERE session_id=? AND "
        "json_extract(trace_json,'$.rag_retrieval.retrieval_status.source_revoked')=1", (sid,),
    )
    for row in rows:
        await _clear_derived(conn, sid, row["turn_index"])


async def erase(conn: aiosqlite.Connection, cid: str, scope: str, memory_id: str = "") -> int:
    selected = [r for r in await _rows(conn, cid, scope) if not memory_id or r["id"] == memory_id]
    for row in selected:
        item, _ = decode(row)
        old_ids = set(item.source_message_ids)
        if not old_ids:
            # Legacy authors may have been ambiguous even though message IDs survived.
            try:
                raw = json.loads(row["source_message_ids_json"])
                if isinstance(raw, list):
                    old_ids = {mid.strip() for mid in raw if isinstance(mid, str) and mid.strip()}
            except (TypeError, ValueError):
                pass
        if old_ids:
            await mask(conn, cid, scope, old_ids)
        await conn.execute("DELETE FROM group_public_memories WHERE id=?", (item.id,))
    return len(selected)


async def prune(
    conn: aiosqlite.Connection, cid: str, scope: str, now: datetime, limit: int,
) -> int:
    candidates = []
    removed = 0
    for row in await _rows(conn, cid, scope):
        item, proofs = decode(row)
        if not proofs:
            continue
        live = [p for p in proofs if p.live(now)]
        if len(live) < len(proofs):
            expired = {key for p in proofs if not p.live(now) for key in p.authors}
            await mask(conn, cid, scope, expired, fact=item.dedup_key)
            if not live:
                await conn.execute("DELETE FROM group_public_memories WHERE id=?", (item.id,))
                removed += 1
                continue
            item = await save(conn, item, live)
        if item.active:
            candidates.append(item)
    candidates.sort(key=lambda m: (m.confidence, m.updated_at), reverse=True)
    for item in candidates[max(1, limit):]:
        await mask(conn, cid, scope, set(item.source_message_ids), fact=item.dedup_key)
        await conn.execute("DELETE FROM group_public_memories WHERE id=?", (item.id,))
        removed += 1
    return removed


async def rollback_sources(conn: aiosqlite.Connection, sid: str, target: int) -> None:
    rows = await conn.execute_fetchall(
        "SELECT trace_json FROM turn_traces WHERE session_id=? AND turn_index>?", (sid, target),
    )
    affected: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        trace: dict[str, Any] = json.loads(row["trace_json"])
        ctx = trace.get("group_context") or {}
        cid, scope, mid = trace.get("character_id"), ctx.get("group_scope"), ctx.get("trigger_message_id")
        if ctx.get("mode") == "group" and cid and scope and mid:
            affected.setdefault((cid, scope), set()).add(mid)
    for (cid, scope), ids in affected.items():
        await revoke(conn, cid, scope, ids, admin=True)
