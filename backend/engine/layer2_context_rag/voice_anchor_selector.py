"""P2 Layer 2 pure voice-anchor selector: social-act bucketing + full trigger-reply pairs.

Zero embeddings and zero LLM calls (0ms local rules). Deterministic per (turn_count, query)
so replay produces the exact same anchor selection. Tech/coding queries are isolated into
`tech_calm` and never fall back to emotional/flustered buckets.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from backend.engine.layer1_perception.private_voice import PrivateAct, PrivateFrame, private_act
from backend.engine.shared.config import VoiceAnchorRagConfig
from backend.engine.shared.models import GroupContext, VoiceAnchor, VoiceAnchorsPack

# Specific acts win ties over broad buckets.
_PRIORITY_ORDER: tuple[str, ...] = (
    "sweet_affection",
    "tired_care",
    "refuse_boundary",
    "daily_food_money",
    "banter_tease",
    "praise_fluster",
    "casual_banter",
)


def classify_social_act(query: str, cfg: VoiceAnchorRagConfig) -> str:
    text = query.strip()
    if not text:
        return "casual_banter"
    if re.search(cfg.tech_query_regex, text):
        return "tech_calm"
    best_act = "casual_banter"
    best_score = (-1, 10_000)  # (-hits, priority_rank)
    priority_rank = {act: idx for idx, act in enumerate(_PRIORITY_ORDER)}
    for act, keywords in cfg.social_act_keywords.items():
        hits = sum(1 for kw in keywords if kw and kw in text)
        if hits <= 0:
            continue
        cand = (-hits, priority_rank.get(act, 999))
        if cand < best_score:
            best_score = cand
            best_act = act
    return best_act


def _query_seed(query: str, turn_count: int) -> int:
    digest = hashlib.sha256(f"{turn_count}:{query}".encode()).hexdigest()
    return int(digest[:8], 16)


def _library(
    pack: VoiceAnchorsPack, cfg: VoiceAnchorRagConfig, *, group: bool, authorized: bool,
) -> list[VoiceAnchor]:
    public = [x for x in pack.pairs if x.audience in {"public", "legacy"}]
    if group:
        return public
    def eligible(x: VoiceAnchor) -> bool:
        return x.audience != "owner_private" or authorized

    base = [x for x in pack.pairs if eligible(x)]
    if cfg.private_library == "base" or not pack.private_pairs:
        return base
    source = pack._profile_pairs if cfg.private_library == "profile" and pack._profile_pairs else pack.private_pairs
    reviewed = [x for x in source if eligible(x) and x.audience != "legacy"
                and x.source_kind != "legacy" and x.review != "disable"]
    if cfg.private_library in {"reviewed", "profile"}:
        return reviewed
    # E never changes trigger words, metadata or candidate ordering.
    edits = {x.id: x.reply for x in reviewed if x.review == "rewrite" and x.enabled
             and x.audience != "owner_private"}
    return [p.model_copy(update={"reply": edits[p.id]}) if p.id in edits else p for p in base]


def _select_private(
    pool: list[VoiceAnchor], query: str, bucket: str, act: PrivateAct, cfg: VoiceAnchorRagConfig,
    recent: list[str], seed: int, audit: dict[str, Any],
) -> list[VoiceAnchor]:
    # A strong typed intent can admit a reviewed generic example. Legacy or
    # subject-specific examples always need a concrete trigger as well.
    fallback = {
        "refuse_boundary": "boundary", "daily_food_money": "daily", "sweet_affection": "affection",
        "casual_banter": "chat", "tired_care": "vent", "banter_tease": "tease",
        "praise_fluster": "praise", "tech_calm": "technical",
    }
    intent = act.intent or fallback.get(bucket, "")
    matches: dict[int, list[VoiceAnchor]] = {}
    for row in pool:
        if (not row.enabled or row.audience == "legacy" or row.source_kind == "legacy"
                or not intent or row.intent != intent or row.review == "disable"):
            continue
        if act.intent and row.direction != act.direction:
            continue
        if not act.intent and row.social_act != bucket:
            continue
        hits = sum(1 for kw in set(row.trigger_keywords) if kw and kw.casefold() in query.casefold())
        if not hits and not (act.intent and row.review == "new"):
            continue
        matches.setdefault(hits, []).append(row)
    audit["candidates"] = [p.id for rows in matches.values() for p in rows]
    if not matches:
        audit["reason"] = "no_supported_match"
        return []
    best = max(matches)
    top = matches[best]
    idx = seed % len(top)
    top = top[idx:] + top[:idx]
    top.sort(key=lambda item: any(
        line.startswith(item.reply.strip()[:cfg.opener_chars]) for line in recent
    ))
    audit["reason"] = "intent_and_trigger" if best and act.intent else ("trigger" if best else "intent")
    return top[:1]


def select_voice_anchors(
    *,
    pack: VoiceAnchorsPack,
    query: str,
    turn_count: int,
    cfg: VoiceAnchorRagConfig,
    action: str = "",
    group: GroupContext | None = None,
    owner: bool = False,
    group_social_enabled: bool = False,
    private_rules: dict[str, str] | None = None,
    verified_private: bool = False,
    recent_replies: list[str] | None = None,
    audit: dict[str, Any] | None = None,
    reading: PrivateFrame | None = None,
    room_voice: bool = False,
) -> tuple[str, list[VoiceAnchor]]:
    trace = audit if audit is not None else {}
    pairs = _library(pack, cfg, group=group is not None, authorized=verified_private)
    if not cfg.enabled or not pairs or not query.strip():
        if group and room_voice:
            trace["reason"] = "empty_input" if not query.strip() else "no_public_library"
        return "", []
    bucket = classify_social_act(query, cfg)
    if bucket != "tech_calm":
        if action in {"self_echo", "peer_echo", "photo_banter", "hypothesis_reply", "member_review"}:
            bucket = "banter_tease"
        elif action == "comfort":
            bucket = "tired_care"
        elif action in {"wish", "congratulate", "repair", "reported_reaction"}:
            bucket = "casual_banter"
        elif action == "familiar_address" and owner and bucket == "casual_banter":
            bucket = "sweet_affection"
        if group and group.mode == "group" and not owner and bucket == "sweet_affection":
            bucket = "casual_banter"
    selective = bool(group_social_enabled and group and group.mode == "group")
    # A profile can add situation-specific examples. Even when only the
    # library switch is set, never rotate these into unrelated conversations.
    private_selective = cfg.private_selective or (cfg.private_library == "profile" and bool(pack._profile_pairs))
    if group is None and (private_selective or cfg.private_rhythm):
        act = private_act(query, cfg, private_rules or {})
        if reading is not None and cfg.private_rhythm and cfg.private_attunement:
            trace["frame"] = reading.flags()
            if act.intent not in {"task", "technical"}:
                if reading.leaving:
                    act = PrivateAct("closing", "mutual")
                elif reading.finished_copy:
                    act = PrivateAct("deliverable", "to_speaker")
                elif reading.advice and act.intent != "teach":
                    act = PrivateAct("advice", "to_speaker")
                elif reading.perspective:
                    act = PrivateAct("perspective", "to_character")
                elif reading.corrected:
                    act = PrivateAct("clarified")
                elif reading.listening:
                    act = PrivateAct("listen", "to_speaker")
                elif reading.distress and act.intent in {"", "tease", "vent", "praise"}:
                    act = PrivateAct("upset", "to_speaker")
        trace.update(intent=act.intent, direction=act.direction, serious=act.serious)
        if private_selective:
            # Keep the historical bucket for reaction cues until the independent G experiment.
            return bucket, _select_private(
                pairs, query, bucket, act, cfg, recent_replies or [], _query_seed(query, turn_count), trace,
            )
    if selective and group and group.social and group.social.reason == "continuation":
        if room_voice:
            trace["reason"] = "ongoing_exchange"
        # The actual exchange is a better voice reference than a new example mid-conversation.
        return bucket, []
    if selective and room_voice and bucket == "casual_banter" and not action:
        # Prefer a specific public social act only with an unambiguous literal pack trigger.
        matches = {p.social_act for p in pairs if p.enabled and p.social_act in {
            "banter_tease", "praise_fluster", "tired_care", "casual_banter"
        } and any(len(k) >= 2 and k in query for k in p.trigger_keywords)}
        if len(matches) == 1:
            bucket = next(iter(matches))
    pool = [p for p in pairs if p.enabled and p.social_act == bucket]
    if not selective and not pool and bucket not in ("tech_calm", "casual_banter"):
        pool = [p for p in pairs if p.enabled and p.social_act == "casual_banter"]
    if not pool:
        if room_voice and selective:
            trace["reason"] = "no_public_act"
        return bucket, []

    # Group by keyword overlap (high overlap first); rotate only within equal-overlap ties.
    by_overlap: dict[int, list[VoiceAnchor]] = {}
    for p in pool:
        overlap = sum(1 for kw in p.trigger_keywords if kw and kw in query)
        if selective and not overlap:
            if not (room_voice and action in {"comfort", "peer_echo", "photo_banter", "self_echo"}
                    and bucket in {"tired_care", "banter_tease"}):
                continue
        by_overlap.setdefault(overlap, []).append(p)
    trace.update(candidates=[p.id for rows in by_overlap.values() for p in rows],
                 reason="group_overlap" if selective else "bucket_rotation")
    if selective and room_voice and not by_overlap:
        trace["reason"] = "no_matching_trigger"
    # Avoid mirroring a just-used opening. Never expand the eligible pack or prompt budget.
    recent = [m.content.strip() for m in group.recent_messages if m.is_self] if group else []
    seed = _query_seed(query, turn_count)
    top_k = 1 if selective else max(1, cfg.top_k)
    picked: list[VoiceAnchor] = []
    for tier_idx, overlap in enumerate(sorted(by_overlap.keys(), reverse=True)):
        tier = by_overlap[overlap]
        off = (seed + tier_idx) % len(tier)
        rotated = [tier[(off + i) % len(tier)] for i in range(len(tier))]
        if recent:
            rotated.sort(key=lambda item: any(
                line.startswith(item.reply.strip()[:cfg.opener_chars]) for line in recent
            ))
        for item in rotated:
            if len(picked) >= top_k:
                break
            picked.append(item)
    return bucket, picked
