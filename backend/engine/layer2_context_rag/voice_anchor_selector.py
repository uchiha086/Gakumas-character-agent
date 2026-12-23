"""P2 Layer 2 pure voice-anchor selector: social-act bucketing + full trigger-reply pairs.

Zero embeddings and zero LLM calls (0ms local rules). Deterministic per (turn_count, query)
so replay produces the exact same anchor selection. Tech/coding queries are isolated into
`tech_calm` and never fall back to emotional/flustered buckets.
"""

from __future__ import annotations

import hashlib
import re

from backend.engine.shared.config import VoiceAnchorRagConfig
from backend.engine.shared.models import VoiceAnchor, VoiceAnchorsPack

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


def select_voice_anchors(
    *,
    pack: VoiceAnchorsPack,
    query: str,
    turn_count: int,
    cfg: VoiceAnchorRagConfig,
) -> tuple[str, list[VoiceAnchor]]:
    if not cfg.enabled or not pack.pairs or not query.strip():
        return "", []
    bucket = classify_social_act(query, cfg)
    pool = [p for p in pack.pairs if p.enabled and p.social_act == bucket]
    if not pool and bucket not in ("tech_calm", "casual_banter"):
        pool = [p for p in pack.pairs if p.enabled and p.social_act == "casual_banter"]
    if not pool:
        return bucket, []

    # Group by keyword overlap (high overlap first); rotate only within equal-overlap ties.
    by_overlap: dict[int, list[VoiceAnchor]] = {}
    for p in pool:
        overlap = sum(1 for kw in p.trigger_keywords if kw and kw in query)
        by_overlap.setdefault(overlap, []).append(p)
    seed = _query_seed(query, turn_count)
    top_k = max(1, cfg.top_k)
    picked: list[VoiceAnchor] = []
    for tier_idx, overlap in enumerate(sorted(by_overlap.keys(), reverse=True)):
        group = by_overlap[overlap]
        off = (seed + tier_idx) % len(group)
        rotated = [group[(off + i) % len(group)] for i in range(len(group))]
        for item in rotated:
            if len(picked) >= top_k:
                break
            picked.append(item)
    return bucket, picked
