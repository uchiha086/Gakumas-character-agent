"""Layer 1 pure-engine multi-user group-chat Reply Willingness Gate.

Decides whether the character should speak in a group chat turn based on:
  - @mention / character name match
  - direct reply to the character
  - topic relevance (lorebook hits + local embedding cosine)
  - active conversation continuation window
  - trailing consecutive bot message cooldown penalty
"""

from __future__ import annotations

from datetime import datetime

from backend.engine.shared.config import GroupChatConfig
from backend.engine.shared.models import CharacterCard, GroupContext, WillingnessDecision

_ENGAGEMENT_CUES = ("?", "？", "谁", "大家", "有人", "要不要", "怎么样", "推荐", "帮我")


class ReplyWillingnessGate:
    def __init__(self, config: GroupChatConfig) -> None:
        self._config = config

    def update_config(self, config: GroupChatConfig) -> None:
        self._config = config

    def evaluate(
        self,
        *,
        card: CharacterCard,
        text: str,
        group_context: GroupContext | None,
        lorebook_hit_count: int = 0,
        embedding_top1_cosine: float | None = None,
        now: datetime | None = None,
    ) -> WillingnessDecision:
        if group_context is None or group_context.mode != "group" or not self._config.enabled:
            return WillingnessDecision(should_reply=True, score=1.0, reason="dm_mode")

        if group_context.force_reply:
            return WillingnessDecision(
                should_reply=True,
                score=1.0,
                reason="force_reply",
                addressee_speaker=group_context.speaker_name,
                reply_message_id=group_context.trigger_message_id,
            )

        cfg = self._config
        mode = group_context.chat_mode or cfg.mode
        if mode not in ("quiet", "normal", "active"):
            mode = "normal"
        addressee = group_context.speaker_name or "群友"
        trigger_mid = group_context.trigger_message_id
        cleaned = text.strip()
        short_name = card.name[-2:] if len(card.name) >= 2 else card.name
        mentioned = group_context.mentioned_bot or (
            bool(card.name) and card.name in cleaned
        ) or (bool(short_name) and len(short_name) >= 2 and short_name in cleaned)
        recent = [row for row in group_context.recent_messages if row.source != "backfill"]

        if group_context.sampled and not group_context.reply_to_is_bot and not group_context.mentioned_bot:
            previous = recent[-1] if recent else None
            social = group_context.social
            aside = bool(social and social.reason in {"everyday", "image_share"})
            priority = bool(social and social.priority and (aside or social.reason in {"continuation", "opportunity"}))
            other = group_context.reply_to_speaker.strip()
            directed_elsewhere = bool(
                (other and other not in (card.name, short_name))
                or (social and social.target == "other")
                or group_context.mentioned_names
                or group_context.mentioned_ids
                or group_context.reply_to_message_id
                or group_context.reply_to_excerpt
            )
            other_bot = bool(previous and previous.is_bot and not previous.is_self and not priority and not mentioned)
            if aside and previous and previous.is_bot and not previous.is_self:
                # The public aside checks apply the configured room window. An undated or
                # incomparable message cannot be assumed to be outside that window.
                try:
                    other_bot = not priority or now is None or datetime.fromisoformat(previous.timestamp) > now
                except (ValueError, TypeError):
                    other_bot = True
            if directed_elsewhere or other_bot:
                return WillingnessDecision(
                    should_reply=False, score=0, reason="skipped:other_thread",
                    addressee_speaker=other, reply_message_id=trigger_mid,
                )
            if priority and mode == "quiet":
                return WillingnessDecision(
                    should_reply=False, score=0, reason="skipped:quiet_mode", reply_message_id=trigger_mid,
                )
        if mentioned:
            score = min(1.0, max(0.0, cfg.mention_score))
            return WillingnessDecision(
                should_reply=True,
                score=round(score, 4),
                reason="mentioned",
                addressee_speaker=addressee,
                reply_message_id=trigger_mid,
            )

        # Count trailing consecutive bot messages for anti-spam cooldown
        trailing_bot_turns = 0
        last_bot_ts: datetime | None = None
        for msg in reversed(recent):
            if msg.is_self:
                trailing_bot_turns += 1
                if last_bot_ts is None and msg.timestamp:
                    try:
                        parsed_ts = datetime.fromisoformat(msg.timestamp.replace("Z", "+00:00"))
                        last_bot_ts = parsed_ts
                    except ValueError:
                        last_bot_ts = None
            else:
                if last_bot_ts is not None:
                    break
                # Continue scanning just in case bot spoke earlier in window
                break

        # Find most recent bot timestamp even if a human message followed it
        if last_bot_ts is None:
            for msg in reversed(recent):
                if msg.is_self and msg.timestamp:
                    try:
                        last_bot_ts = datetime.fromisoformat(msg.timestamp.replace("Z", "+00:00"))
                    except ValueError:
                        last_bot_ts = None
                    break

        cooldown = cfg.cooldown_penalty if trailing_bot_turns >= cfg.cooldown_consecutive_bot_turns else 0.0

        reply_target = group_context.reply_to_speaker.strip()
        is_direct_bot_reply = group_context.reply_to_is_bot or bool(
            reply_target and (reply_target == card.name or (len(short_name) >= 2 and reply_target == short_name))
        )
        if is_direct_bot_reply:
            score = max(0.0, min(1.0, cfg.direct_reply_score - cooldown * 0.5))
            return WillingnessDecision(
                should_reply=score >= cfg.reply_threshold,
                score=round(score, 4),
                reason="direct_reply" if score >= cfg.reply_threshold else "direct_reply_cooled",
                addressee_speaker=addressee,
                reply_message_id=trigger_mid or group_context.reply_to_message_id,
            )

        if mode == "quiet":
            return WillingnessDecision(
                should_reply=False,
                score=0.0,
                reason="skipped:quiet_mode",
                addressee_speaker=addressee,
                reply_message_id=trigger_mid,
            )

        # Compute organic group engagement score
        reasons: list[str] = []
        cos_signal = max(0.0, (embedding_top1_cosine or 0.0) - 0.35)
        raw_topic = min(1.0, lorebook_hit_count * 0.5 + cos_signal)
        topic_contrib = raw_topic * cfg.topic_relevance_weight
        score = topic_contrib
        if topic_contrib >= 0.12:
            reasons.append("topic_match")

        in_continuation = False
        if last_bot_ts is not None and now is not None and cfg.continuation_window_seconds > 0:
            try:
                if last_bot_ts.tzinfo is not None and now.tzinfo is None:
                    delta_sec = abs((now.replace(tzinfo=last_bot_ts.tzinfo) - last_bot_ts).total_seconds())
                elif last_bot_ts.tzinfo is None and now.tzinfo is not None:
                    delta_sec = abs((now - last_bot_ts.replace(tzinfo=now.tzinfo)).total_seconds())
                else:
                    delta_sec = abs((now - last_bot_ts).total_seconds())
                in_continuation = delta_sec <= cfg.continuation_window_seconds
            except TypeError:
                in_continuation = False
        elif any(m.is_self for m in recent[-2:]):
            in_continuation = True

        if group_context.sampled:
            last = recent[-1] if recent else None
            in_continuation = bool(in_continuation and last and last.is_self)
            if not in_continuation and not lorebook_hit_count and not reasons and not any(
                cue in cleaned for cue in ("大家", "有人", "推荐", "要不要")
            ):
                return WillingnessDecision(should_reply=False, score=0, reason="skipped:no_opening",
                                           reply_message_id=trigger_mid)
        if in_continuation and not reply_target:
            score += cfg.continuation_bonus
            reasons.append("continuation")

        open_cue = any(cue in cleaned for cue in _ENGAGEMENT_CUES) and not reply_target
        if open_cue:
            score += 0.15
            reasons.append("open_cue")

        if cooldown > 0.0:
            score -= cooldown
            reasons.append("cooldown")

        final_score = round(max(0.0, min(1.0, score)), 4)
        threshold = cfg.active_reply_threshold if mode == "active" else cfg.reply_threshold
        if group_context.sampled and in_continuation and open_cue:
            threshold = min(threshold, cfg.active_reply_threshold)
        should_reply = final_score >= threshold
        if not reasons:
            reason_str = "low_relevance"
        else:
            reason_str = "+".join(reasons)
        return WillingnessDecision(
            should_reply=should_reply,
            score=final_score,
            reason=(("organic:" if group_context.sampled else "") + reason_str
                    if should_reply else f"skipped:{reason_str}"),
            addressee_speaker=addressee,
            reply_message_id=trigger_mid,
        )
