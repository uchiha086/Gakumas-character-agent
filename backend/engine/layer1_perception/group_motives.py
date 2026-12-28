"""Local invitations to join a public topic. Callers supply only this room's ring."""

from __future__ import annotations

import re
from datetime import datetime

from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import ConversationProfile, GroupContext, GroupMessageItem


def _fresh(message: GroupMessageItem, now: datetime, seconds: int) -> bool:
    try:
        age = (now - datetime.fromisoformat(message.timestamp)).total_seconds()
    except (ValueError, TypeError):
        return False
    return 0 <= age <= seconds


def _excluded(text: str, cfg: RuntimeConfig) -> bool:
    gates = cfg.gates
    return not text.strip() or any(
        re.search(pattern, text)
        for pattern in (
            gates.group_motive_exclude, gates.group_repeat, gates.conversation_reset,
            gates.group_stop, gates.v6_marker,
        )
    )


def _last_human(
    recent: list[GroupMessageItem], cfg: RuntimeConfig, now: datetime
) -> GroupMessageItem | None:
    """A reply, another bot or a new topic breaks the link. Never mine past a barrier."""
    opt = cfg.pipeline.understanding
    for item in reversed(recent[-opt.social_window_messages:]):
        if item.source == "backfill":
            continue
        if (
            item.source != "live" or item.is_bot or item.is_self or not item.speaker_id.strip()
            or not item.message_id.strip() or item.reply_to_message_id or item.reply_to_speaker
            or not _fresh(item, now, opt.social_window_seconds)
            or _excluded(item.content, cfg) or re.search(cfg.gates.group_direct_call, item.content)
        ):
            return None
        return item
    return None


def _mentions(text: str, words: list[str]) -> bool:
    folded = text.casefold()
    return any(word.casefold() in folded for word in words)


def _question(text: str, cfg: RuntimeConfig) -> bool:
    # A final 呢 can also mark an ongoing action. Keep any other question evidence.
    if re.search(cfg.gates.group_progress, text):
        text = text.rstrip("。!！~～ ").removesuffix("呢")
    return bool(re.search(cfg.gates.group_question, text))


def _covered(
    words: list[str], recent: list[GroupMessageItem], cfg: RuntimeConfig, now: datetime
) -> bool:
    """Also catch a delivered suggestion that omits the original topic's words."""
    opt = cfg.pipeline.understanding
    origins: set[str] = set()
    for item in recent[-opt.history_size:]:
        if item.source == "backfill" or not _fresh(item, now, opt.social_topic_seconds):
            continue
        if item.is_self and (_mentions(item.content, words) or item.origin_id in origins):
            return True
        if not item.is_bot and item.message_id and _mentions(item.content, words):
            origins.add(item.message_id)
    return False


def _new_progress(
    text: str, recent: list[GroupMessageItem], cfg: RuntimeConfig, now: datetime
) -> bool:
    opt, gates = cfg.pipeline.understanding, cfg.gates

    def normalized(line: str) -> str:
        return "".join(ch for ch in line.casefold() if ch.isalnum())

    current = normalized(text)
    for item in recent[-opt.social_window_messages:]:
        if item.source == "backfill" or not _fresh(item, now, opt.social_window_seconds):
            continue
        old = normalized(item.content)
        if current in old or (old and old in current and re.search(gates.group_progress, item.content)):
            return False
    return bool(current)


def select_motive(
    text: str,
    recent: list[GroupMessageItem],
    profile: ConversationProfile,
    cfg: RuntimeConfig,
    *,
    target: str,
    now: datetime,
    speaker_id: str = "",
) -> str:
    """Return a pack key only. The adapter still owns admission and all delivery limits."""
    opt, gates = cfg.pipeline.understanding, cfg.gates
    text = text.strip()
    if (
        not opt.group_social_enabled or not opt.group_motives_enabled or not profile.motives
        or target not in {"self", "room", "unknown"}
        or _excluded(text, cfg)
    ):
        return ""
    if target in {"self", "room"} and _question(text, cfg):
        if target == "room" and not re.search(gates.group_room_call, text):
            return ""
        opportunity = "open_question"
        previous = None
    else:
        if (
            not speaker_id.strip() or re.search(gates.group_direct_call, text)
            or _question(text, cfg) or re.search(gates.group_unconfirmed, text)
            or not re.search(gates.group_progress, text)
        ):
            return ""
        previous = _last_human(recent, cfg, now)
        if (
            not previous or previous.speaker_id == speaker_id
            or _question(previous.content, cfg)
        ):
            return ""
        if not _new_progress(text, recent, cfg, now):
            return ""
        opportunity = "progress"

    return _best_motive(text, recent, profile, cfg, now, opportunity, previous)


def _best_motive(
    text: str,
    recent: list[GroupMessageItem],
    profile: ConversationProfile,
    cfg: RuntimeConfig,
    now: datetime,
    opportunity: str,
    previous: GroupMessageItem | None = None,
) -> str:
    # More specific cues win; equal evidence preserves pack order. Do not switch
    # to a less relevant motive just because the best one was already used.
    folded = text.casefold()
    candidates = {
        key: sum(len(word) for word in rule.keywords if word.casefold() in folded)
        for key, rule in profile.motives.items()
        if opportunity in rule.opportunities and (not previous or _mentions(previous.content, rule.keywords))
    }
    if not candidates:
        return ""
    best = max(candidates, key=candidates.__getitem__)
    if not candidates[best] or _covered(profile.motives[best].keywords, recent, cfg, now):
        return ""
    return best


def _everyday_signal(text: str, cfg: RuntimeConfig) -> bool:
    """A named object, a generic interjection or even a pack keyword alone is insufficient."""
    gates = cfg.gates
    if (
        _excluded(text, cfg)
        or any(re.search(pattern, text) for pattern in (
            gates.group_everyday_exclude, gates.sticker_exclude, gates.sticker_task,
            gates.web_search_sensitive, gates.social_decline, *gates.pre_gate.prompt_injection_patterns,
        ))
    ):
        return False
    if re.fullmatch(gates.group_everyday_choice, text):
        return not _question(text.rstrip("？?！!。~～… "), cfg)
    if _question(text, cfg):
        return False
    if wish := re.fullmatch(gates.group_everyday_wish, text):
        detail = (wish.groupdict().get("detail") or "").strip()
        if re.fullmatch(gates.sticker_followup, text) and (
            detail in gates.sticker_cues or any(re.search(p, detail) for p in gates.sticker_cues.values())
        ):
            return False
    elif reaction := re.search(gates.group_everyday_reaction, text):
        if reaction.groupdict().get("contrast"):
            return True
        detail = text[:reaction.start()] + text[reaction.end():]
    else:
        return False
    return len({ch for ch in detail if ch.isalnum()}) >= 2 and not re.search(gates.group_everyday_vague, detail)


def _floor_busy(
    text: str, recent: list[GroupMessageItem], cfg: RuntimeConfig, now: datetime, speaker_id: str,
    *, image_share: bool = False,
) -> bool:
    """Leave questions and directed exchanges to their participants, even across brief interjections."""
    opt = cfg.pipeline.understanding
    speakers: list[str] = []
    for row in recent[-opt.social_window_messages:]:
        if row.source == "backfill" or not _fresh(row, now, opt.social_window_seconds):
            continue
        if row.is_bot or row.is_self or row.source != "live" or row.reply_to_message_id or row.reply_to_speaker:
            return True
        if image_share and re.fullmatch(cfg.gates.group_banter_media, row.content):
            continue
        # Without a caption the subject is unknown until vision. Only an immediate
        # question preempts that check. Older exchanges remain visible to the reader.
        recent_question = not image_share or _fresh(row, now, opt.banter_exchange_seconds)
        if (
            (recent_question and _question(row.content, cfg)) or _excluded(row.content, cfg)
            or re.search(cfg.gates.group_direct_call, row.content)
            or (row.speaker_name.strip() and text.startswith(row.speaker_name.strip()))
        ):
            return True
        if row.speaker_id and (not speakers or speakers[-1] != row.speaker_id):
            speakers.append(row.speaker_id)
    # Alternating A → B → A is likely an exchange even without explicit quotes.
    return len(speakers) >= 2 and speakers[-2] == speaker_id


def image_share_open(
    text: str, recent: list[GroupMessageItem], cfg: RuntimeConfig, now: datetime, speaker_id: str,
) -> bool:
    """The adapter has verified a current attachment. Only consider a public, undirected share."""
    gates = cfg.gates
    if text and (_excluded(text, cfg) or any(re.search(p, text) for p in (
        gates.group_direct_call, gates.group_banter_addressed, gates.web_search_sensitive,
        gates.social_decline, *gates.pre_gate.prompt_injection_patterns,
    ))):
        return False
    return not _floor_busy(text, recent, cfg, now, speaker_id, image_share=True)


def _banter_floor_free(
    text: str, recent: list[GroupMessageItem], cfg: RuntimeConfig, now: datetime, speaker_id: str,
) -> bool:
    """An unrelated old photo isn't a conversation partner. Preserve real question/answer pairs."""
    opt, gates = cfg.pipeline.understanding, cfg.gates
    normalized = "".join(c for c in text.casefold() if c.isalnum())
    if not normalized:
        return False
    for msg in recent[-opt.history_size:]:
        if msg.source != "backfill" and _fresh(msg, now, opt.social_topic_seconds):
            if "".join(c for c in msg.content.casefold() if c.isalnum()) == normalized:
                return False

    speakers: list[str] = []
    for row in recent[-opt.social_window_messages:]:
        if row.source == "backfill" or not _fresh(row, now, opt.social_window_seconds):
            continue
        body = row.content.strip()
        near = _fresh(row, now, opt.banter_exchange_seconds)
        if (row.is_bot or row.is_self or row.source != "live" or not row.speaker_id
                or row.reply_to_message_id or row.reply_to_speaker
                or (row.speaker_name.strip() and text.startswith(row.speaker_name.strip()))):
            return False
        if re.fullmatch(gates.group_banter_media, body):
            continue
        if re.fullmatch(gates.group_stop, body):
            if near:
                return False
            speakers.clear()
            continue
        if (_excluded(body, cfg) or re.search(gates.group_banter_addressed, body)
                or re.search(gates.web_search_sensitive, body)):
            return False
        directed = re.search(gates.group_direct_call, body)
        if _question(body, cfg) or directed:
            shared = any(text[i:i + 2] in body for i in range(len(text) - 1))
            if (shared or re.fullmatch(gates.group_banter_progress, text)
                    or (directed and row.speaker_id != speaker_id) or (near and _question(body, cfg))):
                return False
            speakers.clear()
            continue
        if near and (not speakers or row.speaker_id != speakers[-1]):
            speakers.append(row.speaker_id)
    return len(speakers) < 2 or speakers[-2] != speaker_id


def _banter_motive(
    text: str, recent: list[GroupMessageItem], profile: ConversationProfile, cfg: RuntimeConfig,
    now: datetime, speaker_id: str,
) -> str:
    """A concrete public observation, a playful rename or an invitation to commiserate."""
    opt, gates = cfg.pipeline.understanding, cfg.gates
    if not opt.group_banter_enabled or _excluded(text, cfg) or any(
        re.search(pattern, text) for pattern in (
            gates.group_everyday_exclude, gates.group_banter_addressed, gates.sticker_exclude,
            gates.web_search_sensitive, gates.social_decline, *gates.pre_gate.prompt_injection_patterns,
        )
    ):
        return ""
    opportunity, evidence = "banter", text
    concern = re.fullmatch(gates.group_banter_concern, text)
    if concern:
        opportunity, evidence = "cheer", concern["name"]
        if not any("cheer" in m.opportunities and evidence in m.keywords for m in profile.motives.values()):
            return ""
    elif re.fullmatch(gates.group_banter_emotion, text):
        # A bare exclamation is only a bid after this same human just shared something.
        last = recent[-1] if recent else None
        if (not last or last.source != "live" or not last.message_id or last.speaker_id != speaker_id
                or not _fresh(last, now, opt.banter_exchange_seconds)
                or not re.fullmatch(gates.group_banter_media, last.content)):
            return ""
    elif reframe := re.fullmatch(gates.group_banter_reframe, text):
        prior = _last_human(recent, cfg, now)
        if not prior or prior.speaker_id == speaker_id or _question(prior.content, cfg):
            return ""
        # Require an actual twist on a pack topic from the last human's line.
        new = reframe["new"]
        if new in prior.content or not any(
            word in prior.content and word != new and (word.endswith(new[-1]) or len(set(word) & set(new)) >= 2)
            for rule in profile.motives.values() if "banter" in rule.opportunities for word in rule.keywords
        ):
            return ""
        evidence = prior.content
    elif not re.fullmatch(gates.group_banter_progress, text):
        hyperbole = re.search(gates.group_banter_hyperbole, text)
        statement = re.sub(gates.group_banter_rhetorical, "", text) if hyperbole else text
        if (_question(statement, cfg) or re.search(gates.sticker_task, statement)
                or not (hyperbole or re.search(gates.group_banter_observation, text))):
            return ""
    if not _banter_floor_free(text, recent, cfg, now, speaker_id):
        return ""
    return _best_motive(evidence, recent, profile, cfg, now, opportunity)


def banter_kind(group: GroupContext, text: str, profile: ConversationProfile, cfg: RuntimeConfig) -> str:
    """Only call with a motive revalidated from the current room. Do not trust a model label."""
    hint = group.social
    rule = profile.motives.get(hint.motive) if hint and hint.reason == "everyday" else None
    if not rule or not cfg.pipeline.understanding.group_banter_enabled:
        return ""
    if "cheer" in rule.opportunities:
        return "cheer"
    if "banter" not in rule.opportunities:
        return ""
    if re.fullmatch(cfg.gates.group_banter_reframe, text.strip()):
        return "reframe"
    if re.fullmatch(cfg.gates.group_banter_emotion, text.strip()):
        return "feeling"
    return "aside"


def select_everyday(
    text: str,
    recent: list[GroupMessageItem],
    profile: ConversationProfile,
    cfg: RuntimeConfig,
    *,
    target: str,
    now: datetime,
    speaker_id: str,
) -> str:
    """Nominate a public aside. Neither nomination nor a matching keyword authorizes sending."""
    opt = cfg.pipeline.understanding
    text = text.strip()
    if (
        not (opt.enabled and opt.social_enabled and opt.group_social_enabled
             and opt.group_motives_enabled and opt.group_everyday_enabled and opt.everyday_candidate_limit)
        or target not in {"room", "unknown"} or not speaker_id.strip() or not profile.motives
        or len(text) > opt.everyday_max_chars or not _new_progress(text, recent, cfg, now)
    ):
        return ""
    if _everyday_signal(text, cfg) and not _floor_busy(text, recent, cfg, now, speaker_id):
        if key := _best_motive(text, recent, profile, cfg, now, "everyday"):
            return key
    return _banter_motive(text, recent, profile, cfg, now, speaker_id)


def motive_cue(profile: ConversationProfile, motive: str) -> str:
    rule = profile.motives.get(motive)
    return rule.cue if rule else ""


def verified_motive(
    group: GroupContext, text: str, profile: ConversationProfile, cfg: RuntimeConfig,
    now: datetime, *, blocked: bool,
) -> str:
    """Revalidate everyday evidence in the supplied snapshot before adding a trusted pack cue."""
    social = group.social
    if not social or not social.motive:
        return ""
    if social.reason == "everyday" and (
        blocked or group.mode != "group" or social.target != "room" or not social.priority
        or group.mentioned_bot or group.reply_to_is_bot or group.reply_to_message_id
        or group.reply_to_excerpt or group.reply_to_speaker or group.mentioned_ids or group.mentioned_names
        or group.recent_images or group.image_reference_missing
        or social.motive != select_everyday(
            text, group.recent_messages, profile, cfg,
            target=social.target, now=now, speaker_id=group.speaker_id,
        )
    ):
        return ""
    return motive_cue(profile, social.motive)


def greeting_cue(
    recent: list[GroupMessageItem], profile: ConversationProfile, cfg: RuntimeConfig, now: datetime
) -> str:
    """Only pack text enters the note. Details must already be visible in public history."""
    opt = cfg.pipeline.understanding
    if not (opt.group_social_enabled and opt.group_motives_enabled and profile.motives):
        return ""
    previous = _last_human(recent, cfg, now)
    if (
        not previous or _question(previous.content, cfg)
        or re.search(cfg.gates.group_unconfirmed, previous.content)
        or not re.search(cfg.gates.group_progress, previous.content)
    ):
        return ""
    for rule in profile.motives.values():
        if (
            "greeting" in rule.opportunities and _mentions(previous.content, rule.keywords)
            and not _covered(rule.keywords, recent, cfg, now)
        ):
            return "先打招呼。若看得到上一位群友刚说的进展，可顺带接一个细节，不确定就只问好。" + rule.cue
    return ""
