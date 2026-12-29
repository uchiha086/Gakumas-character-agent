"""High-confidence, local decisions for brief group interactions."""

from __future__ import annotations

import re

from backend.adapters.qq_bot.sticker_policy import (
    EMOJI,
    PLAYFUL,
    Cue,
    auto_tags,
    light_cue,
    safe_reply_context,
)
from backend.engine.shared.config import RuntimeConfig

# An image before the text must be intelligible and friendly even if the text fails.
_FIRST = {
    "surprised": {"震惊", "惊喜"},
    "angry": {"生气"},
    "annoyed": {"生气", "震惊"},
    "sad": {"委屈"},
    "shy": {"感谢", "喜欢"},
    "happy": {"得意", "大笑"},
}


def group_safe(cfg: RuntimeConfig, text: str, reply: str = "") -> bool:
    """Apply the normal opt-outs plus group-specific guards before either picker."""
    gates = cfg.gates
    return bool(
        text.strip()
        and safe_reply_context(cfg, text, reply)
        and not re.search(gates.sticker_task, text)
        and not re.search(gates.sticker_correction, reply)
        and not re.search(gates.sticker_emotion_block, text + "\n" + reply)
        and not any(re.search(gates.sticker_group_serious, part) for part in (text, reply))
    )


def solo_cue(cfg: RuntimeConfig, text: str) -> Cue | None:
    """A self-contained line may receive a single friendly reaction instead of text."""
    text = text.strip()
    if len(text) > cfg.pipeline.stickers.max_light_chars or not group_safe(cfg, text):
        return None
    if cue := light_cue(cfg, text):
        return cue
    for tag, pattern in cfg.gates.sticker_solo_lines.items():
        if tag in EMOJI and tag not in PLAYFUL and re.fullmatch(pattern, text):
            return Cue(tag)
    return None


def group_cue(
    cfg: RuntimeConfig,
    text: str,
    reply: str,
    expression: str,
    available: set[str],
    *,
    multi: bool = False,
    reacting: bool = False,
) -> Cue | None:
    """The final answer and the character's expression must agree on the reaction."""
    opt, gates = cfg.pipeline.stickers, cfg.gates
    text, reply = text.strip(), reply.strip()
    if (
        multi
        or not available
        or not reply
        or len(text) > opt.max_input_chars
        or len(reply) > opt.max_reply_chars
        or not group_safe(cfg, text, reply)
    ):
        return None
    tag = next(
        (name for name, rule in gates.sticker_reply_emotions.items() if re.search(rule, reply)),
        "",
    )
    if not tag and reacting and not re.search(gates.sticker_chat_doubt, reply):
        tag = next(
            (name for name, rule in gates.sticker_chat_reaction.items() if re.search(rule, reply)),
            "",
        )
    if re.search(gates.sticker_relief, reply):
        # A small acknowledgement fits a hard-earned resolution. Relief alone
        # is also common after a scare and must not turn into celebration.
        if not re.search(gates.sticker_effort, text + "\n" + reply):
            return None
        tag = "夸赞"
    if not tag or tag not in auto_tags(cfg, text, reply, available, multi=multi):
        return None
    if tag == "庆祝" and re.search(gates.sticker_question, text) and not re.search(
        gates.social_congrats, text
    ):
        return None
    # Only a teasing exchange can use a negative cue. auto_tags enforces that
    # constraint even when the reply itself contains a strong negative phrase.
    if tag in PLAYFUL:
        if expression not in ({"sad"} if tag == "委屈" else {"annoyed", "angry"}):
            return None
    elif tag == "震惊" and expression == "annoyed":
        if not (re.search(gates.sticker_play, text) or re.search(gates.sticker_group_tease, text)):
            return None
    elif tag in {"震惊", "惊喜"}:
        if expression != "surprised":
            return None
    elif tag in {"感谢", "喜欢"}:
        if expression != "shy" or not re.search(gates.sticker_group_praise, text):
            return None
    elif expression not in {"happy", "shy"}:
        return None
    strong = (expression != "happy" and tag in _FIRST.get(expression, set())) or bool(
        re.search(gates.sticker_strong, reply) or re.search(gates.sticker_emotive_reply, reply)
    )
    return Cue(tag, strong)


def prefer_first(cue: Cue, expression: str, *, reacting: bool = False) -> bool:
    if expression == "happy" and not reacting:
        return False
    return cue.strong and cue.tag in _FIRST.get(expression, set())
