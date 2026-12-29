"""Resolve voluntary text play without changing durable memory or relationship status."""
from __future__ import annotations

import re

from backend.engine.layer1_perception.dialogue_task import TaskFrame
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupContext, TopicContext

MUSIC = {
    "audio": "只在文字里交流，没发过语音。直接回应这次疑问，不推给设备，也不约下次。",
    "supplied": "对方提供了文本。按要求只处理给出的字句，分行、改字或翻译。直接交付，别补写缺失原词，不声称已发声音。",
    "improv": "现在就按他的主题和句数写原创中文短唱词，用自己的口吻，要求两句时分成两行，直接交付。不要引用、续写已有歌曲，别讲设备限制。",
    "song_chat": "对方在聊唱法、感受或含义。用自己的话回答具体问题，别引用歌词、编经历或讨论设备。",
    "performance": "用文字回应点歌。问歌名先答准。用半句把界限讲明白：这里听不到原唱，下面是另给对方现编的应援，不属于原曲。另起两行直接送出，别套用原作或把曲名当作引文标题。只用对方讲过的事，不要编他的疲惫、表情、处境，别转成选项或反复解释设备。",
    "excerpt": "不要复现或编造未提供的原词。简短说明，能说清主题就用自己的话聊，别冒充原文。",
}


def interaction(q: str, group: GroupContext | None, ctx: TopicContext, cfg: RuntimeConfig,
                base: TaskFrame, *, isolated: bool) -> TaskFrame:
    rules = cfg.gates.work_dialogue

    def has(key: str, text: str = q) -> bool:
        return bool(re.search(rules[key], text, re.I))

    def prior() -> list[tuple[int, str]]:
        lines = []
        if group and not (isolated or group.reply_to_message_id):
            for i in reversed(ctx.visible_indices):
                if not 0 <= i < len(group.recent_messages):
                    continue
                row = group.recent_messages[i]
                if row.is_bot or row.is_self or row.speaker_id != group.speaker_id:
                    continue
                line = row.content.partition("（引用：")[0].partition("[被引用的原消息")[0].strip()
                if (row.reply_to_message_id or re.search(cfg.gates.conversation_reset, line)
                        or has("play_stop", line) or has("play_change", line) or has("cancel", line)):
                    break
                lines.append((i, line))
                if len(lines) >= cfg.pipeline.understanding.social_window_messages:
                    break
        return lines

    def social(key: str) -> TaskFrame:
        return TaskFrame(reaction=key)

    def music(key: str) -> TaskFrame:
        return TaskFrame(kind=key, song_context=True)

    if re.search(cfg.gates.private_voice.get("danger", "(?!)"), q) or re.search(cfg.gates.conversation_reset, q):
        return base
    if has("audio_request") and not has("improv") and (not has("edit_supplied") or not has("self_lyrics")):
        return music("audio")
    if has("self_lyrics") and has("provided_song"):
        return music("supplied")
    if has("improv") and has("music_style"):
        return music("improv")
    if has("discuss_song") and not has("lookup"):
        return music("song_chat")
    if has("edit_supplied") or base.inherited:
        for i, line in prior():
            if has("self_lyrics", line) and has("provided_song", line):
                return TaskFrame(kind="supplied", inherited=True, source=i, song_context=True)
            if has("improv", line) and base.inherited:
                return TaskFrame(kind="improv", inherited=True, source=i, song_context=True)
            if not has("edit_supplied", line):
                break
    if base.kind or base.reaction == "repair":
        return base
    if has("play_stop"):
        return social("solace" if has("solace") or has("listen") else "stop_play")
    if has("play_request") and not has("lookup"):
        return social("play")
    if has("play_next"):
        for _, line in prior():
            if has("play_request", line):
                return social("play")
            if not has("play_next", line) and not (has("explicit_act") and has("stage_change", line)):
                break
    if has("solace") or has("listen"):
        return social("solace") if has("solace") else base
    if has("wants_help"):
        return base
    if has("quiet_reply") and any(has("solace", line) or has("listen", line) for _, line in prior()[:1]):
        return social("solace")
    if has("cuddle"):
        return social("cuddle")
    if has("praise_given") and not has("praise_me") and any(has("cuddle", line) for _, line in prior()):
        return social("receive")
    if has("banter"):
        return social("banter")
    return base
