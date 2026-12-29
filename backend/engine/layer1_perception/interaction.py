"""Resolve voluntary text play without changing durable memory or relationship status."""
from __future__ import annotations

import re

from backend.engine.layer1_perception.dialogue_task import TaskFrame
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupContext, TopicContext

MUSIC = {
    "audio": "文字聊天不能真的发语音，顺着气氛自然接话就好。",
    "supplied": "对方提供了文本，按要求自然处理并交付。",
    "improv": "按对方的主题和句数自然写两句原创中文短唱词（可带♪）。",
    "song_chat": "对方在聊唱法、感受或含义，用自己的话自然回答。",
    "performance": "顺着兴致用文字自然唱出1~4句歌词（可带♪），别假装发了语音文件。",
    "excerpt": "结合已知或联网资料自然接出歌词句（可带♪）。",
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
    if (has("improv") and has("music_style")
            and not (cfg.pipeline.web_search.song_index_enabled and has("refuse_improv"))):
        return music("improv")
    if has("discuss_song") and not has("lookup"):
        return music("song_chat")
    if has("edit_supplied") or base.inherited:
        for i, line in prior():
            if has("self_lyrics", line) and has("provided_song", line):
                return TaskFrame(kind="supplied", inherited=True, source=i, song_context=True)
            if (has("improv", line) and base.inherited
                    and not (cfg.pipeline.web_search.song_index_enabled and has("refuse_improv", line))):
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
