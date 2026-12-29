"""Scope short follow-ups to public works in the active character pack."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.engine.layer1_perception.dialogue_task import TaskFrame, task_frame
from backend.engine.layer1_perception.interaction import MUSIC, interaction
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import GroupContext, Lorebook, RetrievalPlan, TopicContext


@dataclass
class WorkTurn:
    task: TaskFrame = field(default_factory=TaskFrame)
    title: str = ""
    ordinal: int = 0
    local: bool = False
    cues: list[str] = field(default_factory=list)

    def bind(self, plan: RetrievalPlan | None, ctx: TopicContext) -> RetrievalPlan | None:
        if not self.title:
            return plan
        ctx.topic = self.title
        ctx.inherited = True
        if plan is None:
            return None
        # Do not let a stale reader rewrite or keyword list override a resolved work.
        return plan.model_copy(update={"topic": self.title[:48], "query": self.title,
                                       "terms": [self.title], "links": ctx.preferred[:6],
                                       "search_keywords": [], "knowledge_gap": plan.knowledge_gap and not self.local,
                                       "search_kind": ""})


def resolve_work(
    question: str, group: GroupContext | None, ctx: TopicContext, book: Lorebook, cfg: RuntimeConfig,
    *, quote: str = "", cross_day: bool = False,
) -> WorkTurn:
    result = WorkTurn()
    r = cfg.gates.work_dialogue
    if not r:
        return result

    def matches(key: str, text: str = question) -> bool:
        return bool(re.search(r[key], text, re.I))

    expressive = cfg.pipeline.understanding.expressive_interaction and "play_request" in r
    if not expressive and matches("imagined"):
        return result
    result.task = task_frame(question, group, ctx, cfg, cross_day=cross_day, quote=quote)
    if expressive:
        result.task = interaction(question, group, ctx, cfg, result.task, isolated=cross_day or bool(quote))
        if result.task.reaction == "play" or (matches("imagined") and not result.task.kind):
            return result
        if result.task.kind:
            result.local = True
            result.cues.append(MUSIC[result.task.kind])
            if result.task.inherited and result.task.kind == "performance":
                result.cues[-1] = "接上刚才的文字应援。用几个字点明是另编的应援、不是原曲，再给两句全新的。不要报歌名、重复设备说明、假装发了语音或讨夸。"
            if result.task.kind in ("audio", "improv", "supplied"):
                return result
    elif result.task.kind:
        result.local = True
        if result.task.inherited:
            result.cues.append("刚才已说过限制。用一句话接住对方的期待，聊自己喜欢这首歌的哪一点，不许诺以后表演。")
        result.cues.append(
            "对方仍在请求演唱或原文。文字聊天不能发歌声，曲目资料也不能证明原句。"
            "简短诚实地说明限制，按对方的兴致聊歌的感觉；不写、改编或假装引用歌词，"
            "别虚构忘词、现场、见面约定或已经发过语音。再次催促时换个角度接，别重复上一句。"
        )
    if matches("reaction"):
        result.cues.append(
            "只接他刚提到的那一点，用你此刻的反应表达性格。别给情绪编原因，不添日程、地点、练习经过或身体感受。"
            "他问你的心情就说你自己的感受，不反过来分析他。"
        )
    if matches("correction"):
        result.cues.append("对方在更正自己的说法，按最新信息接下去。不必替他认错，也不要擅自改动没提到的细节。")
    if matches("praise_me"):
        result.cues.append("对方想听你夸他。只夸他实际说过的努力，别把话转回自己、讨回礼或暗讽。")
    if matches("view"):
        result.local = True
        result.cues.append("看不到窗外和对方周围，坦率说清就好。若刚才猜了景色，直接收回；别责怪对方、猜他在做什么或给建议。")
    performance, excerpt = result.task.kind == "performance", matches("excerpt") or result.task.kind == "excerpt"
    if matches("other_medium") or not (matches("song") or matches("follow") or performance or excerpt):
        return result

    # Only unconditional, public main-continuity catalogue entries can anchor a title.
    catalogue: dict[int, str] = {}
    for entry in book.entries:
        if (not entry.enabled or entry.required_flags or entry.continuity != "game_main"
                or entry.min_relationship_stage != "stranger" or entry.secondary_triggers
                or entry.exclude_triggers or entry.self_profile_only):
            continue
        match = re.match(r["catalogue"], entry.title, re.I)
        if match:
            n = int(match["ordinal"])
            title = match["title"]
            catalogue[n] = title if catalogue.get(n, title) == title else ""
    catalogue = {n: v for n, v in catalogue.items() if v}

    def mentions(text: str) -> list[int]:
        folded = text.casefold().replace("!", "！")
        return [n for n, v in catalogue.items() if v.casefold().replace("!", "！") in folded]

    def number(match: re.Match[str]) -> int:
        index = match.group(1) or "1"
        return int(index) if index.isascii() else "一二三四五六七八九".index(index) + 1

    ask = re.search(r["ordinal"], question)
    concrete = mentions(question)
    quoted = mentions(quote)
    history: list[tuple[int, int]] = []
    if group and not cross_day and not quote and not group.reply_to_message_id and not (
        re.search(cfg.gates.conversation_reset, question) or matches("external_owner")
    ):
        visible = ctx.visible_indices
        rows = group.recent_messages
        relative: list[tuple[int, int]] = []
        for i in sorted(visible, reverse=True):
            if i >= len(rows):
                continue
            row = rows[i]
            if not row.is_self and row.speaker_id != group.speaker_id:
                continue
            if row.is_self and group.mode == "group":
                # The bot's reply to another person must not bind this person's ellipsis.
                if not i or rows[i-1].speaker_id != group.speaker_id or rows[i-1].is_bot:
                    continue
            text = row.content.partition("（引用：")[0]
            if (re.search(cfg.gates.conversation_reset, text) or matches("other_medium", text)
                    or (not row.is_self and (matches("cancel", text) or matches("external_owner", text)))):
                break
            found = mentions(text)
            if len(found) > 1:
                break
            ordinal = re.search(r["ordinal"], text)
            if not row.is_self and not found and ordinal and matches("song_context", text):
                found = [number(ordinal)]
            if found:
                if found[0] not in catalogue:
                    break
                history.append((i, found[0]))
            elif not row.is_self and (matches("previous", text) or matches("next", text)):
                # Resolve the user’s relative request even if the reply omitted the title.
                if not history or history[-1][0] != i + 1:
                    relative.append((i, int(matches("next", text)) - int(matches("previous", text))))
            elif not row.is_self and not any(matches(key, text) for key in (
                "follow", "song", "resume", "perform_direct", "performance", "excerpt"
            )):
                break
            elif not found and matches("explicit_work", text):
                break

        for pos, delta in reversed(relative):
            base = next((n for i, n in history if i < pos), 0)
            if base:
                history.append((pos, base + delta))
                history.sort(reverse=True)

    n = 0
    if len(concrete) == 1 and not matches("external_owner"):
        n = concrete[0]
    elif concrete or matches("explicit_work") or matches("external_owner"):
        return result
    elif ask and (matches("song_context") or history):
        n = number(ask)
    elif len(quoted) == 1 or (history and (matches("follow") or result.task.kind)):
        if quoted:
            n = quoted[0]
        else:
            i, n = history[-1] if matches("initial") else history[0]
            ctx.preferred = [i]
        if matches("previous") and matches("next"):
            return result
        n += int(matches("next")) - int(matches("previous"))
    if n in catalogue:
        result.title, result.ordinal = catalogue[n], n
        result.local = result.local or not (matches("lookup") or matches("work_details"))
        result.cues.append(
            f"这轮指的是第{n}首个人曲《{result.title}》。若问歌名先直接答；之前说错就收回。"
            "只根据已给资料回答，别补创作逸事、共同回忆或排练经历。"
        )
    elif ask and matches("song_context"):
        result.cues.append("资料没有确认这个曲序就直说，不用其他曲名补空。")
    if excerpt and not result.task.kind and not matches("lookup"):
        result.local = True
        result.cues.append("短语不等于歌名，也不能据此认定歌手。缺少作品线索时只确认一下，别擅自加书名号。")
    return result
