"""Scope short follow-ups to public works in the active character pack."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.engine.layer1_perception.dialogue_task import TaskFrame, task_frame
from backend.engine.layer1_perception.interaction import MUSIC, interaction
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    GroupContext,
    Lorebook,
    RetrievalPlan,
    SearchHit,
    TopicContext,
)


@dataclass
class WorkTurn:
    task: TaskFrame = field(default_factory=TaskFrame)
    title: str = ""
    ordinal: int = 0
    local: bool = False  # Keep free-form web research off, even when a catalogue request is available.
    index_title: str = ""
    lyrics_lookup: bool = False  # Ask the research channel for a verified 1~2 line lyric excerpt.
    cues: list[str] = field(default_factory=list)

    def source_link(self, sources: list[SearchHit], cfg: RuntimeConfig, question: str) -> str:
        rules = cfg.gates.work_dialogue
        if not sources or not (self.index_title or self.lyrics_lookup) or re.search(rules["song_no_link"], question):
            return ""
        if self.task.inherited and not self.lyrics_lookup and not re.search(rules["song_source"], question):
            return ""
        return sources[0].url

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


def _catalogue(book: Lorebook, r: dict[str, str]) -> dict[int, str]:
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
    return {n: v for n, v in catalogue.items() if v}


def _alias_titles(book: Lorebook, question: str, catalogue: dict[int, str]) -> list[str]:
    """Resolve a sung-line request that uses a pack's public Chinese song alias."""
    known = {v.casefold().replace("!", "！"): v for v in catalogue.values()}
    if not known:
        return []
    folded = question.casefold().replace("!", "！")
    found: list[str] = []
    for entry in book.entries:
        if (not entry.enabled or entry.required_flags or entry.continuity != "game_main"
                or entry.min_relationship_stage != "stranger" or entry.exclude_triggers
                or entry.self_profile_only):
            continue
        if not any(len(t) >= 2 and t.casefold().replace("!", "！") in folded for t in entry.triggers):
            continue
        for label in re.findall(r"《([^《》\n]{1,64})》", entry.content):
            title = known.get(label.casefold().replace("!", "！"))
            if title and title not in found:
                found.append(title)
    return found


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
    indexed = expressive and "song_request" in r
    title_only = indexed and matches("title_only")
    lyric_signal = (
        r"怎么唱|开唱|唱两句|唱几句|唱一[首段遍下]|原词|原句|第一句|第几句|下一句|上一句|后半句|开头.{0,3}句|接.{0,3}句|"
        r"歌词.{0,6}(?:是什么|是啥|怎么说|怎么唱|念|读|背|内容|意思|全文|几句|两句)|"
        r"(?:歌词|歌詞).{0,4}[：:「]|唱.{0,3}(?:几句|两句|一遍|一段)"
    )

    def lyric_text_ask(text: str) -> bool:
        if not (expressive and cfg.pipeline.web_search.lyrics_excerpt_enabled):
            return False
        if (title_only or matches("song_no_network") or matches("song_cancel_source")
                or matches("other_medium") or matches("improv") or matches("user_composed")
                or matches("external_owner")):
            return False
        if not (
            matches("verbatim_song") or matches("excerpt")
            or matches("performance") or matches("perform_direct")
            or re.search(r"怎么唱|开唱", text)
        ):
            return False
        if matches("song_source") and not re.search(lyric_signal, text):
            return False
        return True

    def lyric_anchor(text: str) -> bool:
        if re.search(r"[「『“\"][^」』”\"]{2,}[」』”\"]", text):
            return True
        folded = text.casefold().replace("!", "！")
        return catalogue is not None and any(v.casefold().replace("!", "！") in folded for v in catalogue.values())

    lyrics_request = False
    if not expressive and matches("imagined"):
        return result
    catalogue: dict[int, str] | None = None
    if expressive and indexed:
        catalogue = _catalogue(book, r)
    result.task = task_frame(question, group, ctx, cfg, cross_day=cross_day, quote=quote)
    if expressive:
        if indexed and matches("song_cancel_source") and result.task.kind in {"", "excerpt"}:
            result.task = TaskFrame()
            result.local = True
            return result
        if indexed and not matches("imagined") and (matches("named_order") or matches("song_source")):
            if catalogue is None:
                catalogue = _catalogue(book, r)
            folded = question.casefold().replace("!", "！")
            named = any(title.casefold().replace("!", "！") in folded for title in catalogue.values())
            if (named and not result.task.kind and matches("named_order") and not matches("cancel")):
                result.task = TaskFrame(kind="performance", song_context=True)
            if matches("song_source"):
                # Cancelling the performance can leave a separate request for a link.
                # Book-title brackets by themselves are not evidence of a song.
                if (named or matches("song") or matches("song_original")) and not result.task.kind:
                    result.task = TaskFrame(kind="excerpt", song_context=True)
                elif (matches("explicit_work") and not named and not matches("song_original")
                      and result.task.kind == "excerpt"):
                    result.task = TaskFrame()
        base_task = result.task
        result.task = interaction(question, group, ctx, cfg, base_task, isolated=cross_day or bool(quote))
        if indexed and result.task.kind == "supplied" and not result.task.inherited and not matches("user_composed"):
            # A quoted title alone is not user-provided song text.
            if matches("quoted_order"):
                result.task = base_task
        if title_only:
            result.task = TaskFrame()
        if result.task.reaction == "play" or (matches("imagined") and not result.task.kind and not title_only):
            return result
        if (not result.task.kind and lyric_text_ask(question) and lyric_anchor(question)):
            # A quoted line or a known work title plus "下一句/第一句" is a lyric
            # continuation request even when the user omits the word "歌词".
            result.task = TaskFrame(kind="excerpt", song_context=True)
        if result.task.kind:
            lyrics_request = lyric_text_ask(question) and result.task.kind in {"performance", "excerpt"}
            if result.task.kind in {"performance", "excerpt"}:
                result.local = not lyrics_request
            else:
                result.local = True
                result.cues.append(MUSIC[result.task.kind])
            if result.task.kind in ("audio", "improv", "supplied"):
                return result
    elif result.task.kind:
        result.local = False
    if matches("reaction"):
        result.cues.append(
            "只接他刚提到的那一点，用你此刻的反应表达性格。别给情绪编原因，不添日程、地点、练习经过或身体感受。"
            "他问你的心情就说你自己的感受，不反过来分析他。"
        )
    if matches("correction"):
        result.cues.append("对方在更正自己的说法，按最新信息接下去。不必替他认错，也不要擅自改动没提到的细节。")
    if matches("praise_me"):
        result.cues.append("对方想听你夸他。只夸他实际说过的努力，别把话转回自己、讨回礼或暗讽。")
    if matches("view") and not lyric_text_ask(question):
        result.local = True
        result.cues.append("看不到窗外和对方周围，坦率说清就好。若刚才猜了景色，直接收回；别责怪对方、猜他在做什么或给建议。")
    performance, excerpt = result.task.kind == "performance", matches("excerpt") or result.task.kind == "excerpt"
    if matches("other_medium") or not (title_only or matches("song") or matches("follow") or performance or excerpt):
        return result

    if catalogue is None:
        catalogue = _catalogue(book, r)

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
    prior_denial: bool | None = None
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
            if indexed and not row.is_self and not row.is_bot and prior_denial is None:
                if matches("song_no_network", text) or re.search(cfg.gates.web_search_exclude, text):
                    prior_denial = True
                elif matches("song_allow_network", text):
                    prior_denial = False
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
    elif len(quoted) == 1 or (history and (title_only or matches("follow") or result.task.kind)):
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
        result.local = title_only or (result.local and not lyrics_request)
        if title_only:
            result.cues.append(f"这轮指的是第{n}首个人曲《{result.title}》，直接答歌名。")
    elif ask and matches("song_context"):
        result.cues.append("资料没有确认这个曲序就直说，不用其他曲名补空。")
    if excerpt and not result.task.kind and not matches("lookup") and not title_only:
        result.local = False
    if lyrics_request and not result.title:
        aliases = _alias_titles(book, question, catalogue)
        if len(aliases) == 1:
            result.title = aliases[0]
            result.ordinal = next((n for n, title in catalogue.items() if title == aliases[0]), 0)
    lyrics_lookup = False
    if lyrics_request:
        has_target = bool(
            result.title or result.ordinal or matches("explicit_work")
            or re.search(r"[「『“\"][^」』”\"]{2,}[」』”\"]", question)
            or (ctx.topic and mentions(ctx.topic))
            or result.task.inherited
        )
        denied = (matches("song_no_network") or matches("song_cancel_source")
                  or (prior_denial and not matches("song_allow_network")))
        lyrics_lookup = has_target and not denied
    if lyrics_lookup:
        result.lyrics_lookup = True
        result.index_title = ""
        result.local = False
        result.cues.append(
            "对方想听歌或问歌词：结合联网资料里的歌词，用自己的口吻自然唱出1~4句（可带♪），别念网址或汇报搜索过程。"
        )
    elif lyrics_request or result.task.kind in {"performance", "excerpt"}:
        result.local = False
        result.cues.append("自然顺着对方的兴致接话，可以凭印象轻松哼唱1~2句（可带♪），别假装发了语音文件。")
    elif (n in catalogue and indexed and result.task.kind in {"performance", "excerpt"}
          and not matches("title_only") and cfg.pipeline.web_search.song_index_enabled):
        continuing = result.task.inherited or (not concrete and not ask and not quoted)
        if not matches("song_cancel_source") and (not (continuing and prior_denial) or matches("song_allow_network")):
            result.index_title = result.title
    return result
