#!/usr/bin/env python3
"""Character-agnostic canon story ingestion and empirical behavior mining CLI.

Extracts all stories and dialogue lines involving a target character from
local checkouts of Campus-Story (CSV) and gakuen-adapted-stories (data/adv),
deduplicates across repos using story-level content hashes, assigns leak-free
story-level train/dev/blind splits (60/20/20), and mines empirical speech,
relationship, and situational-emotion patterns strictly from Japanese canon text.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RUBY_TAG_RE = re.compile(r"<r\\?=[^>]*>(.*?)</r>")
GENERIC_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
MULTI_SPEAKER_SPLIT_RE = re.compile(r"[・＆&、,/／]")
WHITESPACE_RE = re.compile(r"[ \t\u3000]+")

NON_PRIMARY_CATEGORIES = frozenset({"csprt", "event", "unit"})
SYSTEM_ADJACENT_CATEGORIES = frozenset({"startup", "tutorial", "gasha", "pweek", "live"})

DEFAULT_ADDRESS_PATTERNS: dict[str, tuple[str, ...]] = {
    "{user}": ("プロデューサー", "Ｐ", "P", "あんた", "あなた", "先生"),
    "咲季": ("咲季ちゃん", "咲季", "花海咲季", "花海さん"),
    "手毬": ("手毬", "手毬ちゃん", "月村手毬", "月村さん"),
    "星南": ("星南会長", "星南さん", "十王会長", "会長", "星南"),
    "麻央": ("麻央先輩", "麻央さん", "麻央", "有村先輩"),
    "莉波": ("莉波先輩", "莉波さん", "莉波", "姫崎先輩"),
    "燕": ("燕先輩", "燕さん", "燕", "雨夜先輩"),
    "リーリヤ": ("リーリヤちゃん", "リーリヤ", "葛城さん"),
    "千奈": ("千奈ちゃん", "千奈", "倉本さん"),
    "清夏": ("清夏ちゃん", "清夏", "紫雲さん"),
    "広": ("広ちゃん", "広", "篠澤さん"),
    "佑芽": ("佑芽ちゃん", "佑芽", "花海妹"),
    "美鈴": ("美鈴ちゃん", "美鈴", "秦谷さん"),
    "あさり": ("あさり先生", "根緒先生"),
}

DEFAULT_SPEECH_PATTERNS: list[tuple[str, str, str, str]] = [
    ("pronoun_atashi", "pronoun", "第一人称「あたし」", r"あたし"),
    ("pronoun_watashi_kanji", "pronoun", "第一人称「私」", r"私"),
    ("pronoun_watashi_hira", "pronoun", "第一人称「わたし」", r"わたし"),
    ("pronoun_uchi", "pronoun", "第一人称「うち」", r"(?<![お])うち(?=[はがをもの、。！？])"),
    ("pronoun_self_name", "pronoun", "第三人称自称「ことね」", r"ことね"),
    ("addr_producer", "address", "称呼制作人「プロデューサー」", r"プロデューサー"),
    ("addr_anta", "address", "称呼「あんた」", r"あんた"),
    ("addr_anata", "address", "称呼「あなた」", r"あなた"),
    ("laugh_fuhehe", "laughter", "笑声「ふへへ/フヘヘ」", r"ふへへ|フヘヘ"),
    ("laugh_hehe", "laughter", "笑声「へへ/へへっ/えへへ」", r"えへへ|へへ"),
    ("laugh_nihihi", "laughter", "笑声「にひひ/ニヒヒ」", r"にひひ|ニヒヒ"),
    ("laugh_ahaha", "laughter", "笑声「あはは/アハハ」", r"あはは|アハハ"),
    ("tic_sekaiichi", "catchphrase", "招牌词「世界一」", r"世界一"),
    ("tic_kawaii", "catchphrase", "高频词「可愛/かわい」", r"可愛|かわい"),
    ("tic_money", "topic_tic", "金钱词「お金/金/マニー/稼」", r"お金|マニー|稼[ぐぎげご]|儲[けか]"),
    ("tic_baito", "topic_tic", "打工词「バイト」", r"バイト"),
    ("tic_desu_ssu", "ending", "轻快语尾「っす」", r"っす"),
    ("tic_desuu", "ending", "拖长语尾「ですぅ/ますぅ」", r"ですぅ|ますぅ"),
    ("tic_jan", "ending", "口语语尾「じゃん」", r"じゃん"),
    ("tic_mon", "ending", "撒娇/辩解语尾「もん」", r"もん(?=[。！？…～\n]|$)"),
    ("tic_yone", "ending", "确认语尾「よね」", r"よね"),
    ("tic_kana", "ending", "犹豫语尾「かな」", r"かな(?=[。！？…～\n]|$)"),
    ("tic_ne_interj", "interjection", "起手/提醒「ねえ/ねぇ」", r"ねえ|ねぇ"),
    ("tic_chotto", "interjection", "惊慌/吐槽「ちょっと/ちょい」", r"ちょっと|ちょい"),
    ("tic_eh_he", "interjection", "惊讶反应「ええっ/えっ/へっ」", r"ええ+っ|(?<!ふ)へっ|えっ"),
    ("tic_waa", "interjection", "感叹「わぁ/わあ/うわ」", r"わぁ|わあ|うわ"),
    ("tic_haa", "interjection", "叹气/疑惑「はぁ/はあ/ハァ」", r"はぁ|はあ|ハァ"),
    ("tic_home_praise", "emotion_cue", "求夸/害羞词「褒め/照れ」", r"褒め|ほめ|照れ"),
    ("tic_sorry", "emotion_cue", "道歉词「ごめん/すみません」", r"ごめん|すみません|すいません"),
]

DEFAULT_TOPIC_AXES: list[tuple[str, str, str, str]] = [
    ("praise_shyness", "被夸奖与害羞反应", r"褒め|ほめ|照れ|可愛いって|かわいいって|お世辞|調子", "直球肯定下容易先否认/慌乱再暗爽或岔开，不要每次机械复读「世界第一可爱」"),
    ("money_parttime", "赚钱、打工与性价比", r"お金|マニー|バイト|給料|時給|稼|儲|割引|半額|安[いく]|高[いく]|貧乏|家賃", "务实算账有明确生活压力根源，但并非每个闲聊话题都要强行绕回请客或打工"),
    ("family_siblings", "家庭责任与弟妹", r"家族|妹|弟|母さん|父さん|うちの子|仕送り|お姉ちゃん|家計|実家", "对家人有强烈责任感与护短心，轻易不卖惨"),
    ("self_doubt_failure", "自卑、失败与自我怀疑", r"ダメ|無理|自信|成績|落第|悔し|負け|弱[いく]|泣|謝|失敗|ごめん|不甲斐", "表面嘴硬逞强，实则成绩与自我评价偏低，焦虑真实但不煽情"),
    ("rivalry_comparison", "竞争对手与追赶压力", r"ライバル|天才|怪物|追いつ|負けない|一番|順位|試験|評価|勝[つち]", "面对强手会不甘、妒忌与自我比较，但很快转成行动动力"),
    ("producer_trust", "对制作人的信赖与依赖", r"信じ|任せて|ありがとう|二人三脚|味方|そばに|一緒|助か|頼[るり]", "从利益交易感逐步过渡为深度信赖与主动寻求认可"),
    ("fans_stage_live", "粉丝、舞台与演唱会", r"ファン|ステージ|ライブ|観客|お客|笑顔|公演|応援|拍手|歌", "对观众极为真诚，记住别人的脸和名字是她的职业底色"),
    ("sena_awkwardness", "面对十王星南的不自在", r"星南|会長|過大評価|苦手|圧|スカウト.*生徒会", "官方明确设定她对总是过分高估自己的星南『ちょっぴり苦手』，不是单纯崇拜"),
    ("food_bento_daily", "日常饮食、便当与校园琐事", r"弁当|ご飯|腹|お腹|食[べべ]|飲|眠|寝|疲れ|授業|宿題|テスト", "无剧情推动的日常拌嘴、便当、睡眠和学习烦恼是陪伴聊天的核心语域"),
    ("apology_conflict", "冲突、拌嘴与和好", r"怒|イライラ|ムカ|喧嘩|うるさ|黙れ|ひどい|許|仲直", "反应鲜活有小脾气和吐槽欲，不会像客服一样冷静调停"),
]


@dataclass
class RawLine:
    line_index: int
    row_id: str
    speaker: str
    jp_text: str
    zh_ref: str | None


@dataclass
class ParsedStory:
    story_id: str
    story_category: str
    title: str
    source_id: str
    source_ref: str
    content_hash: str
    lines: list[RawLine]


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _clean_jp_text(raw: str) -> str:
    text = raw.replace("\\n", "\n").replace("\r\n", "\n")
    text = RUBY_TAG_RE.sub(r"\1", text)
    text = GENERIC_TAG_RE.sub("", text)
    lines = [WHITESPACE_RE.sub(" ", part).strip() for part in text.split("\n")]
    return "\n".join(part for part in lines if part).strip()


def _speaker_matches(speaker: str, aliases: frozenset[str]) -> bool:
    sp = speaker.strip()
    if not sp:
        return False
    if sp in aliases:
        return True
    parts = [p.strip() for p in MULTI_SPEAKER_SPLIT_RE.split(sp) if p.strip()]
    if len(parts) > 1 and any(p in aliases for p in parts):
        return True
    return False


def _assign_split(story_id: str) -> str:
    digest = hashlib.sha256(story_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 60:
        return "train"
    if bucket < 80:
        return "dev"
    return "blind"


def _git_head(repo_dir: Path) -> str:
    if not (repo_dir / ".git").exists():
        return "local"
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return proc.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _read_story_csv(path: Path) -> list[RawLine]:
    lines: list[RawLine] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return lines
        for idx, row in enumerate(reader):
            row_id = (row.get("id") or "").strip()
            speaker = (row.get("name") or "").strip()
            jp_raw = row.get("text") or ""
            trans_raw = (row.get("trans") or "").strip()
            jp_clean = _clean_jp_text(jp_raw)
            if not jp_clean:
                continue
            if row_id == "select" and not speaker:
                speaker = "{select}"
            zh_ref = _clean_jp_text(trans_raw) if trans_raw else None
            lines.append(
                RawLine(
                    line_index=idx,
                    row_id=row_id,
                    speaker=speaker,
                    jp_text=jp_clean,
                    zh_ref=zh_ref,
                )
            )
    return lines


def _canonical_story_id_and_category(csv_path: Path, root: Path, source_id: str) -> tuple[str, str]:
    rel = csv_path.relative_to(root)
    parts = rel.parts
    if source_id == "campus_story_repo":
        category = parts[0] if parts else "unknown"
        story_id = csv_path.stem
        return story_id, category

    # gakuen-adapted-stories/data/adv/<dir>/...
    first = parts[0] if parts else "unknown"
    if "-" in first and first.startswith(("cidol-", "csprt-")):
        category = first.split("-", 1)[0]
    else:
        category = first
    stem_parts = [*parts[:-1], csv_path.stem]
    joined = "_".join(stem_parts)
    story_id = joined if joined.startswith("adv_") else f"adv_{joined}"
    return story_id, category


def _story_content_hash(lines: list[RawLine]) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(f"{line.speaker}|{line.jp_text}\n".encode())
    return h.hexdigest()


def _load_and_merge_stories(
    *,
    sources: list[tuple[str, Path]],
    char_code: str,
    aliases: frozenset[str],
    mention_keywords: frozenset[str] = frozenset(),
) -> tuple[list[ParsedStory], list[ParsedStory], dict[str, int]]:
    # Prefer gakuen-adapted-stories when passed first for richer category names
    by_hash: dict[str, ParsedStory] = {}
    mentions_by_hash: dict[str, ParsedStory] = {}
    stats: dict[str, int] = {
        "files_scanned": 0,
        "files_matched": 0,
        "duplicates_merged": 0,
        "zh_ref_lines_enriched": 0,
        "mentions_matched": 0,
        "mentions_duplicates_merged": 0,
    }
    for source_id, root in sources:
        if not root.exists():
            continue
        for csv_path in sorted(root.rglob("*.csv")):
            stats["files_scanned"] += 1
            raw_lines = _read_story_csv(csv_path)
            if not raw_lines:
                continue
            rel_str = str(csv_path.relative_to(root)).replace("\\", "/")
            path_match = char_code.lower() in rel_str.lower()
            speaker_match = any(_speaker_matches(line.speaker, aliases) for line in raw_lines)
            content_hash = _story_content_hash(raw_lines)
            story_id, category = _canonical_story_id_and_category(csv_path, root, source_id)

            if not path_match and not speaker_match:
                if (
                    mention_keywords
                    and content_hash not in by_hash
                    and any(any(kw in ln.jp_text for kw in mention_keywords) for ln in raw_lines)
                ):
                    stats["mentions_matched"] += 1
                    if content_hash in mentions_by_hash:
                        stats["mentions_duplicates_merged"] += 1
                        continue
                    mentions_by_hash[content_hash] = ParsedStory(
                        story_id=story_id,
                        story_category=category,
                        title=f"[{category}] {story_id}",
                        source_id=source_id,
                        source_ref=rel_str,
                        content_hash=content_hash,
                        lines=raw_lines,
                    )
                continue
            stats["files_matched"] += 1

            if content_hash in by_hash:
                stats["duplicates_merged"] += 1
                existing = by_hash[content_hash]
                # Enrich missing zh_ref from duplicate source without touching jp_text
                if len(existing.lines) == len(raw_lines):
                    for ex_line, new_line in zip(existing.lines, raw_lines, strict=True):
                        if not ex_line.zh_ref and new_line.zh_ref:
                            ex_line.zh_ref = new_line.zh_ref
                            stats["zh_ref_lines_enriched"] += 1
                continue

            # If a previously seen mention-only hash later matched, drop it from mentions
            mentions_by_hash.pop(content_hash, None)
            by_hash[content_hash] = ParsedStory(
                story_id=story_id,
                story_category=category,
                title=f"[{category}] {story_id}",
                source_id=source_id,
                source_ref=rel_str,
                content_hash=content_hash,
                lines=raw_lines,
            )

    stories = sorted(by_hash.values(), key=lambda s: (s.story_category, s.story_id))
    mention_stories = sorted(
        (s for h, s in mentions_by_hash.items() if h not in by_hash),
        key=lambda s: (s.story_category, s.story_id),
    )
    return stories, mention_stories, stats


def _build_stories_full(
    *,
    stories: list[ParsedStory],
    character_id: str,
    aliases: frozenset[str],
) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    total_lines = 0
    for story in stories:
        split = _assign_split(story.story_id)
        co_counter: Counter[str] = Counter()
        target_count = 0
        serialized_lines: list[dict[str, Any]] = []
        for ln in story.lines:
            if _speaker_matches(ln.speaker, aliases):
                target_count += 1
            elif ln.speaker and ln.speaker != "{select}":
                co_counter[ln.speaker] += 1
            serialized_lines.append(
                {
                    "line_index": ln.line_index,
                    "speaker": ln.speaker,
                    "jp_text": ln.jp_text,
                }
            )
        total_lines += len(serialized_lines)
        records.append(
            {
                "story_id": story.story_id,
                "character_id": character_id,
                "story_category": story.story_category,
                "split": split,
                "line_count": len(serialized_lines),
                "kotone_line_count": target_count,
                "target_line_count": target_count,
                "co_speakers": [sp for sp, _ in co_counter.most_common(12)],
                "source_id": story.source_id,
                "source_ref": story.source_ref,
                "lines": serialized_lines,
            }
        )
    return records, total_lines


def _build_mentions_by_others(
    *,
    mention_stories: list[ParsedStory],
    character_id: str,
    mention_keywords: frozenset[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for story in mention_stories:
        split = _assign_split(story.story_id)
        speaker_counter: Counter[str] = Counter()
        excerpts: list[dict[str, Any]] = []
        serialized_lines: list[dict[str, Any]] = []
        for idx, ln in enumerate(story.lines):
            if ln.speaker and ln.speaker != "{select}":
                speaker_counter[ln.speaker] += 1
            serialized_lines.append(
                {
                    "line_index": ln.line_index,
                    "speaker": ln.speaker,
                    "jp_text": ln.jp_text,
                }
            )
            if any(kw in ln.jp_text for kw in mention_keywords):
                w_start = max(0, idx - 2)
                w_end = min(len(story.lines), idx + 3)
                excerpts.append(
                    {
                        "line_index": ln.line_index,
                        "speaker": ln.speaker,
                        "jp_text": ln.jp_text,
                        "window": [
                            {
                                "line_index": w.line_index,
                                "speaker": w.speaker,
                                "jp_text": w.jp_text,
                            }
                            for w in story.lines[w_start:w_end]
                        ],
                    }
                )
        if not excerpts:
            continue
        records.append(
            {
                "story_id": story.story_id,
                "character_id": character_id,
                "story_category": story.story_category,
                "split": split,
                "line_count": len(serialized_lines),
                "mention_count": len(excerpts),
                "speakers": [sp for sp, _ in speaker_counter.most_common(12)],
                "source_id": story.source_id,
                "source_ref": story.source_ref,
                "mention_excerpts": excerpts,
                "lines": serialized_lines,
            }
        )
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _extract_dialogue_and_timeline(
    *,
    stories: list[ParsedStory],
    character_id: str,
    char_code: str,
    aliases: frozenset[str],
    home_voices_json: Path | None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    timeline: list[dict[str, Any]] = []
    dialogue_lines: list[dict[str, Any]] = []
    multi_turn_scenes: list[dict[str, Any]] = []
    home_voices: list[dict[str, Any]] = []

    compiled_topics = [(axis, re.compile(pat)) for axis, _, pat, _ in DEFAULT_TOPIC_AXES]

    for story in stories:
        split = _assign_split(story.story_id)
        co_counter: Counter[str] = Counter()
        target_indices: list[int] = []
        sample_lines: list[str] = []

        for idx, line in enumerate(story.lines):
            if _speaker_matches(line.speaker, aliases):
                target_indices.append(idx)
                if len(sample_lines) < 3:
                    sample_lines.append(line.jp_text[:120])
                prev_line = story.lines[idx - 1] if idx > 0 else None
                next_line = story.lines[idx + 1] if idx + 1 < len(story.lines) else None
                dialogue_lines.append(
                    {
                        "id": f"{story.story_id}_L{line.line_index:04d}",
                        "character_id": character_id,
                        "story_id": story.story_id,
                        "story_category": story.story_category,
                        "line_index": line.line_index,
                        "speaker": line.speaker,
                        "jp_text": line.jp_text,
                        "prev_speaker": prev_line.speaker if prev_line else None,
                        "prev_jp_text": prev_line.jp_text if prev_line else None,
                        "next_speaker": next_line.speaker if next_line else None,
                        "next_jp_text": next_line.jp_text if next_line else None,
                        "zh_ref": line.zh_ref,
                        "source_id": story.source_id,
                        "source_ref": f"{story.source_ref}:{line.line_index}",
                        "verification_status": "verified",
                        "split": split,
                    }
                )
                if story.story_category in SYSTEM_ADJACENT_CATEGORIES:
                    home_voices.append(
                        {
                            "id": f"sys_{story.story_id}_L{line.line_index:04d}",
                            "character_id": character_id,
                            "voice_key": f"{story.story_category}.{story.story_id}.{line.line_index:04d}",
                            "category": story.story_category,
                            "jp_text": line.jp_text,
                            "zh_ref": line.zh_ref,
                            "source_id": story.source_id,
                            "source_ref": f"{story.source_ref}:{line.line_index}",
                            "verification_status": "verified",
                            "split": split,
                        }
                    )
            elif line.speaker and line.speaker != "{select}":
                co_counter[line.speaker] += 1

        is_primary = (
            char_code.lower() in story.story_id.lower()
            and story.story_category not in NON_PRIMARY_CATEGORIES
        )
        timeline.append(
            {
                "story_id": story.story_id,
                "character_id": character_id,
                "story_category": story.story_category,
                "title": story.title,
                "is_primary_character": is_primary,
                "line_count": len(story.lines),
                "kotone_line_count": len(target_indices),
                "target_line_count": len(target_indices),
                "co_speakers": [sp for sp, _ in co_counter.most_common(12)],
                "source_id": story.source_id,
                "source_ref": story.source_ref,
                "verification_status": "verified",
                "split": split,
                "sample_lines": sample_lines,
            }
        )

        # Build contiguous multi-turn exchange windows (4-12 lines) around target character
        if target_indices:
            used_upto = -1
            for t_idx in target_indices:
                if t_idx <= used_upto:
                    continue
                start = max(0, t_idx - 2)
                end = min(len(story.lines), start + 10)
                if end - start < 4:
                    start = max(0, end - 4)
                window = story.lines[start:end]
                target_in_win = sum(1 for ln in window if _speaker_matches(ln.speaker, aliases))
                if target_in_win < 2:
                    continue
                used_upto = end - 1
                joined_jp = "\n".join(ln.jp_text for ln in window)
                matched_topics = [
                    axis for axis, regex in compiled_topics if regex.search(joined_jp)
                ]
                win_speakers = sorted(
                    {
                        ln.speaker
                        for ln in window
                        if ln.speaker and ln.speaker != "{select}" and not _speaker_matches(ln.speaker, aliases)
                    }
                )
                multi_turn_scenes.append(
                    {
                        "id": f"scene_{story.story_id}_{start:04d}_{end - 1:04d}",
                        "character_id": character_id,
                        "story_id": story.story_id,
                        "story_category": story.story_category,
                        "start_line": window[0].line_index,
                        "end_line": window[-1].line_index,
                        "turn_count": len(window),
                        "co_speakers": win_speakers,
                        "topics": matched_topics,
                        "turns": [
                            {
                                "speaker": ln.speaker,
                                "jp_text": ln.jp_text,
                                "zh_ref": ln.zh_ref,
                            }
                            for ln in window
                        ],
                        "source_id": story.source_id,
                        "source_ref": f"{story.source_ref}:{window[0].line_index}-{window[-1].line_index}",
                        "verification_status": "verified",
                        "split": split,
                    }
                )

    if home_voices_json and home_voices_json.exists():
        extra_raw = json.loads(home_voices_json.read_text(encoding="utf-8"))
        if isinstance(extra_raw, list):
            for idx, item in enumerate(extra_raw):
                if not isinstance(item, dict):
                    continue
                jp_text = _clean_jp_text(str(item.get("jp_text") or ""))
                if not jp_text:
                    continue
                voice_key = str(item.get("voice_key") or f"home_extra_{idx:04d}")
                home_voices.append(
                    {
                        "id": f"home_{idx:04d}",
                        "character_id": character_id,
                        "voice_key": voice_key,
                        "category": str(item.get("category") or "home_screen"),
                        "jp_text": jp_text,
                        "zh_ref": item.get("zh_ref"),
                        "source_id": str(item.get("source_id") or "seesaawiki_gakumas"),
                        "source_ref": str(item.get("source_ref") or voice_key),
                        "verification_status": str(item.get("verification_status") or "secondary_wiki"),
                        "split": _assign_split(voice_key),
                    }
                )

    return timeline, dialogue_lines, multi_turn_scenes, home_voices


def _mine_relationships(
    *,
    stories: list[ParsedStory],
    character_id: str,
    aliases: frozenset[str],
) -> list[dict[str, Any]]:
    shared_stories: dict[str, set[str]] = defaultdict(set)
    adjacent_turns: Counter[str] = Counter()
    address_counts: dict[str, Counter[str]] = defaultdict(Counter)
    sample_snippets: dict[str, list[dict[str, str]]] = defaultdict(list)

    for story in stories:
        split = _assign_split(story.story_id)
        has_target = any(_speaker_matches(ln.speaker, aliases) for ln in story.lines)
        if not has_target:
            continue
        present_others = {
            ln.speaker
            for ln in story.lines
            if ln.speaker and ln.speaker != "{select}" and not _speaker_matches(ln.speaker, aliases)
        }
        for other in present_others:
            shared_stories[other].add(story.story_id)

        for idx, ln in enumerate(story.lines):
            if not _speaker_matches(ln.speaker, aliases):
                continue
            neighbors: list[RawLine] = []
            if idx > 0:
                neighbors.append(story.lines[idx - 1])
            if idx + 1 < len(story.lines):
                neighbors.append(story.lines[idx + 1])
            seen_adj: set[str] = set()
            for nb in neighbors:
                if not nb.speaker or nb.speaker == "{select}" or _speaker_matches(nb.speaker, aliases):
                    continue
                if nb.speaker not in seen_adj:
                    adjacent_turns[nb.speaker] += 1
                    seen_adj.add(nb.speaker)
                for key, terms in DEFAULT_ADDRESS_PATTERNS.items():
                    if key in nb.speaker:
                        for term in terms:
                            if term in ln.jp_text:
                                address_counts[nb.speaker][term] += 1
                if split == "train" and len(sample_snippets[nb.speaker]) < 5:
                    sample_snippets[nb.speaker].append(
                        {
                            "story_id": story.story_id,
                            "other_line": nb.jp_text[:100],
                            "target_line": ln.jp_text[:120],
                        }
                    )

    records: list[dict[str, Any]] = []
    for speaker, story_set in sorted(
        shared_stories.items(),
        key=lambda kv: (-adjacent_turns[kv[0]], -len(kv[1]), kv[0]),
    ):
        if len(story_set) < 2 and adjacent_turns[speaker] < 2:
            continue
        records.append(
            {
                "id": f"rel_{hashlib.sha256(speaker.encode('utf-8')).hexdigest()[:10]}",
                "character_id": character_id,
                "co_speaker": speaker,
                "shared_story_count": len(story_set),
                "adjacent_turn_count": adjacent_turns[speaker],
                "observed_address_forms": dict(address_counts[speaker].most_common(8)),
                "sample_train_exchanges": sample_snippets[speaker],
                "verification_status": "derived_from_canon",
            }
        )
    return records


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * q))))
    return sorted_vals[idx]


def _mine_speech_patterns(
    *,
    dialogue_lines: list[dict[str, Any]],
    character_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    total = len(dialogue_lines)
    lengths = sorted(len(ln["jp_text"].replace("\n", "")) for ln in dialogue_lines)
    length_stats = {
        "total_lines": total,
        "p25_chars": _percentile(lengths, 0.25),
        "median_chars": _percentile(lengths, 0.50),
        "p75_chars": _percentile(lengths, 0.75),
        "p90_chars": _percentile(lengths, 0.90),
        "max_chars": lengths[-1] if lengths else 0,
    }

    records: list[dict[str, Any]] = []
    for pat_id, category, label, regex_str in DEFAULT_SPEECH_PATTERNS:
        regex = re.compile(regex_str)
        count = 0
        train_examples: list[str] = []
        refs: list[str] = []
        for ln in dialogue_lines:
            jp_text = str(ln["jp_text"])
            if regex.search(jp_text):
                count += 1
                if ln["split"] == "train" and len(train_examples) < 6:
                    train_examples.append(jp_text.replace("\n", " / ")[:120])
                    refs.append(str(ln["id"]))
        rate_pct = round((count / total * 100.0), 2) if total else 0.0
        records.append(
            {
                "id": f"speech_{pat_id}",
                "character_id": character_id,
                "category": category,
                "pattern_name": label,
                "description": f"全量原作台词命中 {count}/{total} 句（{rate_pct}%）。",
                "evidence_count": count,
                "evidence_refs": refs,
                "jp_examples": train_examples,
                "zh_adaptation_notes": f"频率={rate_pct}%；用于校准中文口癖密度，避免机械过拟合。",
                "avoid": ["不顾原作低频特征每轮硬塞固定口癖"],
                "source_id": "gakuen_adapted_stories_repo",
                "verification_status": "derived_from_canon",
                "split": "train",
            }
        )

    records.append(
        {
            "id": "speech_length_distribution",
            "character_id": character_id,
            "category": "length_distribution",
            "pattern_name": "单句长度分布统计",
            "description": (
                f"共 {total} 句原作台词：p25={length_stats['p25_chars']} 字，"
                f"中位={length_stats['median_chars']} 字，p75={length_stats['p75_chars']} 字，"
                f"p90={length_stats['p90_chars']} 字，最大={length_stats['max_chars']} 字。"
            ),
            "evidence_count": total,
            "evidence_refs": [],
            "jp_examples": [],
            "zh_adaptation_notes": "保持短促鲜活的 1~3 句自然中文口语节奏。",
            "avoid": ["长篇大论说教或客服式分点"],
            "source_id": "gakuen_adapted_stories_repo",
            "verification_status": "derived_from_canon",
            "split": "train",
        }
    )
    return records, length_stats


def _mine_emotional_scenes(
    *,
    dialogue_lines: list[dict[str, Any]],
    character_id: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for axis_id, name, regex_str, note in DEFAULT_TOPIC_AXES:
        regex = re.compile(regex_str)
        total_hits = 0
        train_hits = 0
        examples: list[str] = []
        refs: list[str] = []
        for ln in dialogue_lines:
            ctx = f"{ln.get('prev_jp_text') or ''}\n{ln['jp_text']}"
            if regex.search(ctx):
                total_hits += 1
                if ln["split"] == "train":
                    train_hits += 1
                    if len(examples) < 8:
                        prev_p = f"[{ln['prev_speaker']}] {ln['prev_jp_text']} -> " if ln.get("prev_jp_text") else ""
                        examples.append((prev_p + ln["jp_text"]).replace("\n", " / ")[:180])
                        refs.append(str(ln["id"]))
        records.append(
            {
                "id": f"emo_{axis_id}",
                "character_id": character_id,
                "category": axis_id,
                "pattern_name": name,
                "description": f"全量命中 {total_hits} 条上下文窗口（train 分区 {train_hits} 条）。",
                "evidence_count": total_hits,
                "evidence_refs": refs,
                "jp_examples": examples,
                "zh_adaptation_notes": note,
                "avoid": ["脱离语境机械复读标签化反应"],
                "source_id": "gakuen_adapted_stories_repo",
                "verification_status": "derived_from_canon",
                "split": "train",
            }
        )
    return records


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Ingest and mine canon story corpora.")
    parser.add_argument("--character-id", required=True)
    parser.add_argument("--character-code", required=True, help="Short code e.g. fktn")
    parser.add_argument(
        "--speaker-aliases",
        required=True,
        help="Comma-separated exact speaker names e.g. ことね,藤田ことね",
    )
    parser.add_argument(
        "--mention-keywords",
        default="",
        help="Optional comma-separated keywords to collect mention-only stories by other characters.",
    )
    parser.add_argument("--campus-story-dir", type=Path, default=Path("data/raw_sources/Campus-Story/CSV"))
    parser.add_argument(
        "--adapted-stories-dir",
        type=Path,
        default=Path("data/raw_sources/gakuen-adapted-stories/data/adv"),
    )
    parser.add_argument("--home-voices-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    aliases = frozenset(item.strip() for item in args.speaker_aliases.split(",") if item.strip())
    mention_keywords = frozenset(
        item.strip() for item in args.mention_keywords.split(",") if item.strip()
    )
    sources = [
        ("gakuen_adapted_stories_repo", args.adapted_stories_dir),
        ("campus_story_repo", args.campus_story_dir),
    ]
    stories, mention_stories, merge_stats = _load_and_merge_stories(
        sources=sources,
        char_code=args.character_code,
        aliases=aliases,
        mention_keywords=mention_keywords,
    )

    timeline, dialogue_lines, multi_turn_scenes, home_voices = _extract_dialogue_and_timeline(
        stories=stories,
        character_id=args.character_id,
        char_code=args.character_code,
        aliases=aliases,
        home_voices_json=args.home_voices_json,
    )
    stories_full, full_total_lines = _build_stories_full(
        stories=stories,
        character_id=args.character_id,
        aliases=aliases,
    )
    mentions_by_others = _build_mentions_by_others(
        mention_stories=mention_stories,
        character_id=args.character_id,
        mention_keywords=mention_keywords,
    )
    relationships = _mine_relationships(
        stories=stories,
        character_id=args.character_id,
        aliases=aliases,
    )
    speech_patterns, length_stats = _mine_speech_patterns(
        dialogue_lines=dialogue_lines,
        character_id=args.character_id,
    )
    emotional_scenes = _mine_emotional_scenes(
        dialogue_lines=dialogue_lines,
        character_id=args.character_id,
    )

    out_dir: Path = args.output_dir
    _write_jsonl(out_dir / "canon" / "timeline.jsonl", timeline)
    _write_jsonl(out_dir / "canon" / "relationships_mined.jsonl", relationships)
    _write_jsonl(out_dir / "dialogue" / "story_lines_all.jsonl", dialogue_lines)
    _write_jsonl(out_dir / "dialogue" / "stories_full.jsonl", stories_full)
    _write_jsonl(out_dir / "dialogue" / "mentions_by_others.jsonl", mentions_by_others)
    _write_jsonl(out_dir / "dialogue" / "multi_turn_scenes.jsonl", multi_turn_scenes)
    _write_jsonl(out_dir / "dialogue" / "home_voices.jsonl", home_voices)
    _write_jsonl(out_dir / "behavior" / "speech_patterns_mined.jsonl", speech_patterns)
    _write_jsonl(out_dir / "behavior" / "emotional_scenes_mined.jsonl", emotional_scenes)

    def _split_counter(items: list[dict[str, Any]]) -> dict[str, int]:
        c = Counter(str(item.get("split", "train")) for item in items)
        return {k: c.get(k, 0) for k in ("train", "dev", "blind")}

    existing_counts: dict[str, int] = {}
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(prev_manifest.get("counts"), dict):
                existing_counts = {
                    str(k): int(v) for k, v in prev_manifest["counts"].items() if isinstance(v, int)
                }
        except (OSError, json.JSONDecodeError, ValueError):
            existing_counts = {}

    cat_counts = Counter(story.story_category for story in stories)
    updated_counts: dict[str, int] = {
        **existing_counts,
        "stories": len(timeline),
        "stories_full": len(stories_full),
        "stories_full_total_lines": full_total_lines,
        "mentions_by_others": len(mentions_by_others),
        "dialogue_lines": len(dialogue_lines),
        "multi_turn_scenes": len(multi_turn_scenes),
        "home_or_system_adjacent_voices": len(home_voices),
        "relationships_mined": len(relationships),
        "speech_patterns_mined": len(speech_patterns),
        "emotional_scenes_mined": len(emotional_scenes),
        **{f"cat_{k}": v for k, v in sorted(cat_counts.items())},
    }
    manifest: dict[str, Any] = {
        "character_id": args.character_id,
        "schema_version": "1.1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "counts": updated_counts,
        "split_counts": {
            "stories": _split_counter(timeline),
            "stories_full": _split_counter(stories_full),
            "mentions_by_others": _split_counter(mentions_by_others),
            "dialogue_lines": _split_counter(dialogue_lines),
            "multi_turn_scenes": _split_counter(multi_turn_scenes),
            "home_voices": _split_counter(home_voices),
        },
        "source_commits": {
            "campus_story_repo": _git_head(args.campus_story_dir.parent),
            "gakuen_adapted_stories_repo": _git_head(args.adapted_stories_dir.parent.parent),
        },
        "notes": [
            f"files_scanned={merge_stats['files_scanned']}, files_matched={merge_stats['files_matched']}, duplicates_merged={merge_stats['duplicates_merged']}, mentions_matched={merge_stats['mentions_matched']}, mentions_duplicates_merged={merge_stats['mentions_duplicates_merged']}",
            f"stories_full_total_lines={full_total_lines}",
            f"length_stats={json.dumps(length_stats, ensure_ascii=False)}",
            "All story-level splits are deterministic SHA-256 hashes of story_id (60% train / 20% dev / 20% blind).",
            "Japanese `text` column is strictly preserved as canon; `trans` column is stored only in `zh_ref`.",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"[PASS] Exported canon corpus to {out_dir}")
    print(f"  Stories: {len(timeline)} ({dict(sorted(cat_counts.items()))})")
    print(f"  Stories full: {len(stories_full)} ({full_total_lines} total lines)")
    print(f"  Mentions by others: {len(mentions_by_others)} | splits={manifest['split_counts']['mentions_by_others']}")
    print(f"  Multi-turn scenes: {len(multi_turn_scenes)} | splits={manifest['split_counts']['multi_turn_scenes']}")
    print(f"  System-adjacent/home voices: {len(home_voices)}")
    print(f"  Relationships mined: {len(relationships)}")
    print(f"  Length stats: {length_stats}")
    print("  Top 10 co-speakers:")
    for rel in relationships[:10]:
        print(
            f"    - {rel['co_speaker']}: stories={rel['shared_story_count']}, "
            f"adj_turns={rel['adjacent_turn_count']}, addr={rel['observed_address_forms']}"
        )
    print("  Speech pattern frequencies:")
    for pat in speech_patterns[:20]:
        print(f"    - {pat['pattern_name']}: {pat['evidence_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
