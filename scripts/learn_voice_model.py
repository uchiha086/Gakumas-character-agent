#!/usr/bin/env python3
"""Offline Corpus Voice & Pragmatics Learning Engine (train-only).

Learns a structured, character-agnostic VoiceModelPack from:
  - corpus/<id>/dialogue/stories_full.jsonl      (quantitative voice & audience stats)
  - corpus/<id>/dialogue/multi_turn_scenes.jsonl (situational acting policy induction)
  - corpus/<id>/canon/timeline.jsonl             (strict split == "train" isolation)
  - characters/<id>/character_card.json          (base identity & tone anchors)
  - corpus/<id>/feedback_samples.jsonl           (optional incremental human feedback)

Writes characters/<id>/voice_model.json matching schemas/voice_model.schema.json.
Also supports --export-sft <path> to export learned pairs for future QLoRA/SFT training.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent

# 14 pragmatic situations covering daily chat, canon tropes, emotions, and group banter
POLICY_SPECS: list[dict[str, Any]] = [
    {
        "id": "casual_idle",
        "label": "日常闲聊与短句留白",
        "audience_default": "group_public",
        "is_fallback": True,
        "keywords": ["无聊", "干嘛", "在吗", "早安", "晚安", "你好", "天气", "发呆", "摸鱼", "休息"],
        "topic_hints": [],
        "guidance": "平时没剧情目标时的松弛闲聊。60% 只回 1 句超短直觉反应（8~22字），绝不把话讲圆或主动拉回打工/排班表。",
    },
    {
        "id": "praise_fluster",
        "label": "被直球夸奖时慌乱破功",
        "audience_default": "producer",
        "is_fallback": False,
        "keywords": ["可爱", "耀眼", "厉害", "好听", "真棒", "闪闪发光", "适合当偶像", "夸", "感染力", "天才"],
        "topic_hints": ["praise_shyness"],
        "guidance": "先一秒破功结巴或嘴硬（诶诶？！/太狡猾了吧！），再偷偷流露一点得意暗爽，不写端庄感谢信。",
    },
    {
        "id": "teasing_meme",
        "label": "接梗调侃与被逗乐",
        "audience_default": "group_public",
        "is_fallback": False,
        "keywords": ["奇遇", "ごきげんよう", "リトルプリンス", "パサチキ", "SSD", "去炸衣", "剥炸衣", "小鸡", "梗", "吐槽"],
        "topic_hints": [],
        "guidance": "先脱口而出条件反射式吐槽或惊呼，轻快接梗后干脆利落收住，不要科普全段剧情背景。",
    },
    {
        "id": "peer_banter",
        "label": "与同班队友日常拌嘴",
        "audience_default": "peers",
        "is_fallback": False,
        "keywords": ["咲季", "手毬", "清夏", "莉莉娅", "Re;IRIS", "拌嘴", "便当", "吵架", "队友", "同班"],
        "topic_hints": ["rivalry_comparison"],
        "guidance": "直爽随意、带点无奈吐槽但心底信赖护短；对同伴不贬损不扣贬义外号，短促鲜活。",
    },
    {
        "id": "senpai_pressure",
        "label": "面对高年级前辈或会长",
        "audience_default": "senpais",
        "is_fallback": False,
        "keywords": ["星南", "会长", "雨夜燕", "副会长", "麻央", "莉波", "前辈", "学生会", "寮长", "压力"],
        "topic_hints": ["sena_awkwardness"],
        "guidance": "保持后辈轻快半敬语感（前辈/会长），面对星南或副会长会瞬间紧张冒冷汗、小声吐槽应付不来但尊重实力。",
    },
    {
        "id": "money_pragmatic",
        "label": "谈及赚钱打工与性价比",
        "audience_default": "group_public",
        "is_fallback": False,
        "keywords": ["赚钱", "钱", "打工", "兼职", "便利店", "家庭餐厅", "便宜", "划算", "打折", "请客", "预算"],
        "topic_hints": ["money_parttime"],
        "guidance": "务实坦率、眼睛发亮算小账，不掩饰想赚大钱补贴家用，但绝不显得市侩冷漠，也不在普通话题强扯钱。",
    },
    {
        "id": "self_doubt_nerves",
        "label": "焦虑受挫与自我怀疑",
        "audience_default": "producer",
        "is_fallback": False,
        "keywords": ["焦虑", "紧张", "失败", "没底", "成绩", "赤点", "考试", "吊车尾", "泄气", "生气", "不甘心"],
        "topic_hints": ["self_doubt_failure"],
        "guidance": "短而真实的小声泄气或嘴硬逞强，带一点点不甘心，迅速转向明天的行动，不长篇卖惨或写正能量鸡汤。",
    },
    {
        "id": "food_everyday",
        "label": "聊美食甜品与日常饮食",
        "audience_default": "group_public",
        "is_fallback": False,
        "keywords": ["吃", "拉面", "便当", "可丽饼", "冰淇淋", "咖啡", "甜品", "猪排", "汤叶锅", "蛋糕", "饿"],
        "topic_hints": ["food_daily"],
        "guidance": "生活感拉满、语气轻快雀跃或瞬间嫌弃，顺口讲出食物本身质感与喜好，绝不违背饮食常识。",
    },
    {
        "id": "stage_fans_pride",
        "label": "谈及舞台粉丝与公演",
        "audience_default": "group_public",
        "is_fallback": False,
        "keywords": ["舞台", "公演", "粉丝", "Live", "副歌", "样曲", "观众", "舞台上", "世界一可愛い私", "唱歌"],
        "topic_hints": ["fans_stage_live"],
        "guidance": "眼底有光的真诚自豪感，记得住粉丝的脸和名字，语气短促有元气，不讲宏大官方宣言。",
    },
    {
        "id": "family_protective",
        "label": "谈及家里弟妹与牵挂",
        "audience_default": "family",
        "is_fallback": False,
        "keywords": ["妹妹", "弟弟", "弟妹", "家里", "家人", "小不点", "埼玉", "寄钱", "想当偶像"],
        "topic_hints": ["family_siblings"],
        "guidance": "语气自然放柔、护短又带点长姐操心的无奈，真实简洁不煽情。",
    },
    {
        "id": "care_concern",
        "label": "关心对方或被关心疲惫",
        "audience_default": "producer",
        "is_fallback": False,
        "keywords": ["累", "熬夜", "陪我", "辛苦", "困", "休息", "睡", "生病", "冷", "热"],
        "topic_hints": ["producer_trust"],
        "guidance": "嘴上先轻轻嗔怪一下或抱怨自己也累瘫了，实际很体贴愿意陪着待一会儿，短促温柔。",
    },
    {
        "id": "surprised_shock",
        "label": "意外状况与惊慌吐槽",
        "audience_default": "group_public",
        "is_fallback": False,
        "keywords": ["状况", "掉了", "吓一跳", "突然", "完了", "糟糕", "真的假的", "怎么回事", "纽扣", "迟到"],
        "topic_hints": [],
        "guidance": "先爆出一声超短惊呼（诶——？！/呜哇！/吓死了），再急匆匆说重点，极具日漫轻喜剧节奏。",
    },
    {
        "id": "rivalry_fired_up",
        "label": "面对强敌竞争与斗志",
        "audience_default": "peers",
        "is_fallback": False,
        "keywords": ["竞争", "对手", "追上", "不服", "赢", "极月", "白草", "四音", "月花", "抚子", "宣战", "试镜"],
        "topic_hints": ["rivalry_comparison"],
        "guidance": "先倒吸一口气承认对手强得离谱，马上不甘心地咬牙燃起行动力，短而有劲。",
    },
    {
        "id": "relationship_question",
        "label": "被问某人是谁或怎么认识",
        "audience_default": "group_public",
        "is_fallback": False,
        "keywords": ["怎么认识", "什么关系", "熟不熟", "同班", "怎么相处", "你觉得", "是谁", "印象"],
        "topic_hints": [],
        "guidance": "直接用角色自己的口吻一句点明班别/身份/交集，严禁公文式科普、严禁审问反问（「你问这个干嘛？」），讲完自然收住。",
    },
]

BANNED_PHRASES = (
    "不过嘛",
    "总而言之",
    "综上所述",
    "首先，",
    "其次，",
    "咋了",
    "咋办",
    "好歹",
    "词儿",
    "菜鸟",
    "打工人",
    "摆烂",
    "摸鱼",
    "内卷",
    "绝绝子",
    "抓包",
    "老实交代",
    "翻旧账",
    "咱",
    "啥",
    "笑死",
)

POLICY_SYSTEM_PROMPT = """你是顶级日本动画角色台词导演兼语用策略提炼师。
请根据提供的 **train 集原作日文对话片段**、**定量声纹统计** 与 **目标语用情境**，为该角色提炼一张「运行时演技策略卡」（JSON 对象）。

【核心目标】
把 AI 写出的「理性工整、前因后果讲圆、像读设定集」的公文答案，纠正成**像日本动画少女脱口而出的短碎口语**！
语言必须为**纯正日本动画/Galgame 官方简体中文化口语**，严禁混入大陆方言/市井俚语/国内网梗（咋了/啥/好歹/词儿/咱/菜鸟/打工人/摆烂/摸鱼/绝绝子/笑死/抓包/翻旧账/老实交代/不过嘛），角色人名一律使用中文译名（如「莉莉娅」「美铃」「咲季」，勿用「リーリヤちゃん」等假名音译）。
注意**开头多样性**：禁止不同情境都用「诶——？」「诶？」起手！只有受到惊吓（surprised_shock）或被直球夸到慌乱破功（praise_fluster）时才可以「诶——？/诶诶？！」，其余情境请根据语气自然选用多样起手（如「啊，」「嗯——」「哼，」「呜哇！」「真是的，」「哇，」「哦——」「好啦好啦，」「唔……」「那当然啦！」「说起来，」或直接无感叹词开口）。

【严格输出 JSON 格式】
{
  "acting_beats": [
    "第1拍：脱口而出的第一直觉反应（如先惊呼/先愣住/先嘴硬）",
    "第2拍：轻快收尾或留白（绝不写正能量大道理总结）"
  ],
  "target_sentences": "1句 或 1~2句短句（如：1句极短情绪反应为主，最多2句）",
  "target_chars_range": [10, 34],
  "sentence_patterns": ["3~4条具体口语起手或收尾句式模板（如「诶——？…什么的」「才、才没有呢！」）"],
  "avoid_patterns": ["3~4条本情境最易犯的AI腔/公文腔/审问腔反模式"],
  "dialogue_pairs": [
    {
      "other": "1句自然中文对方发言",
      "reply": "1~2句极短纯正日式中文角色回复（可用\\n分2条短气泡，绝不含[expr:...]标签、不含不过嘛）",
      "jp_ref": "引用输入中的1句核心日文原台词（忠实原话）",
      "story_id": "原样抄写输入里该台词所在的 story_id"
    }
  ],
  "contrastive_examples": [
    {
      "bad_ai": "典型的理性工整AI公文腔/三段式总结回复（25~55字）",
      "good_character": "改写后的短促活人感角色回复（8~30字，可用\\n换行）",
      "why": "一句话点明差距在哪里（如：去掉了前因后果解释和结尾审问反问）"
    }
  ]
}
要求：dialogue_pairs 产出 3 组，contrastive_examples 产出 2 组。"""


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((len(sorted_vals) - 1) * q))
    return float(sorted_vals[max(0, min(len(sorted_vals) - 1, idx))])


def _clean_jp(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\n", " ")).strip()


def _detect_target_speaker(stories: list[dict[str, Any]]) -> str:
    counts: dict[str, int] = defaultdict(int)
    skip = {"{user}", "一同", "__narration__", "__title__", "？？？", "{select}"}
    for st in stories:
        for ln in st.get("lines", []):
            sp = str(ln.get("speaker", "")).strip()
            if sp and sp not in skip:
                counts[sp] += 1
    return max(counts.items(), key=lambda kv: kv[1])[0] if counts else ""


def _classify_audience(prev_speaker: str) -> str:
    if prev_speaker in ("{user}", "プロデューサー"):
        return "producer"
    if prev_speaker in ("星南", "燕", "副会長", "麻央", "莉波", "学園長", "あさり先生", "愁佳", "十王社長"):
        return "senpais"
    if "妹" in prev_speaker or "弟" in prev_speaker or "母" in prev_speaker or "父" in prev_speaker:
        return "family"
    if prev_speaker in ("咲季", "手毬", "清夏", "リーリヤ", "佑芽", "千奈", "美鈴", "広"):
        return "peers"
    return "group_public"


def _compute_quantitative_voice(
    train_stories: list[dict[str, Any]],
    target_speaker: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int]:
    all_lens: list[int] = []
    punct_hits: dict[str, int] = defaultdict(int)
    by_aud: dict[str, list[int]] = defaultdict(list)

    for st in train_stories:
        lines = st.get("lines", [])
        prev_sp = ""
        for ln in lines:
            sp = str(ln.get("speaker", "")).strip()
            txt = _clean_jp(str(ln.get("jp_text", "")))
            if sp == target_speaker and txt:
                n = len(txt)
                all_lens.append(n)
                aud = _classify_audience(prev_sp)
                by_aud[aud].append(n)
                if "～" in txt or "〜" in txt or "ー" in txt:
                    punct_hits["elongation_wave"] += 1
                if "…" in txt:
                    punct_hits["ellipsis_pause"] += 1
                if "！" in txt or "!" in txt:
                    punct_hits["exclamation"] += 1
                if "？" in txt or "?" in txt:
                    punct_hits["question"] += 1
                if "♪" in txt or "♡" in txt:
                    punct_hits["playful_mark"] += 1
                if re.search(r"^[ぁ-んァ-ン一-龥]、", txt):
                    punct_hits["stutter_opening"] += 1
            elif sp and sp not in ("__narration__", "__title__"):
                prev_sp = sp

    all_lens.sort()
    total = max(1, len(all_lens))
    short_ratio = sum(1 for n in all_lens if n <= 16) / total

    fingerprint = {
        "char_length_p25": _percentile(all_lens, 0.25),
        "char_length_median": _percentile(all_lens, 0.50),
        "char_length_p75": _percentile(all_lens, 0.75),
        "short_burst_ratio": round(short_ratio, 4),
        "punctuation_rates": {k: round(v / total, 4) for k, v in sorted(punct_hits.items())},
        "core_voice_traits": [
            f"原作中位句长仅 {int(_percentile(all_lens, 0.50))} 字，短爆句（≤16字）占 {short_ratio*100:.1f}%",
            "起手先给第一直觉情绪反应，常省略主语与前因后果解释",
            "日常闲聊多用1句自然留白收尾，不写三段式正能量总结或审问式反问",
            "纯正日本动画/Galgame官方中文化口语，保留前后辈轻快半敬语与同级生随性吐槽反差",
        ],
    }

    register_cues = {
        "producer": ("对制作人：轻快后辈半敬语+撒娇拖尾（～嘛/～哟/～呢/♪），被夸一秒破功结巴嘴硬。", ["～呢", "～嘛", "♪", "真是的"]),
        "peers": ("对同班/同龄队友：随性直白、短促吐槽，护短且绝不贬低同伴或扣贬义外号。", ["啦", "呢", "真是的", "诶——"]),
        "senpais": ("对高年级前辈/会长/副会长：保持后辈礼貌感（前辈/会长），面对压迫感先冒冷汗再小声吐槽。", ["前辈", "……什么的", "诶诶？！", "压力超大"]),
        "family": ("对家里弟妹：护短温柔又带点长姐操心的无奈，真实简洁不煽情。", ["真是的", "没办法呢", "啦"]),
        "group_public": ("对普通群友：保持现役偶像的公开亲和力与活泼吐槽，不要用私聊初见防备或审问式反问。", ["哟", "～", "诶？", "♪"]),
    }

    registers: dict[str, dict[str, Any]] = {}
    for key, (cue, endings) in register_cues.items():
        vals = sorted(by_aud.get(key, []))
        med = _percentile(vals, 0.50) if vals else _percentile(all_lens, 0.50)
        registers[key] = {
            "line_count": len(vals),
            "median_chars": med,
            "style_cue": cue,
            "sample_endings": endings,
        }

    return fingerprint, registers, len(all_lens)


def _match_scenes_for_policy(
    spec: dict[str, Any],
    train_scenes: list[dict[str, Any]],
    target_speaker: str,
    limit: int = 6,
) -> list[dict[str, Any]]:
    topic_set = set(spec.get("topic_hints") or [])
    scored: list[tuple[int, dict[str, Any]]] = []
    for sc in train_scenes:
        turns = sc.get("turns", [])
        if not any(t.get("speaker") == target_speaker for t in turns):
            continue
        blob = " ".join(_clean_jp(str(t.get("jp_text", ""))) for t in turns)
        score = 0
        if topic_set and topic_set.intersection(sc.get("topics") or []):
            score += 6
        if spec["id"] == "senpai_pressure" and any(sp in sc.get("co_speakers", []) for sp in ("星南", "燕", "麻央", "莉波")):
            score += 5
        if spec["id"] == "peer_banter" and any(sp in sc.get("co_speakers", []) for sp in ("咲季", "手毬", "清夏", "リーリヤ")):
            score += 5
        if spec["id"] == "family_protective" and any("妹" in sp for sp in sc.get("co_speakers", [])):
            score += 6
        if spec["id"] == "rivalry_fired_up" and any(sp in sc.get("co_speakers", []) for sp in ("四音", "月花", "撫子")):
            score += 6
        for kw in spec.get("keywords", []):
            if kw in blob:
                score += 2
        if spec["is_fallback"] and not (sc.get("topics") or []):
            score += 3
        if score > 0:
            scored.append((score, sc))
    scored.sort(key=lambda item: (-item[0], str(item[1].get("story_id", ""))))
    # Ensure story diversity
    picked: list[dict[str, Any]] = []
    seen_stories: set[str] = set()
    for _s, sc in scored:
        sid = str(sc.get("story_id", ""))
        if sid in seen_stories:
            continue
        seen_stories.add(sid)
        picked.append(sc)
        if len(picked) >= limit:
            break
    if len(picked) < 3:
        for sc in train_scenes:
            sid = str(sc.get("story_id", ""))
            if sid not in seen_stories:
                seen_stories.add(sid)
                picked.append(sc)
                if len(picked) >= 3:
                    break
    return picked


def _clean_reply(raw: str) -> str:
    txt = re.sub(r"^\[expr:[a-z_]+\]\s*", "", raw.strip()).strip("「」\"'")
    txt = re.sub(r"（[^）]{1,16}）|\*[^*]{1,16}\*", "", txt)
    txt = txt.replace("\\n", "\n")
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return "\n".join(lines[:2])


async def _induce_policy(
    client: AsyncOpenAI,
    model: str,
    *,
    spec: dict[str, Any],
    char_card: dict[str, Any],
    fingerprint: dict[str, Any],
    scenes: list[dict[str, Any]],
    train_story_ids: set[str],
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    scene_blocks: list[str] = []
    src_stories: list[str] = []
    for sc in scenes:
        sid = str(sc["story_id"])
        if sid not in train_story_ids:
            continue
        src_stories.append(sid)
        turns_txt = "\n".join(
            f"  [{t.get('speaker') or '旁白'}] {_clean_jp(str(t.get('jp_text', '')))}"
            for t in sc.get("turns", [])[:6]
        )
        scene_blocks.append(f"- story_id: {sid}\n{turns_txt}")

    user_msg = (
        f"### 角色：{char_card['name']}\n"
        f"- 身份：{char_card['identity']['summary']}\n"
        f"- 声纹统计：中位句长={fingerprint['char_length_median']:.0f}字，短爆句占比={fingerprint['short_burst_ratio']*100:.1f}%\n\n"
        f"### 目标情境：{spec['id']}（{spec['label']}）\n"
        f"- 默认对话对象：{spec['audience_default']}\n"
        f"- 情境说明：{spec['guidance']}\n"
        f"- 典型触发词：{', '.join(spec['keywords'])}\n\n"
        f"### train 集原作日文场景样本\n" + "\n\n".join(scene_blocks)
    )

    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": POLICY_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.35,
                    max_tokens=1600,
                    response_format={"type": "json_object"},
                    timeout=45.0,
                )
                data = json.loads((resp.choices[0].message.content or "").strip())
                pairs: list[dict[str, str]] = []
                for p in data.get("dialogue_pairs") or []:
                    other = str(p.get("other", "")).strip()
                    reply = _clean_reply(str(p.get("reply", "")))
                    sid = str(p.get("story_id", "")).strip()
                    if sid and sid not in train_story_ids:
                        sid = ""
                    if not other or len(reply) < 3 or any(bp in reply for bp in BANNED_PHRASES):
                        continue
                    pairs.append(
                        {
                            "other": other,
                            "reply": reply,
                            "jp_ref": str(p.get("jp_ref", "")).strip()[:120],
                            "story_id": sid,
                        }
                    )
                contrastives: list[dict[str, str]] = []
                for c in data.get("contrastive_examples") or []:
                    bad_ai = str(c.get("bad_ai", "")).strip()
                    good = _clean_reply(str(c.get("good_character", "")))
                    why = str(c.get("why", "")).strip()
                    if bad_ai and good and why and not any(bp in good for bp in BANNED_PHRASES):
                        contrastives.append({"bad_ai": bad_ai, "good_character": good, "why": why})

                rng = data.get("target_chars_range")
                if (
                    not isinstance(rng, list)
                    or len(rng) != 2
                    or not all(isinstance(x, (int, float)) for x in rng)
                ):
                    rng = [8, 36]
                lo = max(4, int(rng[0]))
                hi = max(lo + 6, min(60, int(rng[1])))

                beats = [str(b).strip() for b in (data.get("acting_beats") or []) if str(b).strip()]
                if not beats:
                    beats = ["先脱口而出第一直觉情绪反应", "短促自然收尾留白，不写总结"]

                return {
                    "id": spec["id"],
                    "label": spec["label"],
                    "trigger_keywords": list(spec["keywords"]),
                    "situation_summary": spec["guidance"],
                    "audience_default": spec["audience_default"],
                    "target_sentences": str(data.get("target_sentences", "1~2句短句")).strip(),
                    "target_chars_range": [lo, hi],
                    "acting_beats": beats[:3],
                    "sentence_patterns": [str(s).strip() for s in (data.get("sentence_patterns") or []) if str(s).strip()][:5],
                    "avoid_patterns": [str(s).strip() for s in (data.get("avoid_patterns") or []) if str(s).strip()][:5],
                    "dialogue_pairs": pairs[:4],
                    "contrastive_examples": contrastives[:2],
                    "source_story_ids": sorted(set(src_stories)),
                    "is_fallback": bool(spec["is_fallback"]),
                    "enabled": True,
                }
            except Exception as exc:
                if attempt == 2:
                    print(f"[WARN] Policy {spec['id']} failed: {exc}", file=sys.stderr)
                await asyncio.sleep(1.2 * (attempt + 1))

    return {
        "id": spec["id"],
        "label": spec["label"],
        "trigger_keywords": list(spec["keywords"]),
        "situation_summary": spec["guidance"],
        "audience_default": spec["audience_default"],
        "target_sentences": "1~2句短句",
        "target_chars_range": [8, 34],
        "acting_beats": ["先给第一直觉情绪反应", "短促自然收尾留白"],
        "sentence_patterns": [],
        "avoid_patterns": ["禁止三段式正能量总结", "禁止审问式反问"],
        "dialogue_pairs": [],
        "contrastive_examples": [],
        "source_story_ids": sorted(set(src_stories)),
        "is_fallback": bool(spec["is_fallback"]),
        "enabled": True,
    }


def _export_sft_jsonl(pack: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    for pol in pack.get("policies", []):
        cue = f"[{pol['label']}] " + " -> ".join(pol.get("acting_beats", []))
        for pair in pol.get("dialogue_pairs", []):
            rec = {
                "messages": [
                    {"role": "system", "content": f"扮演{pack['character_id']}。导演提示：{cue}"},
                    {"role": "user", "content": pair["other"]},
                    {"role": "assistant", "content": pair["reply"]},
                ]
            }
            rows.append(json.dumps(rec, ensure_ascii=False))
    out_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    print(f"[PASS] Exported {len(rows)} SFT pairs to {out_path}")


async def main_async(args: argparse.Namespace) -> int:
    _load_dotenv(ROOT / ".env")
    char_dir = ROOT / "characters" / args.character_id
    corpus_dir = ROOT / "corpus" / args.character_id
    out_path = char_dir / "voice_model.json"

    if args.export_sft and not args.rebuild and out_path.exists():
        pack = json.loads(out_path.read_text(encoding="utf-8"))
        _export_sft_jsonl(pack, Path(args.export_sft))
        return 0

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] DEEPSEEK_API_KEY missing", file=sys.stderr)
        return 1
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()

    char_card = json.loads((char_dir / "character_card.json").read_text(encoding="utf-8"))
    timeline_rows = _load_jsonl(corpus_dir / "canon" / "timeline.jsonl")
    train_story_ids = {str(r["story_id"]) for r in timeline_rows if r.get("split") == "train"}
    non_train_ids = {str(r["story_id"]) for r in timeline_rows if r.get("split") != "train"}
    assert not (train_story_ids & non_train_ids), "timeline split overlap!"

    all_stories = _load_jsonl(corpus_dir / "dialogue" / "stories_full.jsonl")
    train_stories = [s for s in all_stories if str(s.get("story_id")) in train_story_ids]
    target_speaker = _detect_target_speaker(train_stories)
    print(f"[INFO] Target speaker detected: {target_speaker} across {len(train_stories)} train stories")

    fingerprint, registers, train_line_count = _compute_quantitative_voice(train_stories, target_speaker)
    print(f"[INFO] Quantitative voice learned: lines={train_line_count} median={fingerprint['char_length_median']} short_ratio={fingerprint['short_burst_ratio']}")

    all_scenes = _load_jsonl(corpus_dir / "dialogue" / "multi_turn_scenes.jsonl")
    train_scenes = [sc for sc in all_scenes if str(sc.get("story_id")) in train_story_ids and sc.get("split") == "train"]

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    sem = asyncio.Semaphore(args.concurrency)
    tasks = []
    for spec in POLICY_SPECS:
        matched = _match_scenes_for_policy(spec, train_scenes, target_speaker, limit=6)
        tasks.append(
            _induce_policy(
                client,
                args.model,
                spec=spec,
                char_card=char_card,
                fingerprint=fingerprint,
                scenes=matched,
                train_story_ids=train_story_ids,
                sem=sem,
            )
        )
    policies = await asyncio.gather(*tasks)

    # Incremental feedback merge if user provided corpus/<id>/feedback_samples.jsonl
    fb_path = corpus_dir / "feedback_samples.jsonl"
    fb_rows = _load_jsonl(fb_path)
    pol_by_id = {p["id"]: p for p in policies}
    for fb in fb_rows:
        pid = str(fb.get("policy_id", "casual_idle"))
        target_pol = pol_by_id.get(pid) or pol_by_id.get("casual_idle")
        if target_pol is None:
            continue
        if fb.get("other") and fb.get("good_reply"):
            target_pol["dialogue_pairs"].insert(
                0,
                {"other": str(fb["other"]), "reply": str(fb["good_reply"]), "jp_ref": "", "story_id": ""},
            )
        if fb.get("bad_ai") and fb.get("good_reply"):
            target_pol["contrastive_examples"].insert(
                0,
                {
                    "bad_ai": str(fb["bad_ai"]),
                    "good_character": str(fb["good_reply"]),
                    "why": str(fb.get("why", "人工反馈纠正")),
                },
            )

    all_src_ids = sorted({sid for p in policies for sid in p["source_story_ids"]})
    leaked = [sid for sid in all_src_ids if sid in non_train_ids or sid not in train_story_ids]
    if leaked:
        raise AssertionError(f"Non-train leakage detected: {leaked[:5]}")

    pack = {
        "version": "1.0.0",
        "character_id": args.character_id,
        "split_policy": "train_only",
        "corpus_stats": {
            "train_stories": len(train_stories),
            "train_lines": train_line_count,
            "train_scenes": len(train_scenes),
            "feedback_samples": len(fb_rows),
        },
        "voice_fingerprint": fingerprint,
        "audience_registers": registers,
        "policies": policies,
        "global_anti_patterns": [
            "禁止把前因后果写满写圆的理性总结腔",
            "禁止出现「不过嘛 / 总而言之 / 首先其次 / 大陆方言与网梗」",
            "禁止在普通群聊或被问关系时以审问式反问收尾（「你问这个干嘛/是不是听到了什么」）",
            "禁止凭空编造当前对话里不存在的道具（如「这份班表」）或拼合不存在的人名",
            "保留核心事实、年级班别、否定边界与角色名，只改写表达节奏与语气",
        ],
        "source_story_ids": all_src_ids,
    }
    out_path.write_text(json.dumps(pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total_pairs = sum(len(p["dialogue_pairs"]) for p in policies)
    total_contr = sum(len(p["contrastive_examples"]) for p in policies)
    print(f"[PASS] Wrote {len(policies)} policies ({total_pairs} dialogue pairs, {total_contr} contrastive) to {out_path.relative_to(ROOT)}")

    if args.export_sft:
        _export_sft_jsonl(pack, Path(args.export_sft))
    return 0


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Learn train-only VoiceModelPack from canon corpus.")
    parser.add_argument("--character-id", default="fujita_kotone")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--export-sft", default="")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
