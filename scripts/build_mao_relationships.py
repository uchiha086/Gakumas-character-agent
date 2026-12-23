#!/usr/bin/env python3
"""Reproducible, resumable offline builder for arimura_mao relationships.json.

Data sources (read directly, never bulk-generated into corpus/arimura_mao):
  - Primary mining: data/raw_sources/gakuen-adapted-stories/data/adv (UTF-8 canonical scripts).
    (Campus-Story mirror is not bulk-copied; identical content within adapted is deduped by SHA-256.)
  - Split assignment: scripts.import_corpus._assign_split on canonical story IDs
    (same SHA-256 bucketing as scripts/import_corpus.py, which matches corpus timeline splits 1:1).
  - Anti-leakage: ONLY stories with _assign_split(story_id) == "train" are mined as evidence,
    only train-only adjacent exchanges/windows are sent to DeepSeek, and post-validation asserts
    every source_story_id has _assign_split(sid) == "train" and split_policy == "train_only".

Speaker rules:
  - Exact speaker split on [・＆&、,/／] with strip; Mao speakers are {"麻央", "有村麻央"}.
  - Curated speaker normalization map merges JP/ZH variants; critically maps 十王社長 ONLY to
    十王龍正 (100Pro CEO, Sena's father) and 学園長/十王邦夫 ONLY to 十王邦夫 (Hatsuboshi principal).

LLM stage:
  - DeepSeek (deepseek-chat, response_format=json_object, concurrency 6, trust_env=False httpx client).
  - Resumable cache under gitignored data/shared_canon_cache/mao_rel/ (LLM cards + mined evidence).
  - Programmatic post-validation against RelationshipsPack (Pydantic) and schemas/relationships.schema.json.

Usage:
  E:/Anaconda/python.exe scripts/build_mao_relationships.py
  E:/Anaconda/python.exe scripts/build_mao_relationships.py --remine --rebuild-llm
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
import jsonschema
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.adapters.asset_loader import load_dotenv_file  # noqa: E402
from backend.engine.shared.models import RelationshipsPack  # noqa: E402

from scripts.import_corpus import (  # noqa: E402
    _assign_split,
    _canonical_story_id_and_category,
    _git_head,
    _read_story_csv,
)

ADV_ROOT = ROOT / "data" / "raw_sources" / "gakuen-adapted-stories" / "data" / "adv"
CACHE_DIR = ROOT / "data" / "shared_canon_cache" / "mao_rel"
MINED_CACHE = CACHE_DIR / "mined_evidence.json"
LLM_CACHE = CACHE_DIR / "llm_cards.jsonl"
OUT_PATH = ROOT / "characters" / "arimura_mao" / "relationships.json"
SCHEMA_PATH = ROOT / "schemas" / "relationships.schema.json"

MAO_SPEAKERS = frozenset({"麻央", "有村麻央"})
SPEAKER_SPLIT_RE = re.compile(r"[・＆&、,/／]")

SKIP_SPEAKERS = frozenset({
    "{user}", "{select}", "__narration__", "__title__", "", "一同", "？？？",
    "一般生徒", "生徒", "生徒A", "生徒B", "生徒C", "学生A", "学生B", "学生C",
    "新入生A", "1年生A", "3年生A", "3年生B", "女子生徒", "女の子", "女の子A", "女の子B",
    "客", "客A", "客B", "客C", "お客さん", "観客", "観客A", "観客B", "観客たち",
    "スタッフ", "運営スタッフ", "カフェ店員", "女性店員", "店員", "店主", "受付", "秘書",
    "記者", "アイドルA", "アイドルB", "アイドルC", "極月学園のアイドル", "クラスメイトA",
    "クラス全員", "後輩", "迷惑な客", "熊の着ぐるみ", "アナウンス", "ナレーション",
    "生徒たち", "応援団", "ファンたち", "アンチ？の方々", "偉いひとたち", "ライバルたち",
    "旅行客", "メイド", "トレーナー", "アザッシー",
})

# Raw CSV speaker label -> canonical person key.
SPEAKER_NORMALIZE: dict[str, str] = {
    "莉波": "rinami", "姫崎莉波": "rinami", "姬崎莉波": "rinami",
    "燕": "tsubame", "雨夜燕": "tsubame", "副会長": "tsubame", "雨夜先輩": "tsubame",
    "星南": "sena", "十王星南": "sena",
    "ことね": "kotone", "藤田ことね": "kotone", "藤田琴音": "kotone",
    "清夏": "sumika", "紫雲清夏": "sumika", "紫云清夏": "sumika",
    "リーリヤ": "lilja", "葛城リーリヤ": "lilja", "葛城莉莉娅": "lilja",
    "手毬": "temari", "月村手毬": "temari",
    "咲季": "saki", "花海咲季": "saki",
    "広": "hiro", "篠澤広": "hiro", "筱泽广": "hiro",
    "千奈": "china", "倉本千奈": "china", "仓本千奈": "china",
    "佑芽": "ume", "花海佑芽": "ume",
    "十王社長": "juo_ryusei", "十王社长": "juo_ryusei", "十王龍正": "juo_ryusei", "十王龙正": "juo_ryusei",
    "ダンストレーナー": "dance_trainer",
    "あさり先生": "asari", "根緒亜紗里": "asari", "亜紗里先生": "asari", "根绪亚纱里": "asari",
    "四音": "shion", "白草四音": "shion",
    "美鈴": "misuzu", "美铃": "misuzu", "秦谷美鈴": "misuzu", "秦谷美铃": "misuzu",
    "学園長": "kunio", "学园长": "kunio", "十王邦夫": "kunio",
    "ビジュアルトレーナー": "visual_trainer",
    "月花": "tsukika", "白草月花": "tsukika",
    "撫子": "nadeshiko", "藍井撫子": "nadeshiko", "蓝井抚子": "nadeshiko",
}

# Ordered by relevance / train co-occurrence. Each card carries curated verified facts and
# negative boundaries so the LLM cannot conflate organizations, classes or the two Juo elders.
CANDIDATE_META: dict[str, dict[str, Any]] = {
    "rinami": {
        "id": "rel_mao_rinami", "target_name": "姬崎莉波",
        "aliases": ["姬崎莉波", "姫崎莉波", "莉波", "莉波前辈", "莉波先輩"],
        "address_candidates": ["莉波", "姫崎さん", "姫崎"],
        "affiliation_hint": "初星学园高等部3年1组学生（与麻央同班，且从一年级起一直同班），学生会书记",
        "boundary_seeds": [
            "姬崎莉波与麻央同为3年1组学生，不是麻央的晚辈或学妹，也不是1年生",
            "莉波是学生会书记，但麻央本人是初星寮寮长而非学生会成员，两人不是在学生会共事",
            "莉波不是麻央的亲姐姐或家人（莉波叫麻央「麻央」或「まーお」）"
        ],
        "priority": 92,
    },
    "tsubame": {
        "id": "rel_mao_tsubame", "target_name": "雨夜燕",
        "aliases": ["雨夜燕", "雨夜先輩", "雨夜前辈", "燕副会長", "燕副会长", "副会长"],
        "address_candidates": ["燕", "雨夜さん", "雨夜"],
        "affiliation_hint": "初星学园高等部3年1组学生（与麻央同班），学生会副会长",
        "boundary_seeds": [
            "雨夜燕是3年1组学生、学生会副会长；麻央不是学生会成员，只是初星寮寮长，两人不是学生会共事关系",
            "燕与麻央是同年级同学与劲敌/舞台搭档，不是麻央的后辈或同班同学以外的亲缘关系",
            "不要把极辣冰淇淋事件说成发生在1年级（原作发生在2年级时）"
        ],
        "priority": 90,
    },
    "sena": {
        "id": "rel_mao_sena", "target_name": "十王星南",
        "aliases": ["十王星南", "星南", "星南会长", "星南前輩", "星南前辈", "十王会长"],
        "address_candidates": ["星南", "十王さん"],
        "affiliation_hint": "初星学园高等部3年1组学生（与麻央同班）、学生会长（前「一番星」，曾三连霸）",
        "boundary_seeds": [
            "星南是3年1组学生会长，与麻央同年级同班，但麻央本人并非学生会成员",
            "星南的父亲是100Pro社长十王龍正，祖父是学园长十王邦夫——不要把星南的祖父与父亲混为一人",
            "麻央对「同学星南」和「偶像星南」有自己的区分，不是盲目崇拜星南的小粉丝"
        ],
        "priority": 88,
    },
    "kotone": {
        "id": "rel_mao_kotone", "target_name": "藤田琴音",
        "aliases": ["藤田琴音", "琴音", "ことね", "ことねちゃん"],
        "address_candidates": ["ことね", "琴音"],
        "affiliation_hint": "初星学园高等部偶像科1年1组学生、初星寮后辈（与月村手毬、花海咲季同为Re;IRIS成员）",
        "boundary_seeds": [
            "琴音是1年1组的一年级后辈，麻央是3年1组前辈兼初星寮寮长，两人不是同班同学",
            "琴音不在麻央所在的任何学生会/同班组织里，两人主要因宿舍寮长-寮生及前后辈往来",
            "麻央是琴音的前辈兼寮长，不是琴音的班主任或专属制作人"
        ],
        "priority": 90,
    },
    "sumika": {
        "id": "rel_mao_sumika", "target_name": "紫云清夏",
        "aliases": ["紫云清夏", "紫雲清夏", "清夏", "清夏ちゃん"],
        "address_candidates": ["清夏"],
        "affiliation_hint": "初星学园高等部偶像科1年1组学生（一年生后辈，不在Re;IRIS固定组合内）",
        "boundary_seeds": [
            "紫云清夏是1年1组学生，与3年1组的麻央不同年级不同班，绝不是同班同学",
            "清夏不是麻央的舍友家人或同组织固定搭档成员（初星寮寮长是麻央，清夏是寮生/后辈）"
        ],
        "priority": 80,
    },
    "lilja": {
        "id": "rel_mao_lilja", "target_name": "葛城莉莉娅",
        "aliases": ["葛城莉莉娅", "リーリヤ", "リーリヤちゃん", "葛城リーリヤ", "莉莉娅"],
        "address_candidates": ["リーリヤ"],
        "affiliation_hint": "初星学园高等部偶像科1年1组学生（来自瑞典的留学生后辈）",
        "boundary_seeds": [
            "莉莉娅是1年1组的一年级后辈，与3年1组的麻央不同年级不同班",
            "莉莉娅不是麻央的亲属，也不是Re;IRIS三人组（咲季、手毬、琴音）的成员"
        ],
        "priority": 78,
    },
    "temari": {
        "id": "rel_mao_temari", "target_name": "月村手毬",
        "aliases": ["月村手毬", "手毬", "手毬ちゃん"],
        "address_candidates": ["手毬"],
        "affiliation_hint": "初星学园高等部偶像科1年1组学生（一年级后辈，Re;IRIS成员之一）",
        "boundary_seeds": [
            "手毬是1年1组学生，与3年1组的麻央不同年级不同班，不是同班同学",
            "麻央是寮长兼前辈，不是手毬的制作人或专属舞蹈老师"
        ],
        "priority": 80,
    },
    "saki": {
        "id": "rel_mao_saki", "target_name": "花海咲季",
        "aliases": ["花海咲季", "咲季", "咲季ちゃん"],
        "address_candidates": ["咲季"],
        "affiliation_hint": "初星学园高等部偶像科1年1组学生（一年级后辈，花海佑芽的姐姐，Re;IRIS成员）",
        "boundary_seeds": [
            "咲季是1年1组的一年级后辈，麻央是3年1组前辈，两人不是同班同学",
            "咲季是花海佑芽的姐姐，麻央与咲季没有血缘姐妹关系"
        ],
        "priority": 78,
    },
    "hiro": {
        "id": "rel_mao_hiro", "target_name": "筱泽广",
        "aliases": ["筱泽广", "篠澤広", "筱泽同学", "篠澤さん"],
        "address_candidates": ["広", "篠澤さん"],
        "affiliation_hint": "初星学园高等部偶像科1年2组学生（一年级后辈）",
        "boundary_seeds": [
            "筱泽广是1年2组的一年级学生，与3年1组的麻央不同年级不同班",
            "麻央对广多以寮长/前辈身份一起活动（如章鱼烧派对、练习），两人不是固定组合搭档"
        ],
        "priority": 74,
    },
    "china": {
        "id": "rel_mao_china", "target_name": "仓本千奈",
        "aliases": ["仓本千奈", "倉本千奈", "千奈", "千奈ちゃん"],
        "address_candidates": ["千奈"],
        "affiliation_hint": "初星学园高等部偶像科1年2组学生（一年级后辈，学生会成员，与麻央共享蜜瓜包小秘密）",
        "boundary_seeds": [
            "仓本千奈是1年2组的一年级学生，与3年1组的麻央不同年级不同班",
            "千奈是学生会成员，麻央本人是初星寮寮长、并非学生会成员，两人不是学生会同事",
            "千奈的亲近人士包括「莉波お姉さま」等，不要把她写成麻央的专属随从或姐妹"
        ],
        "priority": 78,
    },
    "ume": {
        "id": "rel_mao_ume", "target_name": "花海佑芽",
        "aliases": ["花海佑芽", "佑芽", "佑芽ちゃん"],
        "address_candidates": ["佑芽"],
        "affiliation_hint": "初星学园高等部偶像科1年2组学生（一年级后辈，花海咲季的妹妹）",
        "boundary_seeds": [
            "佑芽是1年2组的一年级学生，与麻央不同年级不同班，不是同班同学",
            "佑芽是咲季的妹妹，麻央不是佑芽的姐姐或同班队友"
        ],
        "priority": 72,
    },
    "juo_ryusei": {
        "id": "rel_mao_juo_ryusei", "target_name": "十王龙正",
        "aliases": ["十王龙正", "十王龍正", "十王社长", "十王社長", "100Pro社长", "100プロ社長", "100プロ代表取締役"],
        "address_candidates": ["十王社長", "十王さん"],
        "affiliation_hint": "100プロ代表取締役（100Pro社长），本名十王龍正；从初星学园长十王邦夫处继承100Pro，是十王星南的父亲（非初星学园长）",
        "boundary_seeds": [
            "十王社長（十王龍正）是100Pro社长，绝不是初星学园学园长十王邦夫，二人不可混为一人",
            "十王龍正不是初星学园的学生或教师，与麻央不存在师生关系",
            "麻央在dear 21话只是收到100Pro星探邀约、尚未当场拍板决定，不能默认她早已退学或已完成100Pro正式入社"
        ],
        "priority": 82,
    },
    "dance_trainer": {
        "id": "rel_mao_dance_trainer", "target_name": "舞蹈训练师",
        "aliases": ["舞蹈训练师", "ダンストレーナー", "舞蹈教练"],
        "address_candidates": [],
        "affiliation_hint": "初星学园舞蹈指导训练师（任课/训练指导人员，非班主任）",
        "boundary_seeds": [
            "舞蹈训练师是指导麻央舞蹈的训练师，不是麻央的同班同学或学生，也不是制作人",
            "训练师不是麻央的班主任（麻央3年1组的教师体系另有担任老师），也不是100Pro社长"
        ],
        "priority": 70,
    },
    "asari": {
        "id": "rel_mao_asari", "target_name": "根绪亚纱里老师",
        "aliases": ["根绪亚纱里", "根緒亜紗里", "あさり先生", "亚纱里老师", "根绪老师"],
        "address_candidates": ["あさり先生", "先生"],
        "affiliation_hint": "初星学园教师（担任老师，官方名根緒亜紗里，常称「あさり先生」，CV古賀葵）",
        "boundary_seeds": [
            "根绪亚纱里是初星学园的教师，不是学生，与3年1组的麻央不存在同学关系",
            "亚纱里老师不是麻央的专属制作人，也不是100Pro社长十王龍正（她在课堂上讲解过100Pro继承与十王龍正社长的业界知识）"
        ],
        "priority": 76,
    },
    "shion": {
        "id": "rel_mao_shion", "target_name": "白草四音",
        "aliases": ["白草四音", "四音"],
        "address_candidates": ["四音"],
        "affiliation_hint": "极月学园王牌偶像（外校对手，非初星学园学生）",
        "boundary_seeds": [
            "白草四音是极月学园偶像，麻央是初星学园3年1组学生，两人不同校、不是同学或同组织队友",
            "两人交集主要是跨校对抗/公开试镜等竞争场合，平时没有在初星学园日常共同生活"
        ],
        "priority": 76,
    },
    "misuzu": {
        "id": "rel_mao_misuzu", "target_name": "秦谷美铃",
        "aliases": ["秦谷美铃", "秦谷美鈴", "美鈴", "美铃"],
        "address_candidates": ["美鈴"],
        "affiliation_hint": "初星学园高等部偶像科1年2组学生（一年级后辈，月村手毬的亲近好友）",
        "boundary_seeds": [
            "秦谷美铃是1年2组的一年级学生，与3年1组的麻央不同年级不同班",
            "美铃不是初星寮寮长（寮长是麻央），两人交集多在同校前辈后辈或集体活动中"
        ],
        "priority": 68,
    },
    "kunio": {
        "id": "rel_mao_kunio", "target_name": "十王邦夫",
        "aliases": ["十王邦夫", "十王 邦夫", "学园长", "学園長", "校长"],
        "address_candidates": ["学園長", "学園長先生"],
        "self_call_fallback": "学园长（学園長，正式敬称）",
        "affiliation_hint": "初星学园学园长（本名十王邦夫，CV大塚明夫），十王星南的祖父；100Pro社长十王龍正曾从这位学园长处继承100Pro",
        "boundary_seeds": [
            "学园长十王邦夫不是100Pro社长十王社長（十王龍正），两者绝不可混为一人",
            "学园长是初星学园最高负责人、星南的祖父辈家长，与麻央是学园最高负责人与学生前辈的关系，不是班主任或日常私人玩伴",
            "100Pro社长十王龍正是从学园长十王邦夫处继承100Pro的，顺序不可颠倒"
        ],
        "priority": 72,
    },
    "visual_trainer": {
        "id": "rel_mao_visual_trainer", "target_name": "视觉训练师",
        "aliases": ["视觉训练师", "ビジュアルトレーナー", "视觉教练"],
        "address_candidates": [],
        "affiliation_hint": "初星学园视觉/表现方向训练师（指导人员）",
        "boundary_seeds": [
            "视觉训练师是指导麻央的训练师，不是学生或同班同学，也不是专属制作人",
            "两人交集限于课程/训练指导场合，不存在私人亲属或同组织关系"
        ],
        "priority": 66,
    },
    "tsukika": {
        "id": "rel_mao_tsukika", "target_name": "白草月花",
        "aliases": ["白草月花", "月花"],
        "address_candidates": ["月花", "月花さん"],
        "affiliation_hint": "961事务所所属顶级偶像（极月学园相关，非初星学园学生）",
        "boundary_seeds": [
            "白草月花是961事务所顶级偶像，麻央是初星学园学生，两人不同校、不同事务所",
            "麻央在N.I.A决赛击败了白草月花，双方是舞台/试镜竞争关系，不是日常同班或队友关系"
        ],
        "priority": 74,
    },
    "nadeshiko": {
        "id": "rel_mao_nadeshiko", "target_name": "蓝井抚子",
        "aliases": ["蓝井抚子", "藍井撫子", "抚子", "撫子"],
        "address_candidates": ["撫子"],
        "affiliation_hint": "极月学园王牌偶像（与白草四音并称，非初星学园学生）",
        "boundary_seeds": [
            "蓝井抚子是极月学园偶像，麻央是初星学园3年1组学生，两人不同校、不同组织",
            "双方交集以跨校竞争与公开活动为主，不能脑补成初星学园里的同班好友"
        ],
        "priority": 68,
    },
}

# Candidate keys we want cards for (all 20 above have >=2 train stories & substantive evidence).
TARGET_ORDER = list(CANDIDATE_META.keys())

OTHER_TO_MAO_TERMS = [
    "麻央", "有村さん", "有村", "麻央先輩", "麻央寮長", "麻央ちゃん", "まーお", "リトルプリンス",
]

JARGON_PATTERNS = ("共现", "原作共现", "统计", "对话样本中无", "提供的样本", "tr_st", "adj_train")

SYSTEM_PROMPT = """你是严谨的日本游戏《学园偶像大师》原作人际关系考据专家。
请**仅根据提供的有村麻央（主角）基础信息、目标人物已核实所属提示，以及标注为 train 的原作对话片段与场景窗口**，为麻央提炼一张「人物关系硬事实与否定边界卡」。

【主角已核实基础事实（用于否定边界，不得写错）】
- 有村麻央：初星学园高等部偶像科3年1组学生（3年级，不是1年级、不是制作人科）；初星寮（女子学生宿舍）寮长；本人不是学生会成员（学生会长是十王星南、副会长是雨夜燕）；不属于Re;IRIS组合（Re;IRIS是咲季、手毬、琴音三人）；第一人称「ボク」。
- 官方身高157cm，个性温柔可靠又飒爽，被后辈称为「小王子（リトルプリンス）」；与100Pro社长十王龍正不是上下属已确定关系（dear 21话收到星探邀约，需与制作人商量）。
- 两位长辈严禁混淆：100Pro社长「十王社長」＝十王龍正（星南之父）；初星学园「学園長」＝十王邦夫（星南之祖父）。

【防幻觉红线】
1. 严禁脑补未提供的初遇剧情：除非证据里明确演出两人第一次见面的场景，否则 `how_met_or_interacted` 必须严格以「原作未描写具体首次相遇」开头，再概述真实日常交集方式。`first_meeting_explicit` 布尔值表示证据中是否真有明确初遇场景（一般填 false）。
2. `explicit_boundaries` 必须写至少 3 条（每条 >= 10 字）具体否定边界：明确年级/班别/组织差异（参照给定 verified_target_hint 与主角事实）、非亲属/非制作人/非同组合等，绝不虚构负面事实。
3. `aliases` 只列长度 >= 2 的高区分度中/日/英称呼，不要单字（如「燕」「広」）。
4. `attitude_and_vibe` 用自然生活化中文描述两人相处的气场与麻央的态度（2~3句），严禁出现「共现」「样本」「统计」「提供证据中无」等元数据词汇。
5. `key_shared_moments` 写 2~4 条具体、有动作细节的交集片段（来自给定 train 对话/窗口），不要编造未出现的剧情；每条长度 >= 10 字。
6. `how_met_or_interacted` 与 `attitude_and_vibe` 中不要写 story_id 编号。

严格输出 JSON 对象（字段名一字不差）：
{
  "target_name": "标准中文名（按提示给定，不要改名）",
  "aliases": ["长度>=2的别名"],
  "affiliation": "精准年级/班别/组织/身份（<=60字）",
  "relation_type": "简明关系定位，如 同班挚友 / 跨年级寮长与后辈 / 敌对校对手",
  "address_forms": {
    "self_calls_other": "麻央平日对对方的称呼（依据 observed_mao_calls）",
    "other_calls_self": "对方平日对麻央的称呼（依据 observed_other_calls_mao，如「麻央先輩」「有村さん」）"
  },
  "first_meeting_explicit": false,
  "how_met_or_interacted": "原作未描写具体首次相遇。……（或确有初遇证据时的具体说明）",
  "explicit_boundaries": ["否定边界1", "否定边界2", "否定边界3"],
  "attitude_and_vibe": "自然生活化的相处氛围描述",
  "key_shared_moments": ["片段1", "片段2"]
}
"""


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _is_mao_speaker(speaker: str) -> bool:
    parts = {p.strip() for p in SPEAKER_SPLIT_RE.split(speaker or "")}
    return bool(parts & MAO_SPEAKERS)


def _non_mao_parts(speaker: str) -> list[str]:
    out = []
    for p in SPEAKER_SPLIT_RE.split(speaker or ""):
        s = p.strip()
        if not s or s in SKIP_SPEAKERS or _is_mao_speaker(s):
            continue
        if "脳内" in s or "真似" in s:
            continue
        out.append(s)
    return out


def _norm_speaker(raw: str) -> str | None:
    key = SPEAKER_NORMALIZE.get(raw)
    if key:
        return key
    return None  # unmapped/generic labels are not promoted to cards


def _clean_text_for_prompt(t: str, limit: int = 180) -> str:
    s = re.sub(r"\s+", " ", t).strip()
    return s if len(s) <= limit else s[: limit - 1] + "…"


def mine_mao_evidence() -> dict[str, Any]:
    """Mine strictly from adapted raw CSVs with content-hash dedup and train-only gating."""
    seen_hashes: set[str] = set()
    # Per target key accumulators (all-split counts for reporting; train-only evidence retained)
    all_story_count: Counter[str] = Counter()
    train_story_ids: dict[str, set[str]] = defaultdict(set)
    train_adj_count: Counter[str] = Counter()
    train_exchanges: dict[str, list[dict[str, Any]]] = defaultdict(list)
    story_exchange_weight: dict[str, Counter[str]] = defaultdict(Counter)
    # Store train story rows in memory only for stories that feature Mao (bounded & fast)
    mao_train_stories: dict[str, list[dict[str, str]]] = {}

    files_scanned = 0
    mao_stories_total = 0
    for csv_path in sorted(ADV_ROOT.rglob("*.csv")):
        files_scanned += 1
        raw = csv_path.read_text(encoding="utf-8-sig", errors="replace")
        # Fast pre-filter: Mao's full/given name in UTF-8 text
        if "麻央" not in raw:
            continue
        rows = _read_story_csv(csv_path)
        if not rows or not any(_is_mao_speaker(r.speaker) for r in rows):
            continue
        h = hashlib.sha256(
            "\n".join(f"{r.speaker}|{r.jp_text}" for r in rows).encode("utf-8")
        ).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        mao_stories_total += 1

        sid, _cat = _canonical_story_id_and_category(
            csv_path, ADV_ROOT, "gakuen_adapted"
        )
        is_train = _assign_split(sid) == "train"
        if is_train:
            mao_train_stories[sid] = [
                {"speaker": r.speaker, "jp_text": r.jp_text} for r in rows
            ]

        mao_indices = [i for i, r in enumerate(rows) if _is_mao_speaker(r.speaker)]
        present_keys: set[str] = set()
        story_adj_local: Counter[str] = Counter()
        for i, r in enumerate(rows):
            for part in _non_mao_parts(r.speaker):
                key = _norm_speaker(part)
                if key:
                    present_keys.add(key)
            if not is_train:
                continue
            if _is_mao_speaker(r.speaker):
                continue
            # adjacent exchange within +-2 non-system lines
            near_mao = [m for m in mao_indices if 0 < abs(i - m) <= 2]
            if near_mao:
                m_idx = near_mao[0]
                for part in _non_mao_parts(r.speaker):
                    key = _norm_speaker(part)
                    if not key:
                        continue
                    story_adj_local[key] += 1
                    train_adj_count[key] += 1
                    m_row = rows[m_idx]
                    if i < m_idx:
                        other_line, mao_line = r.jp_text, m_row.jp_text
                    else:
                        mao_line, other_line = m_row.jp_text, r.jp_text
                    train_exchanges[key].append(
                        {
                            "story_id": sid,
                            "mao_line": _clean_text_for_prompt(mao_line, 160),
                            "other_line": _clean_text_for_prompt(other_line, 160),
                            "other_speaker_raw": r.speaker,
                        }
                    )

        for key in present_keys:
            all_story_count[key] += 1
            if is_train:
                train_story_ids[key].add(sid)
        for key, cnt in story_adj_local.items():
            story_exchange_weight[key][sid] = cnt

    # Select 20 cards by curated TARGET_ORDER, each required to have train evidence
    targets_out: dict[str, Any] = {}
    for key in TARGET_ORDER:
        meta = CANDIDATE_META[key]
        sids = sorted(s for s in train_story_ids[key] if _assign_split(s) == "train")
        if not sids:
            raise RuntimeError(f"No train evidence for curated candidate {key}")

        # Observed address terms from Mao's lines in train shared stories
        mao_addr_counts: dict[str, int] = {}
        for term in meta["address_candidates"]:
            c = 0
            for sid in sids:
                for ln in mao_train_stories[sid]:
                    if _is_mao_speaker(ln["speaker"]):
                        c += ln["jp_text"].count(term)
            if c:
                mao_addr_counts[term] = c

        other_addr_counts: dict[str, int] = {}
        for term in OTHER_TO_MAO_TERMS:
            c = 0
            for sid in sids:
                for ln in mao_train_stories[sid]:
                    parts = _non_mao_parts(ln["speaker"])
                    norm_keys = {_norm_speaker(p) for p in parts}
                    if key in norm_keys and not _is_mao_speaker(ln["speaker"]):
                        c += ln["jp_text"].count(term)
            if c:
                other_addr_counts[term] = c

        # Pick diverse exchanges: top stories by adjacency weight, round-robin across stories
        ex_by_story: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ex in train_exchanges[key]:
            if ex["story_id"] in sids:
                ex_by_story[ex["story_id"]].append(ex)
        ranked_sids = sorted(
            sids,
            key=lambda s: (-story_exchange_weight[key][s], s),
        )
        selected_ex: list[dict[str, Any]] = []
        used_pairs: set[str] = set()
        # Round-robin so one chatty story doesn't crowd out others
        for round_i in range(4):
            for sid in ranked_sids:
                if len(selected_ex) >= 14:
                    break
                bucket = ex_by_story[sid]
                if round_i < len(bucket):
                    item = bucket[round_i]
                    pair_key = item["mao_line"] + "|" + item["other_line"]
                    if pair_key not in used_pairs:
                        used_pairs.add(pair_key)
                        selected_ex.append(item)

        # Scene windows: take up to 6 top train stories, 1 window of ~9 lines each around dense exchange
        windows: list[dict[str, Any]] = []
        for sid in ranked_sids[:6]:
            lines = mao_train_stories[sid]
            # Center window on first line by this target adjacent to Mao
            center = 0
            for i, ln in enumerate(lines):
                kset = {_norm_speaker(p) for p in _non_mao_parts(ln["speaker"])}
                if key in kset and any(abs(i - m) <= 2 for m, ml in enumerate(lines) if _is_mao_speaker(ml["speaker"])):
                    center = i
                    break
            start = max(0, center - 3)
            end = min(len(lines), center + 6)
            window_text = [
                f"{'麻央' if _is_mao_speaker(lines[j]['speaker']) else lines[j]['speaker']}: "
                f"{_clean_text_for_prompt(lines[j]['jp_text'], 120)}"
                for j in range(start, end)
            ]
            windows.append({"story_id": sid, "window_lines": window_text})

        # All source_story_ids must be train (already filtered)
        assert all(_assign_split(s) == "train" for s in sids)
        targets_out[key] = {
            "meta": meta,
            "all_split_co_story_count": all_story_count[key],
            "train_shared_story_ids": sids,
            "train_adjacent_count": train_adj_count[key],
            "observed_mao_calls": mao_addr_counts,
            "observed_other_calls_mao": other_addr_counts,
            "sample_exchanges": selected_ex,
            "scene_windows": windows,
        }

    return {
        "source_repo": "gakuen-adapted-stories",
        "source_repo_commit": _git_head(ADV_ROOT.parent.parent.parent),
        "files_scanned": files_scanned,
        "mao_speaking_stories_deduped": mao_stories_total,
        "targets": targets_out,
    }


def _cache_key_for_target(key: str, tdata: dict[str, Any], model: str) -> str:
    payload = {
        "key": key,
        "model": model,
        "sids": tdata["train_shared_story_ids"],
        "ex": tdata["sample_exchanges"],
        "win": tdata["scene_windows"],
        "addr": tdata["observed_mao_calls"],
        "oaddr": tdata["observed_other_calls_mao"],
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _load_llm_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ck = obj.get("cache_key")
            if ck and isinstance(obj.get("entry"), dict):
                cache[ck] = obj["entry"]
    return cache


def _has_jargon(text: str) -> bool:
    return any(p in text for p in JARGON_PATTERNS)


def _clean_llm_aliases(target_name: str, raw_aliases: Any, curated: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in [target_name, *curated, *(raw_aliases if isinstance(raw_aliases, list) else [])]:
        s = str(item).strip()
        if len(s) >= 2 and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def post_validate_entry(
    key: str,
    raw: dict[str, Any],
    tdata: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically sanitize LLM output and enforce strict invariants."""
    meta = tdata["meta"]
    target_name = meta["target_name"]

    affiliation = str(raw.get("affiliation", "")).strip() or meta["affiliation_hint"]
    if len(affiliation) < 2:
        affiliation = meta["affiliation_hint"]
    relation_type = str(raw.get("relation_type", "")).strip() or "原作相关人物（非亲属）"

    addr_raw = raw.get("address_forms")
    addr: dict[str, Any] = addr_raw if isinstance(addr_raw, dict) else {}
    # Prefer actual observed Mao address terms over LLM-inferred honorifics (avoids inventing 会长/桑 titles)
    obs_mao = sorted(tdata["observed_mao_calls"].items(), key=lambda kv: -kv[1])
    # Avoid listing overlapping substrings like 姫崎 and 姫崎さん together
    top_terms: list[str] = []
    for term, _cnt in obs_mao:
        if any(term != t and term in t for t in top_terms):
            continue
        top_terms.append(term)
        if len(top_terms) >= 2:
            break
    if top_terms:
        # Keep natural Chinese for 麻央 calling 清夏 etc. (JP kanji/hiragana as in script is authentic)
        self_calls = " / ".join(top_terms)
    else:
        self_calls = CANDIDATE_META[key].get("self_call_fallback", "未明确（对话中未见直接称呼）")

    other_calls = str(addr.get("other_calls_self", "")).strip()
    if "推测" in other_calls or "推測" in other_calls:
        other_calls = ""
    if len(other_calls) < 2:
        obs = sorted(tdata["observed_other_calls_mao"].items(), key=lambda kv: -kv[1])
        terms: list[str] = []
        for term, _c in obs:
            if term in terms:
                continue
            terms.append(term)
            if len(terms) >= 2:
                break
        other_calls = " / ".join(terms) if terms else "未明确"

    how = str(raw.get("how_met_or_interacted", "")).strip()
    if not how or _has_jargon(how):
        how = "两人主要在初星学园校园、宿舍或课程/活动场合自然接触并展开对话。"
    if not how.startswith("原作未描写具体首次相遇"):
        how = "原作未描写具体首次相遇。" + how.lstrip("。")
    if len(how) < 2:
        how = "原作未描写具体首次相遇。两人按原作中的校园/宿舍交集自然往来。"

    # Curated verified boundaries FIRST; LLM boundaries only fill up to 2 extra non-boilerplate slots
    boundaries: list[str] = []
    for b in meta["boundary_seeds"]:
        s = str(b).strip()
        if len(s) >= 2 and s not in boundaries:
            boundaries.append(s)
    extra_llm = 0
    for b in raw.get("explicit_boundaries") or []:
        if extra_llm >= 2 or len(boundaries) >= 5:
            break
        s = str(b).strip()
        if len(s) < 4 or _has_jargon(s) or "制作人科" in s or "初星学园的前后辈" in s:
            continue
        # Skip near-duplicates of curated seeds
        if any(s[:10] == cb[:10] or s in cb or cb in s for cb in boundaries):
            continue
        boundaries.append(s)
        extra_llm += 1
    boundary_final = boundaries[:5]
    if len(boundary_final) < 2:
        boundary_final = meta["boundary_seeds"][:3]
    assert len(boundary_final) >= 2

    vibe = str(raw.get("attitude_and_vibe", "")).strip()
    if not vibe or len(vibe) < 2 or _has_jargon(vibe):
        vibe = f"麻央以3年1组前辈与初星寮寮长的自然口吻与{target_name}相处，态度坦诚而有分寸，具体亲疏依原作场合而定。"

    moments = []
    for m in raw.get("key_shared_moments") or []:
        s = str(m).strip()
        if len(s) >= 2 and not _has_jargon(s) and s not in moments:
            moments.append(s)
    moments = moments[:4]

    src_sids = sorted({s for s in tdata["train_shared_story_ids"] if _assign_split(s) == "train"})
    entry = {
        "id": meta["id"],
        "target_name": target_name,
        "aliases": _clean_llm_aliases(target_name, [], meta["aliases"]),
        "affiliation": affiliation,
        "relation_type": relation_type,
        "address_forms": {
            "self_calls_other": self_calls,
            "other_calls_self": other_calls,
        },
        "how_met_or_interacted": how,
        "explicit_boundaries": boundary_final,
        "attitude_and_vibe": vibe,
        "key_shared_moments": moments,
        "source_story_ids": src_sids,
        "min_relationship_stage": "stranger",
        "required_flags": [],
        "priority": max(1, min(100, int(meta["priority"]))),
        "split": "train",
        "enabled": True,
    }
    # Validate single entry through pydantic + jsonschema later on full pack
    RelationshipsPack.model_validate({
        "version": "1.0.0", "character_id": "arimura_mao", "split_policy": "train_only", "entries": [entry]
    })
    return entry


def _build_user_prompt(key: str, tdata: dict[str, Any]) -> str:
    meta = tdata["meta"]
    ex_lines = "\n".join(
        f"- [{ex['story_id']}] 对方({ex['other_speaker_raw']}): {ex['other_line']} || 麻央: {ex['mao_line']}"
        for ex in tdata["sample_exchanges"]
    ) or "（无相邻对话样本）"
    win_text = []
    for w in tdata["scene_windows"]:
        win_text.append(f"### 场景窗口 [{w['story_id']}]\n" + "\n".join(w["window_lines"]))
    win_block = "\n\n".join(win_text) or "（无场景窗口）"
    return (
        f"### 目标人物（原作说话人标签已归一）\n"
        f"- 指定标准中文 target_name（必须原样使用）：{meta['target_name']}\n"
        f"- 已核实所属提示 verified_target_hint：{meta['affiliation_hint']}\n"
        f"- 必须覆盖到的否定边界要点（可改写措辞但不可违背）：{json.dumps(meta['boundary_seeds'], ensure_ascii=False)}\n\n"
        f"### 麻央称呼对方的实测频次（仅 train 共同出演话数内统计）\n"
        f"{json.dumps(tdata['observed_mao_calls'], ensure_ascii=False)}\n"
        f"### 对方称呼麻央的实测频次（仅 train 共同出演话数内统计）\n"
        f"{json.dumps(tdata['observed_other_calls_mao'], ensure_ascii=False)}\n\n"
        f"### train 集相邻对话片段（{len(tdata['train_shared_story_ids'])} 部 train 共同出演作品，此处仅展示部分）\n{ex_lines}\n\n"
        f"### train 集场景上下文窗口\n{win_block}\n"
    )


async def _distill_one(
    client: AsyncOpenAI,
    model: str,
    key: str,
    tdata: dict[str, Any],
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    user_prompt = _build_user_prompt(key, tdata)
    async with sem:
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=1500,
                    response_format={"type": "json_object"},
                )
                data = json.loads((resp.choices[0].message.content or "").strip())
                entry = post_validate_entry(key, data, tdata)
                # Also jsonschema-validate immediately so bad shapes trigger retry
                schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
                mini_pack = {
                    "version": "1.0.0",
                    "character_id": "arimura_mao",
                    "split_policy": "train_only",
                    "entries": [entry],
                }
                jsonschema.validate(mini_pack, schema)
                return entry
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                await asyncio.sleep(1.5 * (attempt + 1))
        print(f"[WARN] LLM failed for {key} ({last_err}); using deterministic fallback card", file=sys.stderr)
        fallback_raw = {
            "affiliation": tdata["meta"]["affiliation_hint"],
            "relation_type": "原作关系人物（依train证据）",
            "address_forms": {},
            "how_met_or_interacted": "原作未描写具体首次相遇。两人在初星学园校园、寮内或原作活动剧情中有多次自然交集（见 key_shared_moments 所对应场景类型）。",
            "explicit_boundaries": tdata["meta"]["boundary_seeds"],
            "attitude_and_vibe": f"麻央以3年1组前辈与初星寮寮长的自然、坦率态度面对{tdata['meta']['target_name']}，该认真时认真、该关心时主动搭把手。",
            "key_shared_moments": [],
        }
        return post_validate_entry(key, fallback_raw, tdata)


def _enforce_global_invariants(pack_doc: dict[str, Any]) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(pack_doc, schema)
    pack = RelationshipsPack.model_validate(pack_doc)
    assert pack.split_policy == "train_only"
    assert pack_doc["split_policy"] == "train_only"
    assert set(pack_doc.keys()) == {"version", "character_id", "split_policy", "entries"}

    ids: set[str] = set()
    alias_owner: dict[str, str] = {}
    for e in pack_doc["entries"]:
        assert e["id"] not in ids, f"Duplicate id {e['id']}"
        ids.add(e["id"])
        assert e["split"] == "train"
        assert isinstance(e["priority"], int) and 1 <= e["priority"] <= 100
        assert len(e["explicit_boundaries"]) >= 2
        assert all(len(b) >= 2 for b in e["explicit_boundaries"])
        assert len(e["affiliation"]) >= 1 and len(e["relation_type"]) >= 1
        assert len(e["how_met_or_interacted"]) >= 2 and len(e["attitude_and_vibe"]) >= 2
        assert "共现" not in e["attitude_and_vibe"] and "原作共现" not in e["how_met_or_interacted"]
        for sid in e["source_story_ids"]:
            assert _assign_split(sid) == "train", f"Non-train source_story_id {sid} in {e['id']}"

        # De-duplicate aliases and drop 1-char / cross-target collisions deterministically
        clean_aliases: list[str] = []
        for a in e["aliases"]:
            s = str(a).strip()
            if len(s) < 2 or s in clean_aliases:
                continue
            if s in alias_owner and alias_owner[s] != e["target_name"]:
                continue
            alias_owner[s] = e["target_name"]
            clean_aliases.append(s)
        e["aliases"] = clean_aliases

    # Re-validate after alias cleanup
    jsonschema.validate(pack_doc, schema)
    RelationshipsPack.model_validate(pack_doc)


async def main_async(args: argparse.Namespace) -> int:
    _configure_utf8_stdio()
    # Prevent NO_PROXY="[::1]" crash on httpx/OpenAI SDK
    os.environ.pop("NO_PROXY", None)
    os.environ.pop("no_proxy", None)
    load_dotenv_file(ROOT)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if args.remine or not MINED_CACHE.exists():
        print("[INFO] Mining Mao canon scripts from local raw CSVs (train-only evidence gating)...")
        mined = mine_mao_evidence()
        MINED_CACHE.write_text(json.dumps(mined, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        mined = json.loads(MINED_CACHE.read_text(encoding="utf-8"))
        print(f"[INFO] Loaded cached mined evidence from {MINED_CACHE.relative_to(ROOT)}")

    print(
        f"[INFO] Source: {mined['source_repo']} @ commit {mined['source_repo_commit']} "
        f"(files_scanned={mined['files_scanned']}, deduped Mao-speaking stories={mined['mao_speaking_stories_deduped']})"
    )

    model = args.model
    targets = mined["targets"]
    # Rebuild curated order of available keys
    ordered_keys = [k for k in TARGET_ORDER if k in targets]

    cache_map = {} if args.rebuild_llm else _load_llm_cache(LLM_CACHE)
    results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str, str]] = []

    if args.repost:
        # Re-apply current post_validate_entry to latest cached card per target key (pure offline)
        latest_by_key: dict[str, dict[str, Any]] = {}
        if LLM_CACHE.exists():
            for line in LLM_CACHE.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    if obj.get("key"):
                        latest_by_key[obj["key"]] = obj["entry"]
        for k in ordered_keys:
            if k in latest_by_key:
                results[k] = post_validate_entry(k, latest_by_key[k], targets[k])
            else:
                ck = _cache_key_for_target(k, targets[k], model)
                pending.append((k, ck))
        if not pending:
            entries = [results[k] for k in ordered_keys]
            out_doc = {
                "version": "1.0.0",
                "character_id": "arimura_mao",
                "split_policy": "train_only",
                "entries": entries,
            }
            _enforce_global_invariants(out_doc)
            OUT_PATH.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[PASS] Re-postprocessed {len(entries)} cached cards offline into {OUT_PATH.relative_to(ROOT)}")
            return 0
    for key in ordered_keys:
        ck = _cache_key_for_target(key, targets[key], model)
        if ck in cache_map and not args.rebuild_llm:
            results[key] = cache_map[ck]
        else:
            pending.append((key, ck))

    print(f"[INFO] LLM cache hits: {len(results)} / {len(ordered_keys)}; to call DeepSeek: {len(pending)}")

    if pending:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            print("[ERROR] DEEPSEEK_API_KEY missing in environment/.env", file=sys.stderr)
            return 1
        base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()

        http_client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(120.0))
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=http_client)
        sem = asyncio.Semaphore(6)
        try:
            async def _run_one(key: str, ck: str) -> tuple[str, str, dict[str, Any]]:
                entry = await _distill_one(client, model, key, targets[key], sem)
                return key, ck, entry

            done_count = 0
            tasks = [asyncio.create_task(_run_one(k, ck)) for k, ck in pending]
            for coro in asyncio.as_completed(tasks):
                key, ck, entry = await coro
                results[key] = entry
                with LLM_CACHE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"cache_key": ck, "key": key, "entry": entry}, ensure_ascii=False) + "\n")
                done_count += 1
                print(f"[INFO] Distilled {key} ({done_count}/{len(pending)})")
        finally:
            await http_client.aclose()

    entries = [results[k] for k in ordered_keys]
    final_doc: dict[str, Any] = {
        "version": "1.0.0",
        "character_id": "arimura_mao",
        "split_policy": "train_only",
        "entries": entries,
    }
    _enforce_global_invariants(final_doc)

    OUT_PATH.write_text(json.dumps(final_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[PASS] Wrote {len(final_doc['entries'])} train-only relationship cards for arimura_mao to "
        f"{OUT_PATH.relative_to(ROOT)}"
    )
    for e in final_doc["entries"]:
        print(f"  - {e['id']}: {e['target_name']} (train stories={len(e['source_story_ids'])}, priority={e['priority']})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build train-only arimura_mao relationships.json")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--remine", action="store_true", help="Re-mine local raw CSVs ignoring mined cache")
    parser.add_argument("--rebuild-llm", action="store_true", help="Ignore LLM cache and call DeepSeek for all targets")
    parser.add_argument("--repost", action="store_true", help="Re-run deterministic post-validation on cached LLM cards offline")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
