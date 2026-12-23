#!/usr/bin/env python3
"""Deterministic offline enrichment of a character pack from verified corpus facts.

Character-agnostic pipeline (no online LLM calls, zero invented facts):
1. Converts verified corpus/canon/identity.jsonl + world_facts.jsonl rows into lorebook entries
   (or merges with matching existing entries while preserving their id/title).
2. Filters extraction-tooling meta notes, Japanese voice excerpts, and single-char triggers.
3. Adds cross-story macro arc cards (episode_kind="macro") from game_story_structure facts and
   hierarchical arc_path breadcrumbs to every CanonEpisode.
4. Appends concise official profile stats into character_card.identity.background (bumping version).
5. Enforces the exact holdout anti-leakage rule used by scripts/validate_assets.py before writing.

Usage:
  python scripts/enrich_canon_pack.py --character fujita_kotone --apply
  (omit --apply for dry-run summary only)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

CATEGORY_LABELS: dict[str, str] = {
    "pstory": "育成主线",
    "dear": "亲爱度剧情",
    "unit": "组合剧情",
    "cidol": "角色育成剧情",
    "csprt": "支援卡剧情",
    "pevent": "活动剧情",
    "event": "学园活动剧情",
    "live": "演出剧情",
    "pgrowth": "成长剧情",
    "startup": "特别日常",
    "tutorial": "初始剧情",
}

SKIP_CATEGORIES = {"home_voice_status", "voice_excerpt"}
META_TOOL_PATTERNS = ("gkmasobjectmanager", "sud_vo_", "字幕提取", "提取说明", "数据解包", "sud_text")
STAGE_SUFFIX_RE = re.compile(r"（[^（）]{0,10}解锁）")
KANA_PAREN_RE = re.compile(r"（[^（）]*[぀-ヿ][^（）]*）")
JAPANESE_LONG_RUN_RE = re.compile(r"[぀-ヿ]{4,}")

PROFILE_HINT_WORDS = (
    "生日", "血型", "身高", "体重", "三围", "年龄", "星座", "出身", "声优", "cv",
    "兴趣", "爱好", "特技", "特长", "译名", "罗马音", "同学", "班级", "年级",
)
CARD_EXTRA_TRIGGERS = ("育成卡", "卡牌", "卡名", "SSR", "SR")
STOP_TRIGGERS = {"官方", "设定", "角色", "个人曲", "曲目", "剧情", "简介", "概览"}
_SYMBOL_STRIP_RE = re.compile(r"[♡☆★!！？?~～·・\s]+")
_CJK_RE = re.compile(r"[一-鿿]")
_CN_ORDINALS = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八"}
_EN_SUFFIX = {1: "st", 2: "nd", 3: "rd"}
SOLO_OVERVIEW_ID = "lore_solo_song_overview"


def _unclosed_bracket(text: str) -> bool:
    return any(text.count(a) != text.count(b) for a, b in (("《", "》"), ("【", "】"), ("「", "」")))


def _is_clean_trigger(term: Any, min_chars: int = 2) -> bool:
    return (
        isinstance(term, str)
        and len(term.strip()) >= min_chars
        and not _unclosed_bracket(term)
    )


def _dedup_terms(terms: list[str], cap: int = 24) -> list[str]:
    return list(dict.fromkeys(t for t in terms if _is_clean_trigger(t)))[:cap]


def _solo_ordinal_from_title(title: str) -> tuple[int, str] | None:
    """Extract explicit (ordinal, song_name) from a solo-song title; never guess unlabeled order."""
    if "个人曲" not in title and not re.search(r"\d(?:st|nd|rd|th)", title, re.I):
        return None
    m_song = re.search(r"《([^》]+)》", title)
    if not m_song:
        return None
    song_name = m_song.group(1).strip()
    m_num = re.search(r"\b(\d)(st|nd|rd|th)", title, re.I)
    num: int | None = None
    if m_num:
        num = int(m_num.group(1))
    else:
        m_cn = re.search(r"第([一二三四五六七八])首", title)
        if m_cn:
            num = next((k for k, v in _CN_ORDINALS.items() if v == m_cn.group(1)), None)
    if num is None or num not in _CN_ORDINALS:
        return None
    return num, song_name


def _ordinal_solo_triggers(num: int) -> list[str]:
    cn = _CN_ORDINALS.get(num)
    if not cn:
        return []
    suf = _EN_SUFFIX.get(num, "th")
    trigs = [
        f"第{cn}首个人曲", f"第{cn}首单曲",
        f"第{num}首个人曲", f"第{num}首单曲",
        f"{num}{suf}单曲", f"{num}{suf}个人曲",
    ]
    if num == 1:
        trigs += ["出道曲", "首支单曲", "第一张单曲", "首张单曲"]
    return trigs


def _is_overview_title(title: str) -> bool:
    return any(k in title for k in ("其他", "列表", "清单"))


def _fact_priority(row: dict[str, Any]) -> int:
    title = str(row.get("title", ""))
    if row.get("category") == "game_cards" and _is_overview_title(title):
        return 72
    return 65


def compact_text(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def char_4grams(text: str) -> set[str]:
    return {text[i : i + 4] for i in range(max(0, len(text) - 3))}


def holdout_leak_reasons(
    texts: list[str], holdout_prompts: list[str], *, verbatim_min_chars: int = 12,
    containment_threshold: float = 0.65,
) -> list[str]:
    """Same rule as scripts/validate_assets.py find_holdout_leaks."""
    norm_assets = [compact_text(t) for t in texts if len(compact_text(t)) >= verbatim_min_chars]
    asset_grams = [(a, char_4grams(a)) for a in norm_assets]
    leaks: list[str] = []
    for q in holdout_prompts:
        nq = compact_text(q)
        if len(nq) < verbatim_min_chars:
            continue
        q4 = char_4grams(nq)
        for na, a4 in asset_grams:
            if nq in na:
                leaks.append(f"verbatim overlap with holdout ({q[:20]})")
                break
            if q4 and len(q4 & a4) / len(q4) >= containment_threshold:
                leaks.append(f"4gram overlap >= {containment_threshold} with holdout ({q[:20]})")
                break
    return leaks


def load_holdout_prompts(root: Path = ROOT) -> list[str]:
    out: list[str] = []
    holdout_dir = root / "evals" / "datasets" / "holdout"
    if not holdout_dir.is_dir():
        return out
    for hf in sorted(holdout_dir.glob("*.jsonl")):
        for raw in hf.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            for key in ("question", "input", "post_rollback_question"):
                if isinstance(row.get(key), str) and row[key].strip():
                    out.append(row[key])
            for t in row.get("turns") or []:
                if isinstance(t, str) and t.strip():
                    out.append(t)
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def clean_fact_text(fact: str) -> str:
    text = KANA_PAREN_RE.sub("", fact)
    text = re.sub(r"\s+", " ", text).strip(" ，,；;")
    if text and not text.endswith(("。", "！", "!", "？")):
        text += "。"
    return text


def is_usable_fact(row: dict[str, Any]) -> bool:
    if row.get("category") in SKIP_CATEGORIES:
        return False
    fact = str(row.get("fact", ""))
    low = fact.lower()
    if any(p in low for p in META_TOOL_PATTERNS):
        return False
    cleaned = clean_fact_text(fact)
    if len(cleaned) < 6:
        return False
    # Avoid embedding long untranslated Japanese sentence runs into Chinese fact blocks.
    # Individual Japanese proper nouns / card titles (short kana runs) are allowed.
    longest_kana = max(
        (len(m.group(0)) for m in JAPANESE_LONG_RUN_RE.finditer(cleaned)), default=0
    )
    if longest_kana >= 20:
        return False
    return True


def _fact_triggers(row: dict[str, Any]) -> list[str]:
    title = str(row.get("title", ""))
    fact = clean_fact_text(str(row.get("fact", "")))
    blob = title + " " + fact
    cat = str(row.get("category", ""))
    out: list[str] = []

    def add(term: str) -> None:
        t = term.strip().strip("《》【】「」")
        if len(t) >= 2 and t not in out:
            out.append(t)
        ts = _SYMBOL_STRIP_RE.sub("", t)
        if ts != t and len(ts) >= 2 and ts not in out:
            out.append(ts)

    if cat == "game_cards" and not _is_overview_title(title):
        # Specific cards trigger on their own card name only (not generic SSR/卡牌).
        for card_name in re.findall(r"【([^】]+)】", title):
            add(card_name)
        if not out:
            add(title.split("】")[-1][:12])
        return out[:12]

    for ent in row.get("entities") or []:
        if isinstance(ent, str) and len(ent.strip()) >= 2 and len(compact_text(ent)) >= 2:
            add(ent.strip())
            if " " in ent.strip():
                add(ent.replace(" ", ""))

    for m in re.finditer(
        r"\d{1,2}月\d{1,2}日|\d{1,2}岁|\d{2,3}cm|\d{2,3}kg|[A-Za-z]{1,3}型|第\d+卷|第\d+话|第\d+章|\d+卷",
        blob,
    ):
        add(m.group(0))
    for step in ("STEP1", "STEP2", "STEP3"):
        if step in blob:
            add(step)
            add(f"{step[:4]} {step[4]}")
    if "step" in blob.lower() and "STEP" not in blob:
        add("STEP")
    for w in PROFILE_HINT_WORDS:
        if w.lower() in blob.lower():
            add(w.upper() if w == "cv" else w)

    if cat == "game_cards" and _is_overview_title(title):
        for t in CARD_EXTRA_TRIGGERS:
            add(t)
    elif cat == "official_music":
        for song in re.findall(r"《([^》]+)》", title):
            add(song)
        if _is_overview_title(title):
            # Group/unit overview never hijacks bare "单曲" solo-single questions.
            for t in ("歌曲", "组合曲", "全体曲"):
                add(t)
            if "个人" in title:
                add("单曲")
        else:
            ord_info = _solo_ordinal_from_title(title)
            if ord_info is not None:
                for t in _ordinal_solo_triggers(ord_info[0]):
                    add(t)
    elif cat == "official_manga":
        if "简介" in title or "概览" in title:
            add("漫画")
        if "4コマ" in title or "4コマ" in blob:
            for t in ("四格", "4コマ", "短篇"):
                add(t)

    if "脸蛋" in fact or "外貌" in fact:
        add("外貌")
    if "自我评价低" in fact:
        add("没自信")
    if "姓名" in title or "名字" in title:
        add("名字")

    # Title-derived short topic chunks (>=2 chars, non-generic fragments).
    clean_title = STAGE_SUFFIX_RE.sub("", title)
    for chunk in re.split(r"[（(、与的和）)～~\d\s]+", clean_title):
        chunk = chunk.strip("《》【】：: ")
        if (
            2 <= len(chunk) <= 10
            and _CJK_RE.search(chunk)
            and chunk not in STOP_TRIGGERS
            and not _unclosed_bracket(chunk)
            and not JAPANESE_LONG_RUN_RE.search(chunk)
        ):
            add(chunk)
    if not out:
        add(clean_title[:12] if len(clean_title) >= 2 else "设定")
    return out[:16]


def enrich_lorebook(
    lorebook: dict[str, Any],
    fact_rows: list[dict[str, Any]],
    holdout_prompts: list[str],
) -> dict[str, Any]:
    valid_cfact_ids = {
        f"lore_cfact_{r['id']}"[:96] for r in fact_rows if is_usable_fact(r)
    }
    entries = [
        dict(e)
        for e in lorebook.get("entries", [])
        if not (str(e.get("id", "")).startswith("lore_cfact_") and e["id"] not in valid_cfact_ids)
    ]
    for e in entries:
        e["title"] = STAGE_SUFFIX_RE.sub("", str(e.get("title", ""))).strip()
        trig_list = [t for t in e.get("triggers", []) if _is_clean_trigger(t)]
        # Pre-existing group/unit song lists must not hijack bare solo-single queries via "单曲".
        if ("全体曲" in e["title"] or "组合曲" in e["title"]) and "个人" not in e["title"]:
            trig_list = [t for t in trig_list if t not in ("单曲",)]
        e["triggers"] = list(dict.fromkeys(trig_list))
        if not e["triggers"]:
            e["triggers"] = [e["title"][:8]] if e["title"] else ["设定"]

    by_id = {e["id"]: e for e in entries}
    used_targets: set[str] = set()

    for row in fact_rows:
        if not is_usable_fact(row):
            continue
        fact_id = f"lore_cfact_{row['id']}"[:96]
        new_triggers = _fact_triggers(row)
        new_content = clean_fact_text(str(row["fact"]))
        if holdout_leak_reasons([new_content, *new_triggers], holdout_prompts):
            continue

        # Never merge two fact rows into the same pre-existing entry, and never touch flag-locked entries.
        target: dict[str, Any] | None = by_id.get(fact_id)
        prio = _fact_priority(row)
        exclude_trig = (
            ["卡牌", "卡名", "SSR", "SR"]
            if "姓名" in str(row.get("title", ""))
            else []
        )
        if target is not None:
            target["triggers"] = new_triggers
            target["content"] = new_content
            target["title"] = STAGE_SUFFIX_RE.sub("", str(row["title"])).strip()[:40]
            target["priority"] = prio
            target["vectorized"] = False
            target["exclude_triggers"] = exclude_trig
            target["scan_depth"] = 0
            continue

        if row.get("id") == "id_basic_stats":
            for e in entries:
                if (
                    "生日" in e.get("title", "")
                    and not e.get("required_flags")
                    and e["id"] not in used_targets
                    and not e["id"].startswith("lore_cfact_")
                ):
                    target = e
                    used_targets.add(e["id"])
                    break

        if target is None:
            # Normalized-title dedup: merge fact row into an existing pre-fact entry (e.g. spacing
            # differences like "1st 个人曲" vs "1st个人曲") instead of appending a duplicate card.
            want_key = re.sub(r"[\W_]+", "", str(row.get("title", "")).lower())
            if want_key:
                for e in entries:
                    if (
                        not e["id"].startswith("lore_cfact_")
                        and e["id"] not in used_targets
                        and not e.get("required_flags")
                        and re.sub(r"[\W_]+", "", str(e.get("title", "")).lower()) == want_key
                    ):
                        target = e
                        used_targets.add(e["id"])
                        break

        if target is not None:
            target["content"] = new_content
            target["triggers"] = list(dict.fromkeys([*new_triggers, *target["triggers"]]))[:20]
            target["priority"] = max(int(target.get("priority", 50)), prio)
            target["vectorized"] = False
            if row.get("id") == "id_basic_stats":
                target["self_profile_only"] = True
        else:
            entry: dict[str, Any] = {
                "id": fact_id,
                "title": STAGE_SUFFIX_RE.sub("", str(row["title"])).strip()[:40],
                "triggers": new_triggers,
                "content": new_content,
                "priority": prio,
                "min_relationship_stage": "stranger",
                "required_flags": [],
                "enabled": True,
                "scan_depth": 0,
                "vectorized": False,
                "exclude_triggers": exclude_trig,
            }
            entries.append(entry)
            by_id[fact_id] = entry

    # Narrow slogan trigger with secondary keys so casual praise ("你好可爱") does not fire it.
    for e in entries:
        if (
            "世界第一可爱" in e.get("triggers", [])
            and not e.get("secondary_triggers")
            and not e.get("required_flags")
        ):
            if "可爱" not in e["triggers"]:
                e["triggers"].append("可爱")
            e["secondary_triggers"] = ["为什么", "总把", "招牌", "目标", "口号"]

    # Structural solo-song & graduation-tease trigger completion (character-agnostic, title-driven).
    solo_order: dict[int, str] = {}
    other_solo: list[str] = []
    for e in entries:
        if e.get("id") == SOLO_OVERVIEW_ID:
            continue
        title = str(e.get("title", ""))
        content = str(e.get("content", ""))
        ord_info = _solo_ordinal_from_title(title)
        if ord_info is not None and not e.get("required_flags"):
            num, song_name = ord_info
            solo_order[num] = song_name
            e["triggers"] = _dedup_terms(
                [*_ordinal_solo_triggers(num), *e.get("triggers", [])]
            )
        elif "个人曲" in title and not e.get("required_flags"):
            m_song = re.search(r"《([^》]+)》", title)
            if m_song:
                sname = m_song.group(1).strip()
                if sname not in other_solo:
                    other_solo.append(sname)
            if "个人曲" not in e["triggers"]:
                e["triggers"] = _dedup_terms([*e.get("triggers", []), "个人曲"])

        # Romance/retirement promise meme: allow "等你到毕业" variants via secondary narrowing keys.
        if (
            not e.get("required_flags")
            and "引退" in content
            and "恋人" in content
        ):
            e["triggers"] = _dedup_terms(["毕业", "引退", *e.get("triggers", [])])
            e["secondary_triggers"] = list(
                dict.fromkeys(
                    [
                        *(e.get("secondary_triggers") or []),
                        "等你", "让我等", "等琴音", "引退", "恋爱", "恋人",
                    ]
                )
            )

    if solo_order or other_solo:
        ord_trigs: list[str] = []
        for num in sorted(solo_order):
            ord_trigs.extend(_ordinal_solo_triggers(num))
        overview_trigs = _dedup_terms(
            [
                "什么歌", "哪些歌", "唱过什么歌", "会唱什么歌", "你的歌",
                "个人单曲", "代表曲", "歌曲清单", *ord_trigs,
            ],
            cap=24,
        )
        parts: list[str] = []
        if solo_order:
            seq = "、".join(
                f"{num}{_EN_SUFFIX.get(num, 'th')}《{solo_order[num]}》"
                for num in sorted(solo_order)
            )
            parts.append(f"有明确顺序的个人单曲：{seq}")
        if other_solo:
            others = "".join(f"《{name}》" for name in other_solo[:8])
            parts.append(f"其他已确认个人曲：{others}")
        existing_ov = by_id.get(SOLO_OVERVIEW_ID)
        extra_trigs: list[str] = []
        custom_suffix = ""
        if existing_ov is not None:
            extra_trigs = [
                t for t in (existing_ov.get("triggers") or []) if t not in overview_trigs
            ]
            prev_c = str(existing_ov.get("content", ""))
            if "。" in prev_c:
                custom_suffix = prev_c.split("。", 1)[1].strip()
        overview_content = "；".join(parts) + "。" + custom_suffix
        overview_entry = {
            "id": SOLO_OVERVIEW_ID,
            "title": "个人单曲顺序与个人曲清单",
            "triggers": list(dict.fromkeys([*overview_trigs, *extra_trigs]))[:32],
            "content": overview_content,
            "priority": 86,
            "min_relationship_stage": "stranger",
            "required_flags": [],
            "enabled": True,
            "scan_depth": 0,
            "vectorized": False,
            "exclude_triggers": [],
            "secondary_triggers": [],
        }
        if existing_ov is not None:
            existing_ov.clear()
            existing_ov.update(overview_entry)
        else:
            entries.insert(0, overview_entry)
            by_id[SOLO_OVERVIEW_ID] = overview_entry

    return {**lorebook, "entries": entries, "lorebook_version": "2.2.0"}


def build_macro_episodes(
    fact_rows: list[dict[str, Any]], character_name: str
) -> list[dict[str, Any]]:
    macros: list[dict[str, Any]] = []
    for row in fact_rows:
        if row.get("category") != "game_story_structure" or not is_usable_fact(row):
            continue
        fact = clean_fact_text(str(row["fact"]))
        title = str(row["title"]).strip()
        entities = [e for e in row.get("entities", []) if isinstance(e, str) and len(e.strip()) >= 2]
        kws: list[str] = []
        for t in [*entities, *_fact_triggers(row), "主线", "剧情", "经历"]:
            if len(t.strip()) >= 2 and t not in kws:
                kws.append(t)
        macros.append(
            {
                "id": f"macro_{row['id']}"[:96],
                "story_id": f"macro:{row['id']}",
                "story_category": "macro_arc",
                "title": title[:60],
                "summary": fact[:390],
                "participants": [character_name],
                "entities": entities[:12],
                "keywords": kws[:16],
                "emotional_arc": "回顾与感慨",
                "min_relationship_stage": "stranger",
                "required_flags": [],
                "priority": 88,
                "split": "train",
                "enabled": True,
                "arc_path": "成长与剧情总览",
                "episode_kind": "macro",
                "recall_hint": "",
            }
        )
    return macros


def enrich_canon_episodes(
    canon_pack: dict[str, Any],
    fact_rows: list[dict[str, Any]],
    character_name: str,
) -> dict[str, Any]:
    episodes: list[dict[str, Any]] = []
    for ep in canon_pack.get("episodes", []):
        if ep.get("story_category") == "macro_arc" or str(ep.get("id", "")).startswith("macro_wf_"):
            continue
        e = dict(ep)
        label = CATEGORY_LABELS.get(str(e.get("story_category", "")), str(e.get("story_category", "")))
        e["arc_path"] = label[:120]
        e["episode_kind"] = "episode"
        e.setdefault("recall_hint", "")
        episodes.append(e)
    macros = build_macro_episodes(fact_rows, character_name)
    episodes.extend(macros)
    return {**canon_pack, "version": "1.1.0", "episodes": episodes}


def _bump_minor(version: str) -> str:
    parts = str(version).split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
        return f"{major}.{minor + 1}.0"
    except (ValueError, IndexError):
        return "1.1.0"


def enrich_character_card(
    card: dict[str, Any], identity_rows: list[dict[str, Any]], holdout_prompts: list[str]
) -> dict[str, Any]:
    card_out: dict[str, Any] = json.loads(json.dumps(card, ensure_ascii=False))
    raw_bg = card_out["identity"]["background"]
    # Idempotency: strip any suffix previously appended by this script before rebuilding.
    cut_positions = [
        pos for marker in ("。官方档案：", "。姓名资料：", " 官方档案：")
        if (pos := raw_bg.find(marker)) >= 0
    ]
    base_bg = raw_bg[: min(cut_positions)].rstrip("。") if cut_positions else raw_bg.rstrip("。")

    extra_parts: list[str] = []
    for row in identity_rows:
        if row.get("id") == "id_basic_stats" and is_usable_fact(row):
            extra_parts.append("官方档案：" + clean_fact_text(str(row["fact"])))
        elif row.get("id") == "id_name_jp_zh" and is_usable_fact(row):
            extra_parts.append("姓名资料：" + clean_fact_text(str(row["fact"])))
    addition = " ".join(s for s in extra_parts if s)
    if addition and holdout_leak_reasons([addition], holdout_prompts):
        short = re.sub(r"姓名资料：[^。]*。", "", addition).strip()
        addition = short if not holdout_leak_reasons([short], holdout_prompts) else ""

    new_bg = (base_bg + "。" + addition)[:900] if addition else base_bg
    if new_bg != raw_bg:
        card_out["identity"]["background"] = new_bg
        card_out["version"] = _bump_minor(str(card_out.get("version", "2.0.0")))
    else:
        card_out["identity"]["background"] = raw_bg
    return card_out


def run_for_character(root: Path, character_id: str, apply: bool) -> dict[str, Any]:
    corpus_dir = root / "corpus" / character_id
    char_dir = root / "characters" / character_id
    identity_rows = _read_jsonl(corpus_dir / "canon" / "identity.jsonl")
    world_rows = _read_jsonl(corpus_dir / "canon" / "world_facts.jsonl")
    fact_rows = [*identity_rows, *world_rows]
    holdout_prompts = load_holdout_prompts(root)

    card_path = char_dir / "character_card.json"
    lore_path = char_dir / "lorebook.json"
    canon_path = char_dir / "canon_episodes.json"

    card_in = json.loads(card_path.read_text(encoding="utf-8"))
    lore_in = json.loads(lore_path.read_text(encoding="utf-8"))
    char_name = str(card_in.get("name", character_id))

    lore_out = enrich_lorebook(lore_in, fact_rows, holdout_prompts)
    card_out = enrich_character_card(card_in, identity_rows, holdout_prompts)
    canon_out = (
        enrich_canon_episodes(
            json.loads(canon_path.read_text(encoding="utf-8")), fact_rows, char_name
        )
        if canon_path.exists()
        else None
    )

    summary = {
        "character_id": character_id,
        "lore_entries_before": len(lore_in.get("entries", [])),
        "lore_entries_after": len(lore_out["entries"]),
        "canon_episodes_after": len(canon_out["episodes"]) if canon_out else 0,
        "macro_episodes": sum(
            1 for e in (canon_out["episodes"] if canon_out else []) if e.get("episode_kind") == "macro"
        ),
        "card_version": card_out.get("version"),
        "applied": apply,
    }
    if apply:
        card_path.write_text(json.dumps(card_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        lore_path.write_text(json.dumps(lore_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if canon_out is not None:
            canon_path.write_text(
                json.dumps(canon_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True, help="Character pack id (characters/<id>/)")
    parser.add_argument("--apply", action="store_true", help="Write changes to character pack JSONs")
    args = parser.parse_args()
    summary = run_for_character(ROOT, args.character, args.apply)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
