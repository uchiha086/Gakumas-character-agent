#!/usr/bin/env python3
"""Build shared_canon/world_canon.json and per-character knowledge_view.json.

Combines:
  1. Official /idol/ profile pages cached by scripts/fetch_official_pages.py (verified).
  2. Official guide/special pages and curated primary script line evidence.
  3. DeepSeek world-rule/bio fact mining and story event distillation from local CSVs,
     with deterministic file+row evidence lookup and per-prompt cache in
     data/shared_canon_cache/ (--offline replays ONLY that cache).

Usage:
  E:/Anaconda/python.exe scripts/build_shared_canon.py
  E:/Anaconda/python.exe scripts/build_shared_canon.py --offline
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import jsonschema
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.adapters.asset_loader import load_dotenv_file  # noqa: E402
from backend.engine.shared.models import (  # noqa: E402
    CharacterKnowledgeView,
    WorldCanonPack,
)

from scripts.fetch_official_pages import parse_idol_profile  # noqa: E402
from scripts.import_corpus import (  # noqa: E402
    MULTI_SPEAKER_SPLIT_RE,
    _assign_split,
    _canonical_story_id_and_category,
    _read_story_csv,
)
from scripts.world_canon_sources import (  # noqa: E402
    ALLOWED_SCRIPT_PREDS,
    CURATED_FACT_SPECS,
    CURATED_RELATION_SPECS,
    EXTRA_WORLD_ENTITIES,
    EXTRA_WORLD_FACTS,
    IDOL_SEEDS,
    OFFICIAL_BASE,
    OTHER_ENTITY_SEEDS,
    PRED_KEYWORDS,
    PROFILE_PRED_MAP,
    PROFILE_STAT_PREDS,
    RULE_PREDICATES,
    ZODIAC_ZH,
)

OFFICIAL_CACHE = ROOT / "data/raw_sources/official_web"
ADAPTED_ROOT = ROOT / "data/raw_sources/gakuen-adapted-stories/data/adv"
CAMPUS_ROOT = ROOT / "data/raw_sources/Campus-Story/CSV"
LLM_CACHE_DIR = ROOT / "data/shared_canon_cache"
SHARED_DIR = ROOT / "shared_canon"
WORLD_CANON_PATH = SHARED_DIR / "world_canon.json"
SUMMARY_PATH = SHARED_DIR / "build_summary.json"
SCHEMA_DIR = ROOT / "schemas"

SKIP_SPEAKER_NAMES = frozenset({"__narration__", "__title__", "", "info", "译者", "{user}", "{select}"})
EXCLUDE_PROMPT_SPEAKERS = frozenset({"info", "译者", "__title__", "{select}"})
HISTORY_MINIMA = 15
FACT_TEXT_MAX = 200

_HAN_RE = re.compile(r"[一-鿿]")


@dataclass
class StoryRec:
    story_id: str
    category: str
    rel_path: str  # path relative to ADAPTED_ROOT or CAMPUS_ROOT
    repo_rel_path: str  # path relative to repo ROOT (posix)
    lines: list[dict[str, Any]]  # line_index, row_id, speaker, jp_text


# ---------------------------------------------------------------------------
# Local story loading & speaker math
# ---------------------------------------------------------------------------


def load_stories() -> dict[str, StoryRec]:
    """Load deduplicated canonical stories from adapted first, Campus-only stems after."""
    cache_path = LLM_CACHE_DIR / "story_index_v1.json"
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("version") == 1 and isinstance(data.get("stories"), list):
                out: dict[str, StoryRec] = {}
                for row in data["stories"]:
                    rec = StoryRec(
                        story_id=row["story_id"],
                        category=row["category"],
                        rel_path=row["rel_path"],
                        repo_rel_path=row["repo_rel_path"],
                        lines=row["lines"],
                    )
                    out[rec.story_id] = rec
                return out
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    stories: dict[str, StoryRec] = {}
    if ADAPTED_ROOT.exists():
        for p in sorted(ADAPTED_ROOT.rglob("*.csv")):
            sid, cat = _canonical_story_id_and_category(
                p, ADAPTED_ROOT, "gakuen-adapted-stories"
            )
            if sid in stories:
                continue
            raw = _read_story_csv(p)
            stories[sid] = StoryRec(
                story_id=sid,
                category=cat,
                rel_path=p.relative_to(ADAPTED_ROOT).as_posix(),
                repo_rel_path=p.relative_to(ROOT).as_posix(),
                lines=[
                    {
                        "line_index": ln.line_index,
                        "row_id": ln.row_id,
                        "speaker": ln.speaker,
                        "jp_text": ln.jp_text,
                    }
                    for ln in raw
                ],
            )
    if CAMPUS_ROOT.exists():
        for p in sorted(CAMPUS_ROOT.rglob("*.csv")):
            sid = p.stem
            if sid in stories:
                continue
            raw = _read_story_csv(p)
            rel = p.relative_to(CAMPUS_ROOT)
            cat = rel.parts[0] if rel.parts else "unknown"
            stories[sid] = StoryRec(
                story_id=sid,
                category=cat,
                rel_path=rel.as_posix(),
                repo_rel_path=p.relative_to(ROOT).as_posix(),
                lines=[
                    {
                        "line_index": ln.line_index,
                        "row_id": ln.row_id,
                        "speaker": ln.speaker,
                        "jp_text": ln.jp_text,
                    }
                    for ln in raw
                ],
            )

    LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "stories": [
            {
                "story_id": s.story_id,
                "category": s.category,
                "rel_path": s.rel_path,
                "repo_rel_path": s.repo_rel_path,
                "lines": s.lines,
            }
            for s in sorted(stories.values(), key=lambda x: x.story_id)
        ],
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return stories


def speaker_tokens(speaker: str) -> set[str]:
    return {
        part.strip()
        for part in MULTI_SPEAKER_SPLIT_RE.split(speaker or "")
        if part.strip()
    }


def story_exact_speakers(story: StoryRec) -> set[str]:
    out: set[str] = set()
    for ln in story.lines:
        out |= speaker_tokens(ln["speaker"])
    return out


# ---------------------------------------------------------------------------
# Entity registry construction
# ---------------------------------------------------------------------------


def dedup_str(items: list[str], min_len: int = 2) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = item.strip()
        if len(s) < min_len or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def build_entities(
    profiles_by_slug: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    """Return (entities, alias_to_id, speaker_to_entity_id)."""
    entities: list[dict[str, Any]] = []

    for seed in IDOL_SEEDS:
        sid = str(seed["id"])
        slug = str(seed["slug"])
        prof = profiles_by_slug[slug]
        name_ja = str(prof["name_ja"])
        name_zh = str(seed["name_zh"])
        code = str(seed["code"])
        speaker_names = [str(s) for s in seed["speaker_names"]]
        profile_url = (
            f"{OFFICIAL_BASE}/idol/"
            if slug == "saki"
            else f"{OFFICIAL_BASE}/idol/{slug}/"
        )
        extra = [str(a) for a in seed["extra_aliases"]]
        raw_aliases = (
            [name_ja, name_ja.replace(" ", ""), name_zh, code]
            + extra
            + [sp for sp in speaker_names if len(sp) >= 2]
            + [str(prof["name_en"])]
        )
        if slug != "china":
            raw_aliases.append(slug)
        aliases = dedup_str(raw_aliases, min_len=2)
        entities.append(
            {
                "id": sid,
                "entity_type": "person",
                "name_ja": name_ja,
                "name_zh": name_zh,
                "aliases": aliases,
                "character_id": str(seed["character_id"]),
                "code": code,
                "speaker_names": speaker_names,
                "profile_url": profile_url,
                "summary_zh": str(seed["summary_zh"]),
            }
        )

    for seed in OTHER_ENTITY_SEEDS:
        speaker_names = [str(s) for s in seed["speaker_names"]]
        code = str(seed["code"])
        name_ja = str(seed["name_ja"])
        name_zh = str(seed["name_zh"])
        raw_aliases = (
            list(seed["aliases"])
            + [name_ja, name_ja.replace(" ", ""), name_zh]
            + [sp for sp in speaker_names if len(sp) >= 2]
            + ([code] if code else [])
        )
        entities.append(
            {
                "id": str(seed["id"]),
                "entity_type": str(seed["entity_type"]),
                "name_ja": name_ja,
                "name_zh": name_zh,
                "aliases": dedup_str(raw_aliases, min_len=2),
                "character_id": "",
                "code": code,
                "speaker_names": speaker_names,
                "profile_url": str(seed["profile_url"]),
                "summary_zh": str(seed["summary_zh"]),
            }
        )

    alias_owner: dict[str, str] = {}
    speaker_owner: dict[str, str] = {}
    for ent in entities:
        eid = ent["id"]
        for term in [ent["name_ja"], ent["name_zh"], *ent["aliases"]]:
            s = str(term).strip()
            if len(s) < 2:
                continue
            prev = alias_owner.get(s)
            if prev is not None and prev != eid:
                # Drop ambiguous extra alias (keep canonical first owner deterministically)
                if s in ent["aliases"]:
                    ent["aliases"].remove(s)
            else:
                alias_owner[s] = eid
        for sp in ent["speaker_names"]:
            prev = speaker_owner.get(sp)
            if prev is not None and prev != eid:
                raise ValueError(f"Duplicate speaker_names label {sp!r} on {prev} and {eid}")
            speaker_owner[sp] = eid
    return entities, alias_owner, speaker_owner


# ---------------------------------------------------------------------------
# Evidence helpers (programmatic from real CSV rows / cached web markdown)
# ---------------------------------------------------------------------------


def lookup_line(story: StoryRec, row_index: int) -> dict[str, Any] | None:
    for ln in story.lines:
        if ln["line_index"] == row_index:
            return ln
    return None


def make_script_evidence(
    src: list[tuple[str, list[int]]], stories_by_rel: dict[str, StoryRec]
) -> tuple[str, list[str]]:
    texts: list[str] = []
    first_texts: list[str] = []
    refs: list[str] = []
    for s_idx, (rel, indices) in enumerate(src):
        story = stories_by_rel.get(rel)
        if story is None:
            raise ValueError(f"Curated CSV not found: {rel}")
        for idx in indices:
            ln = lookup_line(story, idx)
            if ln is None:
                raise ValueError(f"Row index {idx} missing in {rel}")
            flat = re.sub(r"\s+", " ", ln["jp_text"]).strip()
            if flat and flat not in texts:
                texts.append(flat)
            if s_idx == 0 and flat and flat not in first_texts:
                first_texts.append(flat)
            ref = f"{story.repo_rel_path}#L{idx + 2}"
            if ref not in refs:
                refs.append(ref)
    quote = " / ".join((first_texts or texts)[:2])
    if len(quote) > 160:
        cut = max(quote.rfind("。", 0, 158), quote.rfind("！", 0, 158), quote.rfind("？", 0, 158))
        if cut >= 40:
            quote = quote[: cut + 1]
        else:
            quote = quote[:157].rstrip() + "…"
    return quote, refs


# ---------------------------------------------------------------------------
# DeepSeek cached async runner
# ---------------------------------------------------------------------------


def compute_cache_key(model: str, system: str, user: str) -> str:
    blob = json.dumps(
        {"model": model, "system": system, "user": user},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class LLMRunner:
    def __init__(
        self,
        *,
        offline: bool,
        force_llm: bool,
        model: str,
        concurrency: int,
    ) -> None:
        self.offline = offline
        self.force_llm = force_llm
        self.model = model
        self.sem = asyncio.Semaphore(concurrency)
        self.client: AsyncOpenAI | None = None
        self.missing_offline: list[str] = []
        self.cache_hits = 0
        self.api_calls = 0
        self._api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        self._base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        # Prompt requirement: bypass broken environment proxies / NO_PROXY [::1].
        for bad in ("NO_PROXY", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ.pop(bad, None)

    def _ensure_client(self) -> AsyncOpenAI:
        if self.offline:
            raise RuntimeError("Offline mode must not create an OpenAI client")
        if not self._api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is missing from environment/.env")
        if self.client is None:
            http_client = httpx.AsyncClient(
                trust_env=False,
                timeout=httpx.Timeout(180.0, connect=30.0),
                follow_redirects=True,
            )
            self.client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                http_client=http_client,
            )
        return self.client

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None

    async def run_json(
        self,
        *,
        kind: str,
        system: str,
        user: str,
        validate: Callable[[dict[str, Any]], bool],
        max_tokens: int = 3600,
    ) -> dict[str, Any]:
        key = compute_cache_key(self.model, system, user)
        cpath = LLM_CACHE_DIR / f"{kind}_{key}.json"
        if not self.force_llm and cpath.exists():
            try:
                cached = json.loads(cpath.read_text(encoding="utf-8"))
                resp = cached.get("response")
                if isinstance(resp, dict) and validate(resp):
                    self.cache_hits += 1
                    return resp
            except (json.JSONDecodeError, OSError):
                pass

        if self.offline:
            self.missing_offline.append(f"{kind}:{key[:16]}")
            raise RuntimeError(f"Missing LLM cache in --offline mode: {cpath.name}")

        async with self.sem:
            # Re-check inside semaphore in case duplicate prompts were queued.
            if not self.force_llm and cpath.exists():
                try:
                    cached = json.loads(cpath.read_text(encoding="utf-8"))
                    resp = cached.get("response")
                    if isinstance(resp, dict) and validate(resp):
                        self.cache_hits += 1
                        return resp
                except (json.JSONDecodeError, OSError):
                    pass

            client = self._ensure_client()
            messages: list[Any] = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            last_err: Exception | None = None
            for attempt in range(1, 5):
                try:
                    self.api_calls += 1
                    completion = await client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        response_format={"type": "json_object"},
                        temperature=0.1,
                        max_tokens=max_tokens,
                    )
                    content = completion.choices[0].message.content or ""
                    parsed = json.loads(content)
                    if not isinstance(parsed, dict):
                        raise ValueError("Response is not a JSON object")
                    if validate(parsed):
                        tmp = cpath.with_suffix(".tmp")
                        tmp.write_text(
                            json.dumps(
                                {"key": key, "kind": kind, "model": self.model, "response": parsed},
                                ensure_ascii=False,
                            ),
                            encoding="utf-8",
                        )
                        tmp.replace(cpath)
                        return parsed
                    last_err = ValueError("Response failed schema/shape validation")
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                if attempt < 4:
                    messages.append(
                        {
                            "role": "user",
                            "content": "上次输出不完整或格式校验失败。请重新只输出完整、合法的 JSON 对象（json），不要省略字段。",
                        }
                    )
                    await asyncio.sleep(3.0 * (2 ** (attempt - 1)))
            raise RuntimeError(f"LLM task {kind} failed after retries: {last_err}")


# ---------------------------------------------------------------------------
# Prompt construction and story selection
# ---------------------------------------------------------------------------


def build_entity_reference_text(entities: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for e in entities:
        short_aliases = "、".join(e["aliases"][:4])
        lines.append(
            f"- {e['id']} | {e['name_ja']} / {e['name_zh']} | type={e['entity_type']} | 别名参考: {short_aliases}"
        )
    return "\n".join(lines)


def render_script_lines(story: StoryRec, max_chars: int = 26000) -> str:
    rendered: list[str] = []
    for ln in story.lines:
        if ln["row_id"] == "select" or ln["speaker"] in EXCLUDE_PROMPT_SPEAKERS:
            continue
        sp = "旁白" if ln["speaker"] in ("__narration__", "") else ln["speaker"]
        text = re.sub(r"\s+", " ", ln["jp_text"]).strip()
        if not text:
            continue
        rendered.append(f"[{ln['line_index']}] ({sp}) {text}")
    out = "\n".join(rendered)
    if len(out) > max_chars:
        head = out[: max_chars // 2]
        tail = out[-(max_chars // 2) :]
        out = head + "\n…（中段过长省略，只引用保留行号）…\n" + tail
    return out


def script_system_prompt(entities: list[dict[str, Any]], max_facts: int) -> str:
    return f"""你是学園アイドルマスター（学园偶像大师）剧本的世界观设定整理器与剧情摘要器。必须只依据用户提供的日文原剧本内容输出合法 JSON（json），严禁编造未出现的设定、数值或关系。

【可引用的实体注册表（subject_entity_id 只能从下列 id 中选取）】
{build_entity_reference_text(entities)}

【提取规则】
1. 区分两类产出：剧情摘要（仅当用户要求时）与世界设定 facts。
2. facts 只收录有跨剧情复用价值的世界观/组织/规则/学校制度/课程/学科/考试/赛事/事务所关系/团体历史/设施/稳定人物身份与性格设定。严禁收录纯游戏 UI 或卡组机制（如技能卡、P饮料、参数面板数值、SP课程按钮操作等），严禁把选择支短选项或台词标签当设定，严禁收录无设定价值的寒暄或一次性玩笑。
3. 每条 fact 必须给出 line_indices（1~3 个直接支撑该事实的方括号行号整数），程序会按行号抽取原文作为证据；绝不引用不存在或未提供的行号。
4. subject_entity_id 必须从上方实体列表中选择最贴切的实体（例如 N.I.A 规则归 term_nia，H.I.F 规则归 term_hif，定期公演「初」归 term_sho_live，企业归 org_100pro / org_961pro，学校归 org_hatsuboshi_gakuen / org_gokugetsu_gakuen）。
5. fact_text 用简体中文（15~180字），自然、自足、主体明确写出该实体的中文名（如「十王龙正…」「極月学园（极月学园）…」建议直接用中文名如「极月学园」），不要用「她」「他」「该公司」等悬空代词，不要出现「脚本」「台词标签」等元话语。
6. fact_layer 取值："world_rule"（规则/制度/赛制/课程）或 "entity_bio"（身份/所属/履历/性格/历史）。非官方页角色不要凭空编造身高、体重、三围、生日、年龄或 CV；除非剧本行里明确写出具体数值，否则一律只写 entity_bio / world_rule。
7. predicate 只能从以下英文标识中选：rule, exam_rule, format, curriculum, mechanics, definition, term, overview, affiliation, role, school_role, history, personality, ability, relationship。其中 world_rule 的 predicate 优先用 rule/exam_rule/format/definition/term/curriculum/mechanics。
8. time_scope：通用规则填 "通用"；特定剧情阶段或会随剧情改变的归属/称号填简短时期（如 "初星篇"、"N.I.A篇"、"H.I.F本戦（新制）"、"SyngUp解散当时"、"SyngUp解散后～移籍后"）。
9. facts 最多输出 {max_facts} 条质量最高、互不重复的设定；若本段没有合格设定则返回空数组 []。

【JSON 输出格式示例】
{{
  "title": "6~20字简洁中文标题",
  "summary": "60~160字简体中文剧情梗概，含起因、经过转折与结果，写出主要角色中文名",
  "keywords": ["4~8个具体中日文关键词"],
  "facts": [
    {{
      "subject_entity_id": "term_nia",
      "predicate": "rule",
      "fact_text": "N.I.A要求参赛者是偶像养成学校的学生，外校偶像也会成为对手。",
      "fact_layer": "world_rule",
      "time_scope": "N.I.A篇",
      "line_indices": [4, 6],
      "keywords": ["参加资格", "外校", "跨校"]
    }}
  ]
}}"""


def story_continuity(story: StoryRec) -> str:
    if story.category in ("unit",) or "world-explanation" in story.rel_path:
        return "game_main"
    n765 = sum(1 for ln in story.lines if "765プロ" in ln["jp_text"])
    if n765 >= 5 or (story.category == "event" and n765 >= 3):
        return "collab"
    return "game_main"


def select_extra_stories(stories: dict[str, StoryRec]) -> list[StoryRec]:
    """Deterministically select 75 extra scripts across dear/cidol/event/pevent/pstory."""
    weights = [
        ("賀陽", 5), ("燐羽", 5), ("藍井", 4), ("撫子", 4), ("白草", 3), ("四音", 4),
        ("月花", 5), ("SyngUp", 4), ("961プロ", 5), ("100プロ", 5), ("プリマステラ", 5),
        ("極月学園", 3), ("NEXT IDOL AUDITION", 4), ("N.I.A", 3), ("H.I.F", 2),
        ("QUARTET", 3), ("十王龍正", 5), ("十王社長", 3), ("黒井", 3), ("一番星", 1),
        ("生徒会", 1), ("初星寮", 1),
    ]
    npc_bonus = {
        "燐羽": 8, "撫子": 8, "四音": 8, "月花": 10, "十王社長": 10,
        "黒井": 8, "学園長": 8, "あさり先生": 4,
    }
    pools: dict[str, list[tuple[StoryRec, int]]] = defaultdict(list)
    for s in sorted(stories.values(), key=lambda x: x.story_id):
        cat = s.category
        if cat not in ("dear", "cidol", "event", "pevent", "pstory"):
            continue
        p = Path(s.rel_path)
        if cat == "event" and not p.stem.startswith("main"):
            continue
        if cat == "pstory":
            if "world-explanation" in s.rel_path or not (
                s.rel_path.startswith("pstory/002/") or s.rel_path.startswith("pstory/003/")
            ):
                continue
        texts: list[str] = []
        spk: Counter[str] = Counter()
        sel_cnt = 0
        for ln in s.lines:
            if ln["row_id"] in ("select", "info", "译者") or ln["speaker"] in ("info", "译者", "__title__"):
                if ln["row_id"] == "select":
                    sel_cnt += 1
                continue
            t = ln["jp_text"].strip()
            if t:
                texts.append(t)
                if ln["speaker"] and ln["speaker"] != "__narration__":
                    spk[ln["speaker"]] += 1
        if len(texts) < 20:
            continue
        full = "\n".join(texts)
        if cat == "pstory" and not ("N.I.A" in full or "FINALE" in full or "H.I.F" in full):
            continue
        score = sum(w * min(full.count(kw), 12) for kw, w in weights)
        for name, bonus in npc_bonus.items():
            if spk[name] >= 3:
                score += bonus
        if cat == "pevent":
            if "cmmn" in s.rel_path or sel_cnt > len(texts) * 0.3:
                continue
            score = int(score * 0.7)
        pools[cat].append((s, score))

    for cat in pools:
        pools[cat].sort(key=lambda pair: (-pair[1], pair[0].story_id))

    quotas = {"dear": 24, "cidol": 16, "event": 22, "pevent": 10, "pstory": 4}
    mandatory_rel: dict[str, list[str]] = {
        "dear": [
            "dear/hkne/006.csv",
            "dear/kcna/014.csv",
            "dear/hmsz/012.csv",
            "dear/hmsz/016.csv",
            "dear/kcna/032.csv",
            "dear/jsna/012.csv",
        ]
    }
    chosen: list[StoryRec] = []
    seen_ids: set[str] = set()
    for cat, quota in quotas.items():
        cat_picked: list[StoryRec] = []
        by_rel = {s.rel_path: s for s, _ in pools[cat]}
        for rel in mandatory_rel.get(cat, []):
            if rel in by_rel and by_rel[rel].story_id not in seen_ids:
                cat_picked.append(by_rel[rel])
                seen_ids.add(by_rel[rel].story_id)
        for s, _score in pools[cat]:
            if len(cat_picked) >= quota:
                break
            if s.story_id in seen_ids:
                continue
            cat_picked.append(s)
            seen_ids.add(s.story_id)
        chosen.extend(cat_picked)
    return chosen


# ---------------------------------------------------------------------------
# LLM task validators
# ---------------------------------------------------------------------------


def make_script_validator(is_summary_task: bool) -> Callable[[dict[str, Any]], bool]:
    def _validate(obj: dict[str, Any]) -> bool:
        facts = obj.get("facts")
        if not isinstance(facts, list):
            return False
        if is_summary_task:
            if not isinstance(obj.get("summary"), str) or len(obj["summary"]) < 30:
                return False
            if not isinstance(obj.get("title"), str) or len(obj["title"].strip()) < 4:
                return False
        return True

    return _validate


def make_batch_validator(expected_ids: set[str]) -> Callable[[dict[str, Any]], bool]:
    def _validate(obj: dict[str, Any]) -> bool:
        results = obj.get("results")
        if not isinstance(results, list):
            return False
        got = {
            str(r.get("file_id"))
            for r in results
            if isinstance(r, dict) and isinstance(r.get("facts"), list)
        }
        return expected_ids.issubset(got)

    return _validate


def make_translation_validator(expected_ids: set[str]) -> Callable[[dict[str, Any]], bool]:
    def _validate(obj: dict[str, Any]) -> bool:
        items = obj.get("translations")
        if not isinstance(items, list):
            return False
        got: dict[str, str] = {}
        for it in items:
            if isinstance(it, dict) and isinstance(it.get("id"), str) and isinstance(it.get("zh"), str):
                got[it["id"]] = it["zh"]
        return all(eid in got and len(got[eid]) >= 40 for eid in expected_ids)

    return _validate


# ---------------------------------------------------------------------------
# Fact builders
# ---------------------------------------------------------------------------


def short_names_for(ent: dict[str, Any]) -> list[str]:
    names = [ent["name_zh"], ent["name_ja"].replace(" ", "")]
    for al in ent["aliases"]:
        if 2 <= len(al) <= 5:
            names.append(al)
    return dedup_str(names, min_len=2)


def build_official_profile_facts(
    entities: list[dict[str, Any]],
    profiles_by_slug: dict[str, dict[str, Any]],
    translations: dict[str, str],
) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    slug_by_id: dict[str, str] = {
        str(s["id"]): str(s["slug"]) for s in IDOL_SEEDS
    }
    slug_by_id["npc_juo_kunio"] = "kunio"
    slug_by_id["npc_neo_asari"] = "asari"

    for ent in entities:
        slug = slug_by_id.get(ent["id"])
        if not slug:
            continue
        prof = profiles_by_slug[slug]
        base_url = ent["profile_url"].rstrip("/")
        eid = ent["id"]
        zh = ent["name_zh"]
        short = ent["speaker_names"][0] if ent["speaker_names"] else zh
        kw_names = [zh, short]

        for label, pred in PROFILE_PRED_MAP.items():
            val = prof["profile"].get(label, "")
            if not val:
                continue
            if pred == "age":
                txt = f"{zh}的年龄是{val}（{val.replace('歳', '')}岁）。"
            elif pred == "blood_type":
                txt = f"{zh}的血型是{val}。"
            elif pred == "birthday":
                txt = f"{zh}的生日是{val}。"
            elif pred == "zodiac":
                txt = f"{zh}的星座是{ZODIAC_ZH.get(val, val)}（日文：{val}）。"
            elif pred == "height":
                txt = f"{zh}的身高是{val}。"
            elif pred == "weight":
                txt = f"{zh}的体重是{val}。"
            elif pred == "three_size":
                txt = f"{zh}的三围（スリーサイズ）是{val}。"
            elif pred == "dominant_hand":
                gloss = {"右": "右手利手", "左": "左手利手", "両": "双手均可（左右利）"}.get(val, val)
                txt = f"{zh}的惯用手是{gloss}（利き手：{val}）。"
            elif pred == "birthplace":
                txt = f"{zh}的出身地（出生地）是{val}。"
            elif pred == "hobby":
                txt = f"{zh}的兴趣爱好（趣味）是：{val}。"
            else:
                txt = f"{zh}的特长（特技）是：{val}。"
            layer = "profile_stat" if pred in PROFILE_STAT_PREDS else "entity_bio"
            kws = dedup_str(PRED_KEYWORDS[pred] + kw_names, min_len=2)
            facts.append(
                {
                    "id": f"f_prof_{eid}_{pred}",
                    "subject_entity_id": eid,
                    "predicate": pred,
                    "fact_text": txt,
                    "fact_layer": layer,
                    "keywords": kws,
                    "continuity": "game_main",
                    "time_scope": "通用",
                    "evidence_quote": f"{label}：{val}",
                    "source_refs": [f"{base_url}/#profile:{label}"],
                    "verification_status": "verified",
                    "priority": 85,
                    "enabled": True,
                }
            )

        cv = prof.get("cv", "")
        if cv:
            facts.append(
                {
                    "id": f"f_prof_{eid}_cv",
                    "subject_entity_id": eid,
                    "predicate": "cv",
                    "fact_text": f"{zh}的声优（CV）是{cv}。",
                    "fact_layer": "entity_bio",
                    "keywords": dedup_str(PRED_KEYWORDS["cv"] + kw_names, min_len=2),
                    "continuity": "game_main",
                    "time_scope": "通用",
                    "evidence_quote": f"CV：{cv}",
                    "source_refs": [f"{base_url}/#cv"],
                    "verification_status": "verified",
                    "priority": 85,
                    "enabled": True,
                }
            )

        summary_ja = str(prof.get("summary_ja") or "").strip()
        role_desc = str(prof.get("role_description") or "").strip()
        if eid in translations and summary_ja:
            zh_sum = translations[eid].strip()
            facts.append(
                {
                    "id": f"f_prof_{eid}_official_summary",
                    "subject_entity_id": eid,
                    "predicate": "official_summary",
                    "fact_text": f"{zh}的官方简介：{zh_sum}"[:418],
                    "fact_layer": "entity_bio",
                    "keywords": dedup_str(
                        ["简介", "官方介绍", "人设", "设定", "经历"] + kw_names, min_len=2
                    ),
                    "continuity": "game_main",
                    "time_scope": "通用",
                    "evidence_quote": summary_ja,
                    "source_refs": [f"{base_url}/#profile:official_summary"],
                    "verification_status": "verified",
                    "priority": 90,
                    "enabled": True,
                }
            )
        if role_desc and summary_ja:
            role_zh = {
                "初星学園 学園長": "初星学园的学园长（校长）",
                "きさくで優しい担任の先生": "性格开朗温柔、亲切好相处的担任老师",
            }.get(role_desc, role_desc)
            facts.append(
                {
                    "id": f"f_prof_{eid}_role_description",
                    "subject_entity_id": eid,
                    "predicate": "school_role" if eid == "npc_juo_kunio" else "role_description",
                    "fact_text": f"{zh}的官方职务/身份说明是{role_zh}（日文原文：{role_desc}）。",
                    "fact_layer": "entity_bio",
                    "keywords": dedup_str(
                        PRED_KEYWORDS["role_description"] + ["学园长", "老师", "担任"] + kw_names,
                        min_len=2,
                    ),
                    "continuity": "game_main",
                    "time_scope": "通用",
                    "evidence_quote": role_desc,
                    "source_refs": [f"{base_url}/#profile:role_description"],
                    "verification_status": "verified",
                    "priority": 92,
                    "enabled": True,
                }
            )
        catch = str(prof.get("catchcopy") or "").strip()
        if catch:
            flat = " / ".join(x.strip() for x in catch.splitlines() if x.strip())
            facts.append(
                {
                    "id": f"f_prof_{eid}_catchcopy",
                    "subject_entity_id": eid,
                    "predicate": "catchcopy",
                    "fact_text": f"{zh}的官方角色宣传语是：「{flat}」。",
                    "fact_layer": "entity_bio",
                    "keywords": dedup_str(PRED_KEYWORDS["catchcopy"] + kw_names, min_len=2),
                    "continuity": "game_main",
                    "time_scope": "通用",
                    "evidence_quote": catch.replace("\n", " "),
                    "source_refs": [f"{base_url}/#catchcopy"],
                    "verification_status": "verified",
                    "priority": 80,
                    "enabled": True,
                }
            )
    return facts


def build_official_guide_and_manga_facts() -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []

    def add(
        fid: str, subj: str, pred: str, text: str, layer: str, cont: str,
        quote: str, refs: list[str], kws: list[str], prio: int = 85,
        status: str = "verified", scope: str = "通用",
    ) -> None:
        facts.append(
            {
                "id": fid,
                "subject_entity_id": subj,
                "predicate": pred,
                "fact_text": text,
                "fact_layer": layer,
                "keywords": dedup_str(kws, min_len=2),
                "continuity": cont,
                "time_scope": scope,
                "evidence_quote": quote,
                "source_refs": refs,
                "verification_status": status,
                "priority": prio,
                "enabled": True,
            }
        )

    # Official top page principal greeting (exact lines from cached top.md)
    top_md = (OFFICIAL_CACHE / "top.md").read_text(encoding="utf-8")
    if "## 学園長挨拶" in top_md and "わしは十王邦夫。" in top_md:
        greeting_lines = [
            ln.strip() for ln in top_md.split("## 学園長挨拶", 1)[1].split("[MORE]", 1)[0].splitlines()
            if ln.strip() and not ln.strip().startswith("!")
        ]
        quote = " ".join(greeting_lines)
        add(
            "f_guide_idol_course_greeting",
            "org_idol_course",
            "curriculum",
            "学园长十王邦夫在官方《学園長挨拶》中说明：初星学园设有偶像科（アイドル科），是「培养顶尖偶像的学府」（トップアイドルを育てるための学び舎）。",
            "world_rule",
            "game_main",
            quote[:160],
            [f"{OFFICIAL_BASE}/", f"{OFFICIAL_BASE}/introduction/"],
            ["偶像科", "アイドル科", "学园长", "培养目标", "学び舎"],
            prio=88,
        )

    # /system/ official verified strings
    system_md = (OFFICIAL_CACHE / "system.md").read_text(encoding="utf-8")
    if "プロデューサー科のカリキュラムについてご紹介します" in system_md:
        add(
            "f_guide_producer_course_official",
            "org_producer_course",
            "curriculum",
            "初星学园官方「プロデューサー科」（制作人科）页面专门介绍制作人科的课程体系（カリキュラム）；制作人科学生通过培育与课程安排提升担当偶像的表现能力。",
            "world_rule",
            "game_main",
            "プロデューサー科のカリキュラムについてご紹介します。",
            [f"{OFFICIAL_BASE}/system/"],
            ["制作人科", "プロデューサー科", "カリキュラム", "课程体系"],
            prio=85,
        )
    if "育てたパラメーターで歌もダンスも上手くなる！" in system_md:
        add(
            "f_guide_producer_growth_official",
            "org_producer_course",
            "rule",
            "初星学园制作人科培育的特色是：通过制作人培养提升的各项能力数值，会直接让偶像歌唱和舞蹈表现更出色（育てたパラメーターで歌もダンスも上手くなる），偶像成长后舞台也更盛大。",
            "world_rule",
            "game_main",
            "育てたパラメーターで歌もダンスも上手くなる！ / 成長に応じてステージも大きく、華やかに！",
            [f"{OFFICIAL_BASE}/system/"],
            ["制作人科", "成长", "歌唱舞蹈", "舞台"],
            prio=80,
        )

    # /asari/ official special class
    asari_md = (OFFICIAL_CACHE / "asari.md").read_text(encoding="utf-8")
    for ln in asari_md.splitlines():
        if "特 別 授 業 を 開 講 し ま す" in ln:
            clean_q = ln.strip()
            add(
                "f_guide_asari_lecture_official",
                "npc_neo_asari",
                "school_role",
                "根绪亚纱里（あさり先生）在官方栏目「教えて！あさり先生 めざせA＋！特別授業」中开设特别课程，解答学习者如何培养担当偶像的烦恼。",
                "world_rule",
                "game_main",
                clean_q,
                [f"{OFFICIAL_BASE}/asari/"],
                ["あさり先生", "特别授课", "亚纱里", "A+"],
                prio=78,
            )
            break

    # /media/comics/ official 4-koma
    comics_md = (OFFICIAL_CACHE / "media__comics.md").read_text(encoding="utf-8")
    if "学マス4コマ始まります" in comics_md:
        add(
            "f_media_4koma_ep0",
            "media_official_4koma",
            "official_summary",
            "初星学园官方网站Comics栏目连载有官方四格漫画（学マス4コマ／公式4コマ），第0话标题为「学マス4コマ始まります！」（属官方四格日常喜剧线 continuity: four_koma）。",
            "entity_bio",
            "four_koma",
            "第0話 「学マス4コマ始まります！」",
            [f"{OFFICIAL_BASE}/media/comics/"],
            ["官方四格", "4コマ", "四格漫画", "公式4コマ"],
            prio=75,
        )

    # Story of Re;IRIS official special page
    re_md = (OFFICIAL_CACHE / "hatsuboshi-commu.md").read_text(encoding="utf-8")
    if "Story of Re;IRIS" in re_md:
        add(
            "f_work_reiris_special_site",
            "work_story_of_re_iris",
            "official_summary",
            "官方特别网站标题为「学園アイドルマスター Story of Re;IRIS」（URL路径 /hatsuboshi-commu/），页面公布该作品自2026年1月起在niconico、TVer、Bandai Channel等日本平台陆续配信的信息。",
            "entity_bio",
            "spinoff",
            "Title: 学園アイドルマスター Story of Re;IRIS ｜ 学園アイドルマスター（学マス）｜君と出会い、夢に翔ける",
            [f"{OFFICIAL_BASE}/hatsuboshi-commu/"],
            ["Story of Re;IRIS", "Re;IRIS", "官方特别网站", "配信"],
            prio=80,
        )

    # Manga GOLD RUSH facts from local canon pack lorebook (continuity manga_gold_rush)
    lb_path = ROOT / "characters/fujita_kotone/lorebook.json"
    lb = json.loads(lb_path.read_text(encoding="utf-8"))
    lb_entries = {e["id"]: e for e in lb.get("entries", [])}
    manga_map = [
        ("lore_inuzuka", "manga_inuzuka", "overview", "犬束静红的漫画角色设定："),
        ("lore_miyabi", "manga_hanaoka_miyabi", "overview", "花冈雅（花岡ミヤビ）的漫画角色设定："),
        ("lore_manga_gold_rush", "media_gold_rush", "overview", "官方漫画《GOLD RUSH》简介："),
        ("lore_cfact_wf_manga_gold_rush_vol1", "media_gold_rush", "history", "《GOLD RUSH》第1卷剧情梗概："),
        ("lore_cfact_wf_manga_gold_rush_vol3", "media_gold_rush", "history", "《GOLD RUSH》第3卷剧情梗概："),
    ]
    for lid, subj, pred, prefix in manga_map:
        ent = lb_entries.get(lid)
        if not ent:
            continue
        content = str(ent.get("content", "")).strip()
        add(
            f"f_manga_lore_{lid}",
            subj,
            pred,
            (prefix + content)[:410],
            "entity_bio",
            "manga_gold_rush",
            content[:300],
            [f"characters/fujita_kotone/lorebook.json#{lid}"],
            ["GOLD RUSH", "漫画", "犬束静红" if subj == "manga_inuzuka" else ("花冈雅" if subj == "manga_hanaoka_miyabi" else "漫画设定")],
            prio=85 if subj.startswith("manga_") else 78,
            status="derived_from_canon",
            scope="漫画GOLD RUSH线（非游戏本篇）",
        )
    return facts


def clean_fact_text(text: str, ent: dict[str, Any]) -> str:
    t = re.sub(r"\s+", " ", str(text)).strip()
    names = [ent["name_zh"], ent["name_ja"], ent["name_ja"].replace(" ", "")]
    names.extend(str(a) for a in ent["aliases"] if len(str(a)) >= 2)
    if not any(n and n in t for n in names):
        cand = f"{ent['name_zh']}：{t}"
        if len(cand) <= FACT_TEXT_MAX:
            t = cand
    return t


def normalize_script_predicate(raw_pred: Any, layer: str, ent: dict[str, Any]) -> tuple[str, str]:
    pred = str(raw_pred or "").strip().lower()
    if pred not in ALLOWED_SCRIPT_PREDS:
        pred = "rule" if layer == "world_rule" else "overview"
    if layer == "world_rule" and pred in RULE_PREDICATES | {"definition", "term"}:
        return pred, "world_rule"
    if layer == "world_rule":
        return "rule", "world_rule"
    # entity_bio layer: keep non-rule predicates
    if pred in RULE_PREDICATES:
        return "overview", "entity_bio"
    return pred, "entity_bio"


def extract_verified_script_facts(
    llm_facts: Any,
    *,
    story: StoryRec,
    entity_by_id: dict[str, dict[str, Any]],
    alias_to_id: dict[str, str],
    max_items: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(llm_facts, list):
        return out
    lines_by_idx = {ln["line_index"]: ln for ln in story.lines}
    cont = story_continuity(story)
    cat = story.category
    base_prio = {
        "world-explanation": 80,
        "unit": 72,
        "tutorial": 65,
        "cmmn": 72,
        "dear": 73,
        "cidol": 70,
        "event": 68,
        "pevent": 66,
        "pstory": 70,
    }.get(cat, 68)

    for raw in llm_facts:
        if len(out) >= max_items:
            break
        if not isinstance(raw, dict):
            continue
        raw_subj = str(raw.get("subject_entity_id", "")).strip()
        subj_id = raw_subj if raw_subj in entity_by_id else alias_to_id.get(raw_subj, "")
        if not subj_id or subj_id not in entity_by_id:
            continue
        ent = entity_by_id[subj_id]
        text = clean_fact_text(str(raw.get("fact_text", "")), ent)
        if not (15 <= len(text) <= FACT_TEXT_MAX):
            continue
        if len(_HAN_RE.findall(text)) < 8:
            continue
        if "脚本" in text or "台本" in text or "选择支" in text:
            continue
        indices = raw.get("line_indices")
        if not isinstance(indices, list):
            continue
        cited: list[int] = []
        for v in indices:
            if isinstance(v, int) and v in lines_by_idx and v not in cited:
                ln = lines_by_idx[v]
                if ln["row_id"] == "select" or ln["speaker"] in EXCLUDE_PROMPT_SPEAKERS:
                    continue
                cited.append(v)
        if not cited:
            continue
        # NFKC-normalized numeric consistency check against surrounding script context
        # rejects claims with invented digits/ranks/dates unsupported by the source window.
        context_jp = unicodedata.normalize(
            "NFKC",
            " / ".join(
                str(ln["jp_text"])
                for ln in story.lines
                if any(abs(int(ln["line_index"]) - c) <= 10 for c in cited)
            ),
        )
        text_nfkc = unicodedata.normalize("NFKC", text)
        text_digits_check = re.sub(r"(100|961)\s*(pro|プロ)", "", text_nfkc, flags=re.I)
        digits_missing = [
            d for d in set(re.findall(r"\d+", text_digits_check)) if d not in context_jp
        ]
        if digits_missing:
            continue

        by_len = sorted(
            sorted(cited[:4]),
            key=lambda i: len(str(lines_by_idx[i]["jp_text"]).strip()),
            reverse=True,
        )
        chosen = sorted(by_len[:2])
        quote_parts = [
            re.sub(r"\s+", " ", lines_by_idx[i]["jp_text"]).strip() for i in chosen
        ]
        quote_parts = [q for q in quote_parts if q]
        if not quote_parts:
            continue
        quote = " / ".join(quote_parts)
        if len(quote) > 160:
            quote = quote[:157].rstrip() + "…"
        if len(quote) < 6:
            continue

        layer = str(raw.get("fact_layer", "entity_bio"))
        if layer not in ("world_rule", "entity_bio"):
            layer = "world_rule" if ent["entity_type"] in ("term", "school", "organization") and "rule" in str(raw.get("predicate", "")) else "entity_bio"
        pred, layer = normalize_script_predicate(raw.get("predicate"), layer, ent)

        raw_kw = raw.get("keywords")
        kw_list = raw_kw if isinstance(raw_kw, list) else []
        kws = [
            str(k).strip()
            for k in kw_list
            if isinstance(k, str) and len(str(k).strip()) >= 2 and len(str(k).strip()) <= 16
        ][:5]
        ent_kws = short_names_for(ent)[:3]
        kw_defaults = PRED_KEYWORDS.get(pred, PRED_KEYWORDS.get("overview", []))[:3]
        kws_all = dedup_str(kws + ent_kws + kw_defaults, min_len=2)[:10]

        scope = str(raw.get("time_scope", "通用")).strip()
        if not scope or len(scope) > 32:
            scope = "通用"
        prio = min(85, max(60, base_prio + (3 if pred in ("rule", "exam_rule", "overview") else 0)))
        refs = [f"{story.repo_rel_path}#L{i + 2}" for i in chosen]
        out.append(
            {
                "subject_entity_id": subj_id,
                "predicate": pred,
                "fact_text": text,
                "fact_layer": layer,
                "keywords": kws_all,
                "continuity": cont,
                "time_scope": scope,
                "evidence_quote": quote,
                "source_refs": refs,
                "verification_status": "derived_from_canon",
                "priority": prio,
                "enabled": True,
            }
        )
    return out


def bigram_jaccard(a: str, b: str) -> float:
    sa = re.sub(r"\s+", "", a)
    sb = re.sub(r"\s+", "", b)
    if len(sa) < 4 or len(sb) < 4:
        return 0.0
    ga = {sa[i : i + 2] for i in range(len(sa) - 1)}
    gb = {sb[i : i + 2] for i in range(len(sb) - 1)}
    return len(ga & gb) / len(ga | gb) if (ga or gb) else 0.0


def deduplicate_and_assign_ids(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic dedup with curated/official facts prioritized first."""
    sorted_in = sorted(
        enumerate(facts),
        key=lambda pair: (
            1 if pair[1]["id"].startswith("f_llm_tmp_") else 0,
            pair[0],
        ),
    )
    accepted: list[dict[str, Any]] = []
    per_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    llm_counts: dict[str, int] = defaultdict(int)
    seen_text: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()

    for _orig_idx, orig in sorted_in:
        f = dict(orig)
        is_llm = f["id"].startswith("f_llm_tmp_")
        subj = f["subject_entity_id"]
        text = f["fact_text"].strip()
        key = (subj, re.sub(r"[\s。．、，「」『』（）()：:…・/／]", "", text))
        if key in seen_text:
            continue
        if is_llm and llm_counts[subj] >= 12:
            continue
        dup = False
        for prev in per_subject[subj]:
            if prev["predicate"] == f["predicate"] and bigram_jaccard(prev["fact_text"], text) >= 0.72:
                dup = True
                break
        if dup:
            continue
        seen_text.add(key)
        if is_llm:
            h = hashlib.sha256(f"{subj}|{f['predicate']}|{text}".encode()).hexdigest()[:12]
            fid = f"f_llm_{f['predicate']}_{h}"
            n = 1
            base_fid = fid
            while fid in seen_ids:
                n += 1
                fid = f"{base_fid}_{n}"
            f["id"] = fid
            llm_counts[subj] += 1
        seen_ids.add(f["id"])
        per_subject[subj].append(f)
        accepted.append(f)
    return accepted


# ---------------------------------------------------------------------------
# Relations & events builders
# ---------------------------------------------------------------------------


def build_relations(stories_by_rel: dict[str, StoryRec]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for spec in CURATED_RELATION_SPECS:
        rid = f"rel_{spec['id']}"
        if rid in seen_ids:
            continue
        seen_ids.add(rid)
        src = [(str(rel), list(indices)) for rel, indices in spec.get("src", [])]
        refs: list[str] = []
        if src:
            _q, refs = make_script_evidence(src, stories_by_rel)
        refs.extend(str(u) for u in spec.get("urls", []))
        lore_ref = spec.get("lore_ref")
        if lore_ref:
            refs.append(str(lore_ref))
        if not refs:
            raise ValueError(f"Relation {rid} has empty source_refs")
        out.append(
            {
                "id": rid,
                "subject_entity_id": str(spec["s"]),
                "predicate": str(spec["p"]),
                "object_entity_id": str(spec["o"]),
                "fact_text": str(spec["text"]),
                "continuity": str(spec.get("continuity", "game_main")),
                "time_scope": str(spec["scope"]),
                "source_refs": dedup_str(refs, min_len=1),
                "priority": 86,
                "enabled": True,
            }
        )
    return out


def build_world_explanation_events(
    stories: dict[str, StoryRec],
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    we_stories = sorted(
        [s for s in stories.values() if s.category == "pstory" and "world-explanation" in s.rel_path],
        key=lambda s: s.story_id,
    )
    rule_summaries = {
        "pstory/001/cmmn/world-explanation.csv": (
            "定期公演「初」的规则说明",
            "亚纱里老师在课堂上讲解初星学园定期公演「初」（『初』）的出演规则：学生必须突破中間与最終两次考试才能取得出演资格；而要在メインステージ（主舞台）进行Live演出，还需满足更严苛的条件，其中最终试验的结果尤为重要。",
        ),
        "pstory/002/cmmn/world-explanation.csv": (
            "N.I.A新人选拔规则讲座",
            "亚纱里老师讲解跨校新人选拔大赛N.I.A（NEXT IDOL AUDITION）的规则：多所偶像养成学校联合举办、期间各校试镜密集；参赛资格为偶像养成校学生。最终日FINALE公开试镜仅限N.I.A粉丝投票排名前3名参加，审查含观众投票，制作人提升人气的培养在搭档战中至关重要。",
        ),
        "pstory/003/cmmn/world-explanation-selection.csv": (
            "新制H.I.F与选拔考试说明",
            "亚纱里老师宣布初星学园最大活动H.I.F（Hatsuboshi IDOL FESTIVAL）自今冬起改革：为匹配星南带来的高关注度，将取消个人与组合部门区分并更严格精选出场者。要取得H.I.F参加资格，需在H.I.F选拔考试中参加3次考试并取得好成绩，分数线大幅提高。",
        ),
        "pstory/003/cmmn/world-explanation-final.csv": (
            "H.I.F本戦新规则复习",
            "亚纱里老师复习H.I.F本戦新规则：不再区分个人与组合部门审查，优胜者直接成为新「一番星」；本戦由課題曲（《ガラクタロード》）与自由曲两回合组成，各回合结束评分并合计决定名次，第1名获得一番星称号。",
        ),
    }

    for st_w in we_stories:
        events.append({"_story": st_w})

    # Return raw bundle for caller finalization
    out: list[dict[str, Any]] = []
    for item in events:
        s = item["_story"]
        special = rule_summaries.get(s.rel_path)
        if special is None:
            if s.rel_path.startswith("pstory/003/hski/"):
                title = "佑芽一番星时期H.I.F选拔规则"
                summary = (
                    "亚纱里老师针对花海佑芽已担任新「一番星」的剧情分支说明H.I.F规则：选拔考试需参加3回并取得好成绩，分数线大幅提高，星南等顶尖偶像也会参与竞争；本戦由課題曲与自由曲两回合合计评分，优胜者将成为新一番星。"
                )
            elif s.rel_path.startswith("pstory/003/jsna/"):
                title = "星南王者立场下的H.I.F规则"
                summary = (
                    "亚纱里老师针对十王星南保持「一番星」王者的分支讲解H.I.F新制：个人与组合部门不再分开审查，本戦分課題曲与自由曲两回合合计评分；星南作为现一番星参与示范，目标是在H.I.F中延续王者实力并战胜挑战者。"
                )
            else:
                title = "リバーシ分支的H.I.F新规则"
                summary = (
                    "亚纱里老师在对应分支中说明H.I.F本戦新规则：不再区分个人与组合部门，组合内部优劣也纳入审查；本戦由課題曲与自由曲两回合构成，优胜者成为新的「一番星」，考验偶像实力与制作人的长期培养积累。"
                )
        else:
            title, summary = special
        arc = "初星篇（规则讲座）" if s.rel_path.startswith("pstory/001") else ("N.I.A篇" if s.rel_path.startswith("pstory/002") else "H.I.F篇")
        out.append(
            {
                "story_id": s.story_id,
                "title": title,
                "story_category": "world_explanation",
                "arc": arc,
                "summary": summary,
                "publicly_announced": True,
            }
        )
    return out


def finalize_event(
    *,
    eid: str,
    story: StoryRec,
    title: str,
    summary: str,
    keywords: list[str],
    story_category: str,
    arc: str,
    publicly_announced: bool,
    priority: int,
    speaker_to_eid: dict[str, str],
    default_keywords: list[str],
) -> dict[str, Any]:
    t = re.sub(r"\s+", " ", title).strip()
    if len(t) < 6:
        t = f"{t}的剧情回顾" if t else f"{story.story_id}剧情"
    if len(t) > 20:
        t = t[:20]
    s = re.sub(r"\s+", " ", summary).strip()
    if len(s) < 50:
        s = (
            f"{t}：本段剧情围绕{story.category}活动展开，主要出场角色包括"
            f"{'、'.join([x for x in speaker_names_of_story(story) if not x.startswith('_')][:5])}，"
            f"讲述了相关角色的目标、互动与舞台表现。{s}"
        )
    if len(s) > 480:
        s = s[:477] + "…"

    raw_speakers = speaker_names_of_story(story)
    parts: set[str] = set()
    for sp in raw_speakers:
        parts |= speaker_tokens(sp)
    pids = sorted({speaker_to_eid[p] for p in parts if p in speaker_to_eid})

    kws = dedup_str([str(k) for k in keywords if isinstance(k, str)] + default_keywords, min_len=2)[:8]
    return {
        "id": eid,
        "story_id": story.story_id,
        "title": t,
        "story_category": story_category,
        "arc": arc,
        "summary": s,
        "speaker_names": raw_speakers,
        "participant_entity_ids": pids,
        "keywords": kws,
        "continuity": story_continuity(story),
        "publicly_announced": publicly_announced,
        "split": _assign_split(story.story_id),
        "priority": max(60, min(85, int(priority))),
        "enabled": True,
    }


def speaker_names_of_story(story: StoryRec) -> list[str]:
    return sorted({ln["speaker"] for ln in story.lines if ln["speaker"] not in SKIP_SPEAKER_NAMES})


# ---------------------------------------------------------------------------
# Knowledge views
# ---------------------------------------------------------------------------


def compute_experience_and_co(
    stories: dict[str, StoryRec],
    char_speaker_labels: set[str],
    entities: list[dict[str, Any]],
) -> tuple[list[str], dict[str, int]]:
    exp_ids: list[str] = []
    co: Counter[str] = Counter()
    entity_sp: dict[str, set[str]] = {e["id"]: set(e["speaker_names"]) for e in entities}
    for s in sorted(stories.values(), key=lambda x: x.story_id):
        toks = story_exact_speakers(s)
        if toks & char_speaker_labels:
            exp_ids.append(s.story_id)
            for eid, sps in entity_sp.items():
                if sps and (toks & sps):
                    co[eid] += 1
    return sorted(exp_ids), dict(co)


def build_entity_views(
    character_id: str,
    entities: list[dict[str, Any]],
    co_counts: dict[str, int],
    self_entity_id: str,
) -> list[dict[str, Any]]:
    famous_ids = {
        e["id"]
        for e in entities
        if e["id"].startswith("idol_") or e["id"] in ("npc_juo_kunio", "npc_neo_asari", "npc_juo_ryusei")
    }

    kotone_overrides: dict[str, tuple[str, str, bool]] = {
        "idol_ttmr": ("close", "1年1组同班同学兼Re;IRIS队友，日常爱拌嘴吐槽、嘴硬关心彼此；琴音会给她做便当并拉她练歌。", True),
        "idol_hski": ("close", "1年1组同班同学兼Re;IRIS队友，琴音佩服她的天赋与努力，平时一起自主训练、补习功课，偶尔互相嫌弃又依赖。", True),
        "idol_ssmk": ("familiar", "1年1组同班同学（紫雲清夏），性格轻快自来熟，会关心琴音打工辛苦并约她吃甜品，两人相处轻松。", True),
        "idol_kllj": ("familiar", "1年1组同班同学（葛城リーリヤ，来自瑞典），琴音对她亲切带点姐姐式逗弄，莉莉娅对她较信任。", True),
        "idol_amao": ("familiar", "3年1组前辈兼初星寮寮长；琴音叫她「麻央前辈」，尊敬又带点调皮，会向她请教舞蹈并接受生活指导。", True),
        "idol_hrnm": ("familiar", "3年1组前辈、学生会书记（姬崎莉波）；温柔包容，曾请琴音吃冰淇淋听她倾诉，琴音很亲近她。", True),
        "idol_jsna": ("familiar", "学生会会长兼「一番星」；总过分高估琴音，让她觉得有点苦手、常找借口躲开，但琴音心底佩服她的偶像实力（琴音本人不是学生会成员，两人也非密友）。", True),
        "idol_hume": ("familiar", "同年级1年2组的咲季妹妹；不在Re;IRIS内，平时聊便当、家人话题很直率，琴音常被她坦率夸奖弄得不好意思。", True),
        "idol_hmsz": ("familiar", "1年2组的秦谷美鈴，手毬的挚友；美鈴礼貌地叫她「藤田さん」，最初有点疏离，后因汤叶锅等往来逐渐拉近。", True),
        "idol_kcna": ("familiar", "1年2组的大小姐仓本千奈、学生会成员；礼貌称呼琴音「藤田さん」，曾邀她到家中下午茶，关系温暖但不同班。", True),
        "idol_atbm": ("familiar", "3年1组前辈、学生会副会长（雨夜燕）；平时多在打扫初星寮、打工店偶遇等场合碰面，交集不算很深，琴音常被她的突然严肃说话吓到。", True),
        "idol_shro": ("familiar", "篠澤広（筱泽广），主要在初星寮集体活动如章鱼烧派对上碰面，交集有限，说话节奏奇特难捉摸。", True),
        "npc_neo_asari": ("familiar", "担任老师根绪亚纱里（あさり先生）；课堂上关照琴音的睡眠与状态，琴音尊敬又亲切地叫她亚纱里老师。", True),
        "npc_juo_kunio": ("public_only", "初星学园学园长十王邦夫（星南会长的祖父）。琴音只在大型活动或正式通知等场合接触过他，私下几乎无私交；他不是100Pro社长。", False),
        "npc_juo_ryusei": ("heard_only", "100Pro代表取締役社长十王龙正（十王龍正，亦称十王社長），星南会长的父亲，从学园长十王邦夫手中接掌100Pro。与学园长十王邦夫绝非同一人；琴音主要在业界传闻或正式高层场合间接听闻他，无私下深交。", False),
        "idol_hkne": ("heard_only", "知道千奈身边有位贴身女仆香名江，但没有私下深交（两人暂无同场对手戏）。", False),
        "npc_kotone_sister": ("close", "琴音的家人（妹妹们，说话人称「ことねの妹」），并非初星学园学生；琴音爱护又操心她们，会带她们去游戏厅等地玩。", True),
        "rival_kaya_rinha": ("heard_only", "賀陽燐羽（贺阳燐羽），手毬与美鈴过去在SyngUp!的队长；琴音从手毬等人口中听闻过她，与她本人没有私下深交。", False),
        "rival_aoi_nadeshiko": ("public_only", "藍井撫子（蓝井抚子），极月学园王牌之一。仅在跨校公开对抗场合听闻或见过她与四音挑衅初星，无私下交情。", False),
        "rival_shirakusa_shion": ("public_only", "白草四音，极月学园王牌对手。曾在QUARTET公开试镜等跨校对抗中与她立场对立（星南指派琴音参加公开选拔与她对决），平时无往来。", False),
        "rival_shirakusa_gekka": ("public_only", "白草月花，961Pro顶级偶像、四音的姐姐。琴音从星南处得知她参战的情报后感到压力巨大，仅把她视为强大对手，无私下交情。", False),
        "npc_kuroi_takao": ("public_only", "黒井崇男（黑井理事长／961Pro社长），极月学园高层。琴音仅在极月对抗相关语境中听过他的存在，并不熟。", False),
        "manga_inuzuka": ("unfamiliar", "犬束静红（犬束静紅）是漫画《GOLD RUSH》线（manga_gold_rush）大学部制作人科的天才学生，曾挖掘并引导琴音；这是该作品路线里的公开角色设定，被问到时可以直接介绍他的身份与出处，只是不要把它当成游戏本篇现实里私下深交的经历。", False),
        "manga_hanaoka_miyabi": ("unfamiliar", "花冈雅（花岡ミヤビ）是漫画《GOLD RUSH》线（manga_gold_rush）的劲敌兼搭档角色；这是该作品路线的公开角色设定，被问到时可以介绍其身份与出处，但不要把漫画线剧情说成游戏本篇现实里的亲历。", False),
    }

    mao_overrides: dict[str, tuple[str, str, bool]] = {
        "idol_fktn": ("familiar", "藤田琴音是偶像科1年级后辈；麻央作为初星寮寮长常关照她、指导舞蹈与生活作息，琴音嘴上调皮爱闹但敬重麻央前辈。", True),
        "idol_hrnm": ("close", "姬崎莉波与麻央同为3年1组同学，也是宿舍里的温柔同伴；两人在日常学习、宿舍与学生会事务中交集很深，彼此信赖。", True),
        "idol_atbm": ("familiar", "雨夜燕与麻央同为3年级前辈（燕是学生会副会长）；两人在宿舍事务、训练与三年级生互动中常打交道，熟悉彼此性格。", True),
        "idol_jsna": ("familiar", "十王星南与麻央同属3年1组，同时是学生会长与「一番星」；麻央熟悉她的才能与高标准，也会在她过度勉强时提醒她。", True),
        "idol_hkne": ("heard_only", "听千奈提起过仓本家的贴身女仆香名江，知道她是千奈身边的人；但麻央与香名江没有同场对手戏，不算熟识。", False),
        "npc_juo_ryusei": ("familiar", "100Pro代表取締役社长十王龙正（十王龍正／十王社長），曾在正式场合亲自来初星寮考察发掘麻央，麻央对他既紧张又敬畏；他是星南的父亲，与学园长十王邦夫不是同一人。", False),
        "npc_juo_kunio": ("public_only", "初星学园学园长十王邦夫（星南的祖父），麻央作为学生与寮长敬重的校方最高负责人；他不是100Pro现任社长（100Pro社长是十王龙正）。", False),
        "npc_neo_asari": ("familiar", "担任老师根绪亚纱里（あさり先生），温和关心学生状态，麻央信任她的指导。", True),
        "manga_inuzuka": ("unfamiliar", "犬束静红是漫画《GOLD RUSH》线人物（manga_gold_rush），并非游戏本篇里麻央认识的制作人科学生。", False),
        "manga_hanaoka_miyabi": ("unfamiliar", "花冈雅是漫画《GOLD RUSH》线人物（manga_gold_rush），与游戏本篇的麻央没有交集。", False),
        "rival_shirakusa_shion": ("public_only", "白草四音是极月学园对手偶像；麻央曾在与莉波、四音相关的跨校对抗剧情中正面与她冲突（因友人被愚弄而愤怒对峙），无私下友好往来。", False),
        "rival_shirakusa_gekka": ("public_only", "白草月花是四音的姐姐、961Pro顶级偶像；麻央在相关正式选拔剧情中知晓其实力与压迫感，无私下交情。", False),
    }

    overrides = kotone_overrides if character_id == "fujita_kotone" else mao_overrides
    self_name = "琴音" if character_id == "fujita_kotone" else "麻央"

    views: list[dict[str, Any]] = []
    for ent in sorted(entities, key=lambda e: e["id"]):
        eid = ent["id"]
        if ent["entity_type"] != "person":
            continue
        if eid == self_entity_id:
            views.append(
                {
                    "entity_id": eid,
                    "familiarity": "self",
                    "relation_summary": f"本人（{self_name}自己）。",
                    "allow_profile_stat": True,
                }
            )
            continue
        if eid in overrides:
            fam, note, allow_ps = overrides[eid]
            if eid == "idol_hkne" and character_id == "fujita_kotone" and co_counts.get(eid, 0) > 0:
                # Honest co-speaker guard: only claim zero dialogue if exact count is zero.
                note = f"千奈身边的贴身女仆香名江；两人同场出场过{co_counts[eid]}部故事，但私下交集很少。"
        else:
            shared = co_counts.get(eid, 0)
            if shared >= 45 and ent["entity_type"] == "person":
                fam = "familiar" if not eid.startswith("idol_") else "close"
            elif shared >= HISTORY_MINIMA:
                fam = "familiar"
            elif shared >= 3:
                fam = "familiar"
            elif shared >= 1:
                fam = "public_only"
            else:
                fam = "public_only" if eid in famous_ids else "unfamiliar"
            allow_ps = fam in ("close", "familiar")
            if shared >= 3:
                note = f"与{self_name}有过多次同场往来的角色（共同出场故事约{shared}部），具体亲疏以共同经历为准。"
            elif shared >= 1:
                note = f"与{self_name}偶尔同场出现过的角色，仅有点头或公开活动层面的交集。"
            else:
                note = f"与{self_name}暂无明确同场对手戏记录，不宜编造私下深交。"
        views.append(
            {
                "entity_id": eid,
                "familiarity": fam,
                "relation_summary": note,
                "allow_profile_stat": bool(allow_ps),
            }
        )
    return views


# ---------------------------------------------------------------------------
# Async build orchestration
# ---------------------------------------------------------------------------


async def run_build(args: argparse.Namespace) -> None:
    load_dotenv_file(ROOT)
    LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SHARED_DIR.mkdir(parents=True, exist_ok=True)

    profiles_by_slug: dict[str, dict[str, Any]] = {}
    for slug in [str(s["slug"]) for s in IDOL_SEEDS] + ["kunio", "asari"]:
        cache_file = OFFICIAL_CACHE / ("idol.md" if slug == "saki" else f"idol__{slug}.md")
        if not cache_file.exists():
            raise FileNotFoundError(f"Missing official cache file: {cache_file}")
        profiles_by_slug[slug] = parse_idol_profile(cache_file.read_text(encoding="utf-8"))

    entities, alias_to_id, speaker_to_eid = build_entities(profiles_by_slug)
    entity_by_id = {e["id"]: e for e in entities}

    stories = load_stories()
    stories_by_rel = {s.rel_path: s for s in stories.values() if "/gakuen-adapted-stories/" in s.repo_rel_path}
    print(f"Loaded {len(stories)} canonical deduplicated stories.", flush=True)

    model = args.model
    runner = LLMRunner(
        offline=args.offline,
        force_llm=args.force_llm,
        model=model,
        concurrency=args.concurrency,
    )

    # 1. Official summaries translation (one cached batch call)
    idol_trans_prompt_items = [
        {"id": str(s["id"]), "name_zh": str(s["name_zh"]), "jp_summary": profiles_by_slug[str(s["slug"])]["summary_ja"]}
        for s in IDOL_SEEDS
    ]
    trans_system = (
        "你是严谨的日语角色设定翻译。请把输入的官方日文角色简介忠实翻译/整理成自然简体中文，"
        "每条80~160字，保留全部关键设定（背景、性格、目标、重要人际关系如妹妹/挚友/主人/会长等），不得添加原文没有的信息。"
        "只输出 JSON（json）对象：{\"translations\":[{\"id\":\"原样id\",\"zh\":\"中文简介\"}]}。"
    )
    trans_user = json.dumps({"items": idol_trans_prompt_items}, ensure_ascii=False, indent=1)
    trans_resp = await runner.run_json(
        kind="official_summary_zh",
        system=trans_system,
        user=trans_user,
        validate=make_translation_validator({str(s["id"]) for s in IDOL_SEEDS}),
        max_tokens=4000,
    )
    translations = {it["id"]: it["zh"].strip() for it in trans_resp["translations"] if isinstance(it, dict)}
    print(f"Official summary translations ready ({len(translations)}).", flush=True)

    # 2. Select script tasks
    unit_stories = sorted(
        [s for s in stories.values() if s.category == "unit"],
        key=lambda s: s.rel_path,
    )
    if len(unit_stories) != 66:
        raise RuntimeError(f"Expected 66 unit episodes, found {len(unit_stories)}")
    we_raw_events = build_world_explanation_events(stories)
    we_story_ids = {ev["story_id"] for ev in we_raw_events}
    extra_stories = select_extra_stories(stories)
    # Ensure no overlap between extra and unit/world-explanation
    extra_stories = [s for s in extra_stories if s.story_id not in we_story_ids]

    tutorial_stories = sorted(
        [s for s in stories.values() if s.category == "tutorial"],
        key=lambda s: s.rel_path,
    )
    cmmn_stories = sorted(
        [
            s
            for s in stories.values()
            if s.category == "pevent" and "cmmn" in Path(s.rel_path).parts
        ],
        key=lambda s: s.rel_path,
    )
    print(
        f"Mining sources: unit={len(unit_stories)}, extra={len(extra_stories)}, "
        f"world-exp={len(we_raw_events)}, tutorial={len(tutorial_stories)}, cmmn={len(cmmn_stories)}",
        flush=True,
    )

    script_tasks: list[tuple[str, StoryRec, str, str, bool]] = []
    for s in unit_stories:
        sys_prompt = script_system_prompt(entities, max_facts=6)
        user_prompt = (
            f"【初星コミュ主线 unit 剧本】\nstory_id: {s.story_id}\n文件相对路径: {s.rel_path}\n"
            f"请输出本话的 title（6~20字中文）、summary（60~160字中文忠实剧情摘要）、keywords（4~8个），"
            f"并提取最多6条有世界观价值的事实（如学校制度、单元/组织关系、事务所背景、赛事与称号设定、特待生/班级制度、设施设定、关键人物身份背景等），"
            f"避免把单话纯情绪聊天当世界设定。只根据所给脚本。\n\n剧本行：\n{render_script_lines(s)}"
        )
        script_tasks.append(("unit", s, sys_prompt, user_prompt, True))

    for s in extra_stories:
        sys_prompt = script_system_prompt(entities, max_facts=5)
        user_prompt = (
            f"【N.I.A / 极月 / SyngUp / 事务所 / 校园高信号剧本】\nstory_id: {s.story_id}\n"
            f"story_category: {s.category}\n文件相对路径: {s.rel_path}\n"
            f"请输出 title（6~20字中文标题）、summary（60~160字中文剧情梗概）、keywords（4~8个具体关键词），"
            f"并提取最多5条有长期设定价值的 facts：优先賀陽燐羽、藍井撫子、白草四音、白草月花的身份/所属/性格/能力（严禁编造未给出的生日身高等数值）、"
            f"SyngUp!成员与解散始末（注意时间阶段）、961Pro与极月学园关系、100Pro与十王龍正/十王邦夫角色、N.I.A跨校赛制与FINALE/QUARTET规则、"
            f"十王星南与「一番星」（プリマステラ）称号、仓本千奈与香名江主仆关系、学生会与班级制度等。注意 time_scope 区分时期。\n\n剧本行：\n{render_script_lines(s)}"
        )
        script_tasks.append(("extra", s, sys_prompt, user_prompt, True))

    # Batch tutorials (2 groups) and cmmn (4 groups)
    batch_tasks: list[tuple[str, dict[str, StoryRec], str, str, bool]] = []
    batch_groups: list[tuple[str, list[StoryRec], str]] = []
    for gi in range(0, len(tutorial_stories), 9):
        batch_groups.append(("tutorial_batch", tutorial_stories[gi : gi + 9], "tutorial"))
    for gi in range(0, len(cmmn_stories), 7):
        batch_groups.append(("cmmn_batch", cmmn_stories[gi : gi + 7], "cmmn"))

    for kind, group, mode in batch_groups:
        by_fid: dict[str, StoryRec] = {}
        sys_prompt = script_system_prompt(entities, max_facts=4)
        blocks: list[str] = []
        for idx, st in enumerate(group, start=1):
            fid = f"F{idx}"
            by_fid[fid] = st
            blocks.append(f"=== file_id: {fid} | story_id: {st.story_id} | 路径: {st.rel_path} ===\n{render_script_lines(st)}")
        if mode == "tutorial":
            instr = (
                "以下文件是 tutorial 教学剧本合集。只提取有剧情/世界观意义的学校与制作人知识"
                "（如初星学园偶像科、制作人科制度、学园长身份、担任老师、定期公演「初」与考试要求、制作人本职工作等）；"
                "纯UI操作、技能卡/参数面板机制与2行加油短句一律不要提取（该文件 facts 返回 []）。不要求输出剧情摘要 title/summary。"
            )
        else:
            instr = (
                "以下文件是 pevent cmmn 共通剧情/课堂片段合集。只提取有世界观价值的学校制度、课程、业界事务所（如100Pro与十王龍正、961Pro）、"
                "H.I.F/N.I.A/定期公演规则、社会常识在剧中的设定说明等 facts（每条必须给出本文件内准确的 line_indices）；"
                "日常生活闲聊与选择选项不要当设定，纯生活片段可返回空 facts。不要求输出 title/summary。"
            )
        user_prompt = (
            f"{instr}\n对下列每个 file_id 都必须在 results 中给出对应条目，格式为 "
            f'{{"results":[{{"file_id":"F1","facts":[...]}}]}}。facts 内 subject_entity_id 仍必须从实体注册表选择，line_indices 是该 file 内方括号行号。\n\n'
            + "\n\n".join(blocks)
        )
        batch_tasks.append((kind, by_fid, sys_prompt, user_prompt, False))

    sem_progress = {"done": 0}
    total_tasks = len(script_tasks) + len(batch_tasks)
    prog_lock = asyncio.Lock()

    async def run_script_task(item: tuple[str, StoryRec, str, str, bool]) -> dict[str, Any]:
        kind, st, sys_p, user_p, has_sum = item
        res = await runner.run_json(
            kind=f"mine_{kind}",
            system=sys_p,
            user=user_p,
            validate=make_script_validator(has_sum),
            max_tokens=3600,
        )
        async with prog_lock:
            sem_progress["done"] += 1
            if sem_progress["done"] % 10 == 0 or sem_progress["done"] == total_tasks:
                print(f"[LLM progress] {sem_progress['done']}/{total_tasks} (api_calls={runner.api_calls}, cache_hits={runner.cache_hits})", flush=True)
        return {"_task_kind": kind, "_story": st, **res}

    async def run_batch_task(item: tuple[str, dict[str, StoryRec], str, str, bool]) -> dict[str, Any]:
        kind, by_fid, sys_p, user_p, _ = item
        res = await runner.run_json(
            kind=kind,
            system=sys_p,
            user=user_p,
            validate=make_batch_validator(set(by_fid)),
            max_tokens=3600,
        )
        async with prog_lock:
            sem_progress["done"] += 1
            if sem_progress["done"] % 10 == 0 or sem_progress["done"] == total_tasks:
                print(f"[LLM progress] {sem_progress['done']}/{total_tasks} (api_calls={runner.api_calls}, cache_hits={runner.cache_hits})", flush=True)
        return {"_task_kind": kind, "_by_fid": by_fid, **res}

    try:
        results = await asyncio.gather(
            *[run_script_task(t) for t in script_tasks],
            *[run_batch_task(t) for t in batch_tasks],
        )
    finally:
        await runner.close()

    if runner.missing_offline:
        raise RuntimeError(f"Offline cache misses: {runner.missing_offline[:10]}")

    # 3. Assemble facts
    facts: list[dict[str, Any]] = []
    facts.extend(build_official_profile_facts(entities, profiles_by_slug, translations))
    facts.extend(build_official_guide_and_manga_facts())

    # Curated script facts
    for idx, spec in enumerate(CURATED_FACT_SPECS):
        quote, refs = make_script_evidence(spec["src"], stories_by_rel)  # type: ignore[arg-type]
        ent = entity_by_id[str(spec["subject"])]
        kws = dedup_str(
            list(spec["kw"])  # type: ignore[arg-type]
            + PRED_KEYWORDS.get(str(spec["predicate"]), PRED_KEYWORDS["overview"])
            + short_names_for(ent)[:2],
            min_len=2,
        )[:10]
        facts.append(
            {
                "id": f"f_cur_{str(spec['predicate'])}_{idx:03d}",
                "subject_entity_id": ent["id"],
                "predicate": str(spec["predicate"]),
                "fact_text": str(spec["text"]),
                "fact_layer": str(spec["layer"]),
                "keywords": kws,
                "continuity": "game_main",
                "time_scope": str(spec["scope"]),
                "evidence_quote": quote,
                "source_refs": refs,
                "verification_status": "derived_from_canon",
                "priority": 86,
                "enabled": True,
            }
        )

    existing_fids = {f["id"] for f in facts}
    for extra_fact in copy.deepcopy(EXTRA_WORLD_FACTS):
        if extra_fact["id"] not in existing_fids:
            facts.append(extra_fact)
            existing_fids.add(extra_fact["id"])

    # Extra curated Begrazia fact and unit relations facts
    begrazia_story = stories_by_rel.get("unit/01-04/02.csv")
    if begrazia_story is not None:
        q, refs = make_script_evidence([("unit/01-04/02.csv", [3, 5, 9])], stories_by_rel)
        facts.append(
            {
                "id": "f_cur_begrazia_members",
                "subject_entity_id": "unit_begrazia",
                "predicate": "overview",
                "fact_text": "Begrazia是初星コミュ后期剧情中由十王星南、花海佑芽、秦谷美鈴组成的组合，以生徒会室为据点，与Re;IRIS展开对演竞争。",
                "fact_layer": "entity_bio",
                "keywords": ["Begrazia", "星南", "佑芽", "美鈴", "组合", "初星コミュ"],
                "continuity": "game_main",
                "time_scope": "初星コミュ4章时期",
                "evidence_quote": q,
                "source_refs": refs,
                "verification_status": "derived_from_canon",
                "priority": 80,
                "enabled": True,
            }
        )

    # LLM facts from script and batch results
    for res in results:
        task_kind = res["_task_kind"]
        if task_kind in ("unit", "extra"):
            st_llm: StoryRec = res["_story"]
            max_items = 6 if task_kind == "unit" else 5
            mined = extract_verified_script_facts(
                res.get("facts"),
                story=st_llm,
                entity_by_id=entity_by_id,
                alias_to_id=alias_to_id,
                max_items=max_items,
            )
            for m in mined:
                facts.append({"id": f"f_llm_tmp_{len(facts)}", **m})
        elif task_kind in ("tutorial_batch", "cmmn_batch"):
            batch_by_fid: dict[str, StoryRec] = res["_by_fid"]
            for row in res.get("results", []):
                if not isinstance(row, dict):
                    continue
                fid = str(row.get("file_id", ""))
                batch_st = batch_by_fid.get(fid)
                if batch_st is None:
                    continue
                mined = extract_verified_script_facts(
                    row.get("facts"),
                    story=batch_st,
                    entity_by_id=entity_by_id,
                    alias_to_id=alias_to_id,
                    max_items=4,
                )
                for m in mined:
                    facts.append({"id": f"f_llm_tmp_{len(facts)}", **m})

    facts = deduplicate_and_assign_ids(facts)

    # 4. Relations & Events
    relations = build_relations(stories_by_rel)

    events: list[dict[str, Any]] = []
    unit_chapter_arc = {"01-01": "初星篇1章", "01-02": "初星篇2章", "01-03": "初星篇3章", "01-04": "初星篇4章"}
    llm_by_story: dict[str, dict[str, Any]] = {}
    for res in results:
        if res["_task_kind"] in ("unit", "extra"):
            st = res["_story"]
            llm_by_story[st.story_id] = res

    for st in unit_stories:
        res = llm_by_story.get(st.story_id, {})
        parts = Path(st.rel_path).parts  # unit / 01-01 / 01.csv
        arc = unit_chapter_arc.get(parts[1], "初星篇")
        ev = finalize_event(
            eid=f"ev_unit_{st.story_id.removeprefix('adv_unit_').replace('-', '_')}",
            story=st,
            title=str(res.get("title", f"{st.story_id}主线剧情")),
            summary=str(res.get("summary", "")),
            keywords=[str(k) for k in res.get("keywords", []) if isinstance(k, str)],
            story_category="unit",
            arc=arc,
            publicly_announced=False,
            priority=76,
            speaker_to_eid=speaker_to_eid,
            default_keywords=["初星コミュ", arc],
        )
        events.append(ev)

    for raw_we in we_raw_events:
        st = next(s for s in stories.values() if s.story_id == raw_we["story_id"])
        ev = finalize_event(
            eid=f"ev_we_{hashlib.sha256(st.story_id.encode('utf-8')).hexdigest()[:12]}",
            story=st,
            title=raw_we["title"],
            summary=raw_we["summary"],
            keywords=["规则讲座", "亚纱里老师", raw_we["arc"]],
            story_category="world_explanation",
            arc=raw_we["arc"],
            publicly_announced=True,
            priority=82,
            speaker_to_eid=speaker_to_eid,
            default_keywords=["规则", "制度", "世界说明"],
        )
        events.append(ev)

    for st in extra_stories:
        res = llm_by_story.get(st.story_id, {})
        joined_jp = "\n".join(ln["jp_text"] for ln in st.lines)
        if "N.I.A" in joined_jp or "FINALE" in joined_jp or "QUARTET" in joined_jp:
            arc = "N.I.A篇"
        elif "H.I.F" in joined_jp:
            arc = "H.I.F篇"
        elif st.category == "dear":
            arc = "亲爱度剧情"
        elif st.category == "cidol":
            arc = "偶像日常剧情"
        elif st.category == "event":
            arc = "活动剧情"
        else:
            arc = "校园日常剧情"
        ev = finalize_event(
            eid=f"ev_extra_{hashlib.sha256(st.story_id.encode('utf-8')).hexdigest()[:12]}",
            story=st,
            title=str(res.get("title", st.story_id)),
            summary=str(res.get("summary", "")),
            keywords=[str(k) for k in res.get("keywords", []) if isinstance(k, str)],
            story_category=st.category,
            arc=arc,
            publicly_announced=False,
            priority=68 if st.category in ("event", "pevent") else 73,
            speaker_to_eid=speaker_to_eid,
            default_keywords=[arc],
        )
        events.append(ev)

    # Dedup events by story_id and keep unique IDs
    events_sorted = sorted(events, key=lambda e: (e["story_category"] != "unit", e["story_category"] != "world_explanation", e["story_id"]))
    unique_events: list[dict[str, Any]] = []
    seen_story_ids: set[str] = set()
    seen_ev_ids: set[str] = set()
    for ev in events_sorted:
        if ev["story_id"] in seen_story_ids:
            continue
        if ev["id"] in seen_ev_ids:
            ev["id"] = f"{ev['id']}_{len(unique_events)}"
        seen_story_ids.add(ev["story_id"])
        seen_ev_ids.add(ev["id"])
        unique_events.append(ev)

    all_entities = copy.deepcopy(entities)
    existing_eids = {e["id"] for e in all_entities}
    for extra_ent in copy.deepcopy(EXTRA_WORLD_ENTITIES):
        if extra_ent["id"] not in existing_eids:
            all_entities.append(extra_ent)
            existing_eids.add(extra_ent["id"])

    pack_dict: dict[str, Any] = {
        "version": "1.0.0",
        "split_policy": "all",
        "default_continuity": "game_main",
        "entities": all_entities,
        "facts": sorted(facts, key=lambda f: f["id"]),
        "relations": sorted(relations, key=lambda r: r["id"]),
        "events": unique_events,
    }

    # Validate pack via Pydantic and Draft202012
    WorldCanonPack.model_validate(pack_dict)
    world_schema = json.loads((SCHEMA_DIR / "world_canon.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(world_schema).validate(pack_dict)
    validate_pack_invariants(pack_dict)

    # 5. Knowledge views
    public_story_ids = sorted(ev["story_id"] for ev in unique_events if ev["publicly_announced"])
    view_specs = [
        ("fujita_kotone", "idol_fktn", {"ことね", "藤田ことね"}, ROOT / "characters/fujita_kotone/knowledge_view.json"),
        ("arimura_mao", "idol_amao", {"麻央", "有村麻央"}, ROOT / "characters/arimura_mao/knowledge_view.json"),
    ]
    kv_schema = json.loads((SCHEMA_DIR / "knowledge_view.schema.json").read_text(encoding="utf-8"))
    written_views: list[tuple[Path, dict[str, Any]]] = []
    exp_counts: dict[str, int] = {}
    for cid, self_id, labels, out_path in view_specs:
        exp_ids, co = compute_experience_and_co(stories, labels, entities)
        eviews = build_entity_views(cid, entities, co, self_id)
        kv = {
            "version": "1.0.0",
            "character_id": cid,
            "self_entity_id": self_id,
            "split_policy": "all",
            "experienced_story_ids": exp_ids,
            "public_known_story_ids": public_story_ids,
            "entity_views": eviews,
        }
        CharacterKnowledgeView.model_validate(kv)
        jsonschema.Draft202012Validator(kv_schema).validate(kv)
        validate_view_invariants(kv, pack_dict)
        exp_counts[cid] = len(exp_ids)
        written_views.append((out_path, kv))

    # Atomic-ish writes with indent for reviewability
    pack_json = json.dumps(pack_dict, ensure_ascii=False, indent=2) + "\n"
    WORLD_CANON_PATH.write_text(pack_json, encoding="utf-8", newline="\n")
    for path, kv in written_views:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(kv, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    breakdown = build_summary_breakdown(pack_dict, exp_counts, runner)
    SUMMARY_PATH.write_text(json.dumps(breakdown, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(breakdown, ensure_ascii=False, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Integrity / invariant guards (pre-save)
# ---------------------------------------------------------------------------


def validate_pack_invariants(pack: dict[str, Any]) -> None:
    entities = pack["entities"]
    facts = pack["facts"]
    relations = pack["relations"]
    events = pack["events"]
    eids = {e["id"] for e in entities}
    assert len(eids) == len(entities), "Duplicate entity ids"
    for key, coll in (("fact", facts), ("relation", relations), ("event", events)):
        ids = [x["id"] for x in coll]
        assert len(ids) == len(set(ids)), f"Duplicate {key} ids"

    ent_by_id = {e["id"]: e for e in entities}
    for e in entities:
        for a in e["aliases"]:
            assert len(a.strip()) >= 2, f"1-char or empty alias {a!r} on {e['id']}"
        assert "一番星" not in e["aliases"] or e["id"] == "term_prima_stella", "一番星 alias leaked"
        if e["id"] == "npc_juo_ryusei":
            assert "十王邦夫" not in e["aliases"] and "学園長" not in e["aliases"] and "学园长" not in e["aliases"]
        if e["id"] == "npc_juo_kunio":
            assert "十王社長" not in e["aliases"] and "十王社长" not in e["aliases"] and "十王龍正" not in e["aliases"]
        if e["id"] == "idol_hkne":
            assert "メイド" not in e["speaker_names"] and "倉本家のメイド" not in e["speaker_names"] and "メイド" not in e["aliases"]
        if e["id"] == "idol_jsna":
            assert "一番星" not in e["aliases"]

    required_ids = {
        "idol_amao", "idol_atbm", "idol_fktn", "idol_hmsz", "idol_hrnm", "idol_hski",
        "idol_hume", "idol_jsna", "idol_kcna", "idol_kllj", "idol_shro", "idol_ssmk",
        "idol_ttmr", "idol_hkne", "npc_juo_kunio", "npc_juo_ryusei", "npc_neo_asari",
        "rival_kaya_rinha", "rival_aoi_nadeshiko", "rival_shirakusa_shion", "rival_shirakusa_gekka",
        "manga_inuzuka", "manga_hanaoka_miyabi", "org_hatsuboshi_gakuen", "org_idol_course",
        "org_producer_course", "org_hatsuboshi_dorm", "org_student_council", "unit_re_iris",
        "unit_syng_up", "org_gokugetsu_gakuen", "org_100pro", "org_961pro", "term_prima_stella",
        "term_sho_live", "term_nia", "term_hif", "term_senbatsu", "term_kadai_kyoku",
        "term_jiyu_kyoku", "term_chukan", "term_saishu", "media_gold_rush",
    }
    missing = required_ids - eids
    assert not missing, f"Missing mandatory entity ids: {missing}"
    assert ent_by_id["idol_fktn"]["character_id"] == "fujita_kotone"
    assert ent_by_id["idol_amao"]["character_id"] == "arimura_mao"
    for e in entities:
        if e["id"].startswith("idol_") and e["id"] not in ("idol_fktn", "idol_amao"):
            assert e["character_id"] == ""

    for f in facts:
        assert f["subject_entity_id"] in eids, f"Unknown fact subject {f['subject_entity_id']}"
        assert f["source_refs"], f"Fact without source_refs {f['id']}"
        assert f["verification_status"] in ("verified", "derived_from_canon")
    for r in relations:
        assert r["subject_entity_id"] in eids and r["object_entity_id"] in eids
        assert r["source_refs"], f"Relation without source_refs {r['id']}"
        assert len(r["fact_text"]) <= 300
    for ev in events:
        assert set(ev["participant_entity_ids"]).issubset(eids)
        assert ev["split"] == _assign_split(ev["story_id"])
        assert 10 <= len(ev["summary"]) <= 500
        assert "初" not in ent_by_id["term_sho_live"]["aliases"] or "「初」" in ent_by_id["term_sho_live"]["aliases"]
    assert "初" not in ent_by_id["term_sho_live"]["aliases"]

    unit_events = [e for e in events if e["story_category"] == "unit"]
    we_events = [e for e in events if e["story_category"] == "world_explanation"]
    assert len(unit_events) == 66, f"Expected 66 unit events, got {len(unit_events)}"
    assert len(we_events) == 9, f"Expected 9 world_explanation events, got {len(we_events)}"
    assert all(ev["publicly_announced"] for ev in we_events)
    assert 130 <= len(events) <= 180, f"Event count out of 130-180 range: {len(events)}"
    assert 35 <= len(relations) <= 80, f"Relation count out of 35-80 range: {len(relations)}"
    non_profile_count = sum(1 for f in facts if f["fact_layer"] != "profile_stat")
    assert non_profile_count >= 100, f"Too few non-profile facts: {non_profile_count}"


def validate_view_invariants(view: dict[str, Any], pack: dict[str, Any]) -> None:
    eids = {e["id"] for e in pack["entities"]}
    seen: set[str] = set()
    for ev in view["entity_views"]:
        assert ev["entity_id"] in eids, f"View references unknown entity {ev['entity_id']}"
        assert ev["entity_id"] not in seen, f"Duplicate entity_view {ev['entity_id']}"
        seen.add(ev["entity_id"])
    assert view["split_policy"] == "all"
    vmap = {ev["entity_id"]: ev for ev in view["entity_views"]}
    if view["character_id"] == "fujita_kotone":
        assert view["self_entity_id"] == "idol_fktn"
        assert vmap["idol_hkne"]["familiarity"] == "heard_only"
        assert vmap["idol_hkne"]["allow_profile_stat"] is False
        assert vmap["manga_inuzuka"]["familiarity"] == "unfamiliar"
        assert vmap["manga_hanaoka_miyabi"]["familiarity"] == "unfamiliar"
        assert vmap["npc_juo_ryusei"]["relation_summary"] != vmap["npc_juo_kunio"]["relation_summary"]
    else:
        assert view["self_entity_id"] == "idol_amao"
        assert vmap["idol_hkne"]["familiarity"] == "heard_only"
        assert vmap["idol_hkne"]["allow_profile_stat"] is False
    assert len(view["experienced_story_ids"]) == len(set(view["experienced_story_ids"]))


def build_summary_breakdown(
    pack: dict[str, Any], exp_counts: dict[str, int], runner: LLMRunner
) -> dict[str, Any]:
    facts = pack["facts"]
    return {
        "version": "1.0.0",
        "entities": len(pack["entities"]),
        "facts": len(facts),
        "fact_layer": dict(sorted(Counter(f["fact_layer"] for f in facts).items())),
        "verification_status": dict(sorted(Counter(f["verification_status"] for f in facts).items())),
        "continuity": dict(sorted(Counter(f["continuity"] for f in facts).items())),
        "relations": len(pack["relations"]),
        "events": len(pack["events"]),
        "event_by_category": dict(sorted(Counter(e["story_category"] for e in pack["events"]).items())),
        "event_continuity": dict(sorted(Counter(e["continuity"] for e in pack["events"]).items())),
        "event_split": dict(sorted(Counter(e["split"] for e in pack["events"]).items())),
        "experienced_story_ids_count": exp_counts,
        "llm_cache_hits": runner.cache_hits,
        "llm_api_calls_this_run": runner.api_calls,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use only cached LLM responses (zero API calls)")
    parser.add_argument("--force-llm", action="store_true", help="Ignore existing LLM cache and re-query")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--concurrency", type=int, default=7)
    args = parser.parse_args()
    t0 = time.time()
    asyncio.run(run_build(args))
    print(f"Build completed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
