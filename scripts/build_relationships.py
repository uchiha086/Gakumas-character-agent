#!/usr/bin/env python3
"""General-purpose offline builder for structured character relationship cards.

Reads strictly from train-split canon evidence:
  - corpus/<id>/canon/timeline.jsonl
  - corpus/<id>/canon/relationships_mined.jsonl
  - characters/<id>/character_card.json
  - characters/<id>/canon_episodes.json (optional train-only episode summaries)

Outputs characters/<id>/relationships.json matching schemas/relationships.schema.json.
Zero hardcoded character IDs in schema/engine; enforces ZERO dev/blind leakage.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent

SKIP_SPEAKERS = frozenset(
    {
        "{user}",
        "一同",
        "__narration__",
        "__title__",
        "？？？",
        "客C",
        "客D",
        "観客たち",
        "お客さん",
        "店員",
        "ことねファン",
        "クラスメイトA",
        "ことねの妹（の真似）",
        "極月学園のアイドル",
    }
)

SPEAKER_MERGE_MAP: dict[str, str] = {
    "花海咲季": "咲季",
    "副会長": "燕",
}

SYSTEM_PROMPT = """你是严谨的日本动画/游戏原作人际关系考据专家。
请**仅根据提供的角色基础信息、train 集原作对话证据与剧情摘要**，为主角提炼结构化的「人物关系硬事实与否定边界卡」。

【防幻觉红线（极其重要）】
1. **严禁脑补未提供的初遇剧情**：若证据中没有明确描写双方“第一次是如何认识的”，`how_met_or_interacted` 必须先写明「原作未描写具体首次相遇」，再概述平时真实的交集方式（如校园偶遇、同班、合宿、打工来店、共同活动、前辈后辈往来等）。
2. **必须填写至少 1~3 条 `explicit_boundaries`（显式否定边界）**：
   - 必须明确写清“主角不是对方的什么 / 不是同班 / 不是同一组织成员 / 平时交集很少”等容易被大模型顺着头衔脑补的事实！
   - 例：如果对方是学生会成员而主角不是，必须明确写「主角本人并非学生会成员，不是在学生会共事熟起来的」。
   - 例：如果对方与主角不同班或不同年级，必须明确写「与主角不同班（明确对方班别/年级）」。
   - 例：如果对方是其他学校/反派/教师/店主/路人前辈，必须明确写清组织与身份界线。
3. **`aliases` 只放长度 >= 2 的高区分度中/日/英别名与称呼**（严禁放单字别名如「燕」「广」以免子串误匹配）。
4. **`attitude_and_vibe` 要用自然生活化中文描述**，严禁写「原作共现XX话」等统计元数据，避免官话套话。
5. 严格输出合法 JSON 对象：
{
  "target_name": "标准中文全名或通用称呼（如：雨夜燕、秦谷美铃、花海咲季、根绪亚纱里老师）",
  "aliases": ["至少2个长度>=2的中文/日文/英文名或常用称呼"],
  "signature_phrases": ["该人物标志性台词/口癖/梗/代表曲名（长度>=2，严禁填おはよう等通用日常词）"],
  "signature_reaction": "主角听到上述招牌台词/梗时的自然条件反射与吐槽反应",
  "affiliation": "精准年级/班别/所属组织/身份",
  "relation_type": "简明关系定位（如：同班队友 / 跨年级前辈（非同组织） / 家人 / 老师）",
  "address_forms": {
    "self_calls_other": "主角平日对对方的中文称呼（依据 observed_address_forms）",
    "other_calls_self": "对方平日对主角的称呼（若证据不足写「未明确」）"
  },
  "how_met_or_interacted": "如实说明是否有明确初遇 + 真实日常交集方式",
  "explicit_boundaries": ["否定边界1", "否定边界2"],
  "attitude_and_vibe": "自然生活化的相处态度与互动氛围",
  "key_shared_moments": ["2~4条仅来自提供的 train 集剧情的真实交集片段"],
  "min_relationship_stage": "stranger"
}
"""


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


def _safe_id(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff\u3040-\u30ff]+", "_", name).strip("_")
    return f"rel_{slug}"[:48]


def _clean_aliases(target_name: str, raw_aliases: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    candidates = raw_aliases if isinstance(raw_aliases, list) else []
    for item in [target_name, *candidates]:
        s = str(item).strip()
        if len(s) >= 2 and s not in seen:
            seen.add(s)
            out.append(s)
    return out


async def _distill_one(
    client: AsyncOpenAI,
    model: str,
    *,
    char_card: dict[str, Any],
    speaker: str,
    observed_addr: dict[str, int],
    exchanges: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    sem: asyncio.Semaphore,
    train_story_ids: set[str],
) -> dict[str, Any] | None:
    # Filter episodes & exchanges strictly to train_story_ids
    safe_ex = [ex for ex in exchanges if str(ex.get("story_id", "")) in train_story_ids][:8]
    safe_eps = [ep for ep in episodes if str(ep.get("story_id", "")) in train_story_ids][:6]
    src_stories = sorted(
        {str(ex["story_id"]) for ex in safe_ex} | {str(ep["story_id"]) for ep in safe_eps}
    )

    ex_text = "\n".join(
        f"- [{ex['story_id']}] 对方: {str(ex.get('other_line', '')).replace(chr(10), ' ')} "
        f"/ 主角: {str(ex.get('target_line', '')).replace(chr(10), ' ')}"
        for ex in safe_ex
    ) or "（无相邻对话样本）"
    ep_text = "\n".join(
        f"- [{ep['story_id']}] {ep.get('title', '')}: {ep.get('summary', '')}"
        for ep in safe_eps
    ) or "（无关联 train 剧情摘要）"

    user_prompt = (
        f"### 主角基础信息\n"
        f"- 姓名：{char_card['name']}\n"
        f"- 身份概述：{char_card['identity']['summary']}\n"
        f"- 背景：{char_card['identity']['background']}\n\n"
        f"### 目标关联人物标签（原作剧本说话人）：{speaker}\n"
        f"- observed_address_forms（主角台词中对该人物的称呼频次）：{json.dumps(observed_addr, ensure_ascii=False)}\n\n"
        f"### train 集对话样本\n{ex_text}\n\n"
        f"### train 集相关剧情摘要\n{ep_text}\n"
    )

    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=1200,
                    response_format={"type": "json_object"},
                    timeout=45.0,
                )
                data = json.loads((resp.choices[0].message.content or "").strip())
                target_name = str(data.get("target_name", "")).strip() or speaker
                bounds = [
                    str(b).strip()
                    for b in (data.get("explicit_boundaries") or [])
                    if len(str(b).strip()) >= 2
                ]
                if not bounds:
                    bounds = ["原作未明确双方有超出证据范围的私交或同组织关系，不得擅自脑补"]
                addr = data.get("address_forms") or {}
                moments = [
                    str(m).strip()
                    for m in (data.get("key_shared_moments") or [])
                    if str(m).strip()
                ][:4]
                priority = 90 if len(safe_eps) >= 3 or len(observed_addr) > 0 else 60
                return {
                    "id": _safe_id(speaker),
                    "target_name": target_name,
                    "aliases": _clean_aliases(target_name, data.get("aliases")),
                    "signature_phrases": [
                        str(p).strip()
                        for p in (data.get("signature_phrases") or [])
                        if len(str(p).strip()) >= 2
                    ][:10],
                    "signature_reaction": str(data.get("signature_reaction", "")).strip(),
                    "affiliation": str(data.get("affiliation", "")).strip() or "初星学园相关人员",
                    "relation_type": str(data.get("relation_type", "")).strip() or "校园相关人物",
                    "address_forms": {
                        "self_calls_other": str(addr.get("self_calls_other", "")).strip(),
                        "other_calls_self": str(addr.get("other_calls_self", "")).strip() or "未明确",
                    },
                    "how_met_or_interacted": str(data.get("how_met_or_interacted", "")).strip(),
                    "explicit_boundaries": bounds,
                    "attitude_and_vibe": str(data.get("attitude_and_vibe", "")).strip(),
                    "key_shared_moments": moments,
                    "source_story_ids": src_stories,
                    "min_relationship_stage": "stranger",
                    "required_flags": [],
                    "priority": priority,
                    "split": "train",
                    "enabled": True,
                }
            except Exception as exc:
                if attempt == 2:
                    print(f"[WARN] Failed {speaker}: {exc}", file=sys.stderr)
                await asyncio.sleep(1.2 * (attempt + 1))
    return None


async def main_async(args: argparse.Namespace) -> int:
    _load_dotenv(ROOT / ".env")
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] DEEPSEEK_API_KEY missing", file=sys.stderr)
        return 1
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()

    corpus_dir = ROOT / "corpus" / args.character_id
    char_dir = ROOT / "characters" / args.character_id
    char_card = json.loads((char_dir / "character_card.json").read_text(encoding="utf-8"))

    timeline_rows = _load_jsonl(corpus_dir / "canon" / "timeline.jsonl")
    train_story_ids = {str(r["story_id"]) for r in timeline_rows if r.get("split") == "train"}
    non_train_ids = {str(r["story_id"]) for r in timeline_rows if r.get("split") != "train"}
    assert not (train_story_ids & non_train_ids), "timeline split overlap!"

    mined_rows = _load_jsonl(corpus_dir / "canon" / "relationships_mined.jsonl")
    merged: dict[str, dict[str, Any]] = {}
    for row in mined_rows:
        raw_sp = str(row.get("co_speaker", "")).strip()
        if not raw_sp or raw_sp in SKIP_SPEAKERS:
            continue
        sp = SPEAKER_MERGE_MAP.get(raw_sp, raw_sp)
        bucket = merged.setdefault(
            sp,
            {
                "speaker": sp,
                "shared_story_count": 0,
                "observed_address_forms": {},
                "sample_train_exchanges": [],
            },
        )
        bucket["shared_story_count"] += int(row.get("shared_story_count", 0))
        for k, v in (row.get("observed_address_forms") or {}).items():
            bucket["observed_address_forms"][k] = bucket["observed_address_forms"].get(k, 0) + int(v)
        for ex in row.get("sample_train_exchanges") or []:
            if str(ex.get("story_id", "")) in train_story_ids:
                bucket["sample_train_exchanges"].append(ex)

    # Load train-only canon episodes for richer evidence
    canon_ep_path = char_dir / "canon_episodes.json"
    all_eps: list[dict[str, Any]] = []
    if canon_ep_path.exists():
        pack = json.loads(canon_ep_path.read_text(encoding="utf-8"))
        all_eps = [ep for ep in pack.get("episodes", []) if str(ep.get("story_id")) in train_story_ids]

    targets = [
        b
        for b in merged.values()
        if b["shared_story_count"] >= args.min_stories
    ]
    targets.sort(key=lambda b: -b["shared_story_count"])
    print(f"[INFO] Found {len(targets)} named speakers with >= {args.min_stories} shared stories")

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    sem = asyncio.Semaphore(args.concurrency)

    tasks = []
    for b in targets:
        sp = b["speaker"]
        sp_key = sp[:2] if len(sp) >= 2 else sp
        matching_eps = [
            ep
            for ep in all_eps
            if sp in " ".join(ep.get("participants", []))
            or sp in ep.get("summary", "")
            or (len(sp_key) >= 2 and sp_key in " ".join(ep.get("entities", [])))
        ]
        # Prefer slice-of-life/csprt/event/dear_fktn episodes over late dramatic climaxes
        matching_eps.sort(
            key=lambda ep: (
                0
                if any(tag in str(ep.get("story_id", "")) for tag in ("dear_fktn_00", "csprt", "event_"))
                else 1,
                str(ep.get("story_id", "")),
            )
        )
        tasks.append(
            _distill_one(
                client,
                args.model,
                char_card=char_card,
                speaker=sp,
                observed_addr=b["observed_address_forms"],
                exchanges=b["sample_train_exchanges"],
                episodes=matching_eps,
                sem=sem,
                train_story_ids=train_story_ids,
            )
        )

    results = await asyncio.gather(*tasks)
    entries = [r for r in results if r is not None]

    # Strict anti-leakage assertion
    for ent in entries:
        leaked = [sid for sid in ent["source_story_ids"] if sid in non_train_ids or sid not in train_story_ids]
        if leaked:
            raise AssertionError(f"Non-train leakage in {ent['id']}: {leaked}")

    # Deduplicate IDs deterministically
    seen_ids: set[str] = set()
    for ent in entries:
        eid = ent["id"]
        if eid in seen_ids:
            idx = 2
            while f"{eid}_{idx}" in seen_ids:
                idx += 1
            ent["id"] = f"{eid}_{idx}"
        seen_ids.add(ent["id"])

    out_path = char_dir / "relationships.json"
    out_doc = {
        "version": "1.0.0",
        "character_id": args.character_id,
        "split_policy": "train_only",
        "entries": entries,
    }
    out_path.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {len(entries)} train-only relationship cards to {out_path.relative_to(ROOT)}")
    return 0


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Build structured train-only relationships.json")
    parser.add_argument("--character-id", default="fujita_kotone")
    parser.add_argument("--min-stories", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
