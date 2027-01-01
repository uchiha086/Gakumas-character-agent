#!/usr/bin/env python3
"""Offline resumable DeepSeek distiller for canon episodes & third-party profiles.

Reads complete Japanese scripts from corpus/<id>/dialogue/:
  - stories_full.jsonl       -> Chinese structured CanonEpisodes (strict split filter)
  - mentions_by_others.jsonl -> Third-party persona observations (is_character_known=false)

Never fabricates plot details: strictly summarizes only facts present in the provided script.
Supports resumable incremental JSONL checkpointing.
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
VALID_STAGES = frozenset({"stranger", "acquaintance", "friend", "close", "intimate"})

EPISODE_SYSTEM_PROMPT = """你是一个严谨的日文游戏剧本结构化摘要器。
请只根据用户提供的完整日文剧情脚本，忠实提炼成简体中文 JSON 对象。严禁脑补未出现的剧情、人名、日期或关系设定。
输出必须是合法 JSON 对象，字段如下：
{
  "title": "6~20字简洁中文剧情标题（准确概括本话事件）",
  "summary": "60~200字中文结构化事件摘要，包含起因、关键经过/转折、目标角色的真实情绪或心理反应、以及结局",
  "participants": ["登场人物中文名列表，如目标角色、制作人、花海咲季"],
  "entities": ["双语关键实体词列表（人物/曲名/活动/地点，含日文原名和中文名）"],
  "keywords": ["4~8个具体事件中文触发词，避免过于宽泛的词如开心/今天/聊天"],
  "emotional_arc": "8~24字中文情绪变化弧线，如：紧张退缩→被肯定后嘴硬暗爽",
  "suggested_stage": "stranger | acquaintance | friend | close | intimate（默认从严：普通日常/初遇/组合/活动选 stranger；明确熟悉合作或中期亲爱度选 acquaintance；深入交心/家庭隐私/强情感信任选 friend；特别亲密的告白或核心羁绊选 close）"
}
注意：若脚本仅为简短系统提示/教学，仍须忠实概括其内容，保持 summary 至少 20 字。"""

THIRD_PARTY_SYSTEM_PROMPT = """你是一个严谨的日文角色侧写分析器。
以下剧情中目标角色本人并未出场，仅由其他角色在对话中提及她。
请只根据提供的原文片段，提炼“他人眼中的她 / 侧面性格特征 / 校园口碑”。严禁脑补未在原文中出现的信息。
输出必须是合法 JSON 对象，字段如下：
{
  "perception_summary": "40~160字中文总结：其他角色是如何评价、提起或看待目标角色的",
  "traits_observed": ["2~5个侧面性格/行为标签"],
  "evidence_quotes": ["1~3句最关键的日文原文短引句"]
}"""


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
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _format_script(lines: list[dict[str, Any]], max_chars: int = 12000) -> str:
    rendered = [f"[{ln.get('speaker') or '旁白'}] {ln.get('jp_text', '')}" for ln in lines]
    text = "\n".join(rendered)
    if len(text) <= max_chars:
        return text
    # Keep head and tail intact if unusually long
    head = text[: max_chars // 2]
    tail = text[-(max_chars // 2) :]
    return f"{head}\n…（中段省略）…\n{tail}"


def _clean_str_list(val: Any, limit: int = 10) -> list[str]:
    if not isinstance(val, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= limit:
                break
    return out


def _safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", raw).strip("_")
    return cleaned[:90] or "ep_unknown"


def _compute_priority(category: str, kotone_lines: int) -> int:
    base = {
        "dear": 85,
        "cidol": 80,
        "pstory": 78,
        "unit": 75,
        "event": 72,
        "csprt": 65,
        "pevent": 60,
        "pgrowth": 55,
        "live": 52,
        "startup": 45,
        "tutorial": 40,
    }.get(category, 50)
    bonus = min(10, kotone_lines // 10)
    return max(1, min(100, base + bonus))


def _clamp_stage(category: str, story_id: str, suggested: str) -> str:
    stage = suggested if suggested in VALID_STAGES else "stranger"
    if category == "dear":
        m = re.search(r"_(\d{3})", story_id)
        if m:
            ep_num = int(m.group(1))
            if ep_num <= 3:
                return "stranger"
            if ep_num <= 10 and stage in {"close", "intimate"}:
                return "acquaintance"
            if ep_num >= 11 and stage == "stranger":
                return "friend"
    return stage


async def _call_json(
    client: AsyncOpenAI,
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 600,
    retries: int = 4,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                top_p=0.95,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                timeout=45.0,
            )
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                raise ValueError("Empty JSON response from LLM")
            data = json.loads(content)
            if not isinstance(data, dict):
                raise ValueError("Response JSON is not an object")
            return data
        except Exception as exc:
            last_exc = exc
            await asyncio.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"DeepSeek call failed after {retries} attempts: {last_exc}")


def _character_display_label(character_id: str) -> str:
    card_path = ROOT / "characters" / character_id / "character_card.json"
    if card_path.exists():
        try:
            name = str(json.loads(card_path.read_text(encoding="utf-8")).get("name") or "").strip()
            if name:
                return f"{name}（{character_id}）"
        except (OSError, ValueError):
            pass
    return character_id


async def distill_episodes(
    *,
    client: AsyncOpenAI,
    model: str,
    stories_path: Path,
    checkpoint_path: Path,
    output_pack_path: Path,
    character_id: str,
    target_splits: frozenset[str],
    concurrency: int,
    split_policy: str,
) -> int:
    all_stories = _load_jsonl(stories_path)
    selected = [s for s in all_stories if str(s.get("split")) in target_splits]
    existing_rows = _load_jsonl(checkpoint_path)
    done_map: dict[str, dict[str, Any]] = {str(r["story_id"]): r for r in existing_rows}
    char_label = _character_display_label(character_id)

    pending = [s for s in selected if str(s["story_id"]) not in done_map]
    print(
        f"[episodes] target_splits={sorted(target_splits)}, selected={len(selected)}, "
        f"already_done={len(selected) - len(pending)}, pending={len(pending)}"
    )

    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    completed = 0
    failed = 0

    async def worker(story: dict[str, Any]) -> None:
        nonlocal completed, failed
        sid = str(story["story_id"])
        cat = str(story["story_category"])
        script_text = _format_script(story.get("lines", []))
        user_prompt = (
            f"剧情编号：{sid}\n"
            f"剧情类别：{cat}\n"
            f"共现人物：{', '.join(story.get('co_speakers', []))}\n"
            f"目标角色：{char_label}\n\n"
            f"【完整日文剧本】\n{script_text}"
        )
        async with sem:
            try:
                parsed = await _call_json(
                    client,
                    model=model,
                    system_prompt=EPISODE_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    max_tokens=600,
                )
                title = str(parsed.get("title") or sid).strip()[:60]
                summary = str(parsed.get("summary") or "").strip()[:390]
                if len(summary) < 10:
                    raise ValueError(f"Summary too short for {sid}: {summary!r}")
                arc = str(parsed.get("emotional_arc") or "平稳过渡").strip()[:80]
                suggested_stage = str(parsed.get("suggested_stage") or "stranger").strip().lower()
                record: dict[str, Any] = {
                    "id": f"ep_{_safe_id(sid)}",
                    "story_id": sid,
                    "story_category": cat,
                    "title": title,
                    "summary": summary,
                    "participants": _clean_str_list(parsed.get("participants"), 12),
                    "entities": _clean_str_list(parsed.get("entities"), 14),
                    "keywords": _clean_str_list(parsed.get("keywords"), 10),
                    "emotional_arc": arc,
                    "min_relationship_stage": _clamp_stage(cat, sid, suggested_stage),
                    "required_flags": [],
                    "priority": _compute_priority(cat, int(story.get("kotone_line_count", 0))),
                    "split": str(story["split"]),
                    "enabled": True,
                }
                async with write_lock:
                    _append_jsonl(checkpoint_path, record)
                    done_map[sid] = record
                    completed += 1
                    if completed % 20 == 0 or completed == len(pending):
                        print(f"  [episodes] progress {completed}/{len(pending)} (failed={failed})")
            except Exception as exc:
                failed += 1
                print(f"  [episodes][ERROR] {sid}: {exc}", file=sys.stderr)

    await asyncio.gather(*(worker(s) for s in pending))

    # Assemble clean sorted runtime pack containing ONLY target_splits
    pack_episodes = sorted(
        (done_map[str(s["story_id"])] for s in selected if str(s["story_id"]) in done_map),
        key=lambda e: (str(e["story_category"]), str(e["story_id"])),
    )
    pack = {
        "version": "1.0.0",
        "character_id": character_id,
        "split_policy": split_policy,
        "episodes": pack_episodes,
    }
    output_pack_path.parent.mkdir(parents=True, exist_ok=True)
    output_pack_path.write_text(
        json.dumps(pack, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[PASS] Wrote {len(pack_episodes)} canon episodes to {output_pack_path} (failed={failed})")
    return 1 if failed else 0


async def distill_third_party(
    *,
    client: AsyncOpenAI,
    model: str,
    mentions_path: Path,
    checkpoint_path: Path,
    character_id: str,
    concurrency: int,
) -> int:
    mentions = _load_jsonl(mentions_path)
    existing_rows = _load_jsonl(checkpoint_path)
    done_map: dict[str, dict[str, Any]] = {str(r["story_id"]): r for r in existing_rows}
    pending = [m for m in mentions if str(m["story_id"]) not in done_map]
    char_label = _character_display_label(character_id)
    print(
        f"[third_party] total={len(mentions)}, already_done={len(mentions) - len(pending)}, pending={len(pending)}"
    )

    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    completed = 0
    failed = 0

    async def worker(item: dict[str, Any]) -> None:
        nonlocal completed, failed
        sid = str(item["story_id"])
        cat = str(item["story_category"])
        excerpts_text: list[str] = []
        for ex in item.get("mention_excerpts", [])[:8]:
            win_lines = [f"  [{w.get('speaker') or '旁白'}] {w.get('jp_text', '')}" for w in ex.get("window", [])]
            excerpts_text.append("\n".join(win_lines))
        user_prompt = (
            f"剧情编号：{sid}\n"
            f"剧情类别：{cat}\n"
            f"登场发言人：{', '.join(item.get('speakers', []))}\n"
            f"目标角色：{char_label}（本话未出场）\n\n"
            f"【提及片段上下文】\n" + "\n---\n".join(excerpts_text)
        )
        async with sem:
            try:
                parsed = await _call_json(
                    client,
                    model=model,
                    system_prompt=THIRD_PARTY_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    max_tokens=450,
                )
                summary = str(parsed.get("perception_summary") or "").strip()[:300]
                if not summary:
                    raise ValueError(f"Empty perception_summary for {sid}")
                record: dict[str, Any] = {
                    "id": f"tp_{_safe_id(sid)}",
                    "story_id": sid,
                    "story_category": cat,
                    "character_id": character_id,
                    "split": str(item["split"]),
                    "speakers": _clean_str_list(item.get("speakers"), 12),
                    "perception_summary": summary,
                    "traits_observed": _clean_str_list(parsed.get("traits_observed"), 8),
                    "evidence_quotes": _clean_str_list(parsed.get("evidence_quotes"), 5),
                    "is_character_known": False,
                    "usage": "persona_profiling_only",
                }
                async with write_lock:
                    _append_jsonl(checkpoint_path, record)
                    done_map[sid] = record
                    completed += 1
                    if completed % 20 == 0 or completed == len(pending):
                        print(f"  [third_party] progress {completed}/{len(pending)} (failed={failed})")
            except Exception as exc:
                failed += 1
                print(f"  [third_party][ERROR] {sid}: {exc}", file=sys.stderr)

    await asyncio.gather(*(worker(m) for m in pending))
    print(f"[PASS] Wrote {len(done_map)} third-party profile records to {checkpoint_path} (failed={failed})")
    return 1 if failed else 0


async def _async_main(args: argparse.Namespace) -> int:
    _load_dotenv(ROOT / ".env")
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        print("Missing DEEPSEEK_API_KEY in environment or .env", file=sys.stderr)
        return 1
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
    client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    corpus_dir: Path = args.corpus_dir
    target_splits = frozenset(s.strip() for s in args.splits.split(",") if s.strip())
    if target_splits == {"train"}:
        split_policy = "train_only"
    elif target_splits == {"train", "dev"}:
        split_policy = "train_dev"
    else:
        split_policy = "all"

    rc = 0
    if args.mode in {"episodes", "all"}:
        rc |= await distill_episodes(
            client=client,
            model=args.model,
            stories_path=corpus_dir / "dialogue" / "stories_full.jsonl",
            checkpoint_path=corpus_dir / "derived" / "canon_episodes_distilled.jsonl",
            output_pack_path=ROOT / "characters" / args.character_id / "canon_episodes.json",
            character_id=args.character_id,
            target_splits=target_splits,
            concurrency=args.concurrency,
            split_policy=split_policy,
        )
    if args.mode in {"third_party", "all"}:
        rc |= await distill_third_party(
            client=client,
            model=args.model,
            mentions_path=corpus_dir / "dialogue" / "mentions_by_others.jsonl",
            checkpoint_path=corpus_dir / "behavior" / "third_party_profile.jsonl",
            character_id=args.character_id,
            concurrency=args.concurrency,
        )
    await client.close()
    return rc


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Distill full canon scripts with DeepSeek.")
    parser.add_argument("--character-id", default="fujita_kotone")
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus/fujita_kotone"))
    parser.add_argument("--mode", choices=("episodes", "third_party", "all"), default="all")
    parser.add_argument("--splits", default="train", help="Comma-separated splits for canon_episodes.json")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
