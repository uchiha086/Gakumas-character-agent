#!/usr/bin/env python3
"""Offline resumable builder for train-only Dynamic Style Few-Shot exemplars.

Reads corpus/<id>/dialogue/multi_turn_scenes.jsonl and canon/timeline.jsonl,
strictly enforces split == "train" (ZERO dev/blind leakage), samples diverse
high-signal canon exchanges, and adapts them via DeepSeek into concise Style-A
Chinese spoken exemplars written to characters/<id>/style_exemplars.json.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent
VALID_GEARS = frozenset(
    {"playful_tease", "flustered_tsukkomi", "casual_banter", "sincere_vulnerable"}
)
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
)

SYSTEM_PROMPT = """你是日本动画/Galgame 官方简体中文化台词总监，正在为《学园偶像大师》藤田琴音提炼「动态口语语感范例库」。
目标风格：纯正日本动画/轻小说官方简体中文化口语感——短碎句、鲜活可爱又有反差，同时保留日系日常常识（日元、便利店、自动贩卖机、电车、商店街、寮、定期考査/赤点、レッスン、前辈敬语感与后辈撒娇感）。
善用自然日式中文口语节奏（如「真是的」「……什么的」「太狡猾了吧」「诶——？」「总觉得……」「～呢/～嘛/～哟/♪」）。四个情绪档位：
- playful_tease（营业/撒娇/耍滑头档）：轻快后辈半敬语+拖尾音，俏皮小算计，爱装乖或逗制作人/前辈
- flustered_tsukkomi（一秒破功/日漫吐槽档）：极短促直白碎句（如「诶诶？！」「才、才不是那样呢！」「等、等一下啦！」「太狡猾了吧！」）
- casual_banter（日式学园日常拌嘴档）：随意可爱的同级生/搭档短话，自然停顿
- sincere_vulnerable（认真/焦虑/护短脆弱档）：短而真诚，不端着说教、不写正能量小作文

【硬性要求】
1. 每批输入含多个编号 scene（含 JP 对话片段）。请你只挑出其中藤田琴音（ことね）最有活人感、最日式可爱的一段发言/接话，忠实改编成 1~2 条极其短促自然的中文口语（如分两条短气泡，用 "\\n" 分隔，每条 6~28 字）。
2. **绝对禁止**出现任何大陆方言、市井俚语、国内网络热梗或 AI 总结腔：「不过嘛」「总而言之」「综上所述」「首先/其次」「咋了」「咋办」「好歹」「词儿」「咱」「啥」「菜鸟」「打工人」「摆烂」「摸鱼」「内卷」「绝绝子」「抓包」「老实交代」「翻旧账」「微信」「外卖红包」！
3. **绝对禁止**整句漂移成日语或输出括号动作描写。保留自然的人物名（如咲季、手毬、清夏、麻央前辈、星南前辈、佑芽、千奈、莉波前辈、制作人）。
4. 严格输出 JSON 对象：
{
  "items": [
    {
      "scene_id": "原样抄写输入 scene_id",
      "mood_gear": "playful_tease | flustered_tsukkomi | casual_banter | sincere_vulnerable",
      "situation": "10~26字中文具体对话情境（如：被制作人直球夸奖时嘴硬慌乱）",
      "trigger_keywords": ["3~5个高区分度中文口语检索词"],
      "zh_exemplar": "1~2条极短日式中文口语台词（换行符\\n表示分两条短气泡；不含[expr:...]标签；不含任何禁用词）"
    }
  ]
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


def _clean_jp(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\n", " ")).strip()


def _extract_kotone_quote(scene: dict[str, Any]) -> str:
    lines = [
        _clean_jp(str(t.get("jp_text", "")))
        for t in scene.get("turns", [])
        if t.get("speaker") == "ことね" and len(_clean_jp(str(t.get("jp_text", "")))) >= 6
    ]
    if not lines:
        return ""
    # Pick up to 2 punchy consecutive-ish lines
    return " / ".join(lines[:2])[:180]


def _score_scene(scene: dict[str, Any]) -> tuple[int, str]:
    turns = scene.get("turns", [])
    kotone_turns = [
        _clean_jp(str(t.get("jp_text", "")))
        for t in turns
        if t.get("speaker") == "ことね"
    ]
    if not kotone_turns:
        return (-1, "")
    joined = " ".join(kotone_turns)
    score = 0
    # Prefer rich spoken energy and rhythm markers
    for ch in ("！", "？", "～", "♪", "…", "っ", "ッ"):
        score += min(3, joined.count(ch))
    # Prefer concise multi-turn banter with real responses
    if 2 <= len(kotone_turns) <= 5:
        score += 4
    if any(10 <= len(ln) <= 38 for ln in kotone_turns):
        score += 3
    if scene.get("topics"):
        score += 2
    if any(sp not in ("{user}", "ことね", "__narration__") for sp in scene.get("co_speakers", [])):
        score += 2
    # Avoid narration-heavy or overly tiny scenes
    if len(joined) < 18:
        score -= 5
    # Deterministic tie-breaker
    digest = hashlib.sha256(str(scene.get("id", "")).encode()).hexdigest()
    return (score, digest)


def _select_diverse_scenes(
    train_scenes: list[dict[str, Any]], target_count: int
) -> list[dict[str, Any]]:
    # Deduplicate heavily overlapping windows within the same story
    candidates_by_story: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sc in train_scenes:
        jp_quote = _extract_kotone_quote(sc)
        if not jp_quote:
            continue
        score, _ = _score_scene(sc)
        if score < 3:
            continue
        candidates_by_story[str(sc["story_id"])].append(sc)

    # Sort each story's scenes by score descending and keep well-separated windows
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _story_id, scs in candidates_by_story.items():
        scs.sort(key=_score_scene, reverse=True)
        picked_lines: list[int] = []
        for sc in scs:
            start_ln = int(sc.get("start_line", 0))
            if any(abs(start_ln - prev) < 10 for prev in picked_lines):
                continue
            picked_lines.append(start_ln)
            topics = sc.get("topics") or []
            bucket = str(topics[0]) if topics else "general_banter"
            buckets[bucket].append(sc)
            if len(picked_lines) >= 3:
                break

    # Round-robin across topic buckets for maximal situational diversity
    bucket_keys = sorted(buckets.keys())
    for k in bucket_keys:
        buckets[k].sort(key=_score_scene, reverse=True)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    idx = 0
    while len(selected) < target_count:
        progressed = False
        for k in bucket_keys:
            lst = buckets[k]
            if idx < len(lst):
                sc = lst[idx]
                sid = str(sc["id"])
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    selected.append(sc)
                    progressed = True
                    if len(selected) >= target_count:
                        break
        if not progressed:
            break
        idx += 1
    return selected


def _format_batch_prompt(batch: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for sc in batch:
        turns_text = "\n".join(
            f"  [{t.get('speaker') or '旁白'}] {_clean_jp(str(t.get('jp_text', '')))}"
            for t in sc.get("turns", [])[:8]
        )
        topics = ", ".join(sc.get("topics") or ["日常"])
        blocks.append(
            f"### scene_id: {sc['id']}\n"
            f"topics: {topics}\n"
            f"{turns_text}"
        )
    return "\n\n".join(blocks)


def _clean_zh_exemplar(raw: str) -> str:
    text = raw.strip()
    # Remove accidental leading [expr:...] tags or quotes
    text = re.sub(r"^\[expr:[a-z_]+\]\s*", "", text)
    text = text.strip("「」\"'")
    # Remove bracketed stage directions
    text = re.sub(r"（[^）]{1,16}）|\*[^*]{1,16}\*", "", text)
    # Normalize literal escaped \n if present
    text = text.replace("\\n", "\n")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[:2])


async def _process_batch(
    client: AsyncOpenAI,
    model: str,
    batch: list[dict[str, Any]],
    sem: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    scene_map = {str(sc["id"]): sc for sc in batch}
    user_msg = _format_batch_prompt(batch)
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.4,
                    max_tokens=2200,
                    response_format={"type": "json_object"},
                    timeout=45.0,
                )
                content = (resp.choices[0].message.content or "").strip()
                parsed = json.loads(content)
                items = parsed.get("items", [])
                if not isinstance(items, list):
                    continue
                out: list[dict[str, Any]] = []
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    sid = str(it.get("scene_id", "")).strip()
                    sc = scene_map.get(sid)
                    if sc is None:
                        continue
                    gear = str(it.get("mood_gear", "")).strip()
                    if gear not in VALID_GEARS:
                        gear = "casual_banter"
                    zh_ex = _clean_zh_exemplar(str(it.get("zh_exemplar", "")))
                    if len(zh_ex) < 4 or any(bp in zh_ex for bp in BANNED_PHRASES):
                        continue
                    situation = str(it.get("situation", "")).strip()
                    if len(situation) < 4:
                        continue
                    kws_raw = it.get("trigger_keywords", [])
                    kws: list[str] = []
                    if isinstance(kws_raw, list):
                        for kw in kws_raw:
                            s = str(kw).strip()
                            if s and s not in kws:
                                kws.append(s)
                            if len(kws) >= 6:
                                break
                    jp_src = _extract_kotone_quote(sc)
                    if not jp_src:
                        continue
                    out.append(
                        {
                            "scene_id": sid,
                            "story_id": str(sc["story_id"]),
                            "mood_gear": gear,
                            "situation": situation,
                            "trigger_keywords": kws,
                            "jp_source": jp_src,
                            "zh_exemplar": zh_ex,
                            "split": "train",
                            "enabled": True,
                        }
                    )
                return out
            except Exception as exc:
                if attempt == 2:
                    print(f"[WARN] Batch failed after 3 tries: {exc}", file=sys.stderr)
                await asyncio.sleep(1.5 * (attempt + 1))
    return []


async def main_async(args: argparse.Namespace) -> int:
    _load_dotenv(ROOT / ".env")
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] DEEPSEEK_API_KEY not found in environment or .env", file=sys.stderr)
        return 1
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
    model = args.model

    corpus_dir = ROOT / "corpus" / args.character_id
    timeline_rows = _load_jsonl(corpus_dir / "canon" / "timeline.jsonl")
    train_story_ids = {str(r["story_id"]) for r in timeline_rows if r.get("split") == "train"}
    non_train_story_ids = {str(r["story_id"]) for r in timeline_rows if r.get("split") != "train"}
    assert not (train_story_ids & non_train_story_ids), "timeline split overlap!"

    scenes = _load_jsonl(corpus_dir / "dialogue" / "multi_turn_scenes.jsonl")
    train_scenes = [
        sc
        for sc in scenes
        if sc.get("split") == "train" and str(sc.get("story_id")) in train_story_ids
    ]
    print(f"[INFO] Loaded {len(train_scenes)} train-only canon scenes (from {len(train_story_ids)} train stories)")

    selected = _select_diverse_scenes(train_scenes, target_count=args.target_count)
    print(f"[INFO] Selected {len(selected)} diverse high-signal scenes for distillation")

    ckpt_path = ROOT / "data" / "eval_runs" / f"style_exemplars_ckpt_{args.character_id}.jsonl"
    if args.rebuild and ckpt_path.exists():
        ckpt_path.unlink()
        print(f"[INFO] Cleared existing checkpoint {ckpt_path.name} for clean rebuild")
    existing_rows = _load_jsonl(ckpt_path)
    done_by_scene: dict[str, dict[str, Any]] = {}
    for row in existing_rows:
        sid = str(row.get("scene_id", ""))
        story_id = str(row.get("story_id", ""))
        if sid and story_id in train_story_ids and not any(bp in str(row.get("zh_exemplar", "")) for bp in BANNED_PHRASES):
            done_by_scene[sid] = row

    pending = [sc for sc in selected if str(sc["id"]) not in done_by_scene]
    print(f"[INFO] Resuming checkpoint: {len(done_by_scene)} cached, {len(pending)} pending")

    if pending:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        sem = asyncio.Semaphore(args.concurrency)
        batches = [pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
        tasks = [_process_batch(client, model, b, sem) for b in batches]
        for idx, coro in enumerate(asyncio.as_completed(tasks), start=1):
            batch_out = await coro
            for row in batch_out:
                if row["story_id"] not in train_story_ids:
                    continue
                done_by_scene[row["scene_id"]] = row
                _append_jsonl(ckpt_path, row)
            if idx % 5 == 0 or idx == len(batches):
                print(f"[INFO] Progress: {idx}/{len(batches)} batches done, {len(done_by_scene)} exemplars ready")

    # Assemble deterministic output strictly from train_story_ids
    exemplars: list[dict[str, Any]] = []
    for i, (_sid, row) in enumerate(sorted(done_by_scene.items()), start=1):
        story_id = str(row["story_id"])
        if story_id in non_train_story_ids or story_id not in train_story_ids:
            raise AssertionError(f"Non-train story_id leakage detected: {story_id}")
        exemplars.append(
            {
                "id": f"stex_{i:03d}",
                "story_id": story_id,
                "mood_gear": row["mood_gear"],
                "situation": row["situation"],
                "trigger_keywords": row["trigger_keywords"],
                "jp_source": row["jp_source"],
                "zh_exemplar": row["zh_exemplar"],
                "split": "train",
                "enabled": True,
            }
        )

    out_path = ROOT / "characters" / args.character_id / "style_exemplars.json"
    pack = {
        "version": "1.0.0",
        "character_id": args.character_id,
        "split_policy": "train_only",
        "exemplars": exemplars,
    }
    out_path.write_text(json.dumps(pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    gear_counts: dict[str, int] = defaultdict(int)
    for ex in exemplars:
        gear_counts[ex["mood_gear"]] += 1
    banned_hits = sum(1 for ex in exemplars if any(bp in ex["zh_exemplar"] for bp in BANNED_PHRASES))
    print(f"[PASS] Wrote {len(exemplars)} train-only style exemplars to {out_path.relative_to(ROOT)}")
    print(f"[INFO] Mood gear distribution: {dict(gear_counts)} | banned_phrase_hits={banned_hits}")
    return 0


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Build train-only dynamic style exemplars.")
    parser.add_argument("--character-id", default="fujita_kotone")
    parser.add_argument("--target-count", type=int, default=260)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--rebuild", action="store_true", help="Clear checkpoint and re-distill all exemplars")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
